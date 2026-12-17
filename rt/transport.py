"""Full attention with one discrete, stage-specific key rotation per cell pair."""

import torch
from torch import nn
from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention
from torch.utils.checkpoint import checkpoint


def skew_symmetric_4x4(params: torch.Tensor) -> torch.Tensor:
    """Map (..., 6) unconstrained parameters to (..., 4, 4) skew-symmetric matrices in so(4)."""
    a = params.new_zeros((*params.shape[:-1], 4, 4))
    a[..., 0, 1] = params[..., 0]
    a[..., 0, 2] = params[..., 1]
    a[..., 0, 3] = params[..., 2]
    a[..., 1, 2] = params[..., 3]
    a[..., 1, 3] = params[..., 4]
    a[..., 2, 3] = params[..., 5]
    return a - a.transpose(-1, -2)


def pair_categories(nodes, parents, tables, columns):
    """Return local bank indices [B,S,S] for each stage. Index zero means identity.

    Row IDs are database-wide. Any non-null FK suffices, including repeated
    references. Padding is handled independently of all these categories.
    """
    same_column = (tables[:, :, None] == tables[:, None, :]) & (
        columns[:, :, None] == columns[:, None, :]
    )
    same_row = nodes[:, :, None] == nodes[:, None, :]
    # Accumulate one slot at a time to bound memory even on wide schemas.
    forward = torch.zeros_like(same_row)
    for target in parents.unbind(-1):
        forward |= (target[:, :, None] >= 0) & (target[:, :, None] == nodes[:, None, :])
    feature = (~forward).to(torch.uint8) + 1
    feature.masked_fill_(same_row, 0)
    return ~same_column, feature, ~forward.transpose(1, 2)


def rotate_keys(keys, rotation):
    """Apply one SO(4) map per head and group of four, leaving any tail unchanged."""
    width = 4 * (keys.size(-1) // 4)
    blocks = keys[..., :width].unflatten(-1, (-1, 4))
    rotated = torch.einsum("bhsgi,hgji->bhsgj", blocks, rotation).flatten(-2)
    if width < keys.size(-1):
        rotated = torch.cat([rotated, keys[..., width:]], dim=-1)
    return rotated


def _score_chunk(q, v, categories, invalid, *banks):
    # Select scalars before the single normalization over the original S keys.
    logits = q @ banks[0].transpose(-2, -1)
    for index, keys in enumerate(banks[1:], 1):
        alternate = q @ keys.transpose(-2, -1)
        logits = torch.where(categories[:, None] == index, alternate, logits)
    logits = logits * (q.size(-1) ** -0.5)
    # Entirely padded contexts and empty control neighborhoods must return zero.
    logits = logits.masked_fill(invalid, -torch.inf)
    logits = logits.masked_fill(invalid.all(-1, keepdim=True), 0)
    dtype = torch.float32 if q.dtype in (torch.float16, torch.bfloat16) else q.dtype
    weights = logits.softmax(-1, dtype=dtype).masked_fill(invalid, 0)
    return weights.to(v.dtype) @ v


def chunked_attention(q, v, banks, categories, invalid, *, chunk_size=128):
    """Use the same dot products, softmax precision and recomputation in all trials.

    invalid has shape [B,1,1,S] for key padding, [B,1,S,S] for the masked control.
    """
    pieces = []
    for start in range(0, q.size(2), chunk_size):
        sl = slice(start, start + chunk_size)
        exclude = invalid if invalid.size(2) == 1 else invalid[:, :, sl]
        ids = None if categories is None else categories[:, sl]
        args = (q[:, :, sl], v, ids, exclude, *banks)
        if torch.is_grad_enabled() and q.size(2) > chunk_size:
            part = checkpoint(
                _score_chunk, *args, use_reentrant=False, preserve_rng_state=False
            )
        else:
            part = _score_chunk(*args)
        pieces.append(part)
    return torch.cat(pieces, dim=2) if len(pieces) > 1 else pieces[0]


_cuda_flex = torch.compile(flex_attention)
_cuda_mask = torch.compile(create_block_mask)


def bank_mask(categories, padding, count):
    """Select one bank per valid pair. Single-bank exclusions use True to skip."""
    batch, length = padding.shape

    def visible(b, h, q, kv):
        key = kv % length
        valid = ~padding[b, q] & ~padding[b, key]
        if categories is None:
            return valid
        return valid & (categories[b, q, key] == kv // length)

    build = _cuda_mask if padding.is_cuda else create_block_mask
    return build(visible, batch, None, length, count * length, device=padding.device)


def flex_banks(q, k, v, mask, rotations):
    if rotations is not None:
        banks = [k] + [rotate_keys(k, r) for r in rotations.unbind(0)]
        k = torch.cat(banks, dim=2)
        v = torch.cat([v] * len(banks), dim=2)
    attend = _cuda_flex if q.is_cuda else flex_attention
    return attend(q, k, v, block_mask=mask)


def full_attention(q, k, v, categories, padding, rotations, *, chunk_size=128):
    """Every valid query compares with every valid key, including unrelated cells."""
    banks = (k,)
    if rotations is not None:
        banks += tuple(rotate_keys(k, r) for r in rotations.unbind(0))
    out = chunked_attention(
        q, v, banks, categories, padding[:, None, None, :], chunk_size=chunk_size
    )
    return out.masked_fill(padding[:, None, :, None], 0)


class TransportAttention(nn.Module):
    """One attention stage with its own projections and head normalization."""

    attend = staticmethod(full_attention)

    def __init__(self, d_model, num_heads):
        super().__init__()
        self.heads = num_heads
        d_head = d_model // num_heads
        self.q_norm = nn.RMSNorm(d_head)
        self.k_norm = nn.RMSNorm(d_head)
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, categories, padding, rotations):
        def heads(y):
            return y.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        q = self.q_norm(heads(self.wq(x)))
        k = self.k_norm(heads(self.wk(x)))
        v = heads(self.wv(x))
        if isinstance(categories, BlockMask):
            out = flex_banks(q, k, v, categories, rotations)
        else:
            out = self.attend(q, k, v, categories, padding, rotations)
        return self.wo(out.transpose(1, 2).flatten(2))
