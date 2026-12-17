"""RT-Transport cell embeddings, directed attention blocks and prediction heads."""

import torch
import torch.nn.functional as F
from torch import nn

from . import DEFAULT_FK_SLOTS
from .pooling import LateRowPooler
from .transport import TransportAttention, bank_mask, pair_categories, skew_symmetric_4x4


class FFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class TransportBlock(nn.Module):
    """Three independent pre-norm attention updates followed by one SwiGLU."""

    attn_types = ("col", "feat", "nbr")

    def __init__(self, d_model, num_heads, d_ff, *, attention_cls):
        super().__init__()
        self.norms = nn.ModuleDict(
            {name: nn.RMSNorm(d_model) for name in (*self.attn_types, "ffn")}
        )
        self.attns = nn.ModuleDict(
            {name: attention_cls(d_model, num_heads) for name in self.attn_types}
        )
        self.ffn = FFN(d_model, d_ff)
        self.angles = None

    def forward(self, x, categories, padding):
        rotations = (None, None, None)
        if self.angles is not None:
            skew = skew_symmetric_4x4(self.angles.float())
            rotations = torch.linalg.matrix_exp(skew).to(x.dtype).split((1, 2, 1))
        for i, name in enumerate(self.attn_types):
            x = x + self.attns[name](
                self.norms[name](x), categories[i], padding, rotations[i]
            )
        return x + self.ffn(self.norms["ffn"](x))


class RelationalTransformer(nn.Module):
    attention_cls = TransportAttention
    checkpoint_marker = "_full_attention_v2"

    def __init__(
        self,
        num_blocks: int,
        d_model: int,
        d_text: int,
        num_heads: int,
        d_ff: int,
        *,
        use_rotations: bool = True,
        use_flex: bool = False,
        row_pool: bool = False,
        pool_after: int = 2,
        max_f2p_nbrs: int = DEFAULT_FK_SLOTS,
    ):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
            )
        if row_pool and not (1 <= pool_after < num_blocks):
            raise ValueError(
                f"When row_pool=True, pool_after ({pool_after}) must satisfy 1 <= pool_after < num_blocks ({num_blocks})"
            )

        self.enc_dict = nn.ModuleDict(
            {
                "number": nn.Linear(1, d_model, bias=True),
                "text": nn.Linear(d_text, d_model, bias=True),
                "datetime": nn.Linear(1, d_model, bias=True),
                "col_name": nn.Linear(d_text, d_model, bias=True),
                "boolean": nn.Linear(1, d_model, bias=True),
            }
        )
        self.dec_dict = nn.ModuleDict(
            {
                "number": nn.Linear(d_model, 1, bias=True),
                "text": nn.Linear(d_model, d_text, bias=True),
                "datetime": nn.Linear(d_model, 1, bias=True),
                "boolean": nn.Linear(d_model, 1, bias=True),
            }
        )
        self.norm_dict = nn.ModuleDict(
            {
                "number": nn.RMSNorm(d_model),
                "text": nn.RMSNorm(d_model),
                "datetime": nn.RMSNorm(d_model),
                "col_name": nn.RMSNorm(d_model),
                "boolean": nn.RMSNorm(d_model),
            }
        )
        self.mask_embs = nn.ParameterDict(
            {
                t: nn.Parameter(torch.randn(d_model))
                for t in ["number", "text", "datetime", "boolean"]
            }
        )
        # Also distinguish weights-only checkpoints when rotations are disabled.
        self.register_buffer(self.checkpoint_marker, torch.tensor(1, dtype=torch.uint8))
        self.max_f2p_nbrs = max_f2p_nbrs
        self.use_rotations = use_rotations
        self.use_flex = use_flex
        self.row_pooler = LateRowPooler(d_model) if row_pool else None
        self.pool_after = pool_after if row_pool else num_blocks
        self.blocks = nn.ModuleList(
            TransportBlock(
                d_model,
                num_heads,
                d_ff,
                attention_cls=self.attention_cls,
            )
            for _ in range(num_blocks)
        )
        self.norm_out = nn.RMSNorm(d_model)
        self.d_model = d_model

        # Draw rotation parameters last so the same seed reproduces every
        # original RT backbone weight, including the later blocks and FFNs.
        if use_rotations:
            d_head = d_model // num_heads
            if d_head < 4:
                raise ValueError("SO(4) transport requires head width >= 4")
            for block in self.blocks:
                # Column other, feature parent, feature other, neighbor other.
                block.angles = nn.Parameter(
                    torch.randn(4, num_heads, d_head // 4, 6) * 0.1
                )

    def _pair_data(self, nodes, parents, tables, columns, padding):
        if not self.use_rotations:
            return (None,) * 3
        return pair_categories(nodes, parents, tables, columns)

    def _attention_data(self, nodes, parents, tables, columns, padding):
        pairs = self._pair_data(nodes, parents, tables, columns, padding)
        if not self.use_flex:
            return pairs
        if pairs[0] is None:
            return (bank_mask(None, padding, 1),) * 3
        counts = (2, 3, 2) if self.use_rotations else (1, 1, 1)
        return tuple(bank_mask(ids, padding, n) for ids, n in zip(pairs, counts))

    def forward(self, batch: dict[str, torch.Tensor]):
        node_idxs = batch["node_idxs"]
        f2p_nbr_idxs = batch["f2p_nbr_idxs"]
        col_name_idxs = batch["col_name_idxs"]
        table_name_idxs = batch["table_name_idxs"]
        is_padding = batch["is_padding"]
        is_targets = batch.get("is_targets")
        x = 0
        x = x + (
            self.norm_dict["col_name"](
                self.enc_dict["col_name"](batch["col_name_values"])
            )
            * (~is_padding)[..., None]
        )

        for i, t in enumerate(["number", "text", "datetime", "boolean"]):
            x = x + (
                self.norm_dict[t](self.enc_dict[t](batch[t + "_values"]))
                * ((batch["sem_types"] == i) & ~batch["masks"] & ~is_padding)[..., None]
            )
            x = x + (
                self.mask_embs[t]
                * ((batch["sem_types"] == i) & batch["masks"] & ~is_padding)[..., None]
            )

        if f2p_nbr_idxs.size(-1) != self.max_f2p_nbrs:
            raise ValueError("FK slot count does not match transport configuration")
        categories = self._attention_data(
            node_idxs, f2p_nbr_idxs, table_name_idxs, col_name_idxs, is_padding
        )
        for block in self.blocks[: self.pool_after]:
            x = block(x, categories, is_padding)
        if self.row_pooler is not None:
            x_cells = x * (~is_padding)[..., None]
            (
                x_pool,
                node_pool,
                f2p_pool,
                table_pool,
                col_pool,
                pad_pool,
                keep_src_idx,
                keep_mask,
            ) = self.row_pooler.pool(
                x_cells,
                node_idxs=node_idxs,
                f2p_nbr_idxs=f2p_nbr_idxs,
                table_name_idxs=table_name_idxs,
                col_name_idxs=col_name_idxs,
                is_padding=is_padding,
                masks=batch["masks"].bool(),
                is_targets=is_targets,
            )

            categories = self._attention_data(
                node_pool, f2p_pool, table_pool, col_pool, pad_pool
            )
            for block in self.blocks[self.pool_after :]:
                x_pool = block(x_pool, categories, pad_pool)

            x = self.row_pooler.unpool(x_cells, x_pool, keep_src_idx, keep_mask)

        x = self.norm_out(x) * (~is_padding)[..., None]

        loss_per_seq = x.new_zeros(x.size(0))
        yhat_out = {"number": None, "text": None, "datetime": None, "boolean": None}

        sem_types = batch["sem_types"]  # (B, S) ints 0..3
        masks = batch["masks"].bool()  # (B, S) where to train

        for i, t in enumerate(["number", "text", "datetime", "boolean"]):
            yhat = self.dec_dict[t](x)  # (B, S, D_t)
            y = batch[f"{t}_values"]  # (B, S, D_y)
            sem_type_mask = (sem_types == i) & masks  # (B, S) mask for this type

            if not sem_type_mask.any():
                if t in yhat_out:
                    # still touch the param to avoid unused param error
                    loss_per_seq = loss_per_seq + (yhat.sum() * 0.0)
                    yhat_out[t] = yhat
                continue

            if t in ("number", "datetime"):
                loss_t = F.huber_loss(yhat, y, reduction="none").mean(-1)
            elif t == "boolean":
                loss_t = F.binary_cross_entropy_with_logits(
                    yhat, (y > 0).float(), reduction="none"
                ).mean(-1)
            elif t == "text":
                raise ValueError("masking text not supported")

            loss_per_seq = loss_per_seq + (loss_t * sem_type_mask).sum(dim=1)

            if t in yhat_out:
                yhat_out[t] = yhat

        # Native samplers pad the last batch with empty contexts.
        masks_per_seq = masks.sum(dim=1)
        nonempty = masks_per_seq > 0
        loss_out = (
            loss_per_seq / masks_per_seq.clamp_min(1).float()
        ).sum() / nonempty.sum().clamp_min(1)

        return loss_out, yhat_out
