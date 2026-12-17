"""Optional compression of non-target cells into one token per row."""

import torch
from torch import nn

# Synthetic row tokens share a column distinct from all real columns.
ROW_TOKEN_COL_IDX = -2


class LateRowPooler(nn.Module):
    """Attention-weighted late row pooler preserving target-column cells for zero-shot ICL.

    Combine non-target cells into one token per row, retaining row IDs and FK links.
    Keep the target column and every masked cell individually addressable.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.gate = nn.Linear(d_model, 1, bias=False)

    def pool(
        self,
        x: torch.Tensor,
        *,
        node_idxs: torch.Tensor,
        f2p_nbr_idxs: torch.Tensor,
        table_name_idxs: torch.Tensor,
        col_name_idxs: torch.Tensor,
        is_padding: torch.Tensor,
        masks: torch.Tensor,
        is_targets: torch.Tensor | None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Compress (B, S, D) cells into (B, S_pool, D) row + target-column tokens.

        Returns:
            x_pool: (B, S_pool, D)
            node_pool: (B, S_pool)
            f2p_pool: (B, S_pool, FK_SLOTS)
            table_pool: (B, S_pool)
            col_pool: (B, S_pool)
            pad_pool: (B, S_pool) bool
            keep_src_idx: (B, S_pool) long — original token index for unpooled target-col slots
            keep_mask: (B, S_pool) bool — True on unpooled target-col slots (for unpool scatter)
        """
        batch_size, seq_len, d_model = x.shape
        num_slots = f2p_nbr_idxs.size(-1)
        device = x.device
        dtype = x.dtype

        valid = ~is_padding
        # Identify all target-column cells (focal masked cell + same-table/same-col peers)
        if is_targets is not None and (is_targets & valid).any():
            focal = is_targets & valid
            has_focal = focal.any(dim=1)
            tok_pos = torch.arange(seq_len, device=device)
            first_focal = (
                torch.where(focal, tok_pos[None, :], seq_len).min(dim=1).values
            )
            safe_focal = first_focal.clamp_max(seq_len - 1)
            b_idx = torch.arange(batch_size, device=device)
            focal_col = col_name_idxs[b_idx, safe_focal]
            focal_table = table_name_idxs[b_idx, safe_focal]
            is_target_col = (
                valid
                & has_focal[:, None]
                & (col_name_idxs == focal_col[:, None])
                & (table_name_idxs == focal_table[:, None])
            ) | (masks & valid)
        else:
            is_target_col = masks & valid

        poolable = valid & (~is_target_col) & (~masks)

        # Attention gate scores per cell (float32 for softmax stability)
        gate_logits = self.gate(x).squeeze(-1).float()  # (B, S)

        # Build compact per-sequence pooled tokens cleanly and deterministically
        # (canonical order by node_idx for permutation invariance).
        row_x_list = []
        row_meta_list = []
        keep_x_list = []
        keep_meta_list = []
        keep_idx_list = []
        max_len = 1

        for b in range(batch_size):
            p_mask = poolable[b]
            k_mask = is_target_col[b]

            # 1. Pool non-target-column cells grouped by unique node_idx (sorted -> perm-invariant)
            if p_mask.any():
                p_nids = node_idxs[b, p_mask]
                uniq_nids, inv = torch.unique(p_nids, sorted=True, return_inverse=True)
                num_rows = uniq_nids.numel()
                p_x = x[b, p_mask]  # (Np, D)
                p_logits = gate_logits[b, p_mask]  # (Np,)

                # Numerically stable segment softmax per row
                max_per_row = torch.full(
                    (num_rows,), float("-inf"), device=device, dtype=torch.float32
                )
                max_per_row.scatter_reduce_(
                    0, inv, p_logits, reduce="amax", include_self=True
                )
                exp_w = torch.exp(p_logits - max_per_row[inv])
                sum_per_row = torch.zeros(
                    (num_rows,), device=device, dtype=torch.float32
                )
                sum_per_row.scatter_add_(0, inv, exp_w)
                alpha = (exp_w / sum_per_row[inv].clamp_min(1e-12)).to(dtype=dtype)

                pooled_x = torch.zeros((num_rows, d_model), device=device, dtype=dtype)
                pooled_x.scatter_add_(
                    0, inv[:, None].expand(-1, d_model), p_x * alpha[:, None]
                )

                # Canonical representative token index for each unique row (metadata is identical across a row)
                p_orig_idx = torch.nonzero(p_mask, as_tuple=False).squeeze(-1)
                rep_idx = torch.zeros((num_rows,), device=device, dtype=torch.long)
                rep_idx.scatter_reduce_(
                    0, inv, p_orig_idx, reduce="amin", include_self=False
                )

                row_x_list.append(pooled_x)
                row_meta_list.append((uniq_nids, rep_idx))
            else:
                empty_i = torch.empty((0,), device=device, dtype=torch.long)
                row_x_list.append(torch.empty((0, d_model), device=device, dtype=dtype))
                row_meta_list.append(
                    (torch.empty((0,), device=device, dtype=node_idxs.dtype), empty_i)
                )

            # 2. Keep target-column cells unpooled (sorted by node_idx for permutation invariance)
            k_orig_idx = torch.nonzero(k_mask, as_tuple=False).squeeze(-1)
            if k_orig_idx.numel() > 0:
                order = torch.argsort(node_idxs[b, k_orig_idx], stable=True)
                k_orig_idx = k_orig_idx[order]
            keep_x_list.append(x[b, k_orig_idx])
            keep_meta_list.append(k_orig_idx)
            keep_idx_list.append(k_orig_idx)

            cur_len = row_x_list[-1].size(0) + k_orig_idx.numel()
            if cur_len > max_len:
                max_len = cur_len

        s_pool = max_len
        x_pool = torch.zeros((batch_size, s_pool, d_model), device=device, dtype=dtype)
        node_pool = torch.full(
            (batch_size, s_pool), -1, device=device, dtype=node_idxs.dtype
        )
        f2p_pool = torch.full(
            (batch_size, s_pool, num_slots), -1, device=device, dtype=f2p_nbr_idxs.dtype
        )
        table_pool = torch.zeros(
            (batch_size, s_pool), device=device, dtype=table_name_idxs.dtype
        )
        col_pool = torch.full(
            (batch_size, s_pool),
            ROW_TOKEN_COL_IDX,
            device=device,
            dtype=col_name_idxs.dtype,
        )
        pad_pool = torch.ones((batch_size, s_pool), device=device, dtype=torch.bool)
        keep_src_idx = torch.zeros(
            (batch_size, s_pool), device=device, dtype=torch.long
        )
        keep_mask = torch.zeros((batch_size, s_pool), device=device, dtype=torch.bool)

        for b in range(batch_size):
            r_x = row_x_list[b]
            r_nids, r_rep = row_meta_list[b]
            nr = r_x.size(0)
            if nr > 0:
                x_pool[b, :nr] = r_x
                node_pool[b, :nr] = r_nids
                f2p_pool[b, :nr] = f2p_nbr_idxs[b, r_rep]
                table_pool[b, :nr] = table_name_idxs[b, r_rep]
                col_pool[b, :nr] = ROW_TOKEN_COL_IDX
                pad_pool[b, :nr] = False

            k_x = keep_x_list[b]
            k_idx = keep_idx_list[b]
            nk = k_x.size(0)
            if nk > 0:
                x_pool[b, nr : nr + nk] = k_x
                node_pool[b, nr : nr + nk] = node_idxs[b, k_idx]
                f2p_pool[b, nr : nr + nk] = f2p_nbr_idxs[b, k_idx]
                table_pool[b, nr : nr + nk] = table_name_idxs[b, k_idx]
                col_pool[b, nr : nr + nk] = col_name_idxs[b, k_idx]
                pad_pool[b, nr : nr + nk] = False
                keep_src_idx[b, nr : nr + nk] = k_idx
                keep_mask[b, nr : nr + nk] = True

        # DDP safety: keep gate weight in autograd graph even if a batch has 0 poolable rows
        x_pool = x_pool + self.gate.weight.sum().to(dtype=dtype) * 0.0
        return (
            x_pool,
            node_pool,
            f2p_pool,
            table_pool,
            col_pool,
            pad_pool,
            keep_src_idx,
            keep_mask,
        )

    @staticmethod
    def unpool(
        x_cells: torch.Tensor,
        x_pool: torch.Tensor,
        keep_src_idx: torch.Tensor,
        keep_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Scatter deep-block unpooled target-column tokens back into (B, S, D)."""
        out = x_cells.clone()
        batch_size = x_cells.size(0)
        for b in range(batch_size):
            km = keep_mask[b]
            if km.any():
                out[b, keep_src_idx[b, km]] = x_pool[b, km]
        return out
