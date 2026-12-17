"""Experimental control only. Use PluRel visibility with independent attention stages."""

from .model import RelationalTransformer
from .transport import TransportAttention, chunked_attention, pair_categories


class _MaskedAttention(TransportAttention):
    @staticmethod
    def attend(q, k, v, excluded, padding, rotations):
        # The masks already exclude padded queries and keys. A row with no
        # children gets a zero update, exactly as in the original masked RT.
        return chunked_attention(q, v, (k,), None, excluded[:, None])


class MaskedControl(RelationalTransformer):
    """Match the unrotated full model parameter for parameter, including RMSNorm."""

    attention_cls = _MaskedAttention
    checkpoint_marker = "_masked_control_v2"

    def __init__(self, *args, use_rotations=False, row_pool=False, **kwargs):
        if use_rotations or row_pool:
            raise ValueError("The masked control requires ROTATIONS=0 and ROW_POOL=0")
        super().__init__(*args, use_rotations=False, row_pool=False, **kwargs)

    def _pair_data(self, nodes, parents, tables, columns, padding):
        other_column, feature, other_neighbor = pair_categories(
            nodes, parents, tables, columns
        )
        pad = padding[:, :, None] | padding[:, None, :]
        # A feature pair is visible for the same row (0) or a parent (1).
        return other_column | pad, (feature == 2) | pad, other_neighbor | pad
