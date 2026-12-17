"""Full-attention rotation semantics and gradient checks."""

import copy
import unittest

import torch
import torch.nn.functional as F

from rt.model import RelationalTransformer
from rt.transport import (
    full_attention,
    pair_categories,
    skew_symmetric_4x4,
)
from test.test_model import _make_batch


def fixture():
    # Two cells on row 10, parallel references 10 -> 20, and 30 -> 20
    # in the second slot only. Row 40 is isolated. Column 1 spans two tables.
    return _make_batch(
        [[10, 10, 20, 30, 40, -1]],
        [[[20, 20], [20, 20], [-1, -1], [-1, 20], [-1, -1], [-1, -1]]],
        [[1, 1, 2, 1, 2, 1]],
        [[1, 2, 1, 1, 1, 1]],
        sem_types=[[0, 3, 1, 2, 0, 0]],
    )


def categories(batch):
    return pair_categories(
        batch["node_idxs"],
        batch["f2p_nbr_idxs"],
        batch["table_name_idxs"],
        batch["col_name_idxs"],
    )


def make_block(width, heads):
    return RelationalTransformer(1, width, 384, heads, 2 * width).blocks[0]


def dense_reference(layer, x, batch):
    """Enumerate each valid pair independently for one four-dimensional head."""
    rows = batch["node_idxs"][0].tolist()
    parents = batch["f2p_nbr_idxs"][0].tolist()
    columns = list(
        zip(batch["table_name_idxs"][0].tolist(), batch["col_name_idxs"][0].tolist())
    )
    valid = (~batch["is_padding"][0]).tolist()
    matrices = torch.linalg.matrix_exp(skew_symmetric_4x4(layer.angles[:, 0, 0]))
    identity = torch.eye(4)
    for stage, name in enumerate(("col", "feat", "nbr")):
        attention = layer.attns[name]
        z = layer.norms[name](x[0])
        q, k = attention.q_norm(attention.wq(z)), attention.k_norm(attention.wk(z))
        v = attention.wv(z)
        outputs = []
        for i, ok in enumerate(valid):
            if not ok:
                outputs.append(torch.zeros_like(v[i]))
                continue
            logits = []
            for j, key_ok in enumerate(valid):
                if not key_ok:
                    continue
                if stage == 0:
                    r = identity if columns[i] == columns[j] else matrices[0]
                elif stage == 1:
                    if rows[i] == rows[j]:
                        r = identity
                    else:
                        r = matrices[1] if rows[j] in parents[i] else matrices[2]
                else:
                    r = identity if rows[i] in parents[j] else matrices[3]
                logits.append(q[i] @ (r @ k[j]) / 2)
            outputs.append(torch.stack(logits).softmax(0) @ v[valid])
        x = x + attention.wo(torch.stack(outputs))
    return x + layer.ffn(layer.norms["ffn"](x))


class FullAttentionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)

    def test_dense_outputs_and_gradients(self):
        layer = make_block(4, 1)
        batch = fixture()
        x = torch.randn(1, 6, 4, requires_grad=True)
        actual = layer(x, categories(batch), batch["is_padding"])
        expected = dense_reference(layer, x, batch)
        torch.testing.assert_close(actual, expected)
        inputs = (x, *layer.parameters())
        grad = torch.randn_like(actual)
        computed = torch.autograd.grad(actual, inputs, grad)
        reference = torch.autograd.grad(expected, inputs, grad)
        for a, b in zip(computed, reference):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)

    def test_self_links_parallel_edges_nulls_and_last_slot(self):
        b = fixture()
        original = categories(b)
        fk = b["f2p_nbr_idxs"]
        fk[:, :2, 0] = -1
        torch.testing.assert_close(categories(b), original)
        fk[:, :2, 0] = 10
        col, feature, neighbor = categories(b)
        self.assertEqual(feature[0, 0, 1], 0)
        self.assertEqual(neighbor[0, 0, 1], 0)
        self.assertEqual(feature[0, 0, 2], 1)
        self.assertEqual(feature[0, 0, 4], 2)
        self.assertEqual(neighbor[0, 2, 0], 0)
        self.assertEqual(neighbor[0, 0, 2], 1)
        self.assertEqual(col[0, 0, 2], 1)
        self.assertEqual(col[0, 0, 3], 0)

    def test_zero_queries_give_one_uniform_vote_per_key(self):
        b = fixture()
        k = torch.randn(1, 2, 6, 8)
        v = torch.eye(6).expand(1, 2, -1, -1)
        r = torch.linalg.matrix_exp(skew_symmetric_4x4(torch.randn(4, 2, 2, 6)))
        for ids, rot in zip(categories(b), r.split((1, 2, 1))):
            weights = full_attention(
                torch.zeros_like(k), k, v, ids, b["is_padding"], rot
            )
            expected = torch.zeros_like(weights)
            expected[..., :5, :5] = 0.2
            torch.testing.assert_close(weights, expected)

    def test_identity_equals_ordinary_full_attention_with_empty_batch_member(self):
        b = fixture()
        padding = b["is_padding"].expand(2, -1).clone()
        padding[1].fill_(True)
        q, k, v = torch.randn(3, 2, 2, 6, 10)
        expected = F.scaled_dot_product_attention(
            q, k, v, attn_mask=~padding[:, None, None, :]
        )
        expected = expected.masked_fill(padding[:, None, :, None], 0)
        for ids, n in zip(categories(b), (1, 2, 1)):
            rot = torch.eye(4).expand(n, 2, 2, 4, 4)
            for r in (rot, None):
                actual = full_attention(q, k, v, ids.expand(2, -1, -1), padding, r)
                torch.testing.assert_close(actual, expected)

    def test_chunked_backward_matches_unchunked(self):
        b = fixture()
        q, k, v = [torch.randn(1, 2, 6, 10, requires_grad=True) for _ in range(3)]
        angles = torch.randn(2, 2, 2, 6, requires_grad=True)

        def run(size):
            rot = torch.linalg.matrix_exp(skew_symmetric_4x4(angles))
            y = full_attention(
                q, k, v, categories(b)[1], b["is_padding"], rot, chunk_size=size
            )
            return y, torch.autograd.grad(y.square().mean(), (q, k, v, angles))

        torch.testing.assert_close(run(2), run(6))

    def test_all_padding_finite_backward(self):
        b = fixture()
        layer = make_block(32, 2).bfloat16()
        x = torch.randn(1, 6, 32, dtype=torch.bfloat16)
        y = layer(x, categories(b), torch.ones_like(b["is_padding"]))
        torch.testing.assert_close(y, x + layer.ffn(layer.norms["ffn"](x)))
        y.float().sum().backward()
        for p in layer.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())

    def test_permutation_relabeling_and_masked_value_invariance(self):
        for pool in (False, True):
            model = RelationalTransformer(
                2,
                16,
                384,
                2,
                32,
                max_f2p_nbrs=2,
                row_pool=pool,
                pool_after=1,
            )
            batch = fixture()
            _, before = model(batch)
            order = torch.randperm(6)
            changed = {key: value[:, order].clone() for key, value in batch.items()}
            for key in ("node_idxs", "f2p_nbr_idxs"):
                ids = changed[key]
                ids[ids >= 0] = 99 - ids[ids >= 0]
            changed["number_values"][changed["masks"]] = 123
            changed["col_name_values"][changed["is_padding"]] = 555
            _, after = model(changed)
            torch.testing.assert_close(before["number"][:, order], after["number"])

    def test_zero_angles_recover_matched_seed_full_model(self):
        def build(enabled):
            torch.manual_seed(21)
            return RelationalTransformer(
                2, 16, 384, 2, 32, max_f2p_nbrs=2, use_rotations=enabled
            )

        model = build(True)
        baseline = build(False)
        with torch.no_grad():
            for block in model.blocks:
                block.angles.zero_()
            for name, p in baseline.named_parameters():
                self.assertTrue(torch.equal(p, model.get_parameter(name)), name)
            torch.testing.assert_close(
                model(fixture()), baseline(fixture()), atol=1e-5, rtol=1e-4
            )

    def test_every_relation_has_proper_rotations(self):
        layer = make_block(64, 2)
        matrices = torch.linalg.matrix_exp(skew_symmetric_4x4(layer.angles))
        torch.testing.assert_close(
            matrices.transpose(-1, -2) @ matrices, torch.eye(4).expand_as(matrices)
        )
        det = torch.linalg.det(matrices)
        torch.testing.assert_close(det, torch.ones_like(det))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_matches_cpu(self):
        layer = make_block(64, 2)
        gpu = copy.deepcopy(layer).cuda()
        b = fixture()
        x = torch.randn(1, 6, 64)
        expected = layer(x, categories(b), b["is_padding"])
        actual = gpu(
            x.cuda(),
            categories({k: t.cuda() for k, t in b.items()}),
            b["is_padding"].cuda(),
        )
        torch.testing.assert_close(actual.cpu(), expected, atol=2e-3, rtol=2e-3)
        expected.square().mean().backward()
        actual.square().mean().backward()
        for p, ref in zip(gpu.parameters(), layer.parameters()):
            torch.testing.assert_close(p.grad.cpu(), ref.grad, atol=2e-4, rtol=2e-2)
