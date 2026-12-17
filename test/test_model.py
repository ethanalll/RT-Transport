"""RT-Transport model invariants and command-line checks."""

import subprocess
import sys
import unittest

import torch

from rt.experiment import DIMS, EXPECTED_PARAMS, build_model
from rt.model import RelationalTransformer


def _make_batch(
    node_idxs,
    f2p_nbr_idxs,
    table_name_idxs,
    col_name_idxs,
    *,
    is_padding=None,
    is_targets=None,
    sem_types=None,
    seed=0,
    d_text=384,
):
    gen = torch.Generator().manual_seed(seed)
    node_idxs = torch.tensor(node_idxs, dtype=torch.int32)
    f2p_nbr_idxs = torch.tensor(f2p_nbr_idxs, dtype=torch.int32)
    table_name_idxs = torch.tensor(table_name_idxs, dtype=torch.int32)
    col_name_idxs = torch.tensor(col_name_idxs, dtype=torch.int32)
    bsz, seq = node_idxs.shape
    if is_padding is None:
        is_padding = node_idxs < 0
    else:
        is_padding = torch.tensor(is_padding, dtype=torch.bool)
    if is_targets is None:
        is_targets = torch.zeros((bsz, seq), dtype=torch.bool)
        is_targets[:, 0] = True
    else:
        is_targets = torch.tensor(is_targets, dtype=torch.bool)
    if sem_types is None:
        sem_types = torch.zeros((bsz, seq), dtype=torch.int32)
    else:
        sem_types = torch.tensor(sem_types, dtype=torch.int32)
    return {
        "node_idxs": node_idxs,
        "f2p_nbr_idxs": f2p_nbr_idxs,
        "table_name_idxs": table_name_idxs,
        "col_name_idxs": col_name_idxs,
        "is_padding": is_padding,
        "is_targets": is_targets,
        "masks": is_targets.clone(),
        "sem_types": sem_types,
        "col_name_values": torch.randn((bsz, seq, d_text), generator=gen),
        "number_values": torch.randn((bsz, seq, 1), generator=gen),
        "datetime_values": torch.randn((bsz, seq, 1), generator=gen),
        "boolean_values": (torch.randn((bsz, seq, 1), generator=gen) > 0).float(),
        "text_values": torch.randn((bsz, seq, d_text), generator=gen),
    }


def _pad5(*nbrs):
    return list(nbrs) + [-1] * (5 - len(nbrs))


class TransportModelTest(unittest.TestCase):
    def test_default_model(self):
        model = build_model(torch.device("cpu"))
        self.assertEqual(len(model.blocks), DIMS["num_blocks"])
        self.assertEqual(sum(p.numel() for p in model.parameters()), EXPECTED_PARAMS)

    def test_token_permutation_invariance(self):
        torch.manual_seed(42)
        model = RelationalTransformer(
            num_blocks=2, d_model=32, d_text=384, num_heads=4, d_ff=64
        ).eval()
        # Non-trivial graph with padding at tail
        node_idxs = [[100, 100, 200, 300, 400, 500, -1, -1]]
        table_idxs = [[1, 1, 2, 3, 1, 2, 0, 0]]
        col_idxs = [[10, 11, 20, 30, 10, 20, 0, 0]]
        f2p = [
            [
                _pad5(200),
                _pad5(200),
                _pad5(300),
                _pad5(),
                _pad5(200, 500),
                _pad5(),
                _pad5(),
                _pad5(),
            ]
        ]
        batch = _make_batch(node_idxs, f2p, table_idxs, col_idxs, seed=123)

        perm = torch.tensor([6, 4, 0, 7, 2, 5, 1, 3])
        perm_batch = {k: v[:, perm] for k, v in batch.items()}

        with torch.no_grad():
            loss_orig, out_orig = model(batch)
            loss_perm, out_perm = model(perm_batch)

        torch.testing.assert_close(loss_orig, loss_perm, atol=1e-5, rtol=1e-5)
        valid_orig = ~batch["is_padding"][0]
        # Unpermute out_perm and compare on all valid tokens
        inv_perm = torch.argsort(perm)
        torch.testing.assert_close(
            out_orig["number"][0, valid_orig],
            out_perm["number"][0, inv_perm][valid_orig],
            atol=1e-5,
            rtol=1e-5,
        )

    def test_padding_isolation_and_ddp_gradient_coverage(self):
        torch.manual_seed(0)
        model = RelationalTransformer(
            num_blocks=2, d_model=16, d_text=384, num_heads=2, d_ff=32
        )
        # Seq 0 has 1-hop edge + padding; Seq 1 has only root node + heavy padding
        node_idxs = [
            [1, 1, 2, -1, -1, -1],
            [5, 5, -1, -1, -1, -1],
        ]
        table_idxs = [[1, 1, 2, 0, 0, 0], [1, 1, 0, 0, 0, 0]]
        col_idxs = [[1, 2, 3, 0, 0, 0], [1, 2, 0, 0, 0, 0]]
        f2p = [
            [_pad5(2), _pad5(2), _pad5(), _pad5(), _pad5(), _pad5()],
            [_pad5(), _pad5(), _pad5(), _pad5(), _pad5(), _pad5()],
        ]
        batch_a = _make_batch(node_idxs, f2p, table_idxs, col_idxs, seed=5)
        batch_b = {k: v.clone() for k, v in batch_a.items()}
        # Corrupt values on padding slots; real outputs must not change by a single bit
        pad_mask = batch_b["is_padding"]
        batch_b["number_values"][pad_mask] = 9999.0
        batch_b["col_name_values"][pad_mask] = -123.0

        with torch.no_grad():
            loss_a_ng, out_a_ng = model(batch_a)
            loss_b_ng, out_b_ng = model(batch_b)
        torch.testing.assert_close(loss_a_ng, loss_b_ng, atol=0, rtol=0)
        torch.testing.assert_close(
            out_a_ng["number"][~pad_mask],
            out_b_ng["number"][~pad_mask],
            atol=0,
            rtol=0,
        )

        # Backward: every single parameter must get a finite, non-None gradient (DDP invariant)
        loss_a, _out_a = model(batch_a)
        loss_a.backward()
        self.assertTrue(torch.isfinite(loss_a).all())
        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, msg=f"Missing grad for {name}")
            self.assertTrue(
                torch.isfinite(param.grad).all(), msg=f"Non-finite grad for {name}"
            )

    def test_non_multiple_of_4_d_head_and_bfloat16_dtype(self):
        # d_head = 6 (1 SO(4) block + 2 unrotated dims) in bfloat16
        torch.manual_seed(1)
        model = RelationalTransformer(
            num_blocks=1, d_model=12, d_text=384, num_heads=2, d_ff=24
        ).to(dtype=torch.bfloat16)
        batch = _make_batch(
            [[0, 1, 2, -1]],
            [[_pad5(1), _pad5(2), _pad5(), _pad5()]],
            [[0, 1, 2, 0]],
            [[0, 1, 2, 0]],
            seed=9,
        )
        batch = {
            k: v.to(dtype=torch.bfloat16) if v.is_floating_point() else v
            for k, v in batch.items()
        }
        loss, out = model(batch)
        loss.backward()
        self.assertTrue(torch.isfinite(loss).all())
        self.assertEqual(out["number"].dtype, torch.bfloat16)

    def test_all_ablation_flag_combinations_forward_backward_ddp(self):
        node_idxs = [
            [10, 10, 10, 11, 11, 20, 20, 30, -1, -1],
            [50, 50, 60, 60, -1, -1, -1, -1, -1, -1],
        ]
        table_idxs = [
            [1, 1, 1, 1, 1, 2, 2, 3, 0, 0],
            [1, 1, 2, 2, 0, 0, 0, 0, 0, 0],
        ]
        col_idxs = [
            [1, 2, 3, 1, 2, 4, 5, 6, 0, 0],
            [1, 2, 4, 5, 0, 0, 0, 0, 0, 0],
        ]
        f2p = [
            [
                _pad5(20),
                _pad5(20),
                _pad5(20),
                _pad5(20),
                _pad5(20),
                _pad5(30),
                _pad5(30),
                _pad5(),
                _pad5(),
                _pad5(),
            ],
            [
                _pad5(60),
                _pad5(60),
                _pad5(),
                _pad5(),
                _pad5(),
                _pad5(),
                _pad5(),
                _pad5(),
                _pad5(),
                _pad5(),
            ],
        ]
        batch = _make_batch(node_idxs, f2p, table_idxs, col_idxs, seed=17)

        for use_rotations in (False, True):
            for row_pool in (False, True):
                with self.subTest(
                    use_rotations=use_rotations,
                    row_pool=row_pool,
                ):
                    torch.manual_seed(0)
                    model = RelationalTransformer(
                        num_blocks=3,
                        d_model=16,
                        d_text=384,
                        num_heads=2,
                        d_ff=32,
                        use_rotations=use_rotations,
                        row_pool=row_pool,
                        pool_after=1,
                    )
                    loss, out = model(batch)
                    self.assertEqual(out["number"].shape, (2, 10, 1))
                    self.assertTrue(torch.isfinite(loss).all())
                    loss.backward()
                    for name, param in model.named_parameters():
                        self.assertIsNotNone(param.grad, msg=f"Missing grad for {name}")
                        self.assertTrue(
                            torch.isfinite(param.grad).all(),
                            msg=f"Non-finite grad for {name}",
                        )

    def test_row_pooling_permutation_invariance_and_padding_isolation(self):
        torch.manual_seed(11)
        model = RelationalTransformer(
            num_blocks=3,
            d_model=32,
            d_text=384,
            num_heads=4,
            d_ff=64,
            use_rotations=True,
            row_pool=True,
            pool_after=1,
        ).eval()
        # 4 rows across 3 tables, 10 total cells (8 valid + 2 pad); row 10 & row 11 share target col 10
        node_idxs = [[10, 10, 10, 11, 11, 20, 20, 30, -1, -1]]
        table_idxs = [[1, 1, 1, 1, 1, 2, 2, 3, 0, 0]]
        col_idxs = [[10, 11, 12, 10, 11, 20, 21, 30, 0, 0]]
        f2p = [
            [
                _pad5(20),
                _pad5(20),
                _pad5(20),
                _pad5(20),
                _pad5(20),
                _pad5(30),
                _pad5(30),
                _pad5(),
                _pad5(),
                _pad5(),
            ]
        ]
        batch = _make_batch(node_idxs, f2p, table_idxs, col_idxs, seed=31)
        perm = torch.tensor([8, 4, 0, 9, 6, 1, 7, 3, 2, 5])
        perm_batch = {k: v[:, perm] for k, v in batch.items()}

        corrupted = {k: v.clone() for k, v in batch.items()}
        pad_mask = corrupted["is_padding"]
        corrupted["number_values"][pad_mask] = 7777.0
        corrupted["col_name_values"][pad_mask] = -55.0

        with torch.no_grad():
            loss_orig, out_orig = model(batch)
            loss_perm, out_perm = model(perm_batch)
            loss_corr, out_corr = model(corrupted)

        # Bit-exact padding isolation
        torch.testing.assert_close(loss_orig, loss_corr, atol=0, rtol=0)
        torch.testing.assert_close(
            out_orig["number"][~pad_mask], out_corr["number"][~pad_mask], atol=0, rtol=0
        )
        # Exact token permutation invariance on the focal target prediction & loss
        torch.testing.assert_close(loss_orig, loss_perm, atol=1e-5, rtol=1e-5)
        inv_perm = torch.argsort(perm)
        torch.testing.assert_close(
            out_orig["number"][batch["is_targets"]],
            out_perm["number"][0, inv_perm][batch["is_targets"][0]],
            atol=1e-5,
            rtol=1e-5,
        )

    def test_cli_ablations(self):
        for flags, expected_substr in (
            ([], "rotations=1 row_pool=0"),
            (["--rotations", "0"], "rotations=0 row_pool=0"),
            (
                ["--row-pool", "1", "--pool-after", "2"],
                "rotations=1 row_pool=1 pool_after=2",
            ),
        ):
            out = subprocess.check_output(
                [
                    sys.executable,
                    "-m",
                    "rt.experiment",
                    "check-model",
                    "--device",
                    "cpu",
                    *flags,
                ],
                text=True,
            )
            self.assertIn(expected_substr, out)

        # Invalid pool_after when row_pool=1 must fail CLI validation
        for bad_pool_after in ("0", "12"):
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "rt.experiment",
                    "check-model",
                    "--device",
                    "cpu",
                    "--row-pool",
                    "1",
                    "--pool-after",
                    bad_pool_after,
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0)


if __name__ == "__main__":
    unittest.main()
