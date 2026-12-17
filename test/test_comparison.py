"""Matched controls, sibling RT equivalence, and paired evaluation checks."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from rt import experiment as exp
from rt.comparison import compare, sample_digest, backbone_init_digest
from rt.masked_control import MaskedControl
from rt.model import RelationalTransformer
from rt.transport import chunked_attention
from test.test_transport import fixture

ORIGINAL = exp.ROOT.parent / "relational-transformer/rt/model.py"
SMALL = dict(num_blocks=2, d_model=16, num_heads=2, d_ff=32, d_text=384)


def pair_inputs(batch):
    return [
        batch[k]
        for k in (
            "node_idxs",
            "f2p_nbr_idxs",
            "table_name_idxs",
            "col_name_idxs",
            "is_padding",
        )
    ]


class MaskedControlTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)

    def test_common_initialization_and_checkpoint_isolation(self):
        models = []
        for masked, rotated in ((1, 0), (0, 0), (0, 1)):
            torch.manual_seed(5)
            args = SimpleNamespace(masked_control=masked, rotations=rotated)
            models.append(exp.build_model(torch.device("cpu"), args))
        control, full, rotated = models
        self.assertIsInstance(control, MaskedControl)
        self.assertEqual(len({backbone_init_digest(m) for m in models}), 1)
        self.assertEqual(
            [sum(p.numel() for p in m.parameters()) for m in models],
            [19_189_635, 19_189_635, 19_208_067],
        )
        for a, b in (
            (control, full),
            (full, control),
            (control, rotated),
            (rotated, control),
        ):
            with self.assertRaisesRegex(ValueError, "Incompatible checkpoint"):
                exp.load_weights(a, b.state_dict())
        for opts in (dict(row_pool=True), dict(use_rotations=True)):
            with self.assertRaises(ValueError):
                MaskedControl(**SMALL, **opts)

    def test_empty_neighbors_and_padding_across_chunks(self):
        batch = fixture()
        model = MaskedControl(**SMALL, max_f2p_nbrs=2)
        masks = model._pair_data(*pair_inputs(batch))
        self.assertTrue(masks[2][0, 4].all())  # isolated query
        self.assertEqual((~masks[2][0, 2]).sum(), 3)  # duplicate FK counts once
        for excluded in masks:
            q, k, v = [torch.randn(1, 2, 6, 8, requires_grad=True) for _ in range(3)]
            result = chunked_attention(
                q, v, (k,), None, excluded[:, None], chunk_size=2
            )
            ref = F.scaled_dot_product_attention(q, k, v, attn_mask=~excluded[:, None])
            torch.testing.assert_close(result, ref)
            gradients = [
                torch.autograd.grad(x.square().sum(), (q, k, v)) for x in (result, ref)
            ]
            torch.testing.assert_close(*gradients, atol=1e-5, rtol=1e-4)
            self.assertTrue(torch.isfinite(result).all())

    def test_identity_rotation_and_full_have_matching_backbone_gradients(self):
        for flex in (False, True):
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(flex=flex, dtype=dtype):
                    self._check_identity(flex, dtype)

    def _check_identity(self, flex, dtype):
        batch = fixture()
        batch = {
            k: v.to(dtype) if v.is_floating_point() else v for k, v in batch.items()
        }
        models = []
        for rotate in (False, True):
            torch.manual_seed(7)
            model = RelationalTransformer(
                **SMALL, use_rotations=rotate, max_f2p_nbrs=2, use_flex=flex
            ).to(dtype)
            if rotate:
                with torch.no_grad():
                    for block in model.blocks:
                        block.angles.zero_()
            loss, predictions = model(batch)
            loss.backward()
            models.append((model, predictions))
        (plain, expected), (rotated, actual) = models
        # FlexAttention reduces keys in bank order, changing rounding at identity.
        if flex:
            torch.testing.assert_close(actual, expected)
        else:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for name, p in plain.named_parameters():
            # Separate key banks can sum partial derivatives in a different order.
            atol = 1e-5 if dtype == torch.float32 else 0.01
            torch.testing.assert_close(
                p.grad, rotated.get_parameter(name).grad, atol=atol, rtol=atol
            )

    @unittest.skipUnless(ORIGINAL.is_file(), "sibling PluRel checkout unavailable")
    def test_against_unmodified_original_masked_rt(self):
        spec = importlib.util.spec_from_file_location("original_rt", ORIGINAL)
        rt = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rt)
        torch.manual_seed(17)
        ref = rt.RelationalTransformer(**SMALL)
        torch.manual_seed(17)
        control = MaskedControl(**SMALL, max_f2p_nbrs=2)
        torch.manual_seed(17)
        rotated = RelationalTransformer(**SMALL, max_f2p_nbrs=2)
        # No remapping, copying or parameter tying in the original RT.
        original = dict(ref.named_parameters())
        for model in (control, rotated):
            backbone = {
                k: p for k, p in model.named_parameters() if not k.endswith(".angles")
            }
            torch.testing.assert_close(original, backbone, atol=0, rtol=0)
        batch = {k: v.repeat_interleave(2, dim=0) for k, v in fixture().items()}
        batch["f2p_nbr_idxs"][1, :2, 0] = 10  # self-link plus parent
        batch["masks"][1, [1, 3]] = True  # boolean and time supervision
        observed = {}
        with ref.blocks[0].register_forward_pre_hook(
            lambda _, args: observed.update(args[1])
        ):
            loss_ref, pred_ref = ref(batch)
        for name, excluded in zip(
            ("col", "feat", "nbr"), control._pair_data(*pair_inputs(batch))
        ):
            torch.testing.assert_close(~excluded, observed[name])
        loss, predictions = control(batch)
        torch.testing.assert_close(predictions, pred_ref, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(loss, loss_ref)
        loss_ref.backward()
        loss.backward()
        for name, p in original.items():
            torch.testing.assert_close(
                p.grad, control.get_parameter(name).grad, atol=1e-5, rtol=1e-4
            )

    def test_all_stages_are_independent(self):
        model = RelationalTransformer(**SMALL, max_f2p_nbrs=2)
        stages = [stage for block in model.blocks for stage in block.attns.values()]
        self.assertEqual(len(stages), 3 * SMALL["num_blocks"])
        for field in ("wq", "wk", "wv", "wo", "q_norm", "k_norm"):
            params = [getattr(stage, field).weight for stage in stages]
            self.assertEqual(len({p.data_ptr() for p in params}), len(stages), field)
        loss, _ = model(fixture())
        loss.backward()
        for stage in stages:
            for param in stage.parameters():
                self.assertIsNotNone(param.grad)
                self.assertTrue(torch.isfinite(param.grad).all())

    def test_hidden_targets_and_digest(self):
        batch = fixture()
        batch["true_batch_size"] = 1
        model = MaskedControl(**SMALL, max_f2p_nbrs=2)
        result = exp.score(model, [batch.copy()], "reg", None)
        self.assertEqual(result["samples_sha256"], sample_digest("", batch))
        batch["number_values"][batch["is_targets"]] += 3
        self.assertNotEqual(result["samples_sha256"], sample_digest("", batch))
        batch["masks"].zero_()
        with self.assertRaisesRegex(ValueError, "missing its target mask"):
            exp.score(model, [batch.copy()], "reg", None)


class PairedReportTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.args = SimpleNamespace(
            corpus="train",
            seed=5,
            data_seed=0,
            run="trial",
            eval="synthetic",
            holdout="holdout",
        )
        pre = self.root / "synthetic/pre"
        train, holdout = [pre / name / "corpus.json" for name in ("train", "holdout")]
        exp.write_json(train, {"databases": [{"seed": 0}]})
        tasks = [["db", "t", col, [], "reg"] for col in ("a", "b")]
        exp.write_json(holdout, {"databases": [{"seed": 3}], "tasks": tasks})
        runtime = dict(
            source_sha256="code", sampler_sha256="sampler", device_type="cpu"
        )
        for arm, score in (("masked", 0.2), ("full", 0.1), ("rotated", 0.4)):
            path = exp.run_dir(self.root, "train", 5, f"trial-{arm}")
            model = exp.model_dims(
                SimpleNamespace(
                    masked_control=arm == "masked", rotations=arm == "rotated"
                )
            )
            exp.write_json(
                path / "config.json",
                dict(
                    model=model,
                    steps=6,
                    batch=2,
                    context=4,
                    train_corpus_sha256=exp.digest(train),
                    seed=5,
                    data_seed=0,
                    corpus="train",
                    backbone_init_sha256="common",
                    **runtime,
                ),
            )
            (path / "model.pt").write_text(arm)
            sha = exp.digest(path / "model.pt")
            exp.write_json(
                path / "training.json",
                dict(
                    steps=6,
                    context_slots=48,
                    samples_sha256=["same"],
                    workers=1,
                    checkpoint_sha256=sha,
                ),
            )
            results = [
                dict(
                    split="val",
                    database="db",
                    table="t",
                    target=col,
                    metric="r2",
                    kind="reg",
                    score=score if col == "a" else None,
                    examples=2,
                    samples_sha256=col,
                    loss=0.1 if col == "a" else 0.3,
                )
                for col in ("a", "b")
            ]
            exp.write_json(
                path / "eval-synthetic.json",
                dict(
                    model=model,
                    checkpoint="model.pt",
                    corpus_sha256=exp.digest(holdout),
                    batch_limit=None,
                    holdout="holdout",
                    runtime=runtime,
                    results=results if arm == "masked" else results[::-1],
                    checkpoint_sha256=sha,
                ),
            )
        self.rotated = path

    def report(self):
        return compare(self.root, self.args, "synthetic", exp.run_dir)

    def test_paired_by_task_including_constant_target(self):
        (group,) = self.report()
        self.assertEqual(group["tasks"], 2)
        self.assertEqual(group["scored_tasks"], 1)
        self.assertAlmostEqual(group["score"]["full_minus_masked"], -0.1)
        self.assertAlmostEqual(group["score"]["rotated_minus_full"], 0.3)
        self.assertAlmostEqual(group["score"]["rotated_minus_masked"], 0.2)
        self.assertAlmostEqual(group["loss"]["full"], 0.2)

    def test_reject_wrong_backend(self):
        self.args.flex = 0
        with self.assertRaisesRegex(ValueError, "FLEX"):
            self.report()

    def test_reject_unmatched_comparisons(self):
        for file, key, value in (
            ("config", "backbone_init_sha256", "unmatched"),
            ("config", "data_seed", 1),
            ("config", "batch", 4),
            ("config", "steps", 7),
            ("training", "samples_sha256", ["different rows"]),
            ("eval-synthetic", "checkpoint_sha256", "old"),
            ("eval-synthetic", "holdout", "other-data"),
            ("eval-synthetic", "batch_limit", 1),
            ("eval-synthetic", "results", []),
            ("row", "examples", 1),
            ("row", "samples_sha256", "different rows"),
            ("row", "score", 0.5),  # changes whether a task counts
            ("row", "target", "a"),  # duplicate
        ):
            with self.subTest(file=file, key=key):
                path = self.rotated / (
                    "eval-synthetic.json" if file == "row" else f"{file}.json"
                )
                original = path.read_bytes()
                record = exp.read_json(path)
                (record["results"][0] if file == "row" else record)[key] = value
                exp.write_json(path, record)
                with self.assertRaises(ValueError):
                    self.report()
                path.write_bytes(original)
        (self.rotated / "model.pt").write_text("unrelated weights")
        with self.assertRaisesRegex(ValueError, "final weights"):
            self.report()
