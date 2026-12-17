"""Unit tests for RT step-checkpoint CLI handles and file layout."""

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from rt import experiment


def transport_args():
    return SimpleNamespace(
        rotations=1,
        row_pool=0,
        pool_after=2,
        run="pilot",
        corpus="train",
        corpora="",
        eval="synthetic",
        fk_slots=5,
    )


class CheckpointHelpersTest(unittest.TestCase):
    def test_flex_runner_and_legacy_metadata(self):
        args = transport_args()
        args.flex = 0
        legacy = experiment.model_dims(args)
        legacy.pop("use_flex")
        experiment.check_model_config(legacy, experiment.model_dims(args), "legacy")
        args.flex = 1
        self.assertTrue(experiment.build_model(torch.device("cpu"), args).use_flex)
        with self.assertRaisesRegex(ValueError, "FLEX"):
            experiment.check_model_config(legacy, experiment.model_dims(args), "legacy")

    def test_fk_slot_width_reaches_model_and_sampler(self):
        args = transport_args()
        self.assertEqual(experiment.model_dims(), experiment.model_dims(args))
        fake_data = MagicMock()
        fake_data.RelationalDataset.return_value.__len__.return_value = 1
        with patch.dict(sys.modules, {"rt.data": fake_data}):
            for slots in (5, 8):
                args.fk_slots = slots
                config = dict(vars(args), batch=2, context=64, width=8)
                experiment.dataset(Path("."), [], "train", config, shuffle_seed=0)
                options = fake_data.RelationalDataset.call_args.kwargs
                self.assertEqual(options["max_f2p_nbrs"], slots)
                self.assertEqual(experiment.model_dims(args)["max_f2p_nbrs"], slots)

    def test_checkpoint_filename_contains_step(self):
        self.assertEqual(experiment.checkpoint_filename(1), "step-000001.pt")
        self.assertEqual(experiment.checkpoint_filename(2000), "step-002000.pt")
        self.assertEqual(experiment.checkpoint_filename(1234567), "step-1234567.pt")

    def test_parse_save_steps(self):
        self.assertEqual(experiment.parse_save_steps(""), set())
        self.assertEqual(experiment.parse_save_steps(" , "), set())
        self.assertEqual(
            experiment.parse_save_steps("500, 2000, 1908"), {500, 1908, 2000}
        )
        with self.assertRaises(ValueError):
            experiment.parse_save_steps("0")
        with self.assertRaises(ValueError):
            experiment.parse_save_steps("-10")
        with self.assertRaises(ValueError):
            experiment.parse_save_steps("abc")

    def test_should_save_checkpoint(self):
        self.assertTrue(experiment.should_save_checkpoint(2000, 2000, set()))
        self.assertTrue(experiment.should_save_checkpoint(4000, 2000, set()))
        self.assertFalse(experiment.should_save_checkpoint(1999, 2000, set()))
        self.assertFalse(experiment.should_save_checkpoint(2000, 0, set()))
        self.assertTrue(experiment.should_save_checkpoint(1500, 0, {1500}))
        self.assertTrue(experiment.should_save_checkpoint(1500, 2000, {1500}))

    def test_save_step_checkpoint_and_index_merge(self):
        model = torch.nn.Linear(4, 2)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp) / "checkpoints"
            path_4000 = experiment.save_step_checkpoint(
                ckpt_dir, 4000, model, loss=0.4, tokens=400, slots=512
            )
            path_2000 = experiment.save_step_checkpoint(
                ckpt_dir, 2000, model, loss=0.8, tokens=200, slots=256
            )
            self.assertEqual(path_2000.name, "step-002000.pt")
            self.assertEqual(path_4000.name, "step-004000.pt")

            loaded = torch.nn.Linear(4, 2)
            experiment.load_weights(
                loaded, torch.load(path_2000, weights_only=True, map_location="cpu")
            )
            for key, tensor in model.state_dict().items():
                self.assertTrue(torch.equal(tensor, loaded.state_dict()[key]))

            index = json.loads((ckpt_dir / "index.json").read_text())
            self.assertEqual([item["step"] for item in index], [2000, 4000])
            self.assertEqual(index[0]["file"], "step-002000.pt")
            self.assertEqual(index[1]["file"], "step-004000.pt")

    def test_architecture_mismatch_does_not_overwrite_checkpoint(self):
        dims = experiment.model_dims(transport_args())
        self.assertEqual(dims["num_blocks"], 12)
        other = dict(dims, use_rotations=False)
        model = torch.nn.Linear(4, 2)
        with tempfile.TemporaryDirectory() as tmp:
            path = experiment.save_step_checkpoint(
                Path(tmp), 1, model, loss=0.4, tokens=16, slots=32, dims=dims
            )
            before = path.read_bytes()
            with self.assertRaisesRegex(ValueError, "Model settings mismatch"):
                experiment.save_step_checkpoint(
                    Path(tmp),
                    1,
                    torch.nn.Linear(4, 2),
                    loss=0.2,
                    tokens=8,
                    slots=32,
                    dims=other,
                )
            self.assertEqual(path.read_bytes(), before)

        state = {"config": {"model": other}, "model": model.state_dict()}
        experiment.load_weights(model, state, dims=other)
        with self.assertRaisesRegex(ValueError, "Model settings mismatch"):
            experiment.load_weights(model, state, dims=dims)

    def test_reject_previous_transport_even_without_rotations(self):
        args = transport_args()
        args.rotations = 0
        dims = experiment.model_dims(args)
        model = experiment.build_model(torch.device("cpu"), args)
        with self.assertRaisesRegex(ValueError, "Model settings mismatch"):
            experiment.check_model_config(
                dict(dims, use_rel_bias=False), dims, "checkpoint"
            )
        state = model.state_dict()
        state["_full_attention_v1"] = state.pop("_full_attention_v2")
        old_dims = dict(dims)
        del old_dims["attention_layout"]
        with self.assertRaisesRegex(ValueError, "Model settings mismatch"):
            experiment.check_model_config(old_dims, dims, "legacy run")
        with self.assertRaisesRegex(ValueError, "Incompatible checkpoint"):
            experiment.load_weights(model, state, dims=dims)

    def test_summary_requires_consistent_architecture(self):
        args = transport_args()
        result = {
            "model": experiment.model_dims(args),
            "corpus_sha256": "same",
            "batch_limit": 1,
            "sampling": {"batch": 1, "context": 16, "width": 8},
            "results": [{"split": "val", "metric": "r2", "loss": 0.4, "score": 0.2}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "runs" / args.run
            first = out / "local" / "seed-0" / "eval-synthetic.json"
            second = out / "global" / "seed-0" / "eval-synthetic.json"
            experiment.write_json(first, result)
            experiment.summarize(root, args)
            with (out / "summary-synthetic.csv").open() as stream:
                row = next(csv.DictReader(stream))
                self.assertEqual(row["rotations"], "1")
                self.assertEqual(row["flex"], "1")
                self.assertEqual(row["fk_slots"], "5")
            for other in (
                dict(result["model"], use_flex=False),
                dict(result["model"], row_pool=True),
                dict(result["model"], use_rotations=False),
                dict(result["model"], max_f2p_nbrs=6),
            ):
                experiment.write_json(second, dict(result, model=other))
                with self.assertRaisesRegex(ValueError, "Model settings mismatch"):
                    experiment.summarize(root, args)

    def test_evaluation_rejects_wrong_architecture_even_for_external_weights(self):
        args = transport_args()
        args.holdout = "holdout"
        args.checkpoint = Path("external.pt")
        args.step = None
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = experiment.run_dir(root, "train", 0, args.run)
            experiment.write_json(root / "synthetic/pre/holdout/corpus.json", {})
            experiment.write_json(
                out / "config.json",
                {"model": dict(experiment.model_dims(), use_rotations=False)},
            )
            with self.assertRaisesRegex(ValueError, "Model settings mismatch"):
                experiment.evaluate(args, root, out, torch.device("cpu"))

    def test_external_weights_still_check_available_training_seeds(self):
        args = transport_args()
        args.holdout = "holdout"
        args.checkpoint = Path("external.pt")
        args.step = None
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = experiment.run_dir(root, args.corpus, 0, args.run)
            for corpus in (args.corpus, args.holdout):
                experiment.write_json(
                    root / "synthetic/pre" / corpus / "corpus.json",
                    {"databases": [{"seed": 7}]},
                )
            with self.assertRaisesRegex(ValueError, "seeds intersect"):
                experiment.evaluate(args, root, out, torch.device("cpu"))

    def test_cli_defaults_and_validation(self):
        help_out = subprocess.check_output(
            [sys.executable, "-m", "rt.experiment", "--help"],
            text=True,
        )
        self.assertIn("--save-every", help_out)
        self.assertIn("--save-steps", help_out)
        self.assertIn("--save-dir", help_out)
        self.assertIn("--step", help_out)
        self.assertIn("--rotations", help_out)
        self.assertNotIn("--rel-bias", help_out)
        self.assertNotIn("--arch", help_out)
        self.assertNotIn("--rore", help_out)

        # Default SAVE_EVERY in Makefile and CLI must be 2000.
        makefile = (Path(__file__).resolve().parents[1] / "Makefile").read_text()
        self.assertIn("SAVE_EVERY ?= 2000", makefile)

        for bad_args in (
            ["train", "--flex", "2"],
            ["train", "--save-every", "-1"],
            ["train", "--save-steps", "0"],
            ["evaluate", "--step", "0"],
            ["evaluate", "--step", "2000", "--checkpoint", "/tmp/foo.pt"],
            ["check-model", "--row-pool", "1", "--pool-after", "12"],
            ["check-model", "--fk-slots", "4"],
            ["check-model", "--masked-control", "1", "--rotations", "1"],
            ["check-model", "--masked-control", "1", "--row-pool", "1"],
            ["compare", "--step", "2"],
            ["compare", "--eval-batches", "1"],
        ):
            proc = subprocess.run(
                [sys.executable, "-m", "rt.experiment", *bad_args],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(
                proc.returncode, 0, msg=f"Expected failure for {bad_args}"
            )


if __name__ == "__main__":
    unittest.main()
