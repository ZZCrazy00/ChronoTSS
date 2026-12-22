"""Regression coverage for the EIG-only entry and its checkpoint/TF-MoDISco handoff."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import motif_analysis as pipeline


def args_for(*extra):
    with patch.object(sys, "argv", ["motif_analysis.py", "--device", "cpu", *extra]):
        return pipeline.parse_args()


class ToyPuffin(torch.nn.Module):
    def forward_features(self, dna):
        return dna[:, :1] ** 2 + 0.5 * dna[:, 1:2]


class ToyPredictor(torch.nn.Module):
    def forward(self, dna, features):
        count = (dna[:, 0] ** 3).sum(-1) + features.sum((1, 2))
        return features, torch.stack((count, count * 2), dim=1)


class PipelineTests(unittest.TestCase):
    def test_defaults_and_existing_worker_flags(self):
        args = args_for("--attribution-method", "eig", "--skip-combined-summary")
        self.assertEqual(args.steps, ["attribution", "modisco"])
        self.assertEqual((args.attribution_method, args.attribution_mode), ("eig", "full-model"))
        self.assertEqual((args.backgrounds, args.ig_steps, args.max_sites), (25, 26, 0))
        for flags in [
            ("--attribution-method", "deeplift"),
            ("--attribution-mode", "fixed-puffin"),
            ("--steps", "tomtom"),
        ]:
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                args_for(*flags)

    def test_dependency_checks_follow_selected_step(self):
        # EIG-only must not require any motif executable, FiNeMo or reference database.
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "puffin.pt"
            checkpoint.touch()
            args = args_for("--steps", "attribution", "--puffin-checkpoint", str(checkpoint))
            with patch.object(
                pipeline, "executable", side_effect=AssertionError("Unexpected motif dependency")
            ), patch.object(
                pipeline, "stage_context", return_value={"species": "mouse", "selected": {}}
            ):
                pipeline.check_environment(args)
        # Modisco-only must not require a GPU or load/hash Puffin-D.
        args = args_for(
            "--steps",
            "modisco",
            "--device",
            "cuda:999",
            "--puffin-checkpoint",
            "/missing/puffin.pt",
        )
        with patch.object(
            pipeline, "executable", return_value=Path("/fake/modisco")
        ), patch.object(
            pipeline, "stage_context", return_value={"species": "mouse", "selected": {}}
        ):
            pipeline.check_environment(args)

    def test_modisco_rejects_incomplete_or_other_method_and_exports_completed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = root / "mouse/Oocyte"
            stage.mkdir(parents=True)
            one_hot = root / "mouse/one_hot_4bp.npy"
            np.save(one_hot, np.zeros((2, 4, 4), dtype=np.uint8))
            np.save(stage / "hypothetical_contribs.npy", np.zeros((2, 4, 4), dtype=np.float32))
            args = args_for("--steps", "modisco", "--output-dir", str(root), "--window", "4")
            progress = stage / "attribution_progress.json"
            for status in [
                {"attribution_method": "eig", "complete": False},
                {"attribution_method": "deeplift", "complete": True},
            ]:
                progress.write_text(json.dumps(status))
                with self.assertRaises(ValueError):
                    pipeline.run_modisco(args, "mouse", "Oocyte", one_hot)
            progress.write_text(json.dumps({"attribution_method": "eig", "complete": True}))

            def create_h5(command, log_path):
                self.assertEqual(command[command.index("-s") + 1], str(one_hot))
                self.assertEqual(
                    command[command.index("-a") + 1], str(stage / "hypothetical_contribs.npy")
                )
                with h5py.File(stage / "modisco_results.h5", "w") as handle:
                    group = handle.create_group("pos_patterns/pattern_0")
                    group["sequence"] = np.eye(4)
                    group["contrib_scores"] = np.eye(4) * 0.1
                    group["seqlets/start"] = [0, 1]

            with patch.object(pipeline, "run_logged", side_effect=create_h5) as run:
                rows = pipeline.run_modisco(args, "mouse", "Oocyte", one_hot)
                run.assert_called_once()
            self.assertEqual((rows[0]["consensus"], rows[0]["n_seqlets"]), ("ACGT", 2))
            self.assertTrue((stage / "de_novo_motifs.meme").is_file())
            with patch.object(
                pipeline, "run_logged", side_effect=AssertionError("Should reuse completed H5")
            ):
                self.assertEqual(pipeline.run_modisco(args, "mouse", "Oocyte", one_hot), rows)

    def test_full_path_outputs_and_resume_match_original(self):
        # A nonlinear toy fusion model exercises both differentiable branches on CPU.
        # Original indices are deliberately nonconsecutive to check background seeds.
        spec = importlib.util.spec_from_file_location(
            "motif_analysis_legacy_regression",
            Path(pipeline.__file__).with_name("motif_analysis_legacy_20261126.py"),
        )
        legacy = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = legacy
        spec.loader.exec_module(legacy)
        rng = np.random.default_rng(12)
        dna = np.eye(4, dtype=np.float32)[rng.integers(0, 4, (4, 12))].transpose(0, 2, 1)
        arrays = pipeline.TestArrays(
            dna,
            np.zeros((4, 1, 8), dtype=np.float32),
            np.array(["chr8"] * 4),
            np.arange(4),
            np.array(["+"] * 4),
            ("Oocyte", "16-cell"),
            1,
            np.array([1, 3]),
        )
        contexts = np.zeros((4, 4, 20), dtype=np.float32)
        contexts[:, :, 5:15] = dna[:, :, 1:11]
        cache = SimpleNamespace(one_hot_window=lambda chrom, center, strand: contexts[int(center)])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "checkpoint.pt"
            checkpoint.write_bytes(b"regression-checkpoint")
            context = {
                "species": "mouse",
                "checkpoint": checkpoint,
                "selected": {"Oocyte": {"data_stage": "Oocyte", "model_index": 0}},
            }
            old_args = args_for(
                "--output-dir",
                str(root / "old"),
                "--window",
                "4",
                "--backgrounds",
                "3",
                "--ig-steps",
                "8",
                "--verify-puffin-sites",
                "0",
                "--save-every",
                "1",
            )
            new_args = args_for(
                "--output-dir",
                str(root / "new"),
                "--window",
                "4",
                "--backgrounds",
                "3",
                "--ig-steps",
                "8",
                "--verify-puffin-sites",
                "0",
                "--save-every",
                "1",
            )
            for module, args in [(legacy, old_args), (pipeline, new_args)]:
                with patch.object(module, "PUFFIN_INPUT_SIZE", 20):
                    module.explain_stage(
                        args,
                        context,
                        arrays,
                        ToyPredictor(),
                        torch.zeros(1, 1, 1),
                        torch.ones(1, 1, 1),
                        ToyPuffin(),
                        cache,
                        "toy-puffin-digest",
                        "Oocyte",
                    )
            old = old_args.output_dir / "mouse/Oocyte"
            new = new_args.output_dir / "mouse/Oocyte"
            for name in [
                "hypothetical_contribs.npy",
                "predicted_log_count.npy",
                "eig_completeness.npy",
            ]:
                np.testing.assert_array_equal(np.load(old / name), np.load(new / name))
            self.assertEqual(
                json.loads((old / "analysis_config.json").read_text()),
                json.loads((new / "analysis_config.json").read_text()),
            )
            # Resume a completed stage without recalculating attribution.
            with patch.object(pipeline, "PUFFIN_INPUT_SIZE", 20), patch.object(
                pipeline,
                "expected_integrated_gradients",
                side_effect=AssertionError("Unexpected recalculation"),
            ):
                pipeline.explain_stage(
                    new_args,
                    context,
                    arrays,
                    ToyPredictor(),
                    torch.zeros(1, 1, 1),
                    torch.ones(1, 1, 1),
                    ToyPuffin(),
                    cache,
                    "toy-puffin-digest",
                    "Oocyte",
                )
            # Resume a partial stage and reproduce the original second site's seed/output.
            progress = new / "attribution_progress.json"
            state = json.loads(progress.read_text())
            state.update(next_index=1, complete=False)
            progress.write_text(json.dumps(state))
            with patch.object(pipeline, "PUFFIN_INPUT_SIZE", 20):
                pipeline.explain_stage(
                    new_args,
                    context,
                    arrays,
                    ToyPredictor(),
                    torch.zeros(1, 1, 1),
                    torch.ones(1, 1, 1),
                    ToyPuffin(),
                    cache,
                    "toy-puffin-digest",
                    "Oocyte",
                )
            np.testing.assert_array_equal(
                np.load(old / "hypothetical_contribs.npy"),
                np.load(new / "hypothetical_contribs.npy"),
            )


if __name__ == "__main__":
    unittest.main()
