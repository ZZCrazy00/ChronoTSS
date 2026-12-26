import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from predict import ROOT, Predictor, digest, fasta_records
from train import signals


class WorkflowTests(unittest.TestCase):
    def test_example_pairs(self):
        example = ROOT / "examples/workflow"
        ids, split, stages, y = signals(example / "signals.npz")
        seq = {k: v for k, _, v in fasta_records(example / "sites.fa.gz", "+")}
        self.assertEqual(set(seq), set(ids))
        self.assertTrue(all(len(x) == 100000 for x in seq.values()))
        name, _, query = next(fasta_records(example / "query.fa", "+"))
        self.assertEqual(seq[name], query)
        self.assertIn(name, ids[split == "test"])
        self.assertEqual(y.shape, (10, 7, 1000))
        self.assertEqual(stages[0], "Oocyte")

    def test_reject_invalid_split(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "labels.npz"
            np.savez(path, ids=["a", "b"], split=["train", "test"],
                     stages=["stage"], Y=np.zeros((2, 1, 1000)))
            with self.assertRaisesRegex(ValueError, "val"):
                signals(path)

    def test_custom_model(self):
        from model.bpnet_puffin_attention import BPNetPuffinAttention
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            model = BPNetPuffinAttention(puffin_channels=64, num_stages=2)
            ck = p / "best_model.pt"
            torch.save(model.state_dict(), ck)
            stats = p / "puffin_train_channel_stats.npz"
            np.savez(stats, mean=np.zeros(64), std=np.ones(64))
            cfg = dict(model_output_stage_order=["early", "late"],
                       checkpoint_sha256=digest(ck), stats_sha256=digest(stats))
            (p / "config.json").write_text(json.dumps(cfg))
            loaded = Predictor(None, "cpu", None, p)
            self.assertEqual(loaded.labels, ["early", "late"])
            stats.write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "checksum"):
                Predictor(None, "cpu", None, p)

    def test_archived_examples(self):
        d = ROOT / "examples/workflow"
        with np.load(d / "mouse_oocyte_eig.npz") as z:
            n = len((d / "mouse_oocyte.bed").read_text().splitlines())
            self.assertEqual(z["one_hot"].shape, (n, 4, 1000))
            self.assertEqual(z["hypothetical"].shape, (n, 4, 1000))
            self.assertTrue(np.isfinite(z["hypothetical"]).all())
            self.assertEqual(int(z["backgrounds"])*int(z["steps"]), 650)
