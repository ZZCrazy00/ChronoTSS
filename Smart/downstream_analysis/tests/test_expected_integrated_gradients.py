"""Numerical EIG/projection tests, independent of the trained model and GPU."""
import sys
from pathlib import Path
import unittest
import numpy as np
import torch
from captum.attr import IntegratedGradients

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from motif_analysis import expected_integrated_gradients, dinucleotide_shuffle


class NonlinearTarget(torch.nn.Module):
    def forward(self, x):
        weights = torch.arange(1, x.shape[-1] + 1, device=x.device, dtype=x.dtype)
        return ((x[:, 0] ** 3 + 0.7 * x[:, 1] ** 2 + 0.2 * x[:, 2] * x[:, 3]) * weights).sum(-1)


class EIGTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.nn.functional.one_hot(torch.tensor([0, 1, 2, 3, 0, 1]), 4).T.float()[None]
        self.refs = torch.cat([self.x.roll(i, -1) for i in (1, 2, 3)])
        self.model = NonlinearTarget()

    def test_mean_ig_and_hypothetical_projection(self):
        hyp, qc = expected_integrated_gradients(self.model, self.x, self.refs, 26, 2)
        expected = torch.stack([
            IntegratedGradients(self.model).attribute(self.x, baselines=b[None], n_steps=26)
            for b in self.refs
        ]).mean(0).sum(1)[0]
        observed = (torch.from_numpy(hyp) * self.x[0]).sum(0)
        torch.testing.assert_close(observed, expected, atol=2e-5, rtol=2e-5)
        self.assertLess(abs(qc['completeness_delta']), 2e-5)
        self.assertLess(qc['max_abs_path_delta'], 2e-5)

    def test_batch_size_does_not_change_scores(self):
        a, _ = expected_integrated_gradients(self.model, self.x, self.refs, 26, 1)
        b, _ = expected_integrated_gradients(self.model, self.x, self.refs, 26, 5)
        np.testing.assert_allclose(a, b, atol=2e-5, rtol=2e-5)

    def test_identical_reference_has_zero_actual_attribution(self):
        hyp, qc = expected_integrated_gradients(self.model, self.x, self.x, 26, 1)
        np.testing.assert_allclose((hyp * self.x[0].numpy()).sum(0), 0, atol=1e-7)
        self.assertEqual(qc['completeness_delta'], 0)

    def test_shuffle_preserves_dinucleotides_and_is_reproducible(self):
        rng = np.random.default_rng(23)
        seq = np.eye(4, dtype=np.float32)[rng.integers(0, 4, 200)].T
        a = dinucleotide_shuffle(seq, np.random.default_rng(23))
        b = dinucleotide_shuffle(seq, np.random.default_rng(23))
        np.testing.assert_array_equal(a, b)
        def counts(sample):
            encoded = sample.argmax(0)
            return np.bincount(encoded[:-1] * 4 + encoded[1:], minlength=16)
        np.testing.assert_array_equal(counts(seq), counts(a))

    def test_invalid_shapes_rejected(self):
        with self.assertRaises(ValueError):
            expected_integrated_gradients(self.model, self.x, self.refs[..., :-1])


if __name__ == '__main__':
    unittest.main()
