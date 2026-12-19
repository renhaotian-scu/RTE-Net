"""Synthetic checks for the readout. No dataset or checkpoint is required."""

import unittest

import numpy as np
import torch

from rte_net.ter import (
    TemporalEvidenceReadout,
    directional_evidence,
    dynamic_evidence,
    finalize_mask,
    image_cues,
    preserve_centers,
    rescue_peaks,
)


class ReadoutTests(unittest.TestCase):
    def test_common_features_and_border(self):
        frames = torch.full((2, 5, 15, 17), 40, dtype=torch.uint8)
        cues = image_cues(frames)
        self.assertEqual(cues.shape, (2, 14, 15, 17))
        self.assertEqual(torch.count_nonzero(cues).item(), 0)
        # A constant map also has a constant local background at the corner.
        dynamic = dynamic_evidence(torch.ones_like(cues))
        self.assertEqual(dynamic.shape, (2, 22, 15, 17))
        torch.testing.assert_close(dynamic[:, 14:], torch.zeros_like(dynamic[:, 14:]))

    def test_opposite_directions(self):
        cues = torch.zeros(1, 14, 3, 3)
        cues[0, 0, 0, 0] = 4
        cues[0, 5, 0, 0] = -2
        result = directional_evidence(cues)
        self.assertEqual(result[0, 16, 0, 0].item(), 0)
        self.assertAlmostEqual(result[0, 17, 0, 0].item(), 0.75)
        cues[0, 5, 0, 0] = 2
        self.assertEqual(directional_evidence(cues)[0, 16, 0, 0].item(), 1)

    def test_peak_rescue(self):
        extent = torch.zeros(1, 1, 11, 11)
        extent[0, 0, 4, 4] = 1
        peak = torch.zeros_like(extent)
        peak[0, 0, 2, 2] = 3  # Two pixels away in Chebyshev distance.
        peak[0, 0, 4, 4] = 2  # Existing contour wins.
        peak[0, 0, 8, 8:10] = 4  # Both isolated tied maxima qualify.
        result = rescue_peaks(peak, extent)
        expected = extent.clone()
        expected[0, 0, 8, 8:10] = 4
        torch.testing.assert_close(result, expected)

    def test_isolated_sign_disagreement(self):
        frames = torch.zeros(1, 5, 9, 9)
        frames[:, :4, 3, 3] = 9
        frames[:, 4, 3, 3] = 4
        logits = torch.zeros(1, 1, 9, 9)
        score = torch.zeros_like(logits)
        score[0, 0, 3, 3] = 1
        self.assertFalse(finalize_mask(frames, logits, score, q=0.5).any())
        score[0, 0, 3, 4] = 1
        self.assertEqual(finalize_mask(frames, logits, score, q=0.5).sum().item(), 2)

    def test_preserve_contracted_centers(self):
        direct = np.zeros((8, 9), dtype=bool)
        direct[1, 1:6] = True
        direct[4, 1:5] = True
        direct[6, 1:6] = True
        mask = np.zeros_like(direct)
        mask[1, 1:3] = True  # The sole nearest pixel is gone.
        mask[4, 1:3] = True  # One nearest pixel survives a tie.
        mask[6, [1, 5]] = True  # A split cannot trigger restoration.
        expected = mask.copy()
        expected[1, 1:6] = True
        np.testing.assert_array_equal(preserve_centers(direct, mask), expected)
        self.assertFalse(mask[1, 3])

    def test_contraction_must_preserve_connectivity(self):
        frames = torch.zeros(1, 5, 9, 9)
        logits = torch.zeros(1, 1, 9, 9)
        score = logits.clone()
        score[0, 0, 3, 2:5] = torch.tensor([2.0, 0.01, 2.0])
        score[0, 0, 6, 2:5] = torch.tensor([0.01, 2.0, 0.01])
        result = finalize_mask(frames, logits, score, q=0.0)
        self.assertEqual(result[0, 0, 3].sum().item(), 3)
        self.assertEqual(result[0, 0, 6].sum().item(), 1)

    def test_learned_streams_and_shared_support(self):
        model = TemporalEvidenceReadout().eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 14390)
        calls = []
        hook = model.support.register_forward_hook(lambda *_: calls.append(1))
        self.addCleanup(hook.remove)
        frames = torch.randn(2, 5, 13, 17)
        logits = torch.randn(2, 1, 13, 17)
        with torch.no_grad():
            score = model(frames, logits, alpha=0.5, offset=0.0, support_margin=0.0)
        self.assertEqual(len(calls), 2)
        self.assertTrue(torch.isfinite(score).all())
        self.assertEqual(score.shape, logits.shape)
        mask = finalize_mask(frames, logits, score, q=0.5)
        self.assertEqual(mask.shape, logits.shape)
        self.assertEqual(mask.dtype, torch.bool)

    def test_valid_grid_required(self):
        frames = torch.zeros(1, 5, 12, 14)
        logits = torch.zeros(1, 1, 16, 16)
        with self.assertRaises(ValueError):
            TemporalEvidenceReadout()(frames, logits, alpha=0.5, offset=0.0, support_margin=0.0)


if __name__ == "__main__":
    unittest.main()
