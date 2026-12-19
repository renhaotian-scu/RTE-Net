"""CPU checks for the public RCMF module, using synthetic tensors."""

import unittest

import torch
from torch import nn

from rte_net.rcmf import RCMF, _spatial_weights, _temporal_support


class RCMFTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = RCMF(channels=(2, 3, 4, 5), sizes=(32, 16, 8, 4), grid=4, width=3)
        self.model.eval()
        shapes = [(2, c, s, s) for c, s in zip(self.model.channels, self.model.sizes)]
        self.reference = [torch.randn(*shape) for shape in shapes]
        self.temporal = [torch.randn(*shape) for shape in shapes]

    def test_shape_and_supervision(self):
        self.model.train()
        fused, logits = self.model(self.reference, self.temporal, return_patch_logits=True)
        self.assertEqual(logits.shape, (2, 1, 4, 4))
        self.assertEqual([x.shape for x in fused], [x.shape for x in self.temporal])
        loss = sum(x.square().mean() for x in fused) + logits.square().mean()
        loss.backward()
        for name, param in self.model.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)

    def test_empty_patches_receive_zero_weight(self):
        scores = torch.randn(2, 4, 4)
        coverage = torch.tensor([[[1, 0, 0.5, 0]], [[0, 0, 1, 0]]])
        weights = _spatial_weights(scores, coverage)
        torch.testing.assert_close(weights.sum(-1), torch.ones(2, 4))
        self.assertTrue((weights.masked_select(coverage == 0) == 0).all())
        torch.testing.assert_close(weights[1, :, 2], torch.ones(4))

    def test_full_coverage_preserves_output(self):
        direct = self.model(self.reference, self.temporal)
        weighted = self.model(self.reference, self.temporal, valid_mask=torch.ones(2, 1, 32, 32))
        torch.testing.assert_close(direct, weighted)

    def test_channel_mixing_direction(self):
        mixer = self.model.mixers[1]
        aggregate = self.temporal[1]
        context = torch.randn(2, 3, 4, 4)
        valid = torch.rand(2, 1, 16)
        measured = mixer.affinities(aggregate, context, valid)
        self.assertEqual(measured.shape, (2, 3, 3))
        # A weighted cosine between temporal row i and reference row j.
        pool = torch.nn.functional.avg_pool2d(aggregate, 4)
        x = mixer.temporal(pool).flatten(2)
        y = mixer.reference(context).flatten(2)
        dots = torch.einsum("bin,bjn->bij", x * valid, y)
        nx = (x.square() * valid).sum(-1).sqrt()
        ny = (y.square() * valid).sum(-1).sqrt()
        scores = dots / (nx[:, :, None] * ny[:, None, :] * (3 ** 0.5))
        torch.testing.assert_close(measured, scores.softmax(-1))

    def test_coarse_gains_apply_only_to_updates(self):
        gains = [torch.zeros_like(x[:, :1]) for x in self.temporal]
        gains[0].fill_(1)
        expected = self.model(self.reference, self.temporal)
        actual = self.model(self.reference, self.temporal, spatial_gains=gains)
        torch.testing.assert_close(actual[0], expected[0])
        torch.testing.assert_close(actual[1:], tuple(self.temporal[1:]))

    def test_temporal_consensus_requires_three_comparisons(self):
        frames = torch.zeros(2, 5, 7, 7)
        frames[:, 4, 3, 3] = 1
        frames[0, :2, 3, 3] = 2
        frames[1, :1, 3, 3] = 2
        support = _temporal_support(frames)
        self.assertEqual(support[0, 0, 3, 3].item(), 0)
        self.assertGreater(support[1, 0, 3, 3].item(), 0)

    def test_padded_grid_with_zero_local_support(self):
        frames = torch.zeros(2, 5, 16, 32)
        mask = torch.zeros(2, 1, 32, 32)
        mask[:, :, :16] = 1
        covered = self.model(self.reference, self.temporal, valid_mask=mask)
        padded = self.model.forward_padded(
            self.reference, self.temporal, frames, nn.Conv2d(8, 1, 1)
        )
        torch.testing.assert_close(padded[0], covered[0])
        for i in range(1, 4):
            x = self.temporal[i]
            torch.testing.assert_close(padded[i], x + 0.25 * (covered[i] - x))

    def test_empty_window_is_rejected(self):
        mask = torch.ones(2, 1, 32, 32)
        mask[0].zero_()
        with self.assertRaisesRegex(ValueError, "valid pixel"):
            self.model(self.reference, self.temporal, valid_mask=mask)


if __name__ == "__main__":
    unittest.main()
