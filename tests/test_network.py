"""Synthetic smoke test for the full path. No weights or downloads required."""
from __future__ import annotations

import unittest

import torch
from torch import nn
from torch.nn import functional as F

from rte_net.network import RTENet
from rte_net.rcmf import RCMF


class _FixtureBackbone(nn.Module):
    """Deterministic shape adapter for tests, with no learned alignment."""

    def __init__(self):
        super().__init__()
        self.decode_calls = 0

    def encoder(self, frames):
        return [
            F.avg_pool2d(frames[:, :1], 2**i).expand(-1, 8 * 2**i, -1, -1)
            for i in range(4)
        ]

    def IMC(self, features):
        return [f.flatten(1, 2) for f in features]

    def MFA(self, slots):
        return [x.unflatten(1, (5, -1)).mean(dim=1) for x in slots]

    def decoder(self, levels):
        self.decode_calls += 1
        return sum(F.interpolate(f.mean(1, keepdim=True), size=(32, 32))
                   for f in levels) / len(levels), [], []


class NetworkTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.net = RTENet(
            _FixtureBackbone(), rcmf=RCMF(sizes=(32, 16, 8, 4), grid=4, width=4),
            classifier=nn.Conv2d(32, 1, 1),
        ).eval()
        self.frames = torch.randint(0, 256, (1, 5, 32, 32)).float()
        self.video = self.frames[:, None].expand(-1, 3, -1, -1, -1) / 255

    def test_single_decoder_and_output_extent(self):
        for h, w in [(32, 32), (27, 25)]:
            video = self.video.clone()
            video[..., h:, :] = 0
            video[..., :, w:] = 0
            before = self.net.backbone.decode_calls
            # Neutral test arguments exercise the API on random tensors.
            result = self.net.predict(
                video, self.frames[..., :h, :w], q=0.5, alpha=0.5,
                offset=0.0, support_margin=0.0,
            )
            self.assertEqual(self.net.backbone.decode_calls, before + 1)
            for out in result:
                self.assertEqual(out.shape, (1, 1, h, w))
                self.assertTrue(torch.isfinite(out).all())
            self.assertEqual(result.mask.dtype, torch.bool)

    def test_rejects_incomplete_windows(self):
        with self.assertRaises(ValueError):
            self.net.decoder_logits(self.video[:, :, :4], self.frames)

    def test_padding_requires_local_classifier(self):
        self.net.classifier = None
        with self.assertRaises(ValueError):
            self.net.decoder_logits(self.video, self.frames[..., :25, :25])


if __name__ == "__main__":
    unittest.main()
