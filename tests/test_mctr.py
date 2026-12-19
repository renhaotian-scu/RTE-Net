"""Check temporal direction, branch folding and the destination of the update."""
import unittest

import torch
from torch.nn import functional as F

from rte_net.mctr import MCTR


class TemporalTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.net = MCTR(3).double()
        self.raw = torch.randn(2, 5, 3, 7, 9, dtype=torch.double)
        self.slots = torch.randn(2, 15, 7, 9, dtype=torch.double)

    def test_pair_order_and_projection(self):
        self.assertTrue(torch.equal(self.net(self.raw, self.slots), self.slots))
        for name, expected in (
            ("adjacent", [(i + 1, i) for i in range(4)]),
            ("two_step", [(i + 2, i) for i in range(3)]),
            ("reference", [(4, i) for i in range(4)]),
        ):
            bank = self.net.banks[name]
            self.assertEqual(list(bank.pairs), expected)
            direct = sum(F.conv2d(self.raw[:, i] - self.raw[:, j], bank.weight[:, :, t], padding=1)
                         for t, (i, j) in enumerate(expected))
            kernel = bank.kernel()
            torch.testing.assert_close(kernel.sum(2), torch.zeros_like(kernel[:, :, 0]))
            actual = F.conv3d(self.raw.transpose(1, 2), kernel, padding=(0, 1, 1))
            torch.testing.assert_close(direct, actual.squeeze(2))

    def test_folding_after_bn_update(self):
        with self.assertRaises(RuntimeError):
            self.net.folded()
        with torch.no_grad():
            self.net.projection.weight.normal_()
            self.net(self.raw, self.slots)
        self.net.eval()
        before = self.net(self.raw, self.slots)
        after = self.net.folded()(self.raw, self.slots)
        torch.testing.assert_close(before, after, atol=1e-10, rtol=1e-10)
        self.assertEqual(len(self.net.banks), 3)
        self.assertTrue(torch.equal(before[:, :12], self.slots[:, :12]))
        self.assertFalse(torch.equal(before[:, 12:], self.slots[:, 12:]))

    def test_gradient_reaches_the_encoder_and_slots(self):
        with torch.no_grad():
            self.net.projection.weight.normal_()
        raw = self.raw.requires_grad_()
        slots = self.slots.requires_grad_()
        self.net(raw, slots).sum().backward()
        self.assertGreater(raw.grad.abs().sum().item(), 0)
        torch.testing.assert_close(slots.grad, torch.ones_like(slots))


if __name__ == "__main__":
    unittest.main()
