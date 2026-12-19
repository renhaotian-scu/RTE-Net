"""Motion-compensated temporal reference modeling on five encoder frames.

The temporal pairs and kernel folding follow Fang et al., AAAI 2026,
doi:10.1609/aaai.v40i5.37385. The update is measured on the encoder grid
and goes to the last compensated slot, before multi-frame aggregation.
"""
from __future__ import annotations

from copy import deepcopy
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


# Indices are zero-based. Each ordered pair is (later, earlier).
PAIRS = {
    "adjacent": ((1, 0), (2, 1), (3, 2), (4, 3)),
    "two_step": ((2, 0), (3, 1), (4, 2)),
    "reference": ((4, 0), (4, 1), (4, 2), (4, 3)),
}


class DifferenceBank(nn.Module):
    """One spatial kernel per signed frame pair and one BN per bank."""

    def __init__(self, channels: int, group: str):
        super().__init__()
        self.pairs = PAIRS[group]
        self.weight = nn.Parameter(torch.empty(channels, channels, len(self.pairs), 3, 3))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.bn = nn.BatchNorm3d(channels)

    def kernel(self) -> Tensor:
        # A pair contributes +W at the destination and -W at the origin.
        taps = [torch.zeros_like(self.weight[:, :, 0]) for _ in range(5)]
        for w, (later, earlier) in zip(self.weight.unbind(2), self.pairs):
            taps[later] = taps[later] + w
            taps[earlier] = taps[earlier] - w
        return torch.stack(taps, dim=2)

    def forward(self, x: Tensor) -> Tensor:
        return self.bn(F.conv3d(x, self.kernel(), padding=(0, 1, 1)))

    def affine_kernel(self) -> tuple[Tensor, Tensor]:
        if self.training or self.bn.training:
            raise RuntimeError("Call eval() to use frozen BatchNorm statistics.")
        scale = self.bn.weight * (self.bn.running_var + self.bn.eps).rsqrt()
        weight = self.kernel() * scale[:, None, None, None, None]
        return weight, self.bn.bias - scale * self.bn.running_mean


class MCTR(nn.Module):
    """Input [B,5,C,H,W], compensated slots and output [B,5*C,H,W]."""

    def __init__(self, channels: int = 16):
        super().__init__()
        self.channels = channels
        self.banks = nn.ModuleDict({name: DifferenceBank(channels, name) for name in PAIRS})
        self.projection = nn.Conv2d(channels, channels, 1, bias=False)
        nn.init.zeros_(self.projection.weight)
        self.fused = None

    def forward(self, raw: Tensor, compensated: Tensor) -> Tensor:
        if raw.ndim != 5 or raw.shape[1:3] != (5, self.channels):
            raise ValueError(f"Expected raw L2 features [B,5,{self.channels},H,W].")
        b, _, c, h, w = raw.shape
        if compensated.shape != (b, 5 * c, h, w):
            raise ValueError("Compensated slots must have shape [B,5*C,H,W].")
        x = raw.transpose(1, 2).contiguous()
        if self.fused is None:
            response = sum(bank(x) for bank in self.banks.values())
        else:
            response = self.fused(x)
        update = self.projection(F.relu(response.squeeze(2))).to(compensated.dtype)
        history, reference = compensated.split((4 * c, c), dim=1)
        return torch.cat((history, reference + update), dim=1)

    @torch.no_grad()
    def folded(self) -> "MCTR":
        """Return an inference copy with a single 5 x 3 x 3 temporal kernel."""
        if self.training:
            raise RuntimeError("Call eval() before folding.")
        model = deepcopy(self)
        if self.fused is None:
            weights, biases = zip(*(bank.affine_kernel() for bank in self.banks.values()))
            conv = nn.Conv3d(self.channels, self.channels, (5, 3, 3), padding=(0, 1, 1),
                             device=weights[0].device, dtype=weights[0].dtype)
            conv.weight.copy_(sum(weights))
            conv.bias.copy_(sum(biases))
            model.banks = nn.ModuleDict()
            model.fused = conv
        return model.eval().requires_grad_(False)
