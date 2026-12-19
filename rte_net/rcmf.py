"""Reference-conditioned multi-frame fusion (RCMF) for RTE-Net.

The multiscale query and channel guidance build on Liu et al., PQGNet
(IEEE TGRS, 2026, doi:10.1109/TGRS.2026.3654433). Here the last frame
provides the spatial context and the temporal aggregate provides values.
This module implements the uncompressed feature paths and exposes the
support classifier as an external input for padded inference.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _spatial_weights(scores: Tensor, coverage: Tensor | None) -> Tensor:
    """Normalize over position pairs, then normalize each row over keys."""
    if coverage is None:
        return F.instance_norm(scores.unsqueeze(1)).squeeze(1).softmax(-1)

    # Each entry of coverage is the valid fraction of one reference patch.
    probability = coverage / coverage.sum(dim=-1, keepdim=True)
    pairs = probability.transpose(1, 2) * probability
    axes = (-2, -1)
    centered = scores - (scores * pairs).sum(axes, keepdim=True)
    variance = (centered.square() * pairs).sum(axes, keepdim=True)
    logits = centered * torch.rsqrt(variance + 1e-5)
    # log(0) masks empty keys. Each sample has at least one valid patch.
    return (logits + coverage.log()).softmax(-1)


class _SpatialBlock(nn.Module):
    """Compare reference patches on the common grid."""

    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.features = nn.Sequential(
            nn.Conv2d(dim, 3 * dim, 1, bias=False),
            nn.Conv2d(3 * dim, 3 * dim, 3, padding=1, groups=3 * dim, bias=False),
        )
        self.project = nn.Conv2d(dim, dim, 1)

    def forward(self, x: Tensor, coverage: Tensor | None) -> Tensor:
        spatial = self.norm(x.movedim(1, -1)).movedim(-1, 1)
        # Each row represents one patch and each column one channel.
        q, k, v = self.features(spatial).flatten(2).transpose(1, 2).chunk(3, dim=-1)
        q = F.normalize(q.float(), dim=-1)
        k = F.normalize(k.float(), dim=-1)
        scores = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(q.size(1))
        weights = _spatial_weights(scores, coverage)
        response = torch.bmm(weights, v.float()).transpose(1, 2).reshape_as(x)
        return x + self.project(response.to(x.dtype))


class _ChannelMixer(nn.Module):
    """Use reference channels to select temporal values at each location."""

    def __init__(self, channels: int, width: int):
        super().__init__()
        self.temporal = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.reference = nn.Sequential(
            nn.Conv2d(width, channels, 1, bias=False),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
        )
        self.value = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.output = nn.Conv2d(channels, channels, 1, bias=False)
        self.gamma = nn.Parameter(torch.tensor(0.1))

    def affinities(self, x: Tensor, context: Tensor, coverage: Tensor | None) -> Tensor:
        pooled = F.adaptive_avg_pool2d(x, context.shape[-2:])
        temporal = self.temporal(pooled).flatten(2).float()
        reference = self.reference(context).flatten(2).float()
        if coverage is not None:
            # A pair of square roots gives one factor of coverage per dot product.
            valid = coverage.sqrt()
            temporal = temporal * valid
            reference = reference * valid
        temporal = F.normalize(temporal, dim=-1)
        reference = F.normalize(reference, dim=-1)
        scores = torch.bmm(temporal, reference.transpose(1, 2))
        return (scores / math.sqrt(x.size(1))).softmax(dim=-1)

    def forward(self, x: Tensor, context: Tensor, coverage: Tensor | None) -> Tensor:
        weights = self.affinities(x, context, coverage)
        values = self.value(x)
        response = torch.bmm(weights, values.flatten(2).float()).reshape_as(values)
        return self.gamma * self.output(response.to(values.dtype))


def _temporal_support(frames: Tensor) -> Tensor:
    """Measure contrast agreement with at least three of the four prior frames."""

    def mean(x: Tensor) -> Tensor:
        return F.avg_pool2d(x, 7, stride=1, padding=3, count_include_pad=False)

    current = frames[:, -1:]
    products = (current - mean(current)) * (current - frames[:, :-1])
    consensus = products.relu().kthvalue(2, dim=1, keepdim=True).values
    energy = mean(products.abs().mean(dim=1, keepdim=True))
    return consensus / (consensus + energy + 1e-6)


class RCMF(nn.Module):
    """Fuse two feature pyramids in order from L1 to L4.

    Each input is a sequence of four [B, C, H, W] tensors. The reference
    pyramid comes from the last frame before compensation. The temporal
    pyramid comes from multi-frame aggregation. Outputs retain these shapes.
    """

    def __init__(
        self,
        channels: Sequence[int] = (8, 16, 32, 64),
        sizes: Sequence[int] = (384, 192, 96, 48),
        grid: int = 16,
        width: int = 32,
    ):
        super().__init__()
        if len(channels) != 4 or len(sizes) != 4 or min(channels) < 1 or width < 1:
            raise ValueError("Expected four scales and positive channel counts")
        if grid < 2 or any(s < grid or s % grid or sizes[0] % s for s in sizes):
            raise ValueError("Each scale must divide L1 and be divisible by grid >= 2")

        self.channels = tuple(channels)
        self.sizes = tuple(sizes)
        self.grid = grid
        self.patches = nn.ModuleList()
        for c, side in zip(channels, sizes):
            patch = side // grid
            self.patches.append(
                nn.Sequential(
                    nn.Conv2d(c, width, 1, bias=False),
                    nn.Conv2d(width, width, patch, stride=patch),
                    nn.BatchNorm2d(width),
                    nn.LeakyReLU(0.01),
                )
            )
        self.blocks = nn.ModuleList([_SpatialBlock(4 * width) for _ in range(2)])
        self.reduce = nn.Sequential(
            nn.Conv2d(4 * width, width, 1), nn.BatchNorm2d(width), nn.LeakyReLU(0.01)
        )
        self.mixers = nn.ModuleList(_ChannelMixer(c, width) for c in channels)
        self.patch_head = nn.Conv2d(width, 1, 1)

    def _coverage(self, mask: Tensor | None, x: Tensor) -> Tensor | None:
        if mask is None:
            return None
        if mask.shape != (x.size(0), 1, *x.shape[-2:]):
            raise ValueError("valid_mask must have shape [B, 1, H1, W1]")
        mask = mask.to(device=x.device, dtype=torch.float32)
        if not ((mask >= 0) & (mask <= 1)).all():
            raise ValueError("Expected finite coverage in [0, 1]")
        fractions = F.adaptive_avg_pool2d(mask, self.grid).flatten(2)
        if (fractions.sum(-1) == 0).any():
            raise ValueError("Each sample needs at least one valid pixel")
        return fractions

    @staticmethod
    def _apply_gains(temporal, fused, gains):
        if len(gains) != 4:
            raise ValueError("Expected four spatial gain maps")
        result = []
        for i, (base, full, gain) in enumerate(zip(temporal, fused, gains)):
            if gain.shape != (base.size(0), 1, *base.shape[-2:]):
                raise ValueError(f"Invalid spatial gain shape at L{i + 1}")
            gain = gain.to(base)
            if i == 0 and (gain != 1).any():
                raise ValueError("The L1 gain must be one")
            if not ((gain >= 0) & (gain <= 1)).all():
                raise ValueError("Expected finite gains in [0, 1]")
            result.append(full if i == 0 else base + gain * (full - base))
        return tuple(result)

    def forward(
        self,
        reference: Sequence[Tensor],
        temporal: Sequence[Tensor],
        *,
        valid_mask: Tensor | None = None,
        spatial_gains: Sequence[Tensor] | None = None,
        return_patch_logits: bool = False,
    ):
        """Apply optional coverage weighting and residual gains.

        Omit both optional inputs for the backbone training path. For patch
        supervision, request a pair (pyramid, patch_logits). The ordinary
        inference call skips this head. See forward_padded for local support.
        """
        if len(reference) != 4 or len(temporal) != 4:
            raise ValueError("Expected reference and temporal features at four scales")
        batch = reference[0].size(0)
        for i, (c, s) in enumerate(zip(self.channels, self.sizes)):
            if reference[i].shape != (batch, c, s, s) or temporal[i].shape != reference[i].shape:
                raise ValueError(f"Expected two [{batch}, {c}, {s}, {s}] tensors at L{i + 1}")

        coverage = self._coverage(valid_mask, reference[0])
        patches = [embed(x) for embed, x in zip(self.patches, reference)]
        context = torch.cat(patches, dim=1)
        for block in self.blocks:
            context = block(context, coverage)
        context = self.reduce(context)
        outputs = tuple(
            x + mix(x, context, coverage) for x, mix in zip(temporal, self.mixers)
        )
        if spatial_gains is not None:
            outputs = self._apply_gains(temporal, outputs, spatial_gains)
        if return_patch_logits:
            return outputs, self.patch_head(context)
        return outputs

    def forward_padded(
        self,
        reference: Sequence[Tensor],
        temporal: Sequence[Tensor],
        frames: Tensor,
        classifier: nn.Module,
    ) -> tuple[Tensor, ...]:
        """Apply learned local support on a right- and bottom-padded grid.

        Supply unpadded grayscale frames [B, 5, h, w] and an external
        pointwise classifier with 4*C1 inputs and one logit per L1 location.
        The classifier's fitted coefficients are outside this module.
        """
        side = self.sizes[0]
        if frames.ndim != 4 or frames.shape[:2] != (reference[0].size(0), 5):
            raise ValueError("Expected five grayscale frames per sample")
        h, w = frames.shape[-2:]
        if min(h, w) < 1 or max(h, w) > side:
            raise ValueError("Invalid unpadded frame dimensions")
        if h == w == side:
            return self(reference, temporal)

        pad = (0, side - w, 0, side - h)
        raw = frames.to(device=reference[0].device, dtype=torch.float32)
        mask = F.pad(torch.ones_like(raw[:, :1]), pad)
        fused = self(reference, temporal, valid_mask=mask)
        ref = reference[0]
        contrast = ref - F.avg_pool2d(ref, 5, stride=1, padding=2, count_include_pad=False)
        delta = fused[0] - temporal[0]
        logits = classifier(torch.cat([ref, contrast, temporal[0], delta], dim=1))
        if logits.shape != mask.shape:
            raise ValueError("Expected one support logit per L1 position")
        local = F.max_pool2d(logits[:, :, :h, :w], 3, stride=1, padding=1).sigmoid()
        support = F.pad(local * _temporal_support(raw), pad)
        fraction = (h * w) / (side * side)
        gains = [torch.ones_like(mask)]
        for s in self.sizes[1:]:
            reliable = F.max_pool2d(support, side // s)
            gains.append((fraction + (1 - fraction) * reliable).square())
        return self._apply_gains(temporal, fused, gains)
