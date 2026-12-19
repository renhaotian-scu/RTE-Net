"""Temporal evidence readout on the valid reference-frame grid.

This module operates on one decoder output. The caller supplies the scalar
calibration inputs and, optionally, a precomputed moving-background penalty.
No trained weights, calibration procedure or scene estimator is bundled.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _mean(x: Tensor, width: int) -> Tensor:
    return F.avg_pool2d(x, width, stride=1, padding=width // 2, count_include_pad=False)


def _max(x: Tensor, width: int = 5) -> Tensor:
    return F.max_pool2d(x, width, stride=1, padding=width // 2)


def _sum3(x: Tensor) -> Tensor:
    return F.avg_pool2d(x, 3, stride=1, padding=1, divisor_override=1)


def _check_grid(frames: Tensor, logits: Tensor) -> None:
    if frames.ndim != 4 or frames.size(1) != 5 or frames.numel() == 0:
        raise ValueError("Expected five chronological grayscale frames [B,5,H,W]")
    if logits.shape != frames[:, -1:].shape or logits.device != frames.device:
        raise ValueError("Expected decoder logits [B,1,H,W] on the same device and valid grid")
    if logits.dtype != torch.float32:
        raise TypeError("Use FP32 decoder logits")


def _contrast(x: Tensor, width: int) -> Tensor:
    mu = _mean(x, width)
    variance = _mean(x.square(), width) - mu.square()
    return (x - mu) * (variance + 1).clamp_min(1).rsqrt()


def image_cues(frames: Tensor) -> Tensor:
    """Return 14 channels from raw grayscale intensities before encoder normalization."""
    if frames.ndim != 4 or frames.size(1) != 5:
        raise ValueError("Expected [B,5,H,W]")
    history, ref = frames[:, :4].float(), frames[:, 4:].float()
    previous = history.mean(1, keepdim=True)
    change = ref - previous
    high = ref - _mean(ref, 3)
    maps = [
        _contrast(ref, 13), _contrast(ref, 7), _contrast(ref, 3),
        _contrast(high, 7), torch.log1p(high.abs()),
        _contrast(change, 13), _contrast(change, 5), _contrast(previous, 9),
        _contrast(ref - history[:, -1:], 7),
        _contrast(history.std(1, keepdim=True, unbiased=False), 9),
        _contrast(history, 9),
    ]
    return torch.cat(maps, dim=1).clamp(-7, 7)


def directional_evidence(cues: Tensor) -> Tensor:
    """Append two low-pass maps and three pairs of agreement and discrepancy maps."""
    # Overlapping Haar cells preserve the grid, including single-pixel peaks.
    both = F.pad(cues[:, [0, 5]], (0, 1, 0, 1), mode="replicate")
    a, b = both[..., :-1, :-1], both[..., :-1, 1:]
    c, d = both[..., 1:, :-1], both[..., 1:, 1:]
    maps = [cues, (a + b + c + d) * 0.5]
    for detail in (a + b - c - d, a - b + c - d, a - b - c + d):
        ref, change = (0.5 * detail).chunk(2, dim=1)
        common = ref.sign() * torch.minimum(ref.abs(), change.abs())
        maps.append(common * (ref * change > 0))
        maps.append((ref - change) / (1 + ref.abs() + change.abs()))
    return torch.cat(maps, dim=1)


def dynamic_evidence(cues: Tensor) -> Tensor:
    """Append robust local statistics of the reference and its temporal residual."""
    pair = cues[:, [0, 5]]

    def ring_sum(x: Tensor) -> Tensor:
        # Count only valid samples in the 7 x 7 square outside the central 3 x 3.
        return 49 * F.avg_pool2d(x, 7, 1, 3) - 9 * F.avg_pool2d(x, 3, 1, 1)

    area = ring_sum(torch.ones_like(pair[:, :1])).clamp_min(1)
    background = ring_sum(pair) / area
    gap = pair - background
    confidence = (1 + gap.square()).reciprocal()
    moments = torch.cat((confidence, confidence * pair, confidence * pair.square()), 1)
    mass, first, second = F.avg_pool2d(moments, 3, 1, 1).chunk(3, 1)
    mean = first / mass.clamp_min(1e-5)
    scale = (1 + second / mass.clamp_min(1e-5) - mean.square()).clamp_min(1).sqrt()
    return torch.cat((cues, gap, mean - background, (pair - mean) / scale, scale - 1), 1)


class _Estimator(nn.Module):
    """Each evidence stream has its own projection, residual blocks and output head."""

    def __init__(self, inputs: int, outputs: int):
        super().__init__()
        self.entry = nn.Sequential(
            nn.Conv2d(inputs, 24, 1, bias=False), nn.BatchNorm2d(24), nn.SiLU()
        )
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(24, 24, 3, padding=d, dilation=d, groups=24, bias=False),
                nn.BatchNorm2d(24),
                nn.SiLU(),
                nn.Conv2d(24, 24, 1, bias=False),
                nn.BatchNorm2d(24),
            )
            for d in (1, 1, 2, 2)
        )
        self.head = nn.Sequential(nn.Conv2d(24, 16, 1), nn.SiLU(), nn.Conv2d(16, outputs, 1))

    def forward(self, x: Tensor) -> Tensor:
        x = self.entry(x)
        for block in self.blocks:
            x = F.silu(x + block(x))
        return self.head(x)


def _peak_weight(x: Tensor) -> Tensor:
    support = _sum3(F.softplus(x)) + x.sigmoid()
    return torch.exp(support - _max(support))


def rescue_peaks(peak: Tensor, extent: Tensor) -> Tensor:
    """Admit a positive local maximum only where the 5 x 5 extent is empty."""
    if peak.shape != extent.shape or peak.ndim != 4 or peak.size(1) != 1:
        raise ValueError("Expected two matching [B,1,H,W] score maps")
    allow = (peak > 0) & (peak == _max(peak)) & (_max(extent) <= 0)
    return torch.where(allow, peak, extent)


class TemporalEvidenceReadout(nn.Module):
    """Compute a foreground score from five grayscale frames and one decoder map.

    Use eval mode for inference. Inputs and scores share the unpadded H x W grid.
    The point and image estimators run once. Both mixtures reuse the same support
    layers. Only the decisions that affect the inference score are exposed here.
    """

    def __init__(self):
        super().__init__()
        self.directional = _Estimator(22, 2)
        self.dynamic = _Estimator(22, 2)
        self.point = _Estimator(16, 3)
        self.support = nn.Sequential(
            nn.Conv2d(16, 20, 1), nn.SiLU(),
            nn.Conv2d(20, 20, 3, padding=1, groups=20), nn.SiLU(),
            nn.Conv2d(20, 12, 1), nn.SiLU(),
            nn.Conv2d(12, 3, 1),
        )
        nn.init.zeros_(self.support[-1].weight)
        nn.init.zeros_(self.support[-1].bias)

    def _read(
        self, logits: Tensor, point: Tensor, mixture: Tensor, *,
        alpha: float, offset: float, support_margin: float, include_plain: bool,
    ) -> tuple[Tensor, Tensor | None]:
        """Estimate a protected score and optionally its unprotected counterpart."""
        decoder = logits * 0.1
        pixel, nearby = mixture.chunk(2, dim=1)
        values = torch.cat((decoder, point, pixel, nearby), dim=1)
        features = torch.cat(
            (values, _max(values), _mean(values, 3), values - _mean(values, 7)), dim=1
        )
        edge, confidence, _ = self.support(torch.tanh(features / 5)).chunk(3, dim=1)
        delta = point - decoder
        base = point + decoder - offset + pixel - delta + 3 * torch.tanh(delta / 3)
        contour = base + 4 * torch.tanh(edge)
        common = torch.minimum(point, nearby)
        local = torch.minimum(decoder, _max(torch.maximum(point, nearby), 3))
        decoder_weight, point_weight = _peak_weight(logits), _peak_weight(point)

        def protect(score: Tensor, anchor: Tensor) -> Tensor:
            from_decoder = torch.lerp(score, torch.maximum(score, anchor), decoder_weight)
            from_point = torch.lerp(score, torch.maximum(score, common), point_weight)
            return torch.maximum(from_decoder, from_point)

        vote = torch.minimum(_max(decoder), _max(point)) + confidence
        decrease = 3 * torch.tanh(F.relu(-vote) / 3) * torch.sigmoid(-confidence)

        def blend(initial: Tensor, adjusted: Tensor, weight: Tensor) -> Tensor:
            score = torch.lerp(initial, adjusted, alpha)
            score = torch.lerp(score, torch.maximum(score, initial), weight)
            if support_margin > 0:
                cap = torch.lerp(adjusted, torch.maximum(adjusted, initial), weight)
                cap = torch.maximum(adjusted, cap - F.relu(support_margin - F.relu(common)))
                unsupported = (logits < 0) & (_max(adjusted) <= 0)
                score = torch.where(unsupported, torch.minimum(score, cap), score)
            return score

        initial = protect(base, torch.lerp(decoder, local, alpha))
        adjusted = protect(contour, local) - decrease
        protected = blend(initial, adjusted, _peak_weight(initial))
        plain = blend(base, contour - decrease, torch.zeros_like(base)) if include_plain else None
        return protected, plain

    def forward(
        self, frames: Tensor, logits: Tensor, *, alpha: float, offset: float,
        support_margin: float, scene_penalty: Tensor | None = None,
    ) -> Tensor:
        """Return [B,1,H,W] scores. Supply calibration parameters externally.

        alpha controls the peak mixture and correction strength. offset shifts
        the initial estimate. support_margin caps unsupported responses when
        positive. scene_penalty is an optional penalty map in [0, 1].
        """
        _check_grid(frames, logits)
        if not (0 <= alpha <= 1 and math.isfinite(offset)
                and math.isfinite(support_margin) and support_margin >= 0):
            raise ValueError("Invalid readout calibration")
        if scene_penalty is None:
            scene_penalty = torch.zeros_like(logits)
        elif (scene_penalty.shape != logits.shape or scene_penalty.device != logits.device
              or scene_penalty.dtype != logits.dtype):
            raise ValueError("Expected a scene penalty with the same shape, device and dtype as logits")

        cues = image_cues(frames)
        normalized = (logits / 10).clamp(-12, 12)
        point_inputs = torch.cat((
            cues, torch.tanh(normalized / 3), torch.tanh((_max(normalized) - normalized) / 3)
        ), dim=1)
        delta, trust, _ = self.point(point_inputs).chunk(3, dim=1)
        point = normalized + (0.5 + trust.sigmoid()) * delta
        direction = self.directional(directional_evidence(cues))
        dynamic = self.dynamic(dynamic_evidence(cues))

        def read(fraction: float, include_plain: bool) -> tuple[Tensor, Tensor | None]:
            return self._read(
                logits, point, torch.lerp(direction, dynamic, fraction),
                alpha=alpha, offset=offset, support_margin=support_margin,
                include_plain=include_plain,
            )

        def penalize(x: Tensor) -> Tensor:
            return x - scene_penalty * (1 + F.relu(_max(x, 13)))

        peak, _ = read(alpha, False)
        extent, plain = read(0.5, True)
        assert plain is not None
        extent, plain = penalize(extent), penalize(plain)
        inside = extent > 0
        supported = inside & (plain > 0)
        agree = _max((supported & (logits > 0) & (point > 0)).float(), 3) > 0
        boundary = ~inside & (_sum3(inside.float()) >= 2) & (scene_penalty == 0)
        fringe = inside & ~supported & (extent < _max(extent))
        corrected = torch.where(fringe & ~agree, plain, extent)
        corrected = corrected + (boundary & agree) * (2 * alpha)
        return rescue_peaks(penalize(peak), corrected)

def _components(mask):
    import cv2
    import numpy as np

    return cv2.connectedComponentsWithStatsWithAlgorithm(
        np.ascontiguousarray(mask, dtype=np.uint8), 8, cv2.CV_32S, cv2.CCL_WU
    )


def _regions(mask):
    count, labels, bounds, centers = _components(mask)
    for index in range(1, count):
        x, y, w, h, _ = bounds[index]
        crop = (slice(y, y + h), slice(x, x + w))
        yield crop, labels[crop] == index, centers[index]


def _contract(original, proposed):
    """Accept each connected contraction with a centroid shift of at most 0.25 px."""
    import numpy as np

    result = original.copy()
    for crop, region, center in _regions(original):
        keep = region & proposed[crop]
        if np.array_equal(region, keep):
            continue
        count, _, _, centroids = _components(keep)
        if count != 2:
            continue
        origin = [crop[1].start, crop[0].start]
        if np.linalg.norm(centroids[1] + origin - center) <= 0.25:
            result[crop][region & ~keep] = False
    return result


def preserve_centers(direct, refined):
    """Restore only contracted components that lost all pixels nearest the old centroid.

    Inputs are two 2D NumPy boolean arrays. An empty or split component, or one
    that expanded outside the decoder footprint, cannot trigger restoration.
    """
    import numpy as np

    if (direct.ndim != 2 or direct.shape != refined.shape
            or direct.dtype != bool or refined.dtype != bool):
        raise ValueError("Expected aligned 2D boolean masks")
    result = refined.copy()
    for crop, region, _ in _regions(direct | refined):
        candidate = region & refined[crop]
        if not candidate.any() or np.array_equal(candidate, region):
            continue
        if not direct[crop][region].all() or _components(candidate)[0] != 2:
            continue
        rows, cols = np.nonzero(region)
        # Scale by area to compare squared distances exactly, including ties.
        area = rows.size
        distance = (rows * area - rows.sum()) ** 2 + (cols * area - cols.sum()) ** 2
        nearest = distance == distance.min()
        if not candidate[rows[nearest], cols[nearest]].any():
            result[crop][region] = True
    return result


@torch.no_grad()
def finalize_mask(
    frames: Tensor, logits: Tensor, score: Tensor, *, q: float, center_preservation: bool = True
) -> Tensor:
    """Return a boolean [B,1,H,W] tensor on the input device.

    q is the externally supplied contraction statistic in [0,1]. Connected
    components are evaluated on CPU with NumPy and OpenCV.
    """
    import numpy as np

    _check_grid(frames, logits)
    if not 0 <= q <= 1:
        raise ValueError("q must be in [0, 1]")
    if score.shape != logits.shape or score.device != logits.device:
        raise ValueError("Expected the readout score on the decoder grid")
    if not torch.isfinite(score).all() or not torch.isfinite(logits).all():
        raise ValueError("Nonfinite score or logits")
    mask = score > 0
    if q < 0.5:
        deficit = 1 - torch.exp(-(_max(score) - score).clamp_min(0))
        thin = score - ((1 - q) - q) * deficit * mask > 0
        contracted = [
            _contract(old, candidate)
            for old, candidate in zip(mask[:, 0].cpu().numpy(), thin[:, 0].cpu().numpy())
        ]
        mask = torch.from_numpy(np.stack(contracted)).to(score.device)[:, None]

    reference = frames[:, 4:].float()
    change = reference - frames[:, :4].float().mean(dim=1, keepdim=True)
    disagreement = (reference - _mean(reference, 7)) * change < 0
    mask = mask & ~((_sum3(mask.float()) == 1) & disagreement)

    if center_preservation:
        direct = (logits[:, 0] > 0).cpu().numpy()
        masks = [preserve_centers(a, b) for a, b in zip(direct, mask[:, 0].cpu().numpy())]
        mask = torch.from_numpy(np.stack(masks)).to(score.device)[:, None]
    return mask
