"""Single-backbone RTE-Net assembly for a MISTNet-compatible feature pyramid."""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor, nn

from .mctr import MCTR
from .rcmf import RCMF
from .ter import TemporalEvidenceReadout, finalize_mask


class Prediction(NamedTuple):
    logits: Tensor
    score: Tensor
    mask: Tensor


class RTENet(nn.Module):
    """Build the five-frame path from an external backbone and RTE-Net blocks.

    The backbone supplies encoder, IMC, MFA and decoder. The first three
    operate on all four levels. Level order is fine to coarse. Only the
    finest decoder logit is passed to the readout. A learned padding
    classifier is required when the input is padded.
    """

    def __init__(
        self,
        backbone: nn.Module,
        *,
        mctr: MCTR | None = None,
        rcmf: RCMF | None = None,
        readout: TemporalEvidenceReadout | None = None,
        classifier: nn.Module | None = None,
    ):
        super().__init__()
        self.backbone = backbone
        self.mctr = mctr if mctr is not None else MCTR()
        self.rcmf = rcmf if rcmf is not None else RCMF()
        self.readout = readout if readout is not None else TemporalEvidenceReadout()
        self.classifier = classifier

    def decoder_logits(self, video: Tensor, frames: Tensor) -> Tensor:
        """Encode [B,C,5,H,W] once, then crop logits to the valid grayscale grid."""
        if video.ndim != 5 or video.size(2) != 5:
            raise ValueError("Expected a normalized [B,C,5,H,W] window.")
        b, c, _, h, w = video.shape
        if frames.ndim != 4 or frames.shape[:2] != (b, 5):
            raise ValueError("Expected grayscale frames [B,5,h,w] on the valid grid.")
        height, width = frames.shape[-2:]
        if height > h or width > w or min(height, width) < 1:
            raise ValueError("The valid extent must lie inside the input grid.")
        if frames.device != video.device:
            raise ValueError("The two views of a window must use the same device.")
        padded = (h, w) != (height, width)
        if padded and self.classifier is None:
            raise ValueError("Supply the local support classifier for padded inference.")

        net = self.backbone
        flat = video.transpose(1, 2).reshape(b * 5, c, h, w)
        raw = [x.unflatten(0, (b, 5)) for x in net.encoder(flat)]
        if len(raw) != 4:
            raise ValueError("The encoder must return L1 through L4.")
        reference = tuple(x[:, -1] for x in raw)
        slots = list(net.IMC(raw))
        slots[1] = self.mctr(raw[1], slots[1])
        temporal = net.MFA(slots)
        if padded:
            features = self.rcmf.forward_padded(reference, temporal, frames, self.classifier)
        else:
            features = self.rcmf(reference, temporal)
        decoded = net.decoder(features)
        logits = decoded[0] if isinstance(decoded, (tuple, list)) else decoded
        if logits.shape != (b, 1, h, w):
            raise ValueError("Expected one full-resolution decoder logit per pixel.")
        return logits[..., :height, :width]

    def forward(
        self,
        video: Tensor,
        frames: Tensor,
        *,
        alpha: float,
        offset: float,
        support_margin: float,
        scene_penalty: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return decoder logits and continuous readout scores on the valid grid."""
        logits = self.decoder_logits(video, frames)
        score = self.readout(frames, logits, alpha=alpha, offset=offset,
                             support_margin=support_margin, scene_penalty=scene_penalty)
        return logits, score

    @torch.inference_mode()
    def predict(
        self, video: Tensor, frames: Tensor, *, q: float, alpha: float,
        offset: float, support_margin: float, scene_penalty: Tensor | None = None,
    ) -> Prediction:
        """Use externally supplied calibration and return all three outputs."""
        if self.training:
            raise RuntimeError("Call eval() before predict().")
        logits, score = self(video, frames, alpha=alpha, offset=offset,
                             support_margin=support_margin, scene_penalty=scene_penalty)
        mask = finalize_mask(frames, logits, score, q=q)
        return Prediction(logits, score, mask)
