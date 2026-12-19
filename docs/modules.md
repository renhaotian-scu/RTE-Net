# Working with RTE-Net modules

## Motion-compensated temporal reference modeling (MCTR)

Supply an L2 encoder tensor of shape `[B,5,16,H,W]` and its motion-compensated
counterpart with the slots concatenated in chronological order, `[B,80,H,W]`.
The fifth frame is the reference. In the default input geometry, H and W are 192.

The adjacent, two-step and reference-anchored banks contain four, three and
four ordered pairs. A repeated pair has independent weights in each bank.
Each bank normalizes its output separately. A shared rectifier and a pointwise
projection follow their sum. The projection starts at zero, so a new module
leaves all five slots unchanged until the projection is updated.

For inference, `mctr.eval().folded()` returns a separate module with the three
filters and their normalization parameters folded into a single convolution.
The five kernel taps sum to zero before the affine bias. The
[numerical test](../tests/test_mctr.py) checks the signed pair construction,
reference-only update and equivalence after folding.

## Reference-conditioned multi-frame fusion

RCMF uses the last frame to describe the spatial structure of a scene. Each
scale of the temporal aggregate contributes values on its own coordinate grid.
The multiscale query and channel guidance draw on
[PQGNet by Liu et al.](https://doi.org/10.1109/TGRS.2026.3654433).
This PyTorch implementation exposes the uncompressed RTE-Net feature paths.

```python
import torch
from rte_net.rcmf import RCMF

fusion = RCMF().eval()
reference = [
    torch.randn(1, c, h, h) for c, h in zip(fusion.channels, fusion.sizes)
]
temporal = [torch.randn_like(x) for x in reference]

with torch.no_grad():
    outputs = fusion(reference, temporal)
print([tuple(x.shape) for x in outputs])
```

Each pyramid has four levels, from L1 to L4. Supply the last frame's encoder
features before compensation as `reference` and the aggregated temporal
features as `temporal`. The output preserves every level's shape. To supervise
the reference representation during training, set `return_patch_logits=True`
and unpack the result as `outputs, patch_logits`.

### Two types of attention

* Two spatial blocks compare patches across the common grid. A valid-area
  mask of shape `[B, 1, H1, W1]` supplies the fraction of valid image area
  per patch. Full coverage gives ordinary instance normalization of the
  spatial attention scores. A patch with zero coverage receives zero weight
  as a key.
* A channel mixer at each level compares temporal descriptors against the
  reference descriptors. A row indexes a temporal channel. Its weights sum
  to one over reference channels and mix the corresponding temporal values.
  Only the descriptors use the pooled grid. Values retain the original
  spatial resolution.

### Padding and local support

For images padded on the right and bottom, call
`fusion.forward_padded(reference, temporal, frames, classifier)`. The
`frames` tensor contains five chronological, unpadded grayscale images per
sample with shape `[B, 5, h, w]`. The classifier is a separately fitted
one-output pointwise convolution over four L1 descriptors. Its coefficients
are external to this module.

For controlled experiments, `forward` also accepts `valid_mask` and
`spatial_gains` separately. Supply four gain tensors of shape
`[B, 1, Hs, Ws]` in the range [0, 1]. L1 always has unit gain. Coarser
gains scale only the residual update. Supplying the mask alone applies
coverage weighting with unit gains throughout.

The example uses random inputs and weights to check feature shapes. Compact
embedding approximations, trained weights and calibration files are outside
the scope of this implementation.

## Temporal evidence readout (TER)

TER consumes five raw grayscale frames and one map of decoder logits. Crop the logits to the valid image area before calling the readout. Do not pass the encoder-normalized images as the grayscale input.

The two image estimators measure directional agreement and departures from the local background. The point estimator uses the decoder response and its deficit relative to nearby peaks. Each estimator runs once. The peak and contour estimates then apply the same support layers to two mixtures of those image scores.

| Component | Input channels | Output channels | Parameters |
| --- | ---: | ---: | ---: |
| Directional agreement | 22 | 2 | 4,562 |
| Dynamic background | 22 | 2 | 4,562 |
| Point estimate | 16 | 3 | 4,435 |
| Shared support | 16 | 3 | 831 |
| Total | | | 14,390 |

Peak protection acts during score estimation. Peak rescue admits a positive local maximum only if the contour has no positive score in its 5 × 5 neighborhood. The binary mask then undergoes a connectivity and centroid check, an isolated-pixel sign test and optional center preservation. The final check restores a one-to-one contracted decoder component if no surviving pixel is among the pixels nearest its original centroid.

### Synthetic example

This example exercises the interface using randomly initialized weights and illustrative arguments. Its mask has no benchmark meaning.

```python
import torch
from rte_net.ter import TemporalEvidenceReadout, finalize_mask

frames = torch.randint(0, 256, (1, 5, 48, 64), dtype=torch.uint8)
logits = torch.randn(1, 1, 48, 64)
readout = TemporalEvidenceReadout().eval()
with torch.inference_mode():
    score = readout(frames, logits, alpha=0.5, offset=0.0, support_margin=0.0)
    mask = finalize_mask(frames, logits, score, q=0.5)
assert mask.shape == logits.shape and mask.dtype == torch.bool
```

The caller supplies the mixture weight `alpha`, score `offset`, unsupported-response `support_margin` and contraction statistic `q`. An optional FP32 tensor `scene_penalty` of shape `[B,1,H,W]` supplies values in [0, 1] on the same device as the logits. Omitting it disables the moving-background penalty. The scene estimator, calibration data, trained weights and fitting routines are outside this release.

The module returns FP32 scores on the valid image grid. `finalize_mask` tests for strictly positive scores and processes eight-connected components with OpenCV on CPU. It returns a Boolean tensor on the caller's device. Set `center_preservation=False` to inspect the mask before the final component check.
