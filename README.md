# RTE-Net

**Reference-Guided Temporal Evidence Network for Multi-Frame Infrared Small-Target Detection**

A moving target changes the appearance of pixels that it has already left. RTE-Net uses those changes to detect motion while predicting the target's **current extent in the fifth frame**. One encoder processes the five frames and one decoder produces the logits for the reference frame.

> We will release all configuration files and trained model weights in this repository once the paper is formally accepted for publication.

## Architecture

| Module | Role in the network |
| --- | --- |
| [MCTR](rte_net/mctr.py) · Motion-Compensated Temporal Reference Modeling | Measures signed differences on the original L2 feature maps. The update goes to the compensated reference slot before aggregation. |
| [RCMF](rte_net/rcmf.py) · Reference-Conditioned Multi-Frame Fusion | Uses multiscale features of the fifth frame to compare channels on a common grid. Mixing preserves each feature map's native resolution. |
| [TER](rte_net/ter.py) · Temporal Evidence Readout | Protects compact peaks while estimating target extent from the decoder logits and local image evidence. An isolated peak can add a detection where the contour leaves its neighborhood empty. |

[RTENet](rte_net/network.py) connects these modules to a MISTNet-compatible backbone. The implementation exposes the decoder logits, continuous readout score and final mask separately.

## Run the checks

Use Python 3.10 or later in a clean environment. The tests run on CPU with synthetic tensors and require no data or checkpoints.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

### Example · check a temporal update

The example uses random weights to exercise a nonzero update. It checks both the four history slots and the folded inference path.

```python
import torch
from rte_net.mctr import MCTR

torch.manual_seed(7)
raw = torch.randn(1, 5, 16, 12, 12)
aligned = torch.randn(1, 80, 12, 12)
module = MCTR().eval()

with torch.no_grad():
    module.projection.weight.normal_()  # The projection starts at zero.
    updated = module(raw, aligned)
    folded = module.folded()(raw, aligned)

assert torch.equal(updated[:, :64], aligned[:, :64])
assert not torch.equal(updated[:, 64:], aligned[:, 64:])
torch.testing.assert_close(updated, folded, atol=1e-5, rtol=1e-5)
```

### Connect a backbone

Supply a backbone with the [MISTNet feature interfaces](https://github.com/ShuCvlab/MIST/blob/c95bb20805b823ddbf86a0e9864147f2a43f3a68/deepmist/models/multiframe/MISTNet/model_MISTNet.py). The wrapper calls its components directly, so the decoder runs once. See the [integration test](tests/test_network.py) for a small example with a shape-only fixture.

| Input | Shape | Meaning |
| --- | --- | --- |
| `video` | `[B, 3, 5, 384, 384]` | Normalized frames in chronological order |
| `frames` | `[B, 5, h, w]` | The same window in grayscale, on the valid image grid before normalization |
| L1–L4 | `[B, 5, C, H, W]` | Encoder features with 8, 16, 32 and 64 channels at resolutions 384, 192, 96 and 48 |

For a smaller valid grid, pad the normalized video on the right and bottom and supply the fitted spatial support classifier. The wrapper crops the decoder logits to the valid extent before readout. [Module notes](docs/modules.md) describe the inputs to the fusion and readout stages.

## Current release

This release includes the three modules, their single-backbone integration and numerical tests. The external backbone, fitted weights, training configurations, calibration procedure, scene-penalty estimator and compressed deployment artifacts are outside this release. Reproducing the benchmark scores requires those additional resources.

## Acknowledgments

The backbone interface follows [MISTNet](https://github.com/ShuCvlab/MIST). The signed temporal pair construction and kernel folding follow [Fang et al., AAAI 2026](https://doi.org/10.1609/aaai.v40i5.37385). The multiscale query design builds on [Liu et al., PQGNet](https://doi.org/10.1109/TGRS.2026.3654433).
