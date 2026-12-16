# LumiDrive Architecture & Implementation Reference

## Overview

LumiDrive is a temporal multi-task road perception network (~2.59M parameters; 2,585,813 exact) designed to predict both **lane markings** and the **ego-lane drivable region** under adverse weather conditions (rain, fog, night glare, and sudden weather transitions).

```mermaid
flowchart LR
    I["Input [B, T=4, 3, 180, 320]"] --> B["Shared CSP Backbone (32/64/128/256)"]
    B -->|"1/8, 1/16, 1/32"| FPN["Top-Down FPN (128 ch @ 1/8)"]
    FPN -->|"T maps x_1..x_T"| GRU["ConvGRU (128 ch -> h_T)"]
    FPN -->|"x_T"| GATE["Spatial Attention Gate A*x_T + (1-A)*h_T"]
    GRU -->|"h_T"| GATE
    GATE --> DEC["Refinement + 2x Up + Stem 1/4 Skip + 64-ch Conv + 4x Up"]
    B -->|"1/4 stem (last frame)"| DEC
    DEC --> LANE["Lane Head [B, 2, 180, 320]"]
    DEC --> DRIV["Drivable Head [B, 2, 180, 320]"]
```

## Module Breakdown

1. **Shared CSP Backbone (`ml/models/blocks.py::CSPBackbone`)**:
   - Processes each frame independently with shared weights.
   - Stages: `1/4` (32 ch), `1/8` (64 ch), `1/16` (128 ch), `1/32` (256 ch), with CSP bottleneck depths `(1, 2, 3, 2)`.
2. **Top-Down FPN (`ml/models/blocks.py::TopDownFPN`)**:
   - Projects `1/8`, `1/16`, `1/32` maps to 128 channels and merges top-down into a single `128`-channel map at `1/8` resolution (`23x40` for `180x320` input).
3. **Temporal Memory (`ml/models/blocks.py::ConvGRUCell`)**:
   - Iterates across `T=4` FPN maps `x_1..x_4`, producing hidden state `h_T` (`[B, 128, 23, 40]`).
4. **Spatial Attention Gate (`ml/models/blocks.py::SpatialAttentionGate`)**:
   - Computes `A = sigmoid(conv([x_T, h_T]))` (`[B, 1, 23, 40]`) and fuses `F_fused = A * x_T + (1 - A) * h_T`.
5. **Decoder & Multi-Task Heads (`ml/models/lumidrive.py::LumiDriveNet`)**:
   - Refines `F_fused` at `1/8`, bilinearly upsamples to `1/4`, adds `1x1`-projected `1/4` stem features of the last frame, applies 64-channel convolutions, bilinearly upsamples 4x to `320x180`, and runs two 2-class heads (`lane_logits`, `drivable_logits`).

## Losses (`ml/losses/losses.py`)

$$
L_{\text{total}} = 1.5\,L_{\text{lane}} + 1.0\,L_{\text{driv}} + 0.6\,L_{\text{CTC}} + 0.4\,L_{\text{temp}}
$$

- **$L_{\text{lane}}$**: Focal loss ($\gamma=2$, weights $0.25$ background / $0.75$ lane) + soft Dice loss.
- **$L_{\text{driv}}$**: Cross-entropy + soft Dice loss.
- **$L_{\text{CTC}}$**: Mean of $P_{\text{lane}} \cdot (1 - \hat{D})$, where $\hat{D} = \text{MaxPool}_{11\times 11}(P_{\text{driv}})$.
- **$L_{\text{temp}}$**: L1 distance between current-window lane probabilities (frames 17–20) and **detached** previous-window lane probabilities (frames 16–19).

