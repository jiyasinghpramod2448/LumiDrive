"""Modular building blocks for LumiDrive: CSP backbone blocks, FPN, ConvGRU, and Attention Gate."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNSiLU(nn.Module):
    """Standard Convolution + BatchNorm2d + SiLU activation block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int | None = None,
        groups: int = 1,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    """CSP bottleneck: 1x1 compression followed by 3x3 spatial convolution with optional residual."""

    def __init__(self, channels: int, shortcut: bool = True, expansion: float = 1.0) -> None:
        super().__init__()
        hidden = int(channels * expansion)
        self.cv1 = ConvBNSiLU(channels, hidden, kernel_size=1, padding=0)
        self.cv2 = ConvBNSiLU(hidden, channels, kernel_size=3, padding=1)
        self.add = shortcut

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.cv2(self.cv1(x))
        return x + out if self.add else out


class CSPBlock(nn.Module):
    """Cross-Stage Partial (CSP) block splitting channels across bottleneck path and skip path."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_bottlenecks: int = 1,
        shortcut: bool = True,
        expansion: float = 0.5,
    ) -> None:
        super().__init__()
        hidden = int(out_channels * expansion)
        self.cv1 = ConvBNSiLU(in_channels, hidden, kernel_size=1, padding=0)
        self.cv2 = ConvBNSiLU(in_channels, hidden, kernel_size=1, padding=0)
        self.bottlenecks = nn.Sequential(
            *(Bottleneck(hidden, shortcut=shortcut, expansion=1.0) for _ in range(num_bottlenecks))
        )
        self.cv3 = ConvBNSiLU(2 * hidden, out_channels, kernel_size=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y1 = self.bottlenecks(self.cv1(x))
        y2 = self.cv2(x)
        return self.cv3(torch.cat([y1, y2], dim=1))


class CSPBackbone(nn.Module):
    """Shared CSP-style backbone producing multi-scale maps at 1/4, 1/8, 1/16, 1/32.

    Channel widths per stage: 32 -> 64 -> 128 -> 256.
    """

    def __init__(self, stage_depths: tuple[int, int, int, int] = (1, 2, 3, 2)) -> None:
        super().__init__()
        d1, d2, d3, d4 = stage_depths
        # Stem to 1/4 resolution, 32 channels
        self.stem = nn.Sequential(
            ConvBNSiLU(3, 16, kernel_size=3, stride=2),
            ConvBNSiLU(16, 32, kernel_size=3, stride=2),
        )
        self.stage1 = CSPBlock(32, 32, num_bottlenecks=d1)
        # 1/8 resolution, 64 channels
        self.down2 = ConvBNSiLU(32, 64, kernel_size=3, stride=2)
        self.stage2 = CSPBlock(64, 64, num_bottlenecks=d2)
        # 1/16 resolution, 128 channels
        self.down3 = ConvBNSiLU(64, 128, kernel_size=3, stride=2)
        self.stage3 = CSPBlock(128, 128, num_bottlenecks=d3)
        # 1/32 resolution, 256 channels
        self.down4 = ConvBNSiLU(128, 256, kernel_size=3, stride=2)
        self.stage4 = CSPBlock(256, 256, num_bottlenecks=d4)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c1 = self.stage1(self.stem(x))
        c2 = self.stage2(self.down2(c1))
        c3 = self.stage3(self.down3(c2))
        c4 = self.stage4(self.down4(c3))
        return c1, c2, c3, c4


class TopDownFPN(nn.Module):
    """Merges 1/8 (64ch), 1/16 (128ch), 1/32 (256ch) top-down into one 128-ch map at 1/8."""

    def __init__(self, fpn_channels: int = 128) -> None:
        super().__init__()
        self.lat5 = ConvBNSiLU(256, fpn_channels, kernel_size=1, padding=0)
        self.lat4 = ConvBNSiLU(128, fpn_channels, kernel_size=1, padding=0)
        self.lat3 = ConvBNSiLU(64, fpn_channels, kernel_size=1, padding=0)

        self.smooth4 = ConvBNSiLU(fpn_channels, fpn_channels, kernel_size=3)
        self.smooth3 = ConvBNSiLU(fpn_channels, fpn_channels, kernel_size=3)

    def forward(self, c2: torch.Tensor, c3: torch.Tensor, c4: torch.Tensor) -> torch.Tensor:
        p5 = self.lat5(c4)
        p4 = self.lat4(c3) + F.interpolate(p5, size=c3.shape[-2:], mode="bilinear", align_corners=False)
        p4 = self.smooth4(p4)
        p3 = self.lat3(c2) + F.interpolate(p4, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        p3 = self.smooth3(p3)
        return p3


class ConvGRUCell(nn.Module):
    """2D Convolutional GRU cell operating on spatial feature maps."""

    def __init__(self, input_channels: int = 128, hidden_channels: int = 128, kernel_size: int = 3) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.hidden_channels = hidden_channels
        self.conv_gates = nn.Conv2d(
            input_channels + hidden_channels,
            2 * hidden_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=True,
        )
        self.conv_candidate = nn.Conv2d(
            input_channels + hidden_channels,
            hidden_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=True,
        )

    def forward(self, x: torch.Tensor, h_prev: torch.Tensor | None = None) -> torch.Tensor:
        if h_prev is None:
            h_prev = torch.zeros(
                x.shape[0],
                self.hidden_channels,
                x.shape[2],
                x.shape[3],
                device=x.device,
                dtype=x.dtype,
            )
        combined = torch.cat([x, h_prev], dim=1)
        gates = torch.sigmoid(self.conv_gates(combined))
        z, r = torch.chunk(gates, 2, dim=1)
        combined_reset = torch.cat([x, r * h_prev], dim=1)
        h_tilde = torch.tanh(self.conv_candidate(combined_reset))
        return (1.0 - z) * h_prev + z * h_tilde


class SpatialAttentionGate(nn.Module):
    """Spatial attention gate: F_fused = A * x_T + (1 - A) * h_T, A = sigmoid(conv([x_T, h_T]))."""

    def __init__(self, channels: int = 128) -> None:
        super().__init__()
        self.gate_conv = nn.Conv2d(2 * channels, 1, kernel_size=3, padding=1, bias=True)

    def forward(self, x_last: torch.Tensor, h_last: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        attn = torch.sigmoid(self.gate_conv(torch.cat([x_last, h_last], dim=1)))
        fused = attn * x_last + (1.0 - attn) * h_last
        return fused, attn

