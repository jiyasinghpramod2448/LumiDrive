"""LumiDrive temporal multi-task network and single-frame baseline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.models.blocks import (
    ConvBNSiLU,
    ConvGRUCell,
    CSPBackbone,
    SpatialAttentionGate,
    TopDownFPN,
)


@dataclass
class LumiDriveConfig:
    """Configuration controlling temporal window, modules, and loss flags."""

    window_size: int = 4
    use_convgru: bool = True
    use_attention_gate: bool = True
    use_consistency_loss: bool = True
    use_temporal_loss: bool = True
    fpn_channels: int = 128
    decoder_channels: int = 64
    stage_depths: tuple[int, int, int, int] = (1, 2, 3, 2)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LumiDriveConfig":
        model_cfg = data.get("model", data)
        depths = model_cfg.get("stage_depths", (1, 2, 3, 2))
        return cls(
            window_size=int(model_cfg.get("window_size", 4)),
            use_convgru=bool(model_cfg.get("use_convgru", True)),
            use_attention_gate=bool(model_cfg.get("use_attention_gate", True)),
            use_consistency_loss=bool(model_cfg.get("use_consistency_loss", True)),
            use_temporal_loss=bool(model_cfg.get("use_temporal_loss", True)),
            fpn_channels=int(model_cfg.get("fpn_channels", 128)),
            decoder_channels=int(model_cfg.get("decoder_channels", 64)),
            stage_depths=tuple(int(x) for x in depths),  # type: ignore[arg-type]
        )


class LumiDriveNet(nn.Module):
    """Multi-task lane & drivable-area segmentation network (~2.57M params).

    Accepts [B, T, 3, H, W] (or [B, 3, H, W] for T=1 convenience) and predicts:
      - lane_logits: [B, 2, H, W] (0: background, 1: lane)
      - drivable_logits: [B, 2, H, W] (0: non-drivable, 1: drivable)
    """

    def __init__(self, config: LumiDriveConfig | None = None) -> None:
        super().__init__()
        self.config = config or LumiDriveConfig()
        fpn_ch = self.config.fpn_channels
        dec_ch = self.config.decoder_channels

        self.backbone = CSPBackbone(stage_depths=self.config.stage_depths)
        self.fpn = TopDownFPN(fpn_channels=fpn_ch)

        self.convgru = (
            ConvGRUCell(input_channels=fpn_ch, hidden_channels=fpn_ch, kernel_size=3)
            if self.config.use_convgru
            else None
        )
        self.attention_gate = (
            SpatialAttentionGate(channels=fpn_ch)
            if (self.config.use_convgru and self.config.use_attention_gate)
            else None
        )

        # Decoder: refinement conv at 1/8, upsample to 1/4, add projected 1/4 stem features, 64-ch conv
        self.refine_1_8 = ConvBNSiLU(fpn_ch, fpn_ch, kernel_size=3)
        self.stem_proj = ConvBNSiLU(32, fpn_ch, kernel_size=1, padding=0)
        self.decode_conv = nn.Sequential(
            ConvBNSiLU(fpn_ch, dec_ch, kernel_size=3),
            ConvBNSiLU(dec_ch, dec_ch, kernel_size=3),
        )

        # Two 2-class segmentation heads
        self.lane_head = nn.Sequential(
            ConvBNSiLU(dec_ch, dec_ch // 2, kernel_size=3),
            nn.Conv2d(dec_ch // 2, 2, kernel_size=1),
        )
        self.drivable_head = nn.Sequential(
            ConvBNSiLU(dec_ch, dec_ch // 2, kernel_size=3),
            nn.Conv2d(dec_ch // 2, 2, kernel_size=1),
        )

    def count_parameters(self, trainable_only: bool = False) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.ndim == 4:
            x = x.unsqueeze(1)
        if x.ndim != 5:
            raise ValueError(f"Expected 5D tensor [B, T, 3, H, W], got shape {tuple(x.shape)}.")

        bsz, t_len, channels, height, width = x.shape
        flat = x.reshape(bsz * t_len, channels, height, width)

        c1, c2, c3, c4 = self.backbone(flat)
        fpn_flat = self.fpn(c2, c3, c4)

        fpn_seq = fpn_flat.reshape(bsz, t_len, -1, fpn_flat.shape[-2], fpn_flat.shape[-1])
        c1_seq = c1.reshape(bsz, t_len, -1, c1.shape[-2], c1.shape[-1])

        x_last = fpn_seq[:, -1]
        c1_last = c1_seq[:, -1]

        attn_map: torch.Tensor | None = None
        if self.convgru is not None:
            h_t: torch.Tensor | None = None
            for t in range(t_len):
                h_t = self.convgru(fpn_seq[:, t], h_t)
            assert h_t is not None
            if self.attention_gate is not None:
                fused, attn_map = self.attention_gate(x_last, h_t)
            else:
                fused = h_t
        else:
            # Temporal ablation without ConvGRU: average multi-frame FPN maps (or x_last for T=1)
            fused = fpn_seq.mean(dim=1) if t_len > 1 else x_last

        dec = self.refine_1_8(fused)
        dec_up = F.interpolate(dec, size=c1_last.shape[-2:], mode="bilinear", align_corners=False)
        dec_1_4 = dec_up + self.stem_proj(c1_last)
        dec_feat = self.decode_conv(dec_1_4)

        feat_full = F.interpolate(dec_feat, size=(height, width), mode="bilinear", align_corners=False)
        lane_logits = self.lane_head(feat_full)
        drivable_logits = self.drivable_head(feat_full)

        out: dict[str, torch.Tensor] = {
            "lane_logits": lane_logits,
            "drivable_logits": drivable_logits,
        }
        if attn_map is not None:
            out["attention_map"] = attn_map
        return out


def build_model_from_config(cfg: dict[str, Any] | LumiDriveConfig) -> LumiDriveNet:
    """Instantiate LumiDriveNet from a dict or LumiDriveConfig."""
    if isinstance(cfg, LumiDriveConfig):
        return LumiDriveNet(cfg)
    return LumiDriveNet(LumiDriveConfig.from_dict(cfg))

