"""Unit tests for Phase 2: LumiDrive & baseline model shapes, configs, and parameter count."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from ml.models.lumidrive import LumiDriveConfig, LumiDriveNet, build_model_from_config

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def test_lumidrive_output_shapes_and_param_count() -> None:
    """Verify LumiDrive output shapes and ~2.57M parameter count."""
    with (CONFIG_DIR / "lumidrive.yaml").open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    model = build_model_from_config(cfg)
    model.eval()

    total_params = model.count_parameters()
    print(f"\n[LumiDrive] Total parameters: {total_params:,} ({total_params / 1e6:.3f}M)")
    assert abs(total_params - 2_570_000) <= 150_000, (
        f"Expected ~2.57M parameters, got {total_params:,} ({total_params / 1e6:.3f}M)"
    )

    x = torch.randn(2, 4, 3, 180, 320)
    with torch.no_grad():
        out = model(x)

    assert out["lane_logits"].shape == (2, 2, 180, 320)
    assert out["drivable_logits"].shape == (2, 2, 180, 320)
    assert "attention_map" in out
    assert out["attention_map"].shape[0] == 2
    assert out["attention_map"].shape[1] == 1


def test_baseline_and_ablation_configs() -> None:
    """Verify all YAML configs instantiate cleanly and produce expected output shapes."""
    for yaml_path in sorted(CONFIG_DIR.glob("*.yaml")):
        with yaml_path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        cfg = LumiDriveConfig.from_dict(raw)
        model = LumiDriveNet(cfg)
        x = torch.randn(1, cfg.window_size, 3, 180, 320)
        out = model(x)
        assert out["lane_logits"].shape == (1, 2, 180, 320)
        assert out["drivable_logits"].shape == (1, 2, 180, 320)

    with (CONFIG_DIR / "baseline.yaml").open("r", encoding="utf-8") as fh:
        base_cfg = LumiDriveConfig.from_dict(yaml.safe_load(fh))
    base_model = LumiDriveNet(base_cfg)
    assert base_model.convgru is None
    assert base_model.attention_gate is None
    assert base_cfg.window_size == 1
    assert base_cfg.use_temporal_loss is False

