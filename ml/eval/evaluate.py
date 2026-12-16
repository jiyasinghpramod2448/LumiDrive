"""Evaluation script: test metrics per weather, flicker index over 7-frame clips, latency & memory."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ml.data.tusimple_dataset import (
    TuSimpleTemporalDataset,
    load_tusimple_annotations,
    split_clips,
)
from ml.data.weather import WEATHER_TYPES
from ml.eval.metrics import (
    SegmentationAccumulator,
    compute_flicker_index,
    measure_latency_and_memory,
)
from ml.models.lumidrive import LumiDriveConfig, LumiDriveNet

logger = logging.getLogger(__name__)


@torch.inference_mode()
def evaluate_checkpoint(
    checkpoint_path: str | Path,
    data_dir: str | Path,
    split_seed: int = 42,
    batch_size: int = 8,
    max_flicker_clips: int = 200,
    device_name: str = "auto",
    use_amp: bool = True,
    benchmark_latency: bool = True,
) -> dict[str, Any]:
    """Evaluate a saved checkpoint on the test split under all 5 weather conditions."""
    device = torch.device(
        "cuda" if (device_name in ("auto", "cuda") and torch.cuda.is_available()) else "cpu"
    )
    is_cuda = device.type == "cuda"

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = ckpt["config"]
    model_cfg = LumiDriveConfig.from_dict(config)
    model = LumiDriveNet(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    records = load_tusimple_annotations(data_dir)
    splits = split_clips(records, seed=split_seed)
    test_records = splits["test"]

    # 1. Accuracy evaluation: every test clip under all 5 weathers
    test_ds = TuSimpleTemporalDataset(
        records=test_records,
        data_root=data_dir,
        split="test",
        window_size=model_cfg.window_size,
        include_prev_window=False,
        seed=split_seed,
    )
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    acc = SegmentationAccumulator(WEATHER_TYPES)
    for batch in test_loader:
        frames = batch["frames"].to(device)
        lane_target = batch["lane_mask"].to(device)
        driv_target = batch["drivable_mask"].to(device)
        weathers = batch["weather"]

        with torch.amp.autocast(device_type=device.type, enabled=(use_amp and is_cuda)):
            out = model(frames)

        for i, w in enumerate(weathers):
            acc.update(
                weather=w,
                lane_logits=out["lane_logits"][i : i + 1],
                drivable_logits=out["drivable_logits"][i : i + 1],
                lane_target=lane_target[i : i + 1],
                drivable_target=driv_target[i : i + 1],
            )

    # 2. Flicker evaluation: 7 consecutive frames -> K=4 overlapping windows over up to 200 test clips
    flicker_records = test_records[: min(max_flicker_clips, len(test_records))]
    flicker_ds = TuSimpleTemporalDataset(
        records=flicker_records,
        data_root=data_dir,
        split="test",
        window_size=model_cfg.window_size,
        return_flicker_clip=True,
        seed=split_seed,
    )
    flicker_loader = DataLoader(flicker_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    t_win = model_cfg.window_size
    for batch in flicker_loader:
        seq7 = batch["flicker_frames"].to(device)  # [B, 7, 3, H, W]
        weathers = batch["weather"]

        # 4 overlapping windows ending at frame indices 3, 4, 5, 6 (i.e. TuSimple frames 17, 18, 19, 20)
        window_probs: list[torch.Tensor] = []
        for end_idx in range(3, 7):
            start_idx = end_idx + 1 - t_win
            win = seq7[:, start_idx : end_idx + 1]
            with torch.amp.autocast(device_type=device.type, enabled=(use_amp and is_cuda)):
                out = model(win)
            probs = F.softmax(out["lane_logits"].float(), dim=1)[:, 1]
            window_probs.append(probs)

        prob_seq = torch.stack(window_probs, dim=1)  # [B, K=4, H, W]
        flicker_vals = compute_flicker_index(prob_seq)
        for i, w in enumerate(weathers):
            acc.update_flicker(w, float(flicker_vals[i].item()))

    summary = acc.summarize()
    perf = (
        measure_latency_and_memory(
            model=model,
            window_size=model_cfg.window_size,
            device=device,
            use_amp=use_amp,
            warmup=10,
            runs=50,
        )
        if benchmark_latency
        else {"latency_ms_mean": None, "latency_ms_std": None, "peak_memory_mb": None}
    )

    return {
        "name": config.get("name", "lumidrive"),
        "param_count": model.count_parameters(),
        "window_size": model_cfg.window_size,
        "num_test_clips": len(test_records),
        "num_flicker_clips": len(flicker_records),
        "overall": summary["overall"],
        "per_weather": summary["per_weather"],
        "performance": perf,
    }

