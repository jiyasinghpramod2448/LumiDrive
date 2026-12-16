"""Training pipeline for LumiDrive and baseline/ablation configurations."""

from __future__ import annotations

import argparse
import json
import logging
import random
import threading
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from ml.data.tusimple_dataset import (
    TuSimpleTemporalDataset,
    load_tusimple_annotations,
    split_clips,
)
from ml.data.weather import WEATHER_TYPES
from ml.eval.metrics import SegmentationAccumulator
from ml.losses.losses import LumiDriveLoss
from ml.models.lumidrive import LumiDriveConfig, LumiDriveNet

logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML experiment configuration file."""
    with Path(config_path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _select_device(requested: str = "auto") -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def validate_epoch(
    model: LumiDriveNet,
    val_loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> dict[str, Any]:
    """Run validation across rotating 5 weather conditions."""
    model.eval()
    acc = SegmentationAccumulator(WEATHER_TYPES)
    is_cuda = device.type == "cuda"

    for batch in val_loader:
        frames = batch["frames"].to(device, non_blocking=True)
        lane_target = batch["lane_mask"].to(device, non_blocking=True)
        driv_target = batch["drivable_mask"].to(device, non_blocking=True)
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

    summary = acc.summarize()
    overall = summary["overall"]
    val_score = 0.5 * (overall["lane_iou"] + overall["drivable_miou"])
    return {
        "val_lane_iou": overall["lane_iou"],
        "val_lane_f1": overall["lane_f1"],
        "val_drivable_miou": overall["drivable_miou"],
        "val_score": round(val_score, 4),
        "per_weather": summary["per_weather"],
    }


def train_run(
    config: dict[str, Any],
    data_dir: str | Path,
    output_dir: str | Path,
    seed: int = 0,
    split_seed: int = 42,
    epochs_override: int | None = None,
    batch_size_override: int | None = None,
    device_name: str = "auto",
    num_workers: int = 0,
    on_epoch_end: Callable[[dict[str, Any]], None] | None = None,
    stop_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Train a single seed run and save the best checkpoint + training history."""
    set_seed(seed)
    device = _select_device(device_name)
    is_cuda = device.type == "cuda"

    model_cfg = LumiDriveConfig.from_dict(config)
    train_cfg = config.get("training", {})
    loss_cfg = config.get("loss", {})

    epochs = int(epochs_override if epochs_override is not None else train_cfg.get("epochs", 10))
    batch_size = int(batch_size_override if batch_size_override is not None else train_cfg.get("batch_size", 8))
    lr = float(train_cfg.get("lr", 1e-3))
    min_lr = float(train_cfg.get("min_lr", 1e-6))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    use_amp = bool(train_cfg.get("amp", True)) and is_cuda

    records = load_tusimple_annotations(data_dir)
    splits = split_clips(records, seed=split_seed)

    train_ds = TuSimpleTemporalDataset(
        records=splits["train"],
        data_root=data_dir,
        split="train",
        window_size=model_cfg.window_size,
        include_prev_window=model_cfg.use_temporal_loss,
        seed=seed,
    )
    val_ds = TuSimpleTemporalDataset(
        records=splits["val"],
        data_root=data_dir,
        split="val",
        window_size=model_cfg.window_size,
        include_prev_window=False,
        seed=split_seed,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=is_cuda,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=is_cuda,
    )

    model = LumiDriveNet(model_cfg).to(device)
    param_count = model.count_parameters()
    logger.info(
        "Training '%s' (seed=%d, device=%s, params=%s, T=%d, ConvGRU=%s, Attn=%s, CTC=%s, Temp=%s)",
        config.get("name", "lumidrive"),
        seed,
        device,
        f"{param_count:,}",
        model_cfg.window_size,
        model_cfg.use_convgru,
        model_cfg.use_attention_gate,
        model_cfg.use_consistency_loss,
        model_cfg.use_temporal_loss,
    )

    criterion = LumiDriveLoss(
        use_consistency_loss=model_cfg.use_consistency_loss,
        use_temporal_loss=model_cfg.use_temporal_loss,
        w_lane=float(loss_cfg.get("w_lane", 1.5)),
        w_driv=float(loss_cfg.get("w_driv", 1.0)),
        w_ctc=float(loss_cfg.get("w_ctc", 0.6)),
        w_temp=float(loss_cfg.get("w_temp", 0.4)),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=min_lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    with (out_path / "resolved_config.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(config, fh, sort_keys=False)

    best_score = -1.0
    best_epoch = 0
    best_ckpt = out_path / "best.pt"
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        if stop_event is not None and stop_event.is_set():
            logger.info("Training stopped early at epoch %d.", epoch)
            break

        model.train()
        running = {"loss": 0.0, "l_lane": 0.0, "l_driv": 0.0, "l_ctc": 0.0, "l_temp": 0.0}
        num_batches = 0

        for batch in train_loader:
            if stop_event is not None and stop_event.is_set():
                break

            frames = batch["frames"].to(device, non_blocking=True)
            lane_target = batch["lane_mask"].to(device, non_blocking=True)
            driv_target = batch["drivable_mask"].to(device, non_blocking=True)

            prev_lane_logits = None
            if model_cfg.use_temporal_loss and "prev_frames" in batch:
                prev_frames = batch["prev_frames"].to(device, non_blocking=True)
                with torch.no_grad():
                    with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                        prev_out = model(prev_frames)
                    prev_lane_logits = prev_out["lane_logits"].detach()

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                out = model(frames)
                losses = criterion(
                    lane_logits=out["lane_logits"],
                    drivable_logits=out["drivable_logits"],
                    lane_target=lane_target,
                    drivable_target=driv_target,
                    prev_lane_logits=prev_lane_logits,
                )

            scaler.scale(losses["loss"]).backward()
            scaler.step(optimizer)
            scaler.update()

            num_batches += 1
            for k in running:
                running[k] += float(losses[k].item())

        scheduler.step()
        denom = max(1, num_batches)
        train_metrics = {k: round(v / denom, 5) for k, v in running.items()}
        val_metrics = validate_epoch(model, val_loader, device=device, use_amp=use_amp)

        is_best = val_metrics["val_score"] > best_score
        if is_best:
            best_score = val_metrics["val_score"]
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "seed": seed,
                    "config": config,
                    "model_state_dict": model.state_dict(),
                    "val_score": best_score,
                    "val_lane_iou": val_metrics["val_lane_iou"],
                    "val_drivable_miou": val_metrics["val_drivable_miou"],
                },
                best_ckpt,
            )

        record = {
            "epoch": epoch,
            "lr": round(float(optimizer.param_groups[0]["lr"]), 7),
            **train_metrics,
            "val_lane_iou": val_metrics["val_lane_iou"],
            "val_lane_f1": val_metrics["val_lane_f1"],
            "val_drivable_miou": val_metrics["val_drivable_miou"],
            "val_score": val_metrics["val_score"],
            "is_best": is_best,
        }
        history.append(record)
        logger.info(
            "Epoch %02d/%02d | loss=%.4f | val_lane_iou=%.2f | val_driv_miou=%.2f | best=%.2f (ep %d)",
            epoch,
            epochs,
            train_metrics["loss"],
            val_metrics["val_lane_iou"],
            val_metrics["val_drivable_miou"],
            best_score,
            best_epoch,
        )
        if on_epoch_end is not None:
            on_epoch_end(record)

    result = {
        "name": config.get("name", "lumidrive"),
        "seed": seed,
        "param_count": param_count,
        "best_epoch": best_epoch,
        "best_val_score": best_score,
        "checkpoint": str(best_ckpt),
        "history": history,
    }
    with (out_path / "history.json").open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    return result


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Train LumiDrive or baseline model.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--data-dir", default="data/synthetic_tusimple", help="Dataset directory.")
    parser.add_argument("--output-dir", default="runs/manual", help="Output run directory.")
    parser.add_argument("--seed", type=int, default=0, help="Training random seed.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_run(
        config=cfg,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        seed=args.seed,
        epochs_override=args.epochs,
        batch_size_override=args.batch_size,
        device_name=args.device,
    )


if __name__ == "__main__":
    main()

