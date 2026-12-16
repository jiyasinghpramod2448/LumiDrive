"""Metrics for lane segmentation, drivable-area mIoU, temporal flicker, latency, and significance."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
from scipy import stats


@dataclass
class ConfusionCounts:
    """Pixel confusion matrix accumulator for binary segmentation."""

    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def update(self, pred: torch.Tensor, target: torch.Tensor) -> None:
        pred_b = pred.bool()
        targ_b = target.bool()
        self.tp += int((pred_b & targ_b).sum().item())
        self.fp += int((pred_b & ~targ_b).sum().item())
        self.fn += int((~pred_b & targ_b).sum().item())
        self.tn += int((~pred_b & ~targ_b).sum().item())

    def fg_iou(self) -> float:
        denom = self.tp + self.fp + self.fn
        return 100.0 * (self.tp / denom) if denom > 0 else 0.0

    def bg_iou(self) -> float:
        denom = self.tn + self.fp + self.fn
        return 100.0 * (self.tn / denom) if denom > 0 else 0.0

    def miou(self) -> float:
        return 0.5 * (self.bg_iou() + self.fg_iou())

    def f1(self) -> float:
        denom = 2 * self.tp + self.fp + self.fn
        return 100.0 * (2.0 * self.tp / denom) if denom > 0 else 0.0


class SegmentationAccumulator:
    """Tracks per-weather lane and drivable metrics and computes macro-averages."""

    def __init__(self, weathers: tuple[str, ...]) -> None:
        self.weathers = weathers
        self.lane_counts = {w: ConfusionCounts() for w in weathers}
        self.driv_counts = {w: ConfusionCounts() for w in weathers}
        self.flickers: dict[str, list[float]] = {w: [] for w in weathers}

    def update(
        self,
        weather: str,
        lane_logits: torch.Tensor,
        drivable_logits: torch.Tensor,
        lane_target: torch.Tensor,
        drivable_target: torch.Tensor,
    ) -> None:
        lane_pred = lane_logits.argmax(dim=1)
        driv_pred = drivable_logits.argmax(dim=1)
        self.lane_counts[weather].update(lane_pred, lane_target)
        self.driv_counts[weather].update(driv_pred, drivable_target)

    def update_flicker(self, weather: str, flicker_val: float) -> None:
        self.flickers[weather].append(float(flicker_val))

    def summarize(self) -> dict[str, dict[str, float]]:
        per_weather: dict[str, dict[str, float]] = {}
        for w in self.weathers:
            lc = self.lane_counts[w]
            dc = self.driv_counts[w]
            fl = self.flickers[w]
            per_weather[w] = {
                "lane_iou": round(lc.fg_iou(), 4),
                "lane_f1": round(lc.f1(), 4),
                "drivable_miou": round(dc.miou(), 4),
                "flicker": round(float(np.mean(fl)), 4) if fl else 0.0,
            }

        macro = {
            metric: round(float(np.mean([per_weather[w][metric] for w in self.weathers])), 4)
            for metric in ("lane_iou", "lane_f1", "drivable_miou", "flicker")
        }
        return {"per_weather": per_weather, "overall": macro}


def compute_flicker_index(prob_seq: torch.Tensor) -> torch.Tensor:
    """Compute Flicker index across K overlapping windows:

    Flicker = 100 / ((K - 1) * N) * sum_{k=1..K-1} sum_i |P_{k+1, i} - P_{k, i}|

    Args:
        prob_seq: Foreground lane probability sequence of shape [B, K, H, W] or [K, H, W].

    Returns:
        Scalar tensor if [K, H, W] or [B] tensor if [B, K, H, W].
    """
    if prob_seq.ndim == 3:
        if prob_seq.shape[0] < 2:
            raise ValueError("Need at least K=2 windows to compute flicker index.")
        diffs = torch.abs(prob_seq[1:] - prob_seq[:-1])
        return 100.0 * diffs.mean()

    if prob_seq.ndim == 4:
        if prob_seq.shape[1] < 2:
            raise ValueError("Need at least K=2 windows to compute flicker index.")
        diffs = torch.abs(prob_seq[:, 1:] - prob_seq[:, :-1])
        return 100.0 * diffs.mean(dim=(1, 2, 3))

    raise ValueError(f"Expected 3D or 4D tensor, got shape {tuple(prob_seq.shape)}.")


@torch.inference_mode()
def measure_latency_and_memory(
    model: torch.nn.Module,
    window_size: int,
    device: torch.device,
    use_amp: bool = True,
    warmup: int = 10,
    runs: int = 50,
    height: int = 180,
    width: int = 320,
) -> dict[str, float]:
    """Measure batch-1 inference latency (ms) and peak GPU memory (MB)."""
    model.eval()
    model.to(device)
    dummy = torch.randn(1, window_size, 3, height, width, device=device)
    is_cuda = device.type == "cuda"

    if is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    for _ in range(warmup):
        with torch.amp.autocast(device_type=device.type, enabled=(use_amp and is_cuda)):
            _ = model(dummy)
        if is_cuda:
            torch.cuda.synchronize(device)

    times_ms: list[float] = []
    for _ in range(runs):
        if is_cuda:
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.amp.autocast(device_type=device.type, enabled=(use_amp and is_cuda)):
            _ = model(dummy)
        if is_cuda:
            torch.cuda.synchronize(device)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    peak_mem_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
        if is_cuda
        else 0.0
    )

    return {
        "latency_ms_mean": round(float(np.mean(times_ms)), 3),
        "latency_ms_std": round(float(np.std(times_ms, ddof=1)) if len(times_ms) > 1 else 0.0, 3),
        "peak_memory_mb": round(peak_mem_mb, 2),
    }


def welch_t_test(samples_a: list[float], samples_b: list[float]) -> dict[str, float]:
    """Run two-sided Welch's t-test between two seed lists."""
    t_stat, p_val = stats.ttest_ind(samples_a, samples_b, equal_var=False)
    return {
        "t_stat": round(float(t_stat), 4),
        "p_value": round(float(p_val), 6),
    }

