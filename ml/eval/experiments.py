"""Run the complete LumiDrive experiment suite (a: Baseline vs LumiDrive, b: Window size, c: Ablations).

Produces JSON, CSV tables, and Matplotlib figures in `results/`.
Never fabricates results: every metric is computed from real training + test evaluation.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import logging
import shutil
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from ml.data.tusimple_dataset import TuSimpleTemporalDataset, load_tusimple_annotations, split_clips
from ml.data.weather import WEATHER_TYPES
from ml.eval.evaluate import evaluate_checkpoint
from ml.eval.metrics import welch_t_test
from ml.models.lumidrive import LumiDriveConfig, LumiDriveNet
from ml.train.trainer import load_config, train_run

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"

# Reference numbers from the paper (reported separately for honest comparison)
PAPER_REFERENCE = {
    "baseline": {"lane_iou": 64.47, "lane_f1": 78.39, "drivable_miou": 85.19, "flicker": 1.08},
    "lumidrive": {"lane_iou": 65.89, "lane_f1": 79.44, "drivable_miou": 85.75, "flicker": 0.68},
}


def _aggregate_seed_evals(evals: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = ("lane_iou", "lane_f1", "drivable_miou", "flicker")
    overall_agg: dict[str, dict[str, float]] = {}
    for m in metrics:
        vals = [e["overall"][m] for e in evals]
        overall_agg[m] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
            "values": [round(float(v), 4) for v in vals],
        }

    per_weather_agg: dict[str, dict[str, dict[str, float]]] = {}
    for w in WEATHER_TYPES:
        per_weather_agg[w] = {}
        for m in metrics:
            vals = [e["per_weather"][w][m] for e in evals]
            per_weather_agg[w][m] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
            }

    lat_vals = [e["performance"]["latency_ms_mean"] for e in evals if e["performance"]["latency_ms_mean"] is not None]
    mem_vals = [e["performance"]["peak_memory_mb"] for e in evals if e["performance"]["peak_memory_mb"] is not None]

    return {
        "param_count": evals[0]["param_count"],
        "window_size": evals[0]["window_size"],
        "overall": overall_agg,
        "per_weather": per_weather_agg,
        "performance": {
            "latency_ms_mean": round(float(np.mean(lat_vals)), 3) if lat_vals else 0.0,
            "latency_ms_std": round(float(np.std(lat_vals, ddof=1)) if len(lat_vals) > 1 else 0.0, 3),
            "peak_memory_mb": round(float(np.mean(mem_vals)), 2) if mem_vals else 0.0,
        },
        "per_seed": evals,
    }


def _save_figures(
    results: dict[str, Any],
    baseline_ckpt: Path,
    lumidrive_ckpt: Path,
    data_dir: Path,
    figures_dir: Path,
) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    main = results["experiments"]["baseline_vs_lumidrive"]
    base_pw = main["baseline"]["per_weather"]
    lumi_pw = main["lumidrive"]["per_weather"]

    weathers = list(WEATHER_TYPES)
    x = np.arange(len(weathers))
    width = 0.36

    # 1. Lane IoU per weather
    fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=150)
    b_means = [base_pw[w]["lane_iou"]["mean"] for w in weathers]
    b_stds = [base_pw[w]["lane_iou"]["std"] for w in weathers]
    l_means = [lumi_pw[w]["lane_iou"]["mean"] for w in weathers]
    l_stds = [lumi_pw[w]["lane_iou"]["std"] for w in weathers]
    ax.bar(x - width / 2, b_means, width, yerr=b_stds, capsize=4, label="Baseline (T=1)", color="#64748b")
    ax.bar(x + width / 2, l_means, width, yerr=l_stds, capsize=4, label="LumiDrive (T=4)", color="#0ea5e9")
    ax.set_xticks(x)
    ax.set_xticklabels([w.capitalize() for w in weathers])
    ax.set_ylabel("Lane IoU (%)")
    ax.set_title("Lane Segmentation IoU Across Weather Conditions")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(figures_dir / "lane_iou_per_weather.png")
    plt.close(fig)

    # 2. Flicker per weather
    fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=150)
    b_fl = [base_pw[w]["flicker"]["mean"] for w in weathers]
    b_fl_s = [base_pw[w]["flicker"]["std"] for w in weathers]
    l_fl = [lumi_pw[w]["flicker"]["mean"] for w in weathers]
    l_fl_s = [lumi_pw[w]["flicker"]["std"] for w in weathers]
    ax.bar(x - width / 2, b_fl, width, yerr=b_fl_s, capsize=4, label="Baseline (T=1)", color="#f97316")
    ax.bar(x + width / 2, l_fl, width, yerr=l_fl_s, capsize=4, label="LumiDrive (T=4)", color="#10b981")
    ax.set_xticks(x)
    ax.set_xticklabels([w.capitalize() for w in weathers])
    ax.set_ylabel("Flicker Index (lower is better)")
    ax.set_title("Temporal Flicker Index Across Weather Conditions")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(figures_dir / "flicker_per_weather.png")
    plt.close(fig)

    # 3. Qualitative grid across the 5 weathers
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_ckpt = torch.load(baseline_ckpt, map_location=device, weights_only=False)
    lumi_ckpt = torch.load(lumidrive_ckpt, map_location=device, weights_only=False)
    base_model = LumiDriveNet(LumiDriveConfig.from_dict(base_ckpt["config"])).to(device).eval()
    lumi_model = LumiDriveNet(LumiDriveConfig.from_dict(lumi_ckpt["config"])).to(device).eval()
    base_model.load_state_dict(base_ckpt["model_state_dict"])
    lumi_model.load_state_dict(lumi_ckpt["model_state_dict"])

    records = load_tusimple_annotations(data_dir)
    test_rec = split_clips(records, seed=42)["test"][0]

    fig, axes = plt.subplots(len(weathers), 4, figsize=(12, 11), dpi=140)
    col_titles = ["Input Frame", "Ground Truth", "Baseline (T=1)", "LumiDrive (T=4)"]
    for row_idx, w in enumerate(weathers):
        ds = TuSimpleTemporalDataset(
            records=[test_rec],
            data_root=data_dir,
            split="test",
            window_size=4,
            weather_override=w,
            seed=42,
        )
        sample = ds[0]
        frames4 = sample["frames"].unsqueeze(0).to(device)
        frames1 = frames4[:, -1:]
        with torch.inference_mode():
            b_out = base_model(frames1)
            l_out = lumi_model(frames4)

        rgb = (sample["frames"][-1].permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
        gt_lane = sample["lane_mask"].numpy()
        gt_driv = sample["drivable_mask"].numpy()
        b_lane = b_out["lane_logits"].argmax(dim=1)[0].cpu().numpy()
        b_driv = b_out["drivable_logits"].argmax(dim=1)[0].cpu().numpy()
        l_lane = l_out["lane_logits"].argmax(dim=1)[0].cpu().numpy()
        l_driv = l_out["drivable_logits"].argmax(dim=1)[0].cpu().numpy()

        def _overlay(img: np.ndarray, lane: np.ndarray, driv: np.ndarray) -> np.ndarray:
            canvas = img.astype(np.float32).copy()
            canvas[driv > 0] = canvas[driv > 0] * 0.65 + np.array([16, 185, 129]) * 0.35
            canvas[lane > 0] = canvas[lane > 0] * 0.25 + np.array([56, 189, 248]) * 0.75
            return np.clip(canvas, 0, 255).astype(np.uint8)

        panels = [
            rgb,
            _overlay(rgb, gt_lane, gt_driv),
            _overlay(rgb, b_lane, b_driv),
            _overlay(rgb, l_lane, l_driv),
        ]
        for col_idx, panel in enumerate(panels):
            ax = axes[row_idx, col_idx]
            ax.imshow(panel)
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=10, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(w.capitalize(), fontsize=10, fontweight="bold")

    fig.tight_layout()
    fig.savefig(figures_dir / "qualitative_grid.png")
    plt.close(fig)


def _export_csvs(results: dict[str, Any], results_dir: Path) -> None:
    # Table II: Main comparison
    main = results["experiments"]["baseline_vs_lumidrive"]
    with (results_dir / "table_main.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["Model", "Lane IoU (%)", "Lane F1 (%)", "Drivable mIoU (%)", "Flicker", "Latency (ms)", "Peak Mem (MB)"])
        for key, label in (("baseline", "Baseline (T=1)"), ("lumidrive", "LumiDrive (T=4)")):
            ov = main[key]["overall"]
            perf = main[key]["performance"]
            writer.writerow([
                label,
                f"{ov['lane_iou']['mean']:.2f} ± {ov['lane_iou']['std']:.2f}",
                f"{ov['lane_f1']['mean']:.2f} ± {ov['lane_f1']['std']:.2f}",
                f"{ov['drivable_miou']['mean']:.2f} ± {ov['drivable_miou']['std']:.2f}",
                f"{ov['flicker']['mean']:.2f} ± {ov['flicker']['std']:.2f}",
                f"{perf['latency_ms_mean']:.2f}",
                f"{perf['peak_memory_mb']:.1f}",
            ])

    # Per-weather table
    with (results_dir / "table_per_weather.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["Weather", "Model", "Lane IoU (%)", "Lane F1 (%)", "Drivable mIoU (%)", "Flicker"])
        for w in WEATHER_TYPES:
            for key, label in (("baseline", "Baseline"), ("lumidrive", "LumiDrive")):
                pw = main[key]["per_weather"][w]
                writer.writerow([
                    w,
                    label,
                    f"{pw['lane_iou']['mean']:.2f} ± {pw['lane_iou']['std']:.2f}",
                    f"{pw['lane_f1']['mean']:.2f} ± {pw['lane_f1']['std']:.2f}",
                    f"{pw['drivable_miou']['mean']:.2f} ± {pw['drivable_miou']['std']:.2f}",
                    f"{pw['flicker']['mean']:.2f} ± {pw['flicker']['std']:.2f}",
                ])

    # Table III: Window size study
    with (results_dir / "table_window_size.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["Window Size (T)", "Lane IoU (%)", "Lane F1 (%)", "Drivable mIoU (%)", "Flicker", "Latency (ms)"])
        for entry in results["experiments"]["window_size_study"]:
            ov = entry["overall"]
            writer.writerow([
                entry["window_size"],
                f"{ov['lane_iou']['mean']:.2f} ± {ov['lane_iou']['std']:.2f}",
                f"{ov['lane_f1']['mean']:.2f} ± {ov['lane_f1']['std']:.2f}",
                f"{ov['drivable_miou']['mean']:.2f} ± {ov['drivable_miou']['std']:.2f}",
                f"{ov['flicker']['mean']:.2f} ± {ov['flicker']['std']:.2f}",
                f"{entry['performance']['latency_ms_mean']:.2f}",
            ])

    # Table IV: Ablation study
    with (results_dir / "table_ablation.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["Variant", "Lane IoU (%)", "Lane F1 (%)", "Drivable mIoU (%)", "Flicker"])
        for entry in results["experiments"]["ablations"]:
            ov = entry["overall"]
            writer.writerow([
                entry["label"],
                f"{ov['lane_iou']['mean']:.2f} ± {ov['lane_iou']['std']:.2f}",
                f"{ov['lane_f1']['mean']:.2f} ± {ov['lane_f1']['std']:.2f}",
                f"{ov['drivable_miou']['mean']:.2f} ± {ov['drivable_miou']['std']:.2f}",
                f"{ov['flicker']['mean']:.2f} ± {ov['flicker']['std']:.2f}",
            ])


def run_all_experiments(
    data_dir: str | Path = "data/synthetic_tusimple",
    results_dir: str | Path = "results",
    runs_dir: str | Path = "runs/experiments",
    checkpoints_dir: str | Path = "checkpoints",
    seeds: tuple[int, ...] = (0, 1, 2),
    epochs: int = 10,
    batch_size: int = 8,
    dataset_mode: str = "synthetic_demo",
) -> dict[str, Any]:
    """Execute (a) baseline vs LumiDrive, (b) window size study, (c) ablations."""
    res_path = Path(results_dir)
    res_path.mkdir(parents=True, exist_ok=True)
    ckpt_out = Path(checkpoints_dir)
    ckpt_out.mkdir(parents=True, exist_ok=True)

    def _run_variant(name: str, cfg: dict[str, Any], variant_seeds: tuple[int, ...]) -> tuple[dict[str, Any], Path]:
        evals: list[dict[str, Any]] = []
        best_ckpt_for_demo: Path | None = None
        for idx_s, seed in enumerate(variant_seeds):
            run_out = Path(runs_dir) / name / f"seed_{seed}"
            train_res = train_run(
                config=cfg,
                data_dir=data_dir,
                output_dir=run_out,
                seed=seed,
                epochs_override=epochs,
                batch_size_override=batch_size,
            )
            ckpt_file = Path(train_res["checkpoint"])
            if best_ckpt_for_demo is None:
                best_ckpt_for_demo = ckpt_file
            eval_res = evaluate_checkpoint(
                ckpt_file,
                data_dir=data_dir,
                batch_size=batch_size,
                benchmark_latency=(idx_s == 0),
            )
            eval_res["seed"] = seed
            evals.append(eval_res)
        assert best_ckpt_for_demo is not None
        return _aggregate_seed_evals(evals), best_ckpt_for_demo

    # (a) Baseline vs LumiDrive over 3 seeds
    base_cfg = load_config(CONFIG_DIR / "baseline.yaml")
    lumi_cfg = load_config(CONFIG_DIR / "lumidrive.yaml")
    baseline_agg, base_ckpt = _run_variant("baseline", base_cfg, seeds)
    lumidrive_agg, lumi_ckpt = _run_variant("lumidrive", lumi_cfg, seeds)

    # Copy seed-0 best checkpoints to checkpoints/ for instant backend inference
    shutil.copy2(base_ckpt, ckpt_out / "baseline_best.pt")
    shutil.copy2(lumi_ckpt, ckpt_out / "lumidrive_best.pt")

    t_tests = {}
    if len(seeds) >= 2:
        for metric in ("lane_iou", "lane_f1", "drivable_miou", "flicker"):
            t_tests[metric] = welch_t_test(
                baseline_agg["overall"][metric]["values"],
                lumidrive_agg["overall"][metric]["values"],
            )

    # (b) Window size study T=1..4 without temporal loss (reuse baseline for T=1, no_temporal for T=4)
    no_temp_cfg = load_config(CONFIG_DIR / "ablation_no_temporal.yaml")
    no_temp_agg, _ = _run_variant("ablation_no_temporal", copy.deepcopy(no_temp_cfg), seeds)

    window_study: list[dict[str, Any]] = []
    for t_val in (1, 2, 3, 4):
        if t_val == 1:
            agg_t = copy.deepcopy(baseline_agg)
        elif t_val == 4:
            agg_t = copy.deepcopy(no_temp_agg)
        else:
            cfg_t = copy.deepcopy(no_temp_cfg)
            cfg_t["name"] = f"window_t{t_val}"
            cfg_t["model"]["window_size"] = t_val
            agg_t, _ = _run_variant(f"window_t{t_val}", cfg_t, seeds)
        agg_t["window_size"] = t_val
        window_study.append(agg_t)

    # (c) Ablations (reuse no_temporal and full lumidrive)
    ablation_specs = [
        ("ablation_no_convgru", "w/o ConvGRU", load_config(CONFIG_DIR / "ablation_no_convgru.yaml")),
        ("ablation_no_attention", "w/o Attention Gate", load_config(CONFIG_DIR / "ablation_no_attention.yaml")),
        ("ablation_no_consistency", "w/o Consistency Loss", load_config(CONFIG_DIR / "ablation_no_consistency.yaml")),
    ]
    ablations: list[dict[str, Any]] = []
    for slug, label, cfg_ab in ablation_specs:
        agg_ab, _ = _run_variant(slug, cfg_ab, seeds)
        agg_ab["label"] = label
        agg_ab["slug"] = slug
        ablations.append(agg_ab)

    no_temp_ab = copy.deepcopy(no_temp_agg)
    no_temp_ab["label"] = "w/o Temporal Loss"
    no_temp_ab["slug"] = "ablation_no_temporal"
    ablations.insert(1, no_temp_ab)

    full_ab = copy.deepcopy(lumidrive_agg)
    full_ab["label"] = "Full LumiDrive"
    full_ab["slug"] = "lumidrive"
    ablations.append(full_ab)

    results: dict[str, Any] = {
        "dataset_mode": dataset_mode,
        "data_dir": str(data_dir),
        "epochs": epochs,
        "seeds": list(seeds),
        "paper_reference": PAPER_REFERENCE,
        "experiments": {
            "baseline_vs_lumidrive": {
                "baseline": baseline_agg,
                "lumidrive": lumidrive_agg,
                "welch_t_test": t_tests,
            },
            "window_size_study": window_study,
            "ablations": ablations,
        },
    }

    _save_figures(results, base_ckpt, lumi_ckpt, Path(data_dir), res_path / "figures")
    _export_csvs(results, res_path)
    with (res_path / "experiments.json").open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    logger.info("Saved all experiment JSON, CSVs, and figures to '%s'.", res_path)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full LumiDrive experiments.")
    parser.add_argument("--data-dir", default="data/synthetic_tusimple")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--runs-dir", default="runs/experiments")
    parser.add_argument("--checkpoints-dir", default="checkpoints")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--mode", default="synthetic_demo", choices=["synthetic_demo", "tusimple_full"])
    args = parser.parse_args()

    run_all_experiments(
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        runs_dir=args.runs_dir,
        checkpoints_dir=args.checkpoints_dir,
        seeds=tuple(args.seeds),
        epochs=args.epochs,
        batch_size=args.batch_size,
        dataset_mode=args.mode,
    )


if __name__ == "__main__":
    main()

