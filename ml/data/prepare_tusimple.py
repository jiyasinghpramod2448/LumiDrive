"""Prepare TuSimple dataset splits or generate synthetic TuSimple-format clips.

Usage:
    # Generate synthetic TuSimple dataset + bundled demo sample clips:
    python -m ml.data.prepare_tusimple --synthetic --samples

    # Verify & index a real TuSimple train_set directory (3,626 clips -> 2538/544/544):
    python -m ml.data.prepare_tusimple --verify-dir data/tusimple
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ml.data.masks import ORIG_HEIGHT, ORIG_WIDTH
from ml.data.tusimple_dataset import load_tusimple_annotations, split_clips

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Standard TuSimple h_samples: 160 to 710 in steps of 10 (56 rows)
TUSIMPLE_H_SAMPLES = list(range(160, 720, 10))


def _lane_x_at_y(
    y: float,
    vanishing_x: float,
    vanishing_y: float,
    bottom_x: float,
    bottom_y: float,
    curve: float,
) -> float:
    """Compute perspective lane x-coordinate with gentle quadratic road curvature."""
    t = np.clip((y - vanishing_y) / max(1.0, bottom_y - vanishing_y), 0.0, 1.0)
    linear_x = vanishing_x + t * (bottom_x - vanishing_x)
    # Curvature bends smoothly near the horizon and flattens at the vehicle nose
    bend = curve * ((1.0 - t) ** 2) * 180.0
    return float(linear_x + bend)


def _render_synthetic_frame(
    frame_idx: int,
    vanishing_x: float,
    vanishing_y: float,
    lane_bottom_xs: list[float],
    curve: float,
    road_brightness: float,
    rng: np.random.Generator,
    width: int = ORIG_WIDTH,
    height: int = ORIG_HEIGHT,
) -> np.ndarray:
    """Render one synthetic 1280x720 RGB road frame with perspective lanes and motion."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    vy = int(vanishing_y)

    # Sky gradient (top to horizon)
    sky_y = np.linspace(0.0, 1.0, max(1, vy), dtype=np.float32)[:, None, None]
    sky_top = np.array([115.0, 165.0, 225.0], dtype=np.float32)
    sky_bot = np.array([205.0, 222.0, 238.0], dtype=np.float32)
    img[:vy] = np.clip(sky_top * (1.0 - sky_y) + sky_bot * sky_y, 0, 255).astype(np.uint8)

    # Distant ground / shoulder below horizon
    img[vy:] = np.array([78, 92, 68], dtype=np.uint8)

    # Asphalt road polygon spanning outer lanes + shoulders
    left_outer = [
        (
            _lane_x_at_y(y, vanishing_x, vanishing_y, lane_bottom_xs[0] - 140.0, height, curve),
            y,
        )
        for y in range(vy, height + 1, 20)
    ]
    right_outer = [
        (
            _lane_x_at_y(y, vanishing_x, vanishing_y, lane_bottom_xs[-1] + 140.0, height, curve),
            y,
        )
        for y in range(height, vy - 1, -20)
    ]
    road_poly = np.round(np.array(left_outer + right_outer, dtype=np.float32)).astype(np.int32)
    asphalt = int(np.clip(72 * road_brightness, 45, 110))
    cv2.fillPoly(img, [road_poly], color=(asphalt, asphalt + 2, asphalt + 5))

    # Subtle asphalt noise texture
    noise = rng.integers(-6, 7, size=(height - vy, width, 1), dtype=np.int16)
    road_slice = img[vy:].astype(np.int16) + noise
    img[vy:] = np.clip(road_slice, 0, 255).astype(np.uint8)

    # Perspective lane markings (outer solid, inner dashed moving forward with frame_idx)
    phase_offset = frame_idx * 0.18
    ys = np.linspace(vy + 4, height - 1, 90)
    for lane_i, bx in enumerate(lane_bottom_xs):
        is_dashed = lane_i in (1, 2)
        color = (235, 235, 225) if lane_i != 0 else (235, 200, 95)
        pts = [
            (
                _lane_x_at_y(float(y), vanishing_x, vanishing_y, bx, height, curve),
                float(y),
            )
            for y in ys
        ]
        for k in range(len(pts) - 1):
            y_mid = 0.5 * (pts[k][1] + pts[k + 1][1])
            t = (y_mid - vanishing_y) / max(1.0, height - vanishing_y)
            if is_dashed:
                # Perspective-foreshortened dash cycle moving toward camera
                cycle = (1.0 / max(0.08, t) * 1.4 - phase_offset) % 1.0
                if cycle > 0.52:
                    continue
            thickness = max(2, int(round(2 + 7 * t)))
            p0 = (int(round(pts[k][0])), int(round(pts[k][1])))
            p1 = (int(round(pts[k + 1][0])), int(round(pts[k + 1][1])))
            cv2.line(img, p0, p1, color=color, thickness=thickness, lineType=cv2.LINE_AA)

    return img


def generate_synthetic_tusimple(
    output_dir: str | Path = "data/synthetic_tusimple",
    num_clips: int = 30,
    num_frames: int = 20,
    seed: int = 42,
    width: int = ORIG_WIDTH,
    height: int = ORIG_HEIGHT,
) -> Path:
    """Create a TuSimple-formatted synthetic dataset for tests and CPU demo training."""
    out_root = Path(output_dir)
    clips_root = out_root / "clips" / "0313-1"
    clips_root.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []

    for clip_num in range(num_clips):
        clip_name = f"clip_{clip_num:04d}"
        clip_dir = clips_root / clip_name
        clip_dir.mkdir(parents=True, exist_ok=True)

        # Randomized realistic road geometry per clip
        base_vx = float(width * 0.5 + rng.uniform(-60.0, 60.0))
        vanishing_y = float(height * rng.uniform(0.34, 0.40))
        curve = float(rng.uniform(-0.45, 0.45))
        road_brightness = float(rng.uniform(0.85, 1.15))

        # 4 lanes across the road: left-outer, left-ego, right-ego, right-outer
        ego_half = float(rng.uniform(175.0, 225.0))
        lane_width = float(rng.uniform(280.0, 340.0))
        center_offset = float(rng.uniform(-45.0, 45.0))
        lane_bottom_xs = [
            width * 0.5 + center_offset - ego_half - lane_width,
            width * 0.5 + center_offset - ego_half,
            width * 0.5 + center_offset + ego_half,
            width * 0.5 + center_offset + ego_half + lane_width,
        ]

        # Generate 20 frames with gentle lateral camera sway; frame 20 is annotated
        for f_idx in range(1, num_frames + 1):
            sway = float(np.sin(f_idx * 0.25 + clip_num) * 6.0)
            vx_f = base_vx + sway * 0.4
            bxs_f = [bx + sway for bx in lane_bottom_xs]
            rgb = _render_synthetic_frame(
                frame_idx=f_idx,
                vanishing_x=vx_f,
                vanishing_y=vanishing_y,
                lane_bottom_xs=bxs_f,
                curve=curve,
                road_brightness=road_brightness,
                rng=rng,
                width=width,
                height=height,
            )
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(clip_dir / f"{f_idx}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])

        # Compute exact TuSimple JSON annotations for frame 20
        sway_20 = float(np.sin(num_frames * 0.25 + clip_num) * 6.0)
        vx_20 = base_vx + sway_20 * 0.4
        bxs_20 = [bx + sway_20 for bx in lane_bottom_xs]

        lanes_json: list[list[int]] = []
        for bx in bxs_20:
            xs: list[int] = []
            for y in TUSIMPLE_H_SAMPLES:
                if y < vanishing_y + 12:
                    xs.append(-2)
                else:
                    x_val = _lane_x_at_y(float(y), vx_20, vanishing_y, bx, height, curve)
                    if 0 <= x_val < width:
                        xs.append(int(round(x_val)))
                    else:
                        xs.append(-2)
            lanes_json.append(xs)

        rel_raw_file = f"clips/0313-1/{clip_name}/{num_frames}.jpg"
        records.append(
            {
                "lanes": lanes_json,
                "h_samples": TUSIMPLE_H_SAMPLES,
                "raw_file": rel_raw_file,
            }
        )

    label_path = out_root / "label_data_0313.json"
    with label_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")

    logger.info("Generated %d synthetic TuSimple clips at '%s'.", num_clips, out_root)
    return out_root


def generate_bundled_samples(
    samples_dir: str | Path = "data/samples",
    seed: int = 123,
) -> Path:
    """Create 4 compact bundled demo clips (12 frames each at 640x360) for instant web demo."""
    out = Path(samples_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    scenarios = [
        {
            "id": "highway_straight",
            "title": "Highway Straight (Multi-Lane)",
            "description": "Clean 4-lane highway section with steady ego-lane centering.",
            "curve": 0.05,
            "center_offset": 0.0,
            "brightness": 1.05,
        },
        {
            "id": "gentle_right_curve",
            "title": "Gentle Right Curve",
            "description": "Sweeping right-hand bend testing temporal lane tracking.",
            "curve": 0.42,
            "center_offset": -12.0,
            "brightness": 0.98,
        },
        {
            "id": "left_sweep_overpass",
            "title": "Left Curve & Low Contrast",
            "description": "Left-curving asphalt with lower road contrast.",
            "curve": -0.38,
            "center_offset": 18.0,
            "brightness": 0.86,
        },
        {
            "id": "urban_arterial",
            "title": "Urban Arterial Approach",
            "description": "Wider ego lane with mild lateral vehicle sway.",
            "curve": 0.14,
            "center_offset": -8.0,
            "brightness": 1.0,
        },
    ]

    manifest: list[dict[str, Any]] = []
    width, height = 640, 360
    num_frames = 10

    for idx, sc in enumerate(scenarios):
        clip_dir = out / sc["id"]
        clip_dir.mkdir(parents=True, exist_ok=True)
        base_vx = width * 0.5 + sc["center_offset"] * 0.4
        vanishing_y = height * 0.36
        ego_half = 96.0
        lane_width = 155.0
        lane_bottom_xs = [
            width * 0.5 + sc["center_offset"] - ego_half - lane_width,
            width * 0.5 + sc["center_offset"] - ego_half,
            width * 0.5 + sc["center_offset"] + ego_half,
            width * 0.5 + sc["center_offset"] + ego_half + lane_width,
        ]

        for f_idx in range(1, num_frames + 1):
            sway = float(np.sin(f_idx * 0.35 + idx) * 3.5)
            rgb = _render_synthetic_frame(
                frame_idx=f_idx,
                vanishing_x=base_vx + sway * 0.3,
                vanishing_y=vanishing_y,
                lane_bottom_xs=[bx + sway for bx in lane_bottom_xs],
                curve=sc["curve"] * 0.5,
                road_brightness=sc["brightness"],
                rng=rng,
                width=width,
                height=height,
            )
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(clip_dir / f"{f_idx:02d}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])

        manifest.append(
            {
                "id": sc["id"],
                "title": sc["title"],
                "description": sc["description"],
                "num_frames": num_frames,
                "fps": 10,
                "thumbnail": f"{sc['id']}/01.jpg",
            }
        )

    with (out / "manifest.json").open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    logger.info("Generated %d bundled demo clips at '%s'.", len(manifest), out)
    return out


def verify_and_save_splits(data_dir: str | Path, seed: int = 42) -> dict[str, int]:
    """Load TuSimple annotations, compute seed-42 70/15/15 splits, and save summary."""
    records = load_tusimple_annotations(data_dir)
    splits = split_clips(records, seed=seed)
    counts = {k: len(v) for k, v in splits.items()}
    logger.info(
        "Verified %d TuSimple clips -> train=%d, val=%d, test=%d (seed=%d).",
        len(records),
        counts["train"],
        counts["val"],
        counts["test"],
        seed,
    )
    out_path = Path(data_dir) / f"splits_seed{seed}.json"
    summary = {
        "seed": seed,
        "total": len(records),
        "counts": counts,
        "splits": {k: [r["clip_id"] for r in v] for k, v in splits.items()},
    }
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare TuSimple or synthetic data for LumiDrive.")
    parser.add_argument("--synthetic", action="store_true", help="Generate synthetic TuSimple dataset.")
    parser.add_argument("--synthetic-dir", default="data/synthetic_tusimple", help="Output dir for synthetic TuSimple.")
    parser.add_argument("--num-clips", type=int, default=30, help="Number of synthetic clips to generate.")
    parser.add_argument("--samples", action="store_true", help="Generate bundled demo clips for web app.")
    parser.add_argument("--samples-dir", default="data/samples", help="Output dir for bundled demo clips.")
    parser.add_argument("--verify-dir", default=None, help="Verify and split an existing TuSimple dataset dir.")
    parser.add_argument("--seed", type=int, default=42, help="Split seed (default: 42).")
    args = parser.parse_args()

    if not any([args.synthetic, args.samples, args.verify_dir]):
        args.synthetic = True
        args.samples = True

    if args.synthetic:
        out = generate_synthetic_tusimple(output_dir=args.synthetic_dir, num_clips=args.num_clips, seed=args.seed)
        verify_and_save_splits(out, seed=args.seed)

    if args.samples:
        generate_bundled_samples(samples_dir=args.samples_dir)

    if args.verify_dir:
        verify_and_save_splits(args.verify_dir, seed=args.seed)


if __name__ == "__main__":
    main()

