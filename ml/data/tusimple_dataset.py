"""TuSimple temporal multi-task dataset and clip-level deterministic splitter."""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ml.data.masks import (
    ORIG_HEIGHT,
    ORIG_WIDTH,
    TARGET_HEIGHT,
    TARGET_WIDTH,
    generate_lane_and_drivable_masks,
)
from ml.data.weather import WEATHER_TYPES, WeatherType, apply_weather_to_window

logger = logging.getLogger(__name__)

TUSIMPLE_LABEL_FILES = (
    "label_data_0313.json",
    "label_data_0531.json",
    "label_data_0601.json",
)


def resolve_tusimple_root(data_root: str | Path) -> Path:
    """Resolve either the root dir or its `train_set` subdirectory."""
    root = Path(data_root)
    if (root / "train_set").is_dir():
        return root / "train_set"
    return root


def load_tusimple_annotations(data_root: str | Path) -> list[dict[str, Any]]:
    """Load labelled TuSimple training clips (excluding any official test labels).

    Returns a list of annotation records sorted deterministically by `clip_id`.
    """
    root = resolve_tusimple_root(data_root)
    label_files = [root / name for name in TUSIMPLE_LABEL_FILES if (root / name).is_file()]

    if not label_files:
        # Fallback to any non-test label_data_*.json for custom/synthetic subsets
        label_files = sorted(
            p
            for p in root.glob("label_data_*.json")
            if "test" not in p.name.lower()
        )

    if not label_files:
        raise FileNotFoundError(
            f"No TuSimple label JSON files found in '{root}'. "
            "Run `python -m ml.data.prepare_tusimple --synthetic` or point to TuSimple train_set."
        )

    records: list[dict[str, Any]] = []
    seen_clips: set[str] = set()
    for label_path in label_files:
        with label_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                raw_file = str(item["raw_file"]).replace("\\", "/")
                clip_id = str(Path(raw_file).parent).replace("\\", "/")
                if clip_id in seen_clips:
                    continue
                seen_clips.add(clip_id)
                item["clip_id"] = clip_id
                item["raw_file"] = raw_file
                records.append(item)

    records.sort(key=lambda r: r["clip_id"])
    return records


def split_clips(
    records: list[dict[str, Any]],
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> dict[str, list[dict[str, Any]]]:
    """Deterministically split clip records into train/val/test without clip overlap.

    With 3,626 clips and ratios (0.70, 0.15, 0.15), produces exact sizes 2538 / 544 / 544.
    """
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}.")

    shuffled = list(records)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    n_total = len(shuffled)
    n_train = int(round(n_total * ratios[0]))
    n_val = int(round(n_total * ratios[1]))
    # Guard against rounding exceeding n_total on tiny sets
    if n_train + n_val > n_total:
        n_val = max(0, n_total - n_train)

    train_recs = shuffled[:n_train]
    val_recs = shuffled[n_train : n_train + n_val]
    test_recs = shuffled[n_train + n_val :]

    return {"train": train_recs, "val": val_recs, "test": test_recs}


def _load_frame_sequence(
    root: Path,
    raw_file: str,
    frame_indices: list[int],
    target_w: int = TARGET_WIDTH,
    target_h: int = TARGET_HEIGHT,
) -> list[np.ndarray]:
    """Load RGB frames for the requested 1-indexed TuSimple frame numbers and resize."""
    raw_path = Path(raw_file)
    clip_dir = root / raw_path.parent
    suffix = raw_path.suffix or ".jpg"

    frames: list[np.ndarray] = []
    for idx in frame_indices:
        frame_path = clip_dir / f"{idx}{suffix}"
        if not frame_path.is_file():
            # Fallback to 20.jpg if a clip has fewer than 20 frames on disk
            frame_path = root / raw_path
        bgr = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read frame image: '{frame_path}'")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[1] != target_w or rgb.shape[0] != target_h:
            rgb = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)
        frames.append(rgb)
    return frames


def _frames_to_tensor(frames: list[np.ndarray]) -> torch.Tensor:
    """Convert list of (H, W, 3) uint8 RGB frames into [T, 3, H, W] float32 in [0, 1]."""
    arr = np.stack(frames, axis=0).astype(np.float32) / 255.0
    arr = np.transpose(arr, (0, 3, 1, 2))
    return torch.from_numpy(arr)


class TuSimpleTemporalDataset(Dataset):
    """PyTorch Dataset returning temporal RGB windows and lane/drivable masks.

    Weather schedule:
    - train: random effect per clip
    - val: the five effects in rotation
    - test: every clip evaluated under all five effects (5 * N items)
    """

    def __init__(
        self,
        records: list[dict[str, Any]],
        data_root: str | Path,
        split: str = "train",
        window_size: int = 4,
        include_prev_window: bool = False,
        return_flicker_clip: bool = False,
        weather_override: WeatherType | None = None,
        weather_intensity: float = 1.0,
        seed: int = 42,
        target_w: int = TARGET_WIDTH,
        target_h: int = TARGET_HEIGHT,
        cache_masks: bool = True,
        cache_frames: bool | None = None,
    ) -> None:
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be 'train', 'val', or 'test', got '{split}'.")
        if not 1 <= window_size <= 4:
            raise ValueError(f"window_size must be in [1, 4], got {window_size}.")

        self.records = list(records)
        self.root = resolve_tusimple_root(data_root)
        self.split = split
        self.window_size = window_size
        self.include_prev_window = include_prev_window
        self.return_flicker_clip = return_flicker_clip
        self.weather_override = weather_override
        self.weather_intensity = weather_intensity
        self.seed = seed
        self.target_w = target_w
        self.target_h = target_h
        self.cache_masks = cache_masks
        self.cache_frames = (len(self.records) <= 100) if cache_frames is None else cache_frames
        self._mask_cache: dict[str, tuple[np.ndarray, np.ndarray, bool]] = {}
        self._frame_cache: dict[tuple[str, tuple[int, ...]], list[np.ndarray]] = {}
        self.missing_ego_clips: list[str] = []

    def __len__(self) -> int:
        if self.split == "test" and self.weather_override is None:
            return len(self.records) * len(WEATHER_TYPES)
        return len(self.records)

    def _select_clip_and_weather(self, idx: int) -> tuple[int, WeatherType]:
        if self.weather_override is not None:
            return idx, self.weather_override
        if self.split == "test":
            clip_idx = idx // len(WEATHER_TYPES)
            weather = WEATHER_TYPES[idx % len(WEATHER_TYPES)]
            return clip_idx, weather
        if self.split == "val":
            return idx, WEATHER_TYPES[idx % len(WEATHER_TYPES)]
        # train: random weather per clip/access
        w_idx = int(torch.randint(0, len(WEATHER_TYPES), (1,)).item())
        return idx, WEATHER_TYPES[w_idx]

    def _get_masks(self, record: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, bool]:
        clip_id = record["clip_id"]
        if self.cache_masks and clip_id in self._mask_cache:
            return self._mask_cache[clip_id]

        # Inspect frame 20 resolution if non-standard (default 1280x720)
        raw_path = self.root / record["raw_file"]
        orig_w, orig_h = ORIG_WIDTH, ORIG_HEIGHT
        if raw_path.is_file():
            img = cv2.imread(str(raw_path), cv2.IMREAD_UNCHANGED)
            if img is not None:
                orig_h, orig_w = img.shape[:2]

        lane_mask, drivable_mask, ego_valid = generate_lane_and_drivable_masks(
            lanes=record["lanes"],
            h_samples=record["h_samples"],
            orig_w=orig_w,
            orig_h=orig_h,
            target_w=self.target_w,
            target_h=self.target_h,
            clip_id=clip_id,
        )
        if not ego_valid and clip_id not in self.missing_ego_clips:
            self.missing_ego_clips.append(clip_id)
        if self.cache_masks:
            self._mask_cache[clip_id] = (lane_mask, drivable_mask, ego_valid)
        return lane_mask, drivable_mask, ego_valid

    def __getitem__(self, idx: int) -> dict[str, Any]:
        clip_idx, weather = self._select_clip_and_weather(idx)
        record = self.records[clip_idx]

        # Determine contiguous frame range to load so weather is consistent across windows
        if self.return_flicker_clip:
            # 7 consecutive frames (14..20) give K=4 overlapping 4-frame windows
            start_frame = 14
        elif self.include_prev_window:
            # Include frame 16 so previous window (16..19) is available alongside (17..20)
            start_frame = 20 - self.window_size
        else:
            start_frame = 21 - self.window_size

        frame_indices = list(range(start_frame, 21))
        cache_key = (record["clip_id"], tuple(frame_indices))
        if self.cache_frames and cache_key in self._frame_cache:
            raw_frames = [f.copy() for f in self._frame_cache[cache_key]]
        else:
            raw_frames = _load_frame_sequence(
                self.root,
                record["raw_file"],
                frame_indices,
                target_w=self.target_w,
                target_h=self.target_h,
            )
            if self.cache_frames:
                self._frame_cache[cache_key] = [f.copy() for f in raw_frames]

        # Deterministic seed for val/test, stochastic for train
        if self.split == "train":
            w_seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
        else:
            w_seed = self.seed + clip_idx * 17 + WEATHER_TYPES.index(weather)

        weathered = apply_weather_to_window(
            raw_frames,
            weather=weather,
            seed=w_seed,
            intensity=self.weather_intensity,
        )
        all_tensor = _frames_to_tensor(weathered)

        target_frames = all_tensor[-self.window_size :]
        lane_mask, drivable_mask, ego_valid = self._get_masks(record)

        sample: dict[str, Any] = {
            "frames": target_frames,
            "lane_mask": torch.from_numpy(lane_mask.astype(np.int64)),
            "drivable_mask": torch.from_numpy(drivable_mask.astype(np.int64)),
            "ego_valid": torch.tensor(ego_valid, dtype=torch.bool),
            "weather": weather,
            "clip_id": record["clip_id"],
        }

        if self.include_prev_window:
            sample["prev_frames"] = all_tensor[-(self.window_size + 1) : -1]

        if self.return_flicker_clip:
            sample["flicker_frames"] = all_tensor[-7:]

        return sample

