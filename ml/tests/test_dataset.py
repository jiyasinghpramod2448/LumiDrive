"""Unit tests for Phase 1 data pipeline: dataset shapes, masks, splits, and weather simulator."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from ml.data.masks import generate_lane_and_drivable_masks
from ml.data.prepare_tusimple import TUSIMPLE_H_SAMPLES, generate_synthetic_tusimple
from ml.data.tusimple_dataset import (
    TuSimpleTemporalDataset,
    load_tusimple_annotations,
    split_clips,
)
from ml.data.weather import WEATHER_TYPES, apply_weather_to_window


@pytest.fixture(scope="module")
def synthetic_dataset_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out_dir = tmp_path_factory.mktemp("synthetic_tusimple")
    return generate_synthetic_tusimple(output_dir=out_dir, num_clips=20, num_frames=20, seed=42)


def test_split_sizes_and_no_overlap_3626() -> None:
    """Verify exact 2538 / 544 / 544 split for 3,626 clips with seed 42 and zero overlap."""
    dummy_records = [{"clip_id": f"clips/0313-1/c_{i:04d}"} for i in range(3626)]
    splits = split_clips(dummy_records, seed=42)

    assert len(splits["train"]) == 2538
    assert len(splits["val"]) == 544
    assert len(splits["test"]) == 544

    train_ids = {r["clip_id"] for r in splits["train"]}
    val_ids = {r["clip_id"] for r in splits["val"]}
    test_ids = {r["clip_id"] for r in splits["test"]}

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert len(train_ids | val_ids | test_ids) == 3626


def test_dataset_shapes_and_mask_values(synthetic_dataset_dir: Path) -> None:
    """Check batch shapes [B, T, 3, 180, 320], normalized values, and binary masks."""
    records = load_tusimple_annotations(synthetic_dataset_dir)
    splits = split_clips(records, seed=42)

    train_ds = TuSimpleTemporalDataset(
        records=splits["train"],
        data_root=synthetic_dataset_dir,
        split="train",
        window_size=4,
        include_prev_window=True,
    )
    loader = DataLoader(train_ds, batch_size=4, shuffle=False)
    batch = next(iter(loader))

    assert batch["frames"].shape == (4, 4, 3, 180, 320)
    assert batch["prev_frames"].shape == (4, 4, 3, 180, 320)
    assert batch["frames"].dtype == torch.float32
    assert float(batch["frames"].min()) >= 0.0
    assert float(batch["frames"].max()) <= 1.0

    assert batch["lane_mask"].shape == (4, 180, 320)
    assert batch["drivable_mask"].shape == (4, 180, 320)
    assert set(torch.unique(batch["lane_mask"]).tolist()).issubset({0, 1})
    assert set(torch.unique(batch["drivable_mask"]).tolist()).issubset({0, 1})
    assert int(batch["lane_mask"].sum()) > 0
    assert int(batch["drivable_mask"].sum()) > 0


def test_val_and_test_weather_schedules(synthetic_dataset_dir: Path) -> None:
    """Val rotates 5 weathers; test evaluates every clip under all 5 weathers."""
    records = load_tusimple_annotations(synthetic_dataset_dir)
    splits = split_clips(records, seed=42)

    val_ds = TuSimpleTemporalDataset(records=splits["val"], data_root=synthetic_dataset_dir, split="val")
    val_weathers = [val_ds[i]["weather"] for i in range(len(val_ds))]
    for i, w in enumerate(val_weathers):
        assert w == WEATHER_TYPES[i % 5]

    test_ds = TuSimpleTemporalDataset(records=splits["test"], data_root=synthetic_dataset_dir, split="test")
    assert len(test_ds) == 5 * len(splits["test"])
    first_clip_weathers = [test_ds[i]["weather"] for i in range(5)]
    assert first_clip_weathers == list(WEATHER_TYPES)


def test_missing_ego_boundary_logs_and_returns_empty_drivable(caplog: pytest.LogCaptureFixture) -> None:
    """When only one side of center has lanes, drivable mask must be empty and logged."""
    # Single lane strictly on the left side
    single_lane = [[200 if y >= 300 else -2 for y in TUSIMPLE_H_SAMPLES]]
    with caplog.at_level(logging.WARNING):
        lane_mask, drivable_mask, ego_valid = generate_lane_and_drivable_masks(
            lanes=single_lane,
            h_samples=TUSIMPLE_H_SAMPLES,
            clip_id="missing_ego_clip",
        )
    assert ego_valid is False
    assert int(drivable_mask.sum()) == 0
    assert int(lane_mask.sum()) > 0
    assert "missing_ego_clip" in caplog.text


def test_weather_simulator_transition_and_consistency() -> None:
    """Transition leaves early frames clear and makes the last two frames rainy."""
    base_frame = np.full((180, 320, 3), 128, dtype=np.uint8)
    frames = [base_frame.copy() for _ in range(4)]

    for weather in WEATHER_TYPES:
        out = apply_weather_to_window(frames, weather=weather, seed=7)
        assert len(out) == 4
        for f in out:
            assert f.shape == (180, 320, 3)
            assert f.dtype == np.uint8

    trans = apply_weather_to_window(frames, weather="transition", seed=7)
    assert np.array_equal(trans[0], frames[0])
    assert np.array_equal(trans[1], frames[1])
    assert not np.array_equal(trans[2], frames[2])
    assert not np.array_equal(trans[3], frames[3])

