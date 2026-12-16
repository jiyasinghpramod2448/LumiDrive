"""Ground-truth mask generation from TuSimple lane polyline annotations.

- Lane mask: draw annotation points as polylines on (H, W) and dilate with a 3x3 kernel.
- Drivable-area mask: binary polygon between the two ego-lane boundaries closest to
  image center (one left of center, one right of center). If either boundary cannot
  be identified, returns an empty (all-zero) drivable mask and flags the clip.
"""

from __future__ import annotations

import logging
from typing import Iterable, Sequence

import cv2
import numpy as np

logger = logging.getLogger(__name__)

ORIG_WIDTH = 1280
ORIG_HEIGHT = 720
TARGET_WIDTH = 320
TARGET_HEIGHT = 180


def _extract_valid_lanes(
    lanes: Sequence[Sequence[int]],
    h_samples: Sequence[int],
    orig_w: int = ORIG_WIDTH,
    orig_h: int = ORIG_HEIGHT,
    target_w: int = TARGET_WIDTH,
    target_h: int = TARGET_HEIGHT,
) -> list[np.ndarray]:
    """Convert raw TuSimple lane x-lists and h_samples into scaled (N, 2) float polylines."""
    scale_x = target_w / float(orig_w)
    scale_y = target_h / float(orig_h)
    parsed: list[np.ndarray] = []

    for lane_xs in lanes:
        pts = [
            (float(x) * scale_x, float(y) * scale_y)
            for x, y in zip(lane_xs, h_samples)
            if x >= 0
        ]
        if len(pts) >= 2:
            arr = np.asarray(pts, dtype=np.float32)
            # Ensure sorted from top (small y) to bottom (large y)
            order = np.argsort(arr[:, 1])
            parsed.append(arr[order])
    return parsed


def _lane_reference_x(lane_pts: np.ndarray, target_h: int) -> float:
    """Estimate a lane's horizontal coordinate near the lower half / bottom of the image."""
    lower = lane_pts[lane_pts[:, 1] >= 0.55 * target_h]
    if len(lower) >= 2:
        # Extrapolate/evaluate at bottom-most observed y or 0.85 * H
        return float(np.median(lower[-min(4, len(lower)):, 0]))
    return float(lane_pts[-1, 0])


def _find_ego_boundaries(
    parsed_lanes: Iterable[np.ndarray],
    target_w: int = TARGET_WIDTH,
    target_h: int = TARGET_HEIGHT,
    min_separation_px: float = 8.0,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Select the left and right ego-lane boundaries closest to the horizontal center."""
    cx = target_w / 2.0
    left_candidates: list[tuple[float, np.ndarray]] = []
    right_candidates: list[tuple[float, np.ndarray]] = []

    for pts in parsed_lanes:
        ref_x = _lane_reference_x(pts, target_h=target_h)
        if ref_x < cx:
            left_candidates.append((cx - ref_x, pts))
        else:
            right_candidates.append((ref_x - cx, pts))

    if not left_candidates or not right_candidates:
        return None

    left_candidates.sort(key=lambda item: item[0])
    right_candidates.sort(key=lambda item: item[0])

    left_lane = left_candidates[0][1]
    right_lane = right_candidates[0][1]

    # Verify reasonable separation on overlapping vertical range
    y_min = max(float(left_lane[0, 1]), float(right_lane[0, 1]))
    y_max = min(float(left_lane[-1, 1]), float(right_lane[-1, 1]))
    if y_max <= y_min:
        return None

    ys = np.linspace(y_min, y_max, num=12, dtype=np.float32)
    lx = np.interp(ys, left_lane[:, 1], left_lane[:, 0])
    rx = np.interp(ys, right_lane[:, 1], right_lane[:, 0])
    if float(np.median(rx - lx)) < min_separation_px:
        return None

    return left_lane, right_lane


def generate_lane_and_drivable_masks(
    lanes: Sequence[Sequence[int]],
    h_samples: Sequence[int],
    orig_w: int = ORIG_WIDTH,
    orig_h: int = ORIG_HEIGHT,
    target_w: int = TARGET_WIDTH,
    target_h: int = TARGET_HEIGHT,
    clip_id: str | None = None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Generate binary lane and ego-drivable masks at (target_h, target_w).

    Args:
        lanes: TuSimple `lanes` list of x-coordinate lists (-2 for missing).
        h_samples: TuSimple `h_samples` list of y-coordinates.
        orig_w: Source image width (1280 for TuSimple).
        orig_h: Source image height (720 for TuSimple).
        target_w: Output mask width (320).
        target_h: Output mask height (180).
        clip_id: Optional identifier used when logging missing ego boundaries.

    Returns:
        lane_mask: uint8 binary mask of shape (target_h, target_w) with values in {0, 1}.
        drivable_mask: uint8 binary mask of shape (target_h, target_w) with values in {0, 1}.
        ego_found: True if both ego-lane boundaries were found, False otherwise.
    """
    parsed_lanes = _extract_valid_lanes(
        lanes=lanes,
        h_samples=h_samples,
        orig_w=orig_w,
        orig_h=orig_h,
        target_w=target_w,
        target_h=target_h,
    )

    lane_canvas = np.zeros((target_h, target_w), dtype=np.uint8)
    for pts in parsed_lanes:
        poly = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(lane_canvas, [poly], isClosed=False, color=1, thickness=1, lineType=cv2.LINE_8)

    kernel = np.ones((3, 3), dtype=np.uint8)
    lane_mask = cv2.dilate(lane_canvas, kernel, iterations=1)
    lane_mask = (lane_mask > 0).astype(np.uint8)

    drivable_mask = np.zeros((target_h, target_w), dtype=np.uint8)
    ego_pair = _find_ego_boundaries(parsed_lanes, target_w=target_w, target_h=target_h)
    if ego_pair is None:
        logger.warning(
            "Ego-lane boundaries not found for clip '%s'; leaving drivable mask empty.",
            clip_id or "unknown",
        )
        return lane_mask, drivable_mask, False

    left_lane, right_lane = ego_pair
    y_top = max(float(left_lane[0, 1]), float(right_lane[0, 1]))
    y_bot = min(float(left_lane[-1, 1]), float(right_lane[-1, 1]))

    # Extend down to image bottom along the last slope if lanes terminate near bottom
    ys = np.linspace(y_top, y_bot, num=32, dtype=np.float32)
    left_x = np.interp(ys, left_lane[:, 1], left_lane[:, 0])
    right_x = np.interp(ys, right_lane[:, 1], right_lane[:, 0])

    # Ensure left <= right at each row to avoid self-intersecting bowtie polygons
    valid = right_x >= left_x
    if int(valid.sum()) < 2:
        logger.warning(
            "Degenerate ego-lane polygon for clip '%s'; leaving drivable mask empty.",
            clip_id or "unknown",
        )
        return lane_mask, drivable_mask, False

    ys = ys[valid]
    left_x = left_x[valid]
    right_x = right_x[valid]

    left_poly = np.stack([left_x, ys], axis=1)
    right_poly = np.stack([right_x[::-1], ys[::-1]], axis=1)
    polygon = np.round(np.concatenate([left_poly, right_poly], axis=0)).astype(np.int32)
    cv2.fillPoly(drivable_mask, [polygon], color=1)
    drivable_mask = (drivable_mask > 0).astype(np.uint8)

    return lane_mask, drivable_mask, True

