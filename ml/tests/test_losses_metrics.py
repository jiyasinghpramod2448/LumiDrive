"""Unit tests for Phase 3 losses (including L_temp detach) and evaluation metrics."""

from __future__ import annotations

import torch

from ml.eval.metrics import SegmentationAccumulator, compute_flicker_index
from ml.losses.losses import LumiDriveLoss, TemporalConsistencyLoss


def test_temporal_loss_detaches_previous_window() -> None:
    """L_temp must backpropagate ONLY through curr_lane_logits, never prev_lane_logits."""
    loss_fn = TemporalConsistencyLoss()
    curr_logits = torch.randn(2, 2, 32, 32, requires_grad=True)
    prev_logits = torch.randn(2, 2, 32, 32, requires_grad=True)

    loss = loss_fn(curr_logits, prev_logits)
    loss.backward()

    assert curr_logits.grad is not None
    assert float(curr_logits.grad.abs().sum()) > 0.0
    assert prev_logits.grad is None


def test_composite_loss_and_baseline_mode() -> None:
    """Verify composite L_total runs with and without L_temp / L_CTC."""
    lane_logits = torch.randn(2, 2, 180, 320, requires_grad=True)
    driv_logits = torch.randn(2, 2, 180, 320, requires_grad=True)
    prev_logits = torch.randn(2, 2, 180, 320, requires_grad=True)
    lane_target = torch.randint(0, 2, (2, 180, 320))
    driv_target = torch.randint(0, 2, (2, 180, 320))

    full_loss_fn = LumiDriveLoss(use_consistency_loss=True, use_temporal_loss=True)
    res_full = full_loss_fn(lane_logits, driv_logits, lane_target, driv_target, prev_logits)
    res_full["loss"].backward()

    assert float(res_full["l_ctc"]) >= 0.0
    assert float(res_full["l_temp"]) >= 0.0
    assert prev_logits.grad is None

    base_loss_fn = LumiDriveLoss(use_consistency_loss=True, use_temporal_loss=False, w_temp=0.0)
    res_base = base_loss_fn(lane_logits.detach(), driv_logits.detach(), lane_target, driv_target, None)
    assert float(res_base["l_temp"]) == 0.0


def test_flicker_index_and_segmentation_metrics() -> None:
    """Verify flicker index formula and IoU/F1/mIoU accumulator."""
    # Constant predictions across K=4 windows -> zero flicker
    const_probs = torch.full((2, 4, 10, 10), 0.7)
    fl_zero = compute_flicker_index(const_probs)
    assert torch.allclose(fl_zero, torch.zeros(2))

    # Alternating 0 and 1 across K=4 windows -> |P_{k+1} - P_k| = 1 everywhere -> flicker = 100.0
    alt_probs = torch.zeros((4, 10, 10))
    alt_probs[1::2] = 1.0
    fl_max = compute_flicker_index(alt_probs)
    assert abs(float(fl_max) - 100.0) < 1e-4

    acc = SegmentationAccumulator(("clear",))
    # Perfect predictions
    lane_logits = torch.zeros(1, 2, 4, 4)
    lane_logits[:, 0] = 5.0
    lane_logits[:, 1, :, :2] = 10.0  # left half predicted as lane
    lane_target = torch.zeros(1, 4, 4, dtype=torch.long)
    lane_target[:, :, :2] = 1

    driv_logits = lane_logits.clone()
    driv_target = lane_target.clone()
    acc.update("clear", lane_logits, driv_logits, lane_target, driv_target)
    acc.update_flicker("clear", 0.0)
    summary = acc.summarize()

    assert summary["overall"]["lane_iou"] == 100.0
    assert summary["overall"]["lane_f1"] == 100.0
    assert summary["overall"]["drivable_miou"] == 100.0
    assert summary["overall"]["flicker"] == 0.0

