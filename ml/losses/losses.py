"""Loss functions for LumiDrive:
L_total = 1.5 * L_lane + 1.0 * L_driv + 0.6 * L_CTC + 0.4 * L_temp
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Multi-class focal loss with per-class alpha weights and focusing parameter gamma."""

    def __init__(self, gamma: float = 2.0, class_weights: tuple[float, float] = (0.25, 0.75)) -> None:
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weights", torch.tensor(class_weights, dtype=torch.float32))

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Compute unweighted per-pixel cross-entropy, then modulate with (1 - pt)^gamma * alpha
        ce = F.cross_entropy(logits, target, reduction="none")
        pt = torch.exp(-ce)
        alpha = self.weights.to(device=logits.device, dtype=logits.dtype)[target]
        loss = alpha * ((1.0 - pt) ** self.gamma) * ce
        return loss.mean()


class DiceLoss(nn.Module):
    """Soft binary Dice loss on foreground class-1 probabilities."""

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=1)[:, 1]
        target_f = target.float()
        dims = (1, 2)
        intersection = (probs * target_f).sum(dim=dims)
        union = probs.sum(dim=dims) + target_f.sum(dim=dims)
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return (1.0 - dice).mean()


class CrossTaskConsistencyLoss(nn.Module):
    """Penalize lane probabilities falling outside a 11x11 dilated drivable region."""

    def __init__(self, kernel_size: int = 11) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2

    def forward(self, lane_logits: torch.Tensor, drivable_logits: torch.Tensor) -> torch.Tensor:
        p_lane = F.softmax(lane_logits, dim=1)[:, 1:2]
        p_driv = F.softmax(drivable_logits, dim=1)[:, 1:2]
        d_hat = F.max_pool2d(p_driv, kernel_size=self.kernel_size, stride=1, padding=self.padding)
        return (p_lane * (1.0 - d_hat)).mean()


class TemporalConsistencyLoss(nn.Module):
    """L1 between current lane probabilities and detached previous-window lane probabilities."""

    def forward(
        self,
        curr_lane_logits: torch.Tensor,
        prev_lane_logits: torch.Tensor,
    ) -> torch.Tensor:
        p_curr = F.softmax(curr_lane_logits, dim=1)[:, 1]
        # Explicitly detach previous window predictions so gradients flow only through current window
        p_prev = F.softmax(prev_lane_logits.detach(), dim=1)[:, 1].detach()
        return F.l1_loss(p_curr, p_prev)


class LumiDriveLoss(nn.Module):
    """Composite LumiDrive loss combining lane, drivable, CTC, and temporal terms."""

    def __init__(
        self,
        use_consistency_loss: bool = True,
        use_temporal_loss: bool = True,
        w_lane: float = 1.5,
        w_driv: float = 1.0,
        w_ctc: float = 0.6,
        w_temp: float = 0.4,
    ) -> None:
        super().__init__()
        self.use_consistency_loss = use_consistency_loss
        self.use_temporal_loss = use_temporal_loss
        self.w_lane = w_lane
        self.w_driv = w_driv
        self.w_ctc = w_ctc
        self.w_temp = w_temp

        self.lane_focal = FocalLoss(gamma=2.0, class_weights=(0.25, 0.75))
        self.dice = DiceLoss(smooth=1.0)
        self.ctc_loss = CrossTaskConsistencyLoss(kernel_size=11)
        self.temp_loss = TemporalConsistencyLoss()

    def forward(
        self,
        lane_logits: torch.Tensor,
        drivable_logits: torch.Tensor,
        lane_target: torch.Tensor,
        drivable_target: torch.Tensor,
        prev_lane_logits: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        l_lane = self.lane_focal(lane_logits, lane_target) + self.dice(lane_logits, lane_target)
        l_driv = F.cross_entropy(drivable_logits, drivable_target) + self.dice(drivable_logits, drivable_target)

        total = self.w_lane * l_lane + self.w_driv * l_driv

        if self.use_consistency_loss:
            l_ctc = self.ctc_loss(lane_logits, drivable_logits)
            total = total + self.w_ctc * l_ctc
        else:
            l_ctc = lane_logits.new_zeros(())

        if self.use_temporal_loss and prev_lane_logits is not None:
            l_temp = self.temp_loss(lane_logits, prev_lane_logits)
            total = total + self.w_temp * l_temp
        else:
            l_temp = lane_logits.new_zeros(())

        return {
            "loss": total,
            "l_lane": l_lane.detach(),
            "l_driv": l_driv.detach(),
            "l_ctc": l_ctc.detach(),
            "l_temp": l_temp.detach(),
        }

