"""Multi-task objective: masked speed regression + weighted congestion CE."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiTaskLoss(nn.Module):
    """``L = lambda_speed * L_speed + lambda_class * L_class``.

    ``L_speed`` is a masked Smooth-L1 on standardized speed and ``L_class`` a
    class-weighted cross-entropy with ``ignore_index=-1`` (unobserved cells).
    The weights are selected on validation data only.
    """

    def __init__(self, lambda_speed: float = 1.0, lambda_class: float = 0.5,
                 class_weights: Optional[torch.Tensor] = None, mode: str = "both",
                 speed_loss: str = "l1"):
        super().__init__()
        self.speed_loss = speed_loss
        self.lambda_speed = lambda_speed
        self.lambda_class = lambda_class
        self.mode = mode
        self.register_buffer("class_weights", class_weights if class_weights is not None
                             else torch.ones(1))

    def forward(self, speed_pred, speed_true, mask, logits, cls_true):
        zero = speed_pred.sum() * 0.0
        loss_speed = zero
        loss_class = zero
        if self.mode in {"both", "speed"} and mask.sum() > 0:
            diff = (speed_pred - speed_true) * mask
            if self.speed_loss == "l1":
                loss_speed = diff.abs().sum() / mask.sum().clamp_min(1.0)
            elif self.speed_loss == "mse":
                loss_speed = (diff ** 2).sum() / mask.sum().clamp_min(1.0)
            else:
                loss_speed = F.smooth_l1_loss(diff, torch.zeros_like(diff),
                                              reduction="sum") / mask.sum().clamp_min(1.0)
        if self.mode in {"both", "class"}:
            valid = cls_true >= 0
            if valid.any():
                w = self.class_weights if self.class_weights.numel() > 1 else None
                loss_class = F.cross_entropy(
                    logits[valid], cls_true[valid].clamp_min(0), weight=w,
                )
        total = self.lambda_speed * loss_speed + self.lambda_class * loss_class
        return total, {"loss_speed": float(loss_speed.detach()), "loss_class": float(loss_class.detach())}
