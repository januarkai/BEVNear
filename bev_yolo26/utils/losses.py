from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def _reduce_sample_loss(loss: Tensor, valid: Tensor | None) -> Tensor:
    if loss.ndim > 1:
        loss = loss.flatten(1).mean(dim=1)
    if valid is None:
        return loss.mean()
    valid = valid.float().view(-1)
    valid_sum = valid.sum().clamp_min(1.0)
    return (loss * valid).sum() / valid_sum


def dice_loss(logits: Tensor, targets: Tensor, valid: Tensor | None = None) -> Tensor:
    probabilities = torch.sigmoid(logits)
    probabilities = probabilities.flatten(1)
    targets = targets.flatten(1)
    intersection = (probabilities * targets).sum(dim=1)
    denominator = probabilities.sum(dim=1) + targets.sum(dim=1)
    loss = 1.0 - ((2.0 * intersection + 1.0) / (denominator + 1.0))
    return _reduce_sample_loss(loss, valid)


def drivable_area_loss(logits: Tensor, targets: Tensor, valid: Tensor) -> Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    return _reduce_sample_loss(bce, valid) + dice_loss(logits, targets, valid)


def lane_line_loss(logits: Tensor, targets: Tensor, valid: Tensor, gamma: float = 2.0) -> Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probabilities = torch.sigmoid(logits)
    pt = torch.where(targets > 0.5, probabilities, 1.0 - probabilities)
    focal = ((1.0 - pt) ** gamma) * bce
    return _reduce_sample_loss(focal, valid) + dice_loss(logits, targets, valid)


def geometry_loss(predictions: Tensor, targets: Tensor, valid: Tensor) -> Tensor:
    error = F.smooth_l1_loss(predictions, targets, reduction="none").mean(dim=1)
    return _reduce_sample_loss(error, valid)
