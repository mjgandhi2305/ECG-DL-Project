"""Losses for the 2-channel output."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def weighted_bce(logits: torch.Tensor, target: torch.Tensor, pos_weight: float) -> torch.Tensor:
    """BCE on soft targets, with extra weight on (soft) positives to offset the
    ~1% positive rate of the 1-px curve."""
    w = 1.0 + pos_weight * target
    return (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * w).sum() / w.sum()


def soft_dice(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    p = torch.sigmoid(logits)
    inter = (p * target).sum(dim=(-2, -1))
    den = p.sum(dim=(-2, -1)) + target.sum(dim=(-2, -1))
    return (1 - (2 * inter + eps) / (den + eps)).mean()


def seg_loss(logits: torch.Tensor, target: torch.Tensor, curve_pos_weight: float = 20.0,
             stroke_weight: float = 0.5) -> tuple[torch.Tensor, dict]:
    logits = logits.float()
    l_curve = weighted_bce(logits[:, 0], target[:, 0], curve_pos_weight) + 0.5 * soft_dice(logits[:, 0], target[:, 0])
    l_stroke = F.binary_cross_entropy_with_logits(logits[:, 1], target[:, 1]) + soft_dice(logits[:, 1], target[:, 1])
    total = l_curve + stroke_weight * l_stroke
    return total, {"curve": l_curve.item(), "stroke": l_stroke.item()}
