"""Frozen multiclass soft Dice plus deterministic, unweighted pixel cross-entropy."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class MulticlassDiceLoss(nn.Module):
    def __init__(self, include_background=True, smooth=1e-6):
        super().__init__()
        self.include_background = include_background
        self.smooth = float(smooth)

    def forward(self, logits, target):
        probabilities = torch.softmax(logits.float(), dim=1)
        truth = F.one_hot(target.long(), num_classes=4).permute(0, 3, 1, 2).float()
        intersection = (probabilities * truth).sum(dim=(2, 3))
        denominator = probabilities.sum(dim=(2, 3)) + truth.sum(dim=(2, 3))
        dice = (2 * intersection + self.smooth) / (denominator + self.smooth)
        if not self.include_background:
            dice = dice[:, 1:]
        return 1 - dice.mean()


def pixel_cross_entropy(logits, target):
    return -F.log_softmax(logits.float(), dim=1).gather(1, target[:, None]).mean()


class DiceCELoss(nn.Module):
    def __init__(self, include_background=True, smooth=1e-6, ce_weight=1.0):
        super().__init__()
        self.dice = MulticlassDiceLoss(include_background, smooth)
        self.ce_weight = float(ce_weight)
        if not math.isfinite(self.ce_weight) or self.ce_weight < 0:
            raise ValueError("CE weight must be finite and nonnegative")

    def components(self, logits, target):
        dice, ce = self.dice(logits, target), pixel_cross_entropy(logits, target)
        total = dice + self.ce_weight * ce
        return {"dice": dice, "ce": ce, "regional": total, "total": total}

    def forward(self, logits, target):
        return self.components(logits, target)["total"]


def create_loss(config):
    if config["name"] != "dice_ce":
        raise ValueError("This release supports the frozen Dice + Cross-Entropy loss")
    return DiceCELoss(**{k: v for k, v in config.items() if k != "name"})


def loss_with_components(criterion, logits, target):
    parts = criterion.components(logits, target)
    return parts["total"], {k: float(v.detach()) for k, v in parts.items() if k != "total"}
