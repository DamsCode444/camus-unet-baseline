"""Explicit initialization, gradient clipping and dead-gradient diagnostics."""
import math
from torch import nn
import torch


def initialize_model(model, scheme="pytorch_default", output_gain=1.0):
    if scheme == "pytorch_default":
        return
    if scheme != "kaiming_relu" or not math.isfinite(output_gain) or output_gain <= 0:
        raise ValueError("Invalid initialization scheme or output gain")
    for layer in model.modules():
        if isinstance(layer, nn.Conv2d):
            if layer is model.output:
                nn.init.xavier_uniform_(layer.weight, gain=output_gain)
            else:
                nn.init.kaiming_normal_(layer.weight, mode="fan_in", nonlinearity="relu")
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)


def clip_gradients(parameters, max_norm=None):
    limit = float("inf") if max_norm is None else float(max_norm)
    if limit <= 0 or math.isnan(limit):
        raise ValueError("max_grad_norm must be positive")
    return torch.nn.utils.clip_grad_norm_(parameters, limit, error_if_nonfinite=True)


class ZeroGradientGuard:
    def __init__(self, patience=3):
        self.patience = int(patience)
        if self.patience < 0:
            raise ValueError("zero_gradient_patience cannot be negative")
        self.consecutive = 0

    def observe(self, norm, loss):
        # A genuinely zero loss can legitimately have zero gradients.
        self.consecutive = self.consecutive + 1 if norm == 0.0 and loss > 1e-6 else 0
        if self.patience and self.consecutive >= self.patience:
            raise FloatingPointError(
                f"Zero gradients for {self.consecutive} consecutive optimizer updates "
                "with nonzero loss; possible softmax saturation or disconnected gradients. "
                "Stop and inspect this run instead of continuing collapsed training.")
