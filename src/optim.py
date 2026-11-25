"""The optimiser's parameter groups and the learning-rate schedule (lab 4)."""
from __future__ import annotations

import math

import torch


@torch.no_grad()
def update_ema(ema: torch.nn.Module, model: torch.nn.Module, decay: float, step: int) -> None:
    """Move the averaged copy `ema` a step towards the trained weights (`train.ema` is the decay).

    The average of the last few hundred steps' weights is a smoother point
    than the weights after the very last batch, which on 1400 photographs
    still jump with every step. The decay ramps up over the first steps, so
    that the average does not remember the random head. BatchNorm statistics
    are copied, not averaged.
    """
    d = min(decay, (1 + step) / (10 + step))
    for e, p in zip(ema.parameters(), model.parameters(), strict=True):
        e.lerp_(p, 1 - d)
    for e, b in zip(ema.buffers(), model.buffers(), strict=True):
        e.copy_(b)


def lr_at(step: int, total: int, warmup: float) -> float:
    """Linear warm-up, then a cosine down to zero; a factor on the base learning rate.

    `step` counts optimiser steps (batches), not epochs. The first `warmup`
    fraction of them ramps the factor from almost 0 to 1, so that the first,
    still random updates cannot throw the network far off; the rest follows
    half a cosine from 1 to 0, so that the last epoch makes only small changes
    and the final weights are a settled point rather than a random one.
    """
    w = max(1, int(total * warmup))
    if step < w:
        return (step + 1) / w
    return 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, total - w)))


def param_groups(model: torch.nn.Module, weight_decay: float, head_lr_mult: float = 1.0) -> list[dict]:
    """Weight decay on the convolution and linear weights only, not on biases and norms (lab 4).

    Tensors with more than one dimension are convolution kernels and linear
    weight matrices; the one-dimensional ones are biases and the BatchNorm
    scales and shifts. Pulling those towards zero would only fight the
    normalisation, so they get no decay. The new head (parameters named
    `head.*`) can learn `head_lr_mult` times faster than a pretrained
    backbone, which needs only small changes.
    """
    groups = []
    for is_head in (False, True):
        ps = [(n, p) for n, p in model.named_parameters() if n.startswith("head.") == is_head]
        mult = head_lr_mult if is_head else 1.0
        groups += [{"params": [p for _, p in ps if p.ndim > 1], "weight_decay": weight_decay, "lr_mult": mult},
                   {"params": [p for _, p in ps if p.ndim <= 1], "weight_decay": 0.0, "lr_mult": mult}]
    return [g for g in groups if g["params"]]
