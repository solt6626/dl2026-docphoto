"""The optimiser's parameter groups and the learning-rate schedule (lab 4)."""
from __future__ import annotations

import math

import torch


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


def param_groups(model: torch.nn.Module, weight_decay: float, lr: float,
                 head_lr_mult: float = 1.0, layer_decay: float | None = None) -> list[dict]:
    """Weight decay on the convolution and linear weights only, not on biases and norms (lab 4).

    Tensors with more than one dimension are convolution kernels and linear
    weight matrices; the one-dimensional ones are biases and the BatchNorm
    scales and shifts. Pulling those towards zero would only fight the
    normalisation, so they get no decay.

    The new head (parameters named `head.*`, and `aux_head.*` with `train.aux`)
    learns at `head_lr_mult` times the rate of the rest. A pretrained backbone
    should only be nudged, but the head starts from nothing.

    `layer_decay` (a pretrained backbone only) gives each layer of the backbone
    `layer_decay` times the rate of the layer above it, timm's layer-wise decay:
    the last block learns at nearly `lr`, the first layers, the most general
    ones, barely move. The layers are the backbone's own grouping (its blocks).
    """
    if layer_decay:
        from timm.optim import param_groups_layer_decay
        groups = [{"params": g["params"], "weight_decay": g["weight_decay"], "lr": lr * g["lr_scale"]}
                  for g in param_groups_layer_decay(model.backbone, weight_decay, layer_decay=layer_decay)]
        head: dict[bool, list] = {}
        for name, p in model.named_parameters():
            if not name.startswith("backbone."):
                head.setdefault(p.ndim > 1, []).append(p)
        return [{**g, "head": False} for g in groups] + [
            {"params": ps, "weight_decay": weight_decay if decay else 0.0, "lr": lr * head_lr_mult, "head": True}
            for decay, ps in head.items()]
    groups: dict[tuple[bool, bool], list] = {}
    for name, p in model.named_parameters():
        groups.setdefault((name.startswith(("head.", "aux_head.")), p.ndim > 1), []).append(p)
    return [{"params": ps, "weight_decay": weight_decay if decay else 0.0,
             "lr": lr * (head_lr_mult if head else 1.0), "head": head}
            for (head, decay), ps in groups.items()]


@torch.no_grad()
def pull_to_start(opt: torch.optim.Optimizer, start: dict, strength: float) -> None:
    """L2-SP (Li et al., 2018) in decoupled form: every backbone weight moves back towards its pretrained value.

    Like AdamW's weight decay, but towards the starting point instead of
    zero: after each step a parameter loses `lr * strength` of its distance
    from where it started. Fine-tuning can still move it, but drifting far
    from the pretrained features costs more the further it goes.
    """
    for g in opt.param_groups:
        if g.get("head"):
            continue
        for p in g["params"]:
            p.add_(start[p] - p, alpha=g["lr"] * strength)
