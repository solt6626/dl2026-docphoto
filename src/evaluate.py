"""Predictions for a loader of photographs, and the metric they are scored with."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.config import autocast, device
from src.loss import to_prediction


# Test-time augmentation: views of a photograph that have the same label. Each
# is a transformation of that one photograph only, so averaging over them
# keeps "one image in, one prediction out".
VIEWS = {
    "none": lambda x: x,
    "hflip": lambda x: x.flip(3),
    "rot180": lambda x: x.flip(2, 3),
    "vflip": lambda x: x.flip(2),
}


@torch.no_grad()
def predict(model: nn.Module, loader, amp: bool = True, tta=("none",)) -> np.ndarray:
    """Usability in [0, 1] for every photograph of the loader, in order, averaged over the `tta` views."""
    dev = device()
    model.to(dev).eval()
    out = []
    for x, _ in loader:
        x = x.to(dev, non_blocking=True)
        with autocast(dev, amp):
            p = torch.stack([to_prediction(model(VIEWS[v](x))) for v in tta]).mean(0)
        out.append(p.cpu())
    return torch.cat(out).numpy()


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))
