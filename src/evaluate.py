"""Predictions for a loader of photographs (also averaged over test-time views), and the metric they are scored with."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import autocast, device
from src.loss import to_prediction


@torch.no_grad()
def predict(model: nn.Module, loader, amp: bool = True) -> np.ndarray:
    """Usability in [0, 1] for every photograph of the loader, in order."""
    dev = device()
    model.to(dev).eval()
    out = []
    for x, e, _ in loader:
        with autocast(dev, amp):
            out.append(to_prediction(model(x.to(dev, non_blocking=True), e.to(dev, non_blocking=True))).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def predict_views(model: nn.Module, dataset, views: list[int], batch_size: int, workers: int,
                  amp: bool = True) -> np.ndarray:
    """The mean prediction over test-time views of a dataset (src/data.py: flips and turns, no resampling)."""
    out = []
    for k in views:
        dataset.view = k
        out.append(predict(model, DataLoader(dataset, batch_size=batch_size, num_workers=workers), amp))
    dataset.view = 0
    return np.mean(out, axis=0)


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))
