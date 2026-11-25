"""The loss, and how the network's output becomes a prediction: one pair, kept in one file.

The network returns a raw number (a logit). `to_prediction` maps it into
[0, 1], the range of the label; `loss_fn` scores that prediction. Training
(train.py), the checks (scripts/sanity.py) and prediction (src/evaluate.py,
hence predict.py) all use these two, so if you change what the output means
(another activation, classes instead of a number, ...), change both here and
every part of the pipeline follows. Changing one without the other trains a
model whose predictions mean something else than what it was trained for,
and nothing raises an error.

With `train.aux_weight` > 0 the network has a second output, trained on the
human rating of the photograph (Practical 2, `mean_cal` scaled to [0, 1]),
where there is one: a second, independent view of the same image quality.
The label of a photograph is then the pair (usability, rating), the rating
NaN where nobody rated it. Only the first output is ever a prediction.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def to_prediction(out: torch.Tensor) -> torch.Tensor:
    """The network's raw output as usability in [0, 1]: the sigmoid, in full precision."""
    if out.ndim == 2:                   # (usability, human rating): the first is the prediction
        out = out[:, 0]
    return torch.sigmoid(out.float())


def loss_fn(out: torch.Tensor, y: torch.Tensor, aux_weight: float = 0.0) -> torch.Tensor:
    """MSE of the prediction against the label: the loss is the square of the metric (RMSE).

    With a second output, plus `aux_weight` times its MSE against the human
    rating, averaged over the photographs of the batch that have one.
    """
    if out.ndim == 1:
        return nn.functional.mse_loss(to_prediction(out), y)
    loss = nn.functional.mse_loss(to_prediction(out), y[:, 0])
    rated = ~torch.isnan(y[:, 1])
    if aux_weight and rated.any():
        aux = torch.sigmoid(out[rated, 1].float())
        loss = loss + aux_weight * nn.functional.mse_loss(aux, y[rated, 1])
    return loss
