"""Second targets, for training only: what was printed on the page and what the human raters saw.

With `train.aux` > 0 the network gets a second head beside the usability one
(src/model.py), on the same pooled features, that predicts
  * size_pt, the font size (standardised),
  * font, family and lang: which of the 8 fonts, 5 page kinds and 2 languages,
  * for the 669 photographs people rated (train_consensus.csv): mean_cal, the
    raters' mean after removing each one's harshness (standardised), and the
    fraction of raters who ticked each of the 8 defects.
The training loss is the usability loss plus `train.aux` times the mean of
these terms; a photograph nobody rated adds nothing to the rating terms.
Prediction reads only the usability: the second head is there to point the
features at what the character error rate depends on (small text, the font,
what a person calls blurry), and is never used for the answer.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

CLASSES = {
    "font": ("DVMono", "DVSans", "DVSansC", "DVSerif", "DVSerifC", "LBMono", "LBSans", "LBSerif"),
    "family": ("prose", "receipt", "sparse", "table", "twocol"),
    "lang": ("en", "hu"),
}
DEFECTS = ("blur", "glare", "shadow", "skew", "cropped", "low_light", "low_resolution", "other")
# the targets' columns: size_pt, mean_cal, the defects, then one class number per entry of CLASSES
N_TARGETS = 2 + len(DEFECTS) + len(CLASSES)
# the head's outputs: size_pt, mean_cal, a logit per defect, then a logit per class
N_OUTPUTS = 2 + len(DEFECTS) + sum(len(c) for c in CLASSES.values())


def aux_targets(cfg: dict, rows: pd.DataFrame) -> np.ndarray:
    """(N, N_TARGETS) for rows of train.csv; NaN in the rating columns of photographs nobody rated.

    The two numbers are standardised with these rows' own mean and standard
    deviation, so that their squared errors start near 1 like the other terms.
    """
    rated = pd.read_csv(Path(cfg["data"]["raw"]) / "train_consensus.csv").set_index("image_id")
    r = rated.reindex(rows["image_id"])
    cols = [(rows["size_pt"] - rows["size_pt"].mean()) / rows["size_pt"].std(),
            (r["mean_cal"] - r["mean_cal"].mean()) / r["mean_cal"].std()]
    cols += [r[f"defect_{d}"] for d in DEFECTS]
    cols += [rows[k].map({c: i for i, c in enumerate(v)}) for k, v in CLASSES.items()]
    out = np.column_stack([np.asarray(c, np.float32) for c in cols])
    assert not np.isnan(out[:, [0] + list(range(2 + len(DEFECTS), N_TARGETS))]).any(), "unknown size, font, family or lang"
    return out


def aux_loss(out: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """The mean of the terms: MSE for the two numbers, cross-entropy for the defects and for each class.

    `out` is the head's (N, N_OUTPUTS), `t` the (N, N_TARGETS) of aux_targets.
    A term with no rated photograph in the batch is left out of the mean.
    """
    out, t = out.float(), t.float()
    terms = [F.mse_loss(out[:, 0], t[:, 0])]
    ok = ~torch.isnan(t[:, 1])
    if ok.any():
        nd = 2 + len(DEFECTS)
        terms += [F.mse_loss(out[ok, 1], t[ok, 1]),
                  F.binary_cross_entropy_with_logits(out[ok, 2:nd], t[ok, 2:nd])]
    k, j = 2 + len(DEFECTS), 2 + len(DEFECTS)
    for classes in CLASSES.values():
        terms.append(F.cross_entropy(out[:, k:k + len(classes)], t[:, j].long()))
        k, j = k + len(classes), j + 1
    return torch.stack(terms).mean()
