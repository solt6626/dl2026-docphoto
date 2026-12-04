"""How much each training photograph looks like the test photographs: a train-vs-test classifier.

    python -m src.testlike --config configs/<a config with features>.yaml

The 31 measurements of src/features.py (sharpness, contrast, colour, size, ...)
of all training and test photographs go into a gradient-boosted classifier
that tells the two sets apart; every photograph's probability of being a test
one comes from the folds it was not trained on (5-fold cross_val_predict).
No label of any photograph is used, only which set it is in: the same footing
as pretraining on the test photographs, which the rules allow. The training
photographs' probabilities go to testlike_train.csv beside the measurements
(the config's data.work, e.g. configs/reference.yaml), and `train.test_like`
(src/train.py) turns them into sampling weights.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.config import load_config
from src.features import features_path


def test_like_weights(spec: dict, image_ids) -> np.ndarray:
    """Sampling weights for training photographs: (p / (1 - p)) ** power, mean 1, capped at `cap`.

    p / (1 - p) is how much likelier the photograph is under the test
    photographs' distribution than under the training ones' (importance
    weighting for covariate shift). The power (0.5: the square root) and the
    cap temper it: the classifier tells the sets apart almost perfectly, so
    the raw ratio would put most of the weight on a few dozen photographs.
    `spec` is train.test_like: {file, power, cap}.
    """
    p = pd.read_csv(spec["file"], index_col=0).iloc[:, 0].loc[list(image_ids)].clip(1e-4, 1 - 1e-4).values
    w = (p / (1 - p)) ** spec.get("power", 0.5)
    w = w / w.mean()
    for _ in range(20):                     # cap, renormalise, until the cap holds
        w = np.minimum(w, spec.get("cap", 10.0))
        w = w / w.mean()
    return w.astype(np.float64)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    a = pd.read_csv(features_path(cfg, "train")).set_index("image_id")
    b = pd.read_csv(features_path(cfg, "test")).set_index("image_id")
    cols = [c for c in a.columns if c in b.columns]
    x = pd.concat([a[cols], b[cols]]).values
    y = np.r_[np.zeros(len(a)), np.ones(len(b))]
    p = cross_val_predict(HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0), x, y,
                          cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    out = features_path(cfg, "train").with_name("testlike_train.csv")
    pd.Series(p[:len(a)], index=a.index, name="p_test").to_csv(out)
    print(f"{len(a)} training photographs -> {out}; mean p {p[:len(a)].mean():.3f}, "
          f"above 0.5: {(p[:len(a)] > 0.5).sum()}")


if __name__ == "__main__":
    main()
