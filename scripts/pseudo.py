#!/usr/bin/env python3
"""Pseudo-labels for the test photographs from a trained experiment, one file per checkpoint.

    python scripts/pseudo.py models/<experiment> [models/<another> ...]

Every checkpoint of the experiment(s) predicts every test photograph, with
the test-time views of its config, and models/<first experiment>/pseudo_fold<k>.csv
gets the mean over the experiments of the fold-k checkpoints' predictions
(k = 0..3, and `all`: the all-data checkpoints if there are any, otherwise
the mean of every fold checkpoint). A training run with `train.pseudo:
models/<experiment>` then adds the test photographs with the labels of its own
fold's file (src/train.py): the fold-k labels come from networks that never
saw fold k, so the fold's score stays honest.

The rules allow this (practices/README.md, section 2: the unlabelled test
images "for unsupervised or semi-supervised work: ... pseudo-labelling"): it
happens while training. At prediction time every photograph is still
predicted on its own.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from src.data import TARGET, dataset, test_table
from src.evaluate import predict
from src.model import load_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folders", nargs="+", type=Path)
    a = ap.parse_args()
    preds: dict[str, list[np.ndarray]] = {}
    sub = None
    for folder in a.folders:
        for ck in sorted(folder.glob("*_fold*_seed*.pt")):
            fold = re.search(r"_fold(\w+?)_seed", ck.name).group(1)
            model, cfg = load_checkpoint(ck)
            sub = test_table(cfg)
            dl = DataLoader(dataset(cfg, "test", sub["image_id"]), batch_size=8,
                            num_workers=cfg["train"]["num_workers"])
            p = predict(model, dl, cfg["train"]["amp"], cfg.get("predict", {}).get("tta", ["none"]))
            preds.setdefault(fold, []).append(p)
            print(f"{ck.name}: test mean {p.mean():.4f}, sd {p.std():.4f}", flush=True)
    if "all" not in preds:
        # no all-data checkpoint: the all-data run learns from the mean of the four fold networks
        preds["all"] = [np.mean([p for k, ps in preds.items() for p in ps], axis=0)]
    for fold, ps in sorted(preds.items()):
        out = a.folders[0] / f"pseudo_fold{fold}.csv"
        sub.assign(**{TARGET: np.mean(ps, axis=0).round(5)}).to_csv(out, index=False)
        print(f"{out}: mean of {len(ps)} checkpoint(s)")


if __name__ == "__main__":
    main()
