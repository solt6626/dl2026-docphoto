#!/usr/bin/env python3
"""The out-of-fold RMSE of one experiment, or of an ensemble of several: *_val.csv pooled, eval_ok rows.

    python scripts/oof.py models/<experiment>                 # one experiment: its four folds
    python scripts/oof.py models/<a> models/<b> models/<c>    # the average of their predictions

Prints one RMSE per fold and the pooled one, the numbers that go into
EXPERIMENTS.md. With several folders, each photograph's prediction is the mean
of the experiments' predictions for it, as src/predict.py averages several
checkpoints; every experiment must have predicted every photograph.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config
from src.data import assign_folds, train_table


def rmse(d: pd.DataFrame) -> float:
    return float(np.sqrt(np.mean((d["usability"] - d["pred"]) ** 2)))


def predictions(folder: Path) -> pd.DataFrame:
    files = sorted(folder.glob("*_val.csv"))
    if len(files) != 4:
        raise SystemExit(f"{folder}: {len(files)} *_val.csv files, expected one per fold (4)")
    return pd.concat([pd.read_csv(f) for f in files]).set_index("image_id")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folders", nargs="+", type=Path)
    a = ap.parse_args()
    runs = [predictions(f) for f in a.folders]
    res = runs[0][["usability", "eval_ok", "family"]].copy()
    res["pred"] = np.mean([r.loc[res.index, "pred"].to_numpy() for r in runs], axis=0)
    cfg = load_config()
    df = train_table(cfg)
    res["fold"] = pd.Series(assign_folds(df, "group_strict", 4), index=df["image_id"]).loc[res.index]
    ok = res[res["eval_ok"] == 1]
    per_fold = "  ".join(f"fold {k} {rmse(ok[ok['fold'] == k]):.4f}" for k in range(4))
    name = " + ".join(f.name for f in a.folders)
    print(f"{per_fold}  OOF {rmse(ok):.4f} on {len(ok)}  {name}")


if __name__ == "__main__":
    main()
