"""The out-of-fold RMSE of one model or a weighted average of several, as in EXPERIMENTS.md.

    python scripts/oof.py models/vit_b_dinov3_page_ink_aug_soft
    python scripts/oof.py models/vit_b_dinov3:6 models/vit_b_dinov3_page_ink_aug_soft:6 models/vit_l_dinov3_aug:12

Each argument is a folder written by four fold runs of src.train (`--fold 0` to `3`, `--out <folder>`),
optionally with its weight after a colon (a checkpoint given w times in src.predict counts w times).
The four *_val.csv files of each folder are pooled; the predictions are averaged with the weights;
the RMSE leaves out the photographs with eval_ok = 0, like src.train's reported score.
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd


def folds(folder: str, seed: int) -> pd.DataFrame:
    files = sorted(glob.glob(str(Path(folder) / f"*_fold[0-3]_seed{seed}_val.csv")))
    if len(files) != 4:
        raise SystemExit(f"{folder}: {len(files)} fold files for seed {seed}, need 4 (run --fold 0 to 3)")
    return pd.concat(pd.read_csv(f).assign(fold=int(f.split("_fold")[1][0])) for f in files).set_index("image_id")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("models", nargs="+", help="folder[:weight]")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    parts = []
    for m in a.models:
        folder, _, w = m.rpartition(":")
        parts.append((folder, float(w)) if folder else (m, 1.0))
    runs = [(folds(f, a.seed), w) for f, w in parts]
    d = runs[0][0][["usability", "eval_ok", "fold"]].copy()
    d["pred"] = sum(w * r.loc[d.index, "pred"] for r, w in runs) / sum(w for _, w in runs)
    d = d[d["eval_ok"] == 1]
    e = (d["pred"] - d["usability"]) ** 2
    per_fold = " / ".join(f"{np.sqrt(e[d['fold'] == k].mean()):.4f}" for k in range(4))
    print(f"folds {per_fold}   out-of-fold {np.sqrt(e.mean()):.4f}   ({len(d)} photographs)")


if __name__ == "__main__":
    main()
