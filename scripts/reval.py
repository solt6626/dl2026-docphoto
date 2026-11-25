#!/usr/bin/env python3
"""Re-predict the held-out folds of a trained experiment with another config's `predict` section.

    python scripts/reval.py models/<trained> configs/<new>.yaml models/<new>

For a step that changes only the prediction (test-time views), not the
training: the four fold checkpoints of <trained> predict their own validation
folds as <new>.yaml says, and the *_val.csv files go into models/<new>.
Training does not read the `predict` section (src/train.py uses it only for
the validation predictions after the last epoch), so this gives exactly the
files `bash scripts/cv.sh configs/<new>.yaml models/<new>` would write,
without training the same four networks again. The config must differ from
the trained one in `predict` only; anything else is refused.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd
from torch.utils.data import DataLoader

from src.config import load_config
from src.data import TARGET, assign_folds, dataset, train_table
from src.evaluate import predict
from src.model import load_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("trained", type=Path)
    ap.add_argument("config")
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    new = load_config(a.config)
    a.out.mkdir(parents=True, exist_ok=True)
    for ck_path in sorted(a.trained.glob("*_fold[0-9]_seed*.pt")):
        model, cfg = load_checkpoint(ck_path)
        same = {k: v for k, v in cfg.items() if k != "predict"} == \
               {k: v for k, v in new.items() if k != "predict"} | {"seed": cfg["seed"]}
        if not same:
            raise SystemExit(f"{a.config} differs from {ck_path.name}'s config outside `predict`")
        df = train_table(cfg)
        df["fold"] = assign_folds(df, cfg["split"]["column"], cfg["split"]["n_folds"])
        k = int(ck_path.stem.split("_fold")[1].split("_")[0])
        va = df[df["fold"] == k]
        dl = DataLoader(dataset(cfg, "train", va["image_id"]), batch_size=8,
                        num_workers=cfg["train"]["num_workers"])
        p = predict(model, dl, cfg["train"]["amp"], new.get("predict", {}).get("tta", ["none"]))
        stem = ck_path.stem
        va[["image_id", TARGET, "eval_ok", "family"]].assign(pred=p).to_csv(a.out / f"{stem}_val.csv", index=False)
        print(f"{stem}: re-predicted fold {k}")
    # the checkpoints themselves are unchanged: the new folder points at them
    (a.out / "TRAINED_IN.txt").write_text(f"checkpoints: {a.trained}\n", encoding="utf-8")
    shutil.copy(a.config, a.out / Path(a.config).name)


if __name__ == "__main__":
    main()
