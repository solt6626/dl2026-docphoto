"""Predict the test photographs and write a submission.

    python -m src.predict models/reference/smallcnn_768_foldall_seed42.pt
    python -m src.predict a.pt b.pt c.pt --out submissions/ensemble.csv

With several checkpoints the predictions are averaged; a checkpoint given
twice counts twice (it is run once). Every photograph is
predicted on its own; nothing about one test image influences another (rule
"one image in, one prediction out").
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from src.data import TARGET, Photos, cache_path, test_table, views
from src.evaluate import predict, predict_views
from src.features import load_features
from src.model import feature_names, load_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser(description="Write a submission from one or more checkpoints")
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--out", default="submissions/reference.csv")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    counts: dict[str, int] = {}          # a checkpoint given twice counts twice, but is run once
    for ck in a.checkpoints:
        counts[ck] = counts.get(ck, 0) + 1

    preds, weights, sub = [], [], None
    for ck, n in counts.items():
        weights.append(n)
        model, cfg = load_checkpoint(ck)
        sub = test_table(cfg)
        paths = [cache_path(cfg, "test", i) for i in sub["image_id"]]
        missing = [p for p in paths if not p.exists()]
        if missing:
            raise SystemExit(f"{len(missing)} test photographs are not resized yet; "
                             f"run python -m src.prepare first")
        names = feature_names(cfg)
        extra = load_features(cfg, "test", sub["image_id"], names) if names else None
        ds = Photos(paths, size=cfg["data"]["image_size"], extra=extra, colour=cfg["data"].get("colour", False),
                    tiles=cfg["data"].get("tiles", 0), overview=cfg["data"].get("overview", False))
        if cfg["train"].get("tta"):      # the mean over the flips and turns the model was trained with
            preds.append(predict_views(model, ds, views(cfg["data"]["image_size"]), a.batch_size, a.workers,
                                       cfg["train"]["amp"]))
        else:
            dl = DataLoader(ds, batch_size=a.batch_size, num_workers=a.workers)
            preds.append(predict(model, dl, cfg["train"]["amp"]))
        print(f"{ck} (x{n}): mean {preds[-1].mean():.4f}, sd {preds[-1].std():.4f}")

    sub[TARGET] = np.clip(np.average(preds, axis=0, weights=weights), 0, 1).round(5)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out, index=False)
    print(f"{len(sub)} rows -> {out}")


if __name__ == "__main__":
    main()
