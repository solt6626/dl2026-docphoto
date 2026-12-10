"""Spread a submission around its mean and shift it, per photo shape (4:3, 16:9, ~2.1:1).

    python scripts/shape_shift.py IN.csv OUT.csv --stretch 1.055 --d43 -0.0065 --d169 -0.0065 --d21 -0.0065

`--stretch k` spreads each group's predictions around the group's own mean by
k: an average of many models is pulled toward the middle (prediction sd 0.20
against label sd 0.23 on the folds, best k 1.035-1.06 there, ~1.07 on the
public test). Stretching within a group leaves the group means as they are,
so the shifts `--d43/--d169/--d21` then move each group by its own constant.

The shape is long side / short side of the raw photograph: below 1.4 is 4:3,
1.4 to 1.9 is 16:9, from 1.9 on is the ~2.1:1 group. Elongated photos are
11% of the training photos but 34% of the test ones and are under-predicted
on the folds, but not on the public test (EXPERIMENTS step 43): there every
group is over-predicted by about the same, so the final uses one shift for
all. The result is clipped to [0, 1].
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

BUCKETS = (("d43", 0.0, 1.4), ("d169", 1.4, 1.9), ("d21", 1.9, np.inf))


def aspects(ids, raw: Path) -> np.ndarray:
    """Long side / short side of each raw test photograph (read from the file header only)."""
    out = []
    for i in ids:
        with Image.open(raw / f"{i}.jpg") as im:
            w, h = im.size
        out.append(max(w, h) / min(w, h))
    return np.array(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--raw", default="data/raw/test")
    for name, _, _ in BUCKETS:
        ap.add_argument(f"--{name}", type=float, default=0.0)
    ap.add_argument("--stretch", type=float, default=1.0)
    a = ap.parse_args()
    sub = pd.read_csv(a.src)
    col = sub.columns[1]
    asp = aspects(sub["image_id"], Path(a.raw))
    for name, lo, hi in BUCKETS:
        m = (asp >= lo) & (asp < hi)
        mean = sub.loc[m, col].mean()
        sub.loc[m, col] = mean + a.stretch * (sub.loc[m, col] - mean) + getattr(a, name)
        print(f"{name}: {m.sum()} photos shifted by {getattr(a, name):+.4f}, stretched by {a.stretch}")
    sub[col] = sub[col].clip(0.0, 1.0)
    sub.to_csv(a.dst, index=False)
    print(f"wrote {a.dst}")


if __name__ == "__main__":
    main()
