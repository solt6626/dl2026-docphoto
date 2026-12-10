"""Write the flattened pages: every photograph cropped to its page and seen square on (src/page.py).

    python -m src.pages --config configs/vit_b_dinov3_page_ink_aug.yaml

For each training and test photograph: Segment Anything finds the page on a
1024 px copy, the corners are scaled to the original (up to 2048 px), the page
is warped out of the original at about its own resolution, and the result is
shrunk with area averaging to `data.cache_size` on the long side, like the
plain cache of src/prepare.py. When no page is found, the whole photograph is
used, turned to portrait. `pages_<split>.csv` beside the images records the
corners and how sure the finder was. Training and test photographs go through
the same code, one photograph at a time. Idempotent: files already there are
skipped (all or nothing per split). Needs a GPU for reasonable speed (about 0.2 s per photograph).
`data.page_ink` sets how the page is chosen among SAM's masks (src/page.py).

When `pages_<split>.csv` is already there (from a run with another
`cache_size`), its corners are reused and only the warp runs, on the CPU: the
same pages, cut at another resolution. `cache_size: 2048` keeps every page at
the resolution it has in the original photograph.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from src.config import load_config
from src.data import cache_path, test_table, train_table
from src.page import SamPageFinder, flatten_page

DETECT = 1024          # long side of the copy SAM looks at


def _load(path: Path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    s = min(1.0, DETECT / max(h, w))
    small = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
    return img, cv2.cvtColor(small, cv2.COLOR_BGR2RGB), s


def _save(img, quad, dst: Path, size: int) -> None:
    page = flatten_page(img, quad)
    h, w = page.shape[:2]
    s = size / max(h, w)
    if s < 1:
        page = cv2.resize(page, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), page, [cv2.IMWRITE_JPEG_QUALITY, 95])


def _recut(src: Path, row, dst: Path, size: int) -> None:
    """The page again from the original, with the corners a previous run found (none: the whole photograph)."""
    quad = (np.array([[row[f"x{k}"], row[f"y{k}"]] for k in range(4)], np.float32)
            if row["found"] else None)
    _save(cv2.imread(str(src), cv2.IMREAD_COLOR), quad, dst, size)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True, help="a config whose data.work is the page cache")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    cfg = load_config(a.config)
    raw, size = Path(cfg["data"]["raw"]), cfg["data"]["cache_size"]
    finder = None

    for split, df in (("train", train_table(cfg)), ("test", test_table(cfg))):
        table = Path(cfg["data"]["work"]) / f"pages_{split}.csv"
        if table.exists():          # corners found before: cut the pages again at this cache_size
            ids = [i for i in df["image_id"] if not cache_path(cfg, split, i).exists()]
            print(f"{split}: {len(df)} photographs, {len(ids)} to cut from the corners in {table}", flush=True)
            known = pd.read_csv(table).set_index("image_id")
            with ThreadPoolExecutor(a.workers) as pool:
                list(pool.map(lambda i, sp=split: _recut(raw / sp / f"{i}.jpg", known.loc[i],
                                                         cache_path(cfg, sp, i), size), ids))
            continue
        if finder is None:
            finder = SamPageFinder("cuda" if torch.cuda.is_available() else "cpu", cfg["data"].get("page_ink", 0.0))
        ids = list(df["image_id"])
        print(f"{split}: {len(df)} photographs, {len(ids)} to flatten", flush=True)
        rows = []
        with ThreadPoolExecutor(a.workers) as pool:
            saves = []
            for start in range(0, len(ids), 32):          # 32 originals in memory at a time
                chunk = ids[start:start + 32]
                loads = list(pool.map(lambda i, sp=split: _load(raw / sp / f"{i}.jpg"), chunk))
                for f in saves:                            # the previous chunk's pages are written
                    f.result()
                saves = []
                for i, (img, small, s) in zip(chunk, loads, strict=True):
                    with torch.no_grad():
                        quad, info = finder(small)
                    if quad is not None:
                        quad = quad / s                    # back to the original photograph's pixels
                    rows.append({"image_id": i, "found": quad is not None, **info,
                                 **({f"{c}{k}": float(quad[k][j]) for k in range(4) for j, c in enumerate("xy")}
                                    if quad is not None else {})})
                    saves.append(pool.submit(_save, img, quad, cache_path(cfg, split, i), size))
                if (start // 32) % 8 == 7:
                    print(f"  {start + len(chunk)}/{len(ids)}", flush=True)
            for f in saves:
                f.result()
        if rows:
            pd.DataFrame(rows).to_csv(table, index=False)
            found = sum(r["found"] for r in rows)
            print(f"  page found in {found}/{len(rows)}; -> {table}", flush=True)


if __name__ == "__main__":
    main()
