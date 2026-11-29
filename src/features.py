"""Measurements of each photograph that the network cannot see: sharpness, contrast, size, compression.

The network sees the page shrunk to 768 px. These numbers are measured on the
original JPEG (up to 2048 px), where fine blur and JPEG noise are still there,
and they keep what the letterbox throws away: the original resolution and the
file's size per pixel. (Every photograph was saved at the same JPEG quality, so
the quantisation table says nothing and is not used.) Each photograph is measured on its own, the same way for
training and test photographs ("one image in, one prediction out").

    python -m src.features          # (also run by src.prepare) writes features_<split>.csv

Every value is already on a log or ratio scale; train.py standardises them
with the training photographs' mean and standard deviation, which the model
stores like its pixel statistics.
"""
from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from src.config import load_config

EPS = 1e-6
TILES = 8            # the page is cut into TILES x TILES tiles for the local sharpness numbers


def features_path(cfg: dict, split: str) -> Path:
    return Path(cfg["data"]["work"]) / f"features_{split}.csv"


def _log(x: float) -> float:
    return math.log(float(x) + EPS)


def _sharpness(g: np.ndarray) -> tuple[float, float]:
    """Variance of the Laplacian and mean squared Sobel gradient (Tenengrad) of a float32 grey image."""
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return float(lap.var()), float(np.mean(gx * gx + gy * gy))


def _spectrum_shares(g: np.ndarray, size: int = 1024) -> dict[str, float]:
    """Share of the spectral energy above 1/8 and 1/4 cycles per pixel, in a central crop at full resolution.

    Blur removes the high frequencies first, so these fall as the page gets blurrier.
    """
    h, w = g.shape
    s = min(size, h, w)
    top, left = (h - s) // 2, (w - s) // 2
    c = g[top:top + s, left:left + s]
    c = (c - c.mean()) * np.outer(np.hanning(s), np.hanning(s)).astype(np.float32)
    p = np.abs(np.fft.rfft2(c)) ** 2
    fy = np.fft.fftfreq(s)[:, None]
    fx = np.fft.rfftfreq(s)[None, :]
    r = np.sqrt(fx * fx + fy * fy)
    base = p[r > 0.02].sum() + EPS                 # leave out the page's large-scale shading
    return {"spec_share_8": _log(p[r > 0.125].sum() / base), "spec_share_4": _log(p[r > 0.25].sum() / base)}


def _noise_sigma(g: np.ndarray) -> float:
    """Immerkaer's estimate of the standard deviation of the pixel noise."""
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    h, w = g.shape
    return float(np.abs(cv2.filter2D(g, cv2.CV_32F, k)).sum() * math.sqrt(math.pi / 2) / (6 * (w - 2) * (h - 2)))


def photo_features(path: str | Path) -> dict[str, float]:
    path = Path(path)
    pil = Image.open(path)
    w, h = pil.size
    col = cv2.imread(str(path), cv2.IMREAD_COLOR)
    grey = cv2.cvtColor(col, cv2.COLOR_BGR2GRAY)
    g = grey.astype(np.float32)
    pct = np.percentile(grey, [1, 5, 50, 95, 99])

    f = {
        "log_megapixels": _log(w * h / 1e6),
        "aspect": max(w, h) / min(w, h),
        "log_bits_per_pixel": _log(path.stat().st_size * 8 / (w * h)),
        "grey_mean": float(g.mean()) / 255,
        "grey_std": float(g.std()) / 255,
        "grey_p1": pct[0] / 255, "grey_p5": pct[1] / 255, "grey_p50": pct[2] / 255,
        "grey_p95": pct[3] / 255, "grey_p99": pct[4] / 255,
        "grey_range": (pct[3] - pct[1]) / 255,
        "clip_white": float((grey >= 250).mean()),
        "clip_black": float((grey <= 5).mean()),
        "saturation": float(cv2.cvtColor(col, cv2.COLOR_BGR2HSV)[..., 1].mean()) / 255,
        "log_noise": _log(_noise_sigma(g)),
        "edge_density": float((cv2.Canny(grey, 50, 150) > 0).mean()),
    }
    # sharpness of the whole page at full, half and quarter resolution
    for s in (1, 2, 4):
        im = g if s == 1 else cv2.resize(g, (w // s, h // s), interpolation=cv2.INTER_AREA)
        lap, ten = _sharpness(im)
        f[f"log_lapvar_{s}"] = _log(lap)
        f[f"log_tenengrad_{s}"] = _log(ten)
    f["log_lapvar_per_contrast"] = _log(_sharpness(g)[0] / (g.var() + EPS))
    f.update(_spectrum_shares(g))

    # local sharpness: a partly blurred page can be fine on average. Tiles with
    # the most contrast are the ones with text on them; blank paper says nothing.
    th, tw = h // TILES, w // TILES
    lap_t, std_t = [], []
    for i in range(TILES):
        for j in range(TILES):
            t = g[i * th:(i + 1) * th, j * tw:(j + 1) * tw]
            lap_t.append(_log(_sharpness(t)[0]))
            std_t.append(float(t.std()))
    lap_t, std_t = np.array(lap_t), np.array(std_t)
    texty = lap_t[std_t >= np.percentile(std_t, 75)]
    f.update({
        "tile_lap_text_median": float(np.median(texty)),
        "tile_lap_text_min": float(texty.min()),
        "tile_lap_p10": float(np.percentile(lap_t, 10)),
        "tile_lap_p90": float(np.percentile(lap_t, 90)),
        "tile_lap_spread": float(np.percentile(lap_t, 90) - np.percentile(lap_t, 10)),
        "tile_contrast_spread": float(np.std(std_t) / (np.mean(std_t) + EPS)),
    })
    return {k: float(v) for k, v in f.items()}


FEATURES = [
    "log_megapixels", "aspect", "log_bits_per_pixel",
    "grey_mean", "grey_std", "grey_p1", "grey_p5", "grey_p50", "grey_p95", "grey_p99", "grey_range",
    "clip_white", "clip_black", "saturation", "log_noise", "edge_density",
    "log_lapvar_1", "log_tenengrad_1", "log_lapvar_2", "log_tenengrad_2", "log_lapvar_4", "log_tenengrad_4",
    "log_lapvar_per_contrast", "spec_share_8", "spec_share_4",
    "tile_lap_text_median", "tile_lap_text_min", "tile_lap_p10", "tile_lap_p90", "tile_lap_spread",
    "tile_contrast_spread",
]


def _one(job):
    image_id, path = job
    f = photo_features(path)
    assert list(f) == FEATURES, "photo_features and FEATURES disagree"
    return {"image_id": image_id, **f}


def write_features(cfg: dict, workers: int = 8) -> None:
    """features_<split>.csv for the training and the test photographs; skipped when already there."""
    from src.data import test_table, train_table
    raw = Path(cfg["data"]["raw"])
    for split, df in (("train", train_table(cfg)), ("test", test_table(cfg))):
        out = features_path(cfg, split)
        if out.exists():
            continue
        jobs = [(i, raw / split / f"{i}.jpg") for i in df["image_id"]]
        print(f"{split}: measuring {len(jobs)} photographs", flush=True)
        with ProcessPoolExecutor(workers) as ex:
            rows = list(ex.map(_one, jobs, chunksize=8))
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"  -> {out}")


def load_features(cfg: dict, split: str, image_ids, names: list[str]) -> np.ndarray:
    """(N, len(names)) float32 in the order of image_ids."""
    path = features_path(cfg, split)
    if not path.exists():
        raise SystemExit(f"{path} is missing: run python -m src.prepare first")
    df = pd.read_csv(path).set_index("image_id")
    return df.loc[list(image_ids), names].to_numpy(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    write_features(load_config(a.config) if a.config else load_config(), a.workers)


if __name__ == "__main__":
    main()
