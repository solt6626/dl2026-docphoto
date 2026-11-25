"""The data: the tables, the folds, the resized copies, and the photographs as the network sees them.

Anything that touches pixels lives here and nowhere else. If training and
prediction prepared an image in two slightly different ways, the difference
would not show in the validation score and would show on the leaderboard.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

TARGET = "usability"
GREY = 128


# ------------------------------------------------------------------ tables

def train_table(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(Path(cfg["data"]["raw"]) / "train.csv")


def targets(cfg: dict, rows: pd.DataFrame) -> np.ndarray:
    """What the network is trained on for these rows of train.csv.

    The usability alone; with `train.aux_weight` > 0 also the human rating
    (train_consensus.csv, `mean_cal` on the 1 to 5 scale mapped to [0, 1], NaN
    for the two thirds of the photographs nobody rated), see src/loss.py.
    """
    y = rows[TARGET].to_numpy(np.float32)
    if not cfg["train"].get("aux_weight", 0):
        return y
    rating = pd.read_csv(Path(cfg["data"]["raw"]) / "train_consensus.csv").set_index("image_id")["mean_cal"]
    r = ((rows["image_id"].map(rating) - 1) / 4).clip(0, 1).to_numpy(np.float32)
    return np.stack([y, r], axis=1)


def test_table(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(Path(cfg["data"]["raw"]) / "sample_submission.csv")[["image_id"]]


def assign_folds(df: pd.DataFrame, column: str, n_folds: int) -> np.ndarray:
    """A fold number per row; every unit of `column` lands whole in one fold.

    Units are dealt largest first to the fold with the fewest photographs so
    far, which keeps the folds close in size. Deterministic: the same table
    gives the same folds on every machine.
    """
    sizes = df[column].value_counts().sort_index()
    order = sorted(sizes.index, key=lambda u: (-sizes[u], u))
    load, fold_of = [0] * n_folds, {}
    for u in order:
        k = int(np.argmin(load))
        fold_of[u] = k
        load[k] += sizes[u]
    return df[column].map(fold_of).to_numpy()


# ------------------------------------------------------------------ images

def cache_path(cfg: dict, split: str, image_id: str) -> Path:
    return Path(cfg["data"]["work"]) / f"{split}_{cfg['data']['cache_size']}" / f"{image_id}.jpg"


def resize_photo(src: Path, dst: Path, size: int) -> None:
    """Long side to `size` px, aspect kept. Used for training and test photographs alike."""
    im = Image.open(src)
    im.draft("RGB", (size, size))          # decode the JPEG at 1/2 or 1/4 scale when that is enough
    im = im.convert("RGB")
    im.thumbnail((size, size), Image.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, quality=95)


def letterbox(path: Path, size: int) -> np.ndarray:
    """The photograph as grey uint8 (size, size): long side scaled to `size`, centred on mid-grey.

    Area averaging when shrinking, so that fine blur survives the resize as
    well as it can; that blur is what the label is mostly about. Grey, as in
    labs 3 and 4: the cache keeps the colour for whoever needs it.
    """
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    h, w = im.shape
    s = size / max(h, w)
    if s != 1.0:
        im = cv2.resize(im, (round(w * s), round(h * s)),
                        interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        h, w = im.shape
    out = np.full((size, size), GREY, np.uint8)
    top, left = (size - h) // 2, (size - w) // 2
    out[top:top + h, left:left + w] = im
    return out


class Photos(Dataset):
    """Photographs from the resize cache, letterboxed, as float tensors (1, size, size) in [0, 1].

    With `augment`, each photograph is mirrored left-right with probability
    1/2 and shifted by up to `max_shift` px (lab 4's "safe" augmentation).
    Nothing else: brightness, contrast and blur are what the label measures,
    so changing them would make a training example with the wrong label.
    """

    def __init__(self, paths, targets=None, size: int = 768, augment: bool = False,
                 max_shift: int = 16):
        self.paths = list(paths)
        self.targets = None if targets is None else np.asarray(targets, np.float32)
        self.size, self.augment, self.max_shift = size, augment, max_shift

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        x = letterbox(self.paths[i], self.size)
        if self.augment:
            if np.random.rand() < 0.5:
                x = x[:, ::-1]
            s = self.max_shift
            if s:
                pad = np.pad(x, s, constant_values=GREY)
                dy, dx = np.random.randint(0, 2 * s + 1, size=2)
                x = pad[dy:dy + self.size, dx:dx + self.size]
        x = torch.from_numpy(np.ascontiguousarray(x)[None]).float().div_(255)
        y = torch.tensor(self.targets[i]) if self.targets is not None else torch.tensor(float("nan"))
        return x, y


# ------------------------------------------------------------------ portrait input

def portrait_path(cfg: dict, split: str, image_id: str) -> Path:
    d = cfg["data"]
    return Path(d["work"]) / f"portrait_{d['height']}x{d['width']}" / split / f"{image_id}.jpg"


def to_portrait(im: np.ndarray, height: int, width: int) -> np.ndarray:
    """A photograph as a (height, width) portrait canvas: landscape turned a quarter, then fitted.

    Nine photographs in ten are 3:4 portraits, so a portrait canvas wastes
    nothing on them, where the reference's square letterbox wastes a quarter
    of its pixels. Landscape photographs are turned clockwise instead of being
    shrunk into the canvas: the labelling found the page by its corner
    markers, so the label does not depend on which way the phone was held,
    and the turn keeps their full resolution. Area averaging when shrinking,
    as in `letterbox`; other aspect ratios are centred on mid-grey.
    """
    if im.shape[1] > im.shape[0]:
        im = cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE)
    h, w = im.shape[:2]
    s = min(height / h, width / w)
    if s != 1.0:
        im = cv2.resize(im, (min(width, round(w * s)), min(height, round(h * s))),
                        interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        h, w = im.shape[:2]
    out = np.full((height, width) + im.shape[2:], GREY, np.uint8)
    top, left = (height - h) // 2, (width - w) // 2
    out[top:top + h, left:left + w] = im
    return out


def prepare_portrait(src: Path, dst: Path, height: int, width: int) -> None:
    """The colour photograph as a portrait canvas, cached as a high-quality JPEG."""
    out = to_portrait(cv2.imread(str(src), cv2.IMREAD_COLOR), height, width)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), out, [cv2.IMWRITE_JPEG_QUALITY, 97])


class PortraitPhotos(Dataset):
    """Portrait canvases from the cache, as float tensors (channels, height, width) in [0, 1].

    `channels` 1 reads them grey, 3 in RGB. With `augment`: a left-right
    mirror with probability 1/2, a half turn with probability 1/2 if `rot180`
    (the label does not depend on orientation, see `to_portrait`), and a shift
    of up to `max_shift` px. Still nothing that changes sharpness, brightness
    or contrast: those are what the label measures.
    """

    def __init__(self, paths, targets=None, channels: int = 1, augment: bool = False,
                 max_shift: int = 16, rot180: bool = False):
        self.paths = list(paths)
        self.targets = None if targets is None else np.asarray(targets, np.float32)
        self.channels, self.augment, self.max_shift, self.rot180 = channels, augment, max_shift, rot180

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        if self.channels == 1:
            x = cv2.imread(str(self.paths[i]), cv2.IMREAD_GRAYSCALE)[..., None]
        else:
            x = cv2.cvtColor(cv2.imread(str(self.paths[i]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        if self.augment:
            if np.random.rand() < 0.5:
                x = x[:, ::-1]
            if self.rot180 and np.random.rand() < 0.5:
                x = x[::-1, ::-1]
            s = self.max_shift
            if s:
                h, w = x.shape[:2]
                pad = np.pad(x, ((s, s), (s, s), (0, 0)), constant_values=GREY)
                dy, dx = np.random.randint(0, 2 * s + 1, size=2)
                x = pad[dy:dy + h, dx:dx + w]
        x = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).float().div_(255)
        y = torch.tensor(self.targets[i]) if self.targets is not None else torch.tensor(float("nan"))
        return x, y


def image_path(cfg: dict, split: str, image_id: str) -> Path:
    """Where the network's input for a photograph is cached, for either kind of input."""
    if cfg["data"].get("input", "square") == "portrait":
        return portrait_path(cfg, split, image_id)
    return cache_path(cfg, split, image_id)


def dataset(cfg: dict, split: str, ids, targets=None, augment: bool = False) -> Dataset:
    """The photographs `ids` of `split` as the config's network sees them.

    `data.input: square` is the reference's grey square letterbox,
    `data.input: portrait` the portrait canvas above. Training, the checks
    and prediction all build their data here, so they cannot differ.
    """
    d, t = cfg["data"], cfg["train"]
    paths = [image_path(cfg, split, i) for i in ids]
    if d.get("input", "square") == "portrait":
        return PortraitPhotos(paths, targets, channels=d.get("channels", 1), augment=augment,
                              max_shift=t["max_shift"], rot180=t.get("rot180", False))
    return Photos(paths, targets, size=d["image_size"], augment=augment, max_shift=t["max_shift"])


def size_tag(cfg: dict) -> str:
    d = cfg["data"]
    if d.get("input", "square") == "portrait":
        return f"{d['height']}x{d['width']}" + ("rgb" if d.get("channels", 1) == 3 else "")
    return str(d["image_size"])


def worker_init(worker_id: int) -> None:
    # each DataLoader worker gets its own numpy stream, derived from torch's seed
    np.random.seed(torch.initial_seed() % 2**32)
