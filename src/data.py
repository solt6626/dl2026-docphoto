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


def canvas(size) -> tuple[int, int]:
    """`data.image_size` as (height, width): one number is a square, two are height and width."""
    return (int(size), int(size)) if np.isscalar(size) else (int(size[0]), int(size[1]))


def size_name(size) -> str:
    h, w = canvas(size)
    return str(h) if h == w else f"{h}x{w}"


def letterbox(path: Path, size, colour: bool = False, soften: float = 0.0) -> np.ndarray:
    """The photograph as grey uint8 (height, width): scaled to fit the canvas, centred on mid-grey.

    `size` is one number (a square) or (height, width). Area averaging when
    shrinking, so that fine blur survives the resize as well as it can; that
    blur is what the label is mostly about. Grey, as in labs 3 and 4; with
    `colour`, RGB (height, width, 3) from the colour the cache keeps.
    `soften` > 0: a Gaussian blur of that sigma (cache pixels) before the resize.
    """
    H, W = canvas(size)
    im = cv2.imread(str(path), cv2.IMREAD_COLOR if colour else cv2.IMREAD_GRAYSCALE)
    if soften > 0:
        im = cv2.GaussianBlur(im, (0, 0), soften)
    if colour:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    h, w = im.shape[:2]
    s = min(H / h, W / w)
    if s != 1.0:
        im = cv2.resize(im, (min(W, round(w * s)), min(H, round(h * s))),
                        interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        h, w = im.shape[:2]
    out = np.full((H, W) + im.shape[2:], GREY, np.uint8)
    top, left = (H - h) // 2, (W - w) // 2
    out[top:top + h, left:left + w] = im
    return out


def views(size) -> list[int]:
    """The flips and quarter turns that keep the canvas's shape (see `view`): all 8 on a square, 4 otherwise."""
    h, w = canvas(size)
    return list(range(8)) if h == w else [0, 2, 4, 6]


def view(x: np.ndarray, k: int) -> np.ndarray:
    """View k of 8: turned k % 4 quarter turns, then mirrored left-right if k >= 4.

    Only moves pixels around, so blur, contrast and brightness stay exactly as
    they were. 0 as is, 2 upside down, 4 mirrored, 6 mirrored upside down.
    """
    x = np.rot90(x, k % 4)
    return x[:, ::-1] if k >= 4 else x


class Photos(Dataset):
    """Photographs from the resize cache, letterboxed, as float tensors (1, height, width) in [0, 1].

    With `colour`, (3, height, width) RGB instead of grey.

    With `augment`, each photograph is shifted by up to `max_shift` px and
    either mirrored left-right with probability 1/2 (`augment` true or "flip",
    lab 4's "safe" augmentation) or shown in one of the views that keep the
    canvas's shape, drawn uniformly (`augment` "dihedral": every flip and
    quarter turn on a square canvas; as is, upside down and both mirrored on a
    portrait one). Nothing else: brightness, contrast and blur are what the
    label measures, so changing them would make a training example with the
    wrong label. Without `augment`, every photograph is shown in view `view`
    (test-time views, src/evaluate.py).

    Each item is (image, measurements, label). `extra` is an (N, F) array of
    the photographs' measurements (src/features.py); without it the
    measurements are an empty vector. Mirroring and shifting do not change them.
    """

    def __init__(self, paths, targets=None, size=768, augment: bool | str = False,
                 max_shift: int = 16, extra=None, view: int = 0, colour: bool = False, tone: float = 0.0,
                 soften: float = 0.0):
        self.paths = list(paths)
        self.tone = tone            # with augment: random contrast, gamma and brightness of this strength (`tone`)
        # with augment: a Gaussian blur of a random sigma up to `soften` (cache pixels) before the resize. The
        # test phones keep about half the fine detail of the training ones at the same rated quality (smoother
        # strokes, less fine noise: models/search/tools/pixshift.py), so a model that reads fine detail as
        # legibility under-rates them; slightly softened training pages teach it to look past that.
        self.soften = soften
        self.targets = None if targets is None else np.asarray(targets, np.float32)
        self.extra = (np.zeros((len(self.paths), 0), np.float32) if extra is None
                      else np.asarray(extra, np.float32))
        self.size, self.augment, self.max_shift, self.view = size, augment, max_shift, view
        self.colour = colour
        self.hw = canvas(size)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        sigma = np.random.uniform(0, self.soften) if self.augment and self.soften else 0.0
        x = letterbox(self.paths[i], self.size, self.colour, sigma)
        H, W = self.hw
        if self.augment:
            if self.tone:
                x = tone(x, self.tone)
            if self.augment == "dihedral":
                x = view(x, int(np.random.choice(views(self.size))))
            elif np.random.rand() < 0.5:
                x = x[:, ::-1]
            s = self.max_shift
            if s:
                pad = np.pad(x, ((s, s), (s, s)) + ((0, 0),) * (x.ndim - 2), constant_values=GREY)
                dy, dx = np.random.randint(0, 2 * s + 1, size=2)
                x = pad[dy:dy + H, dx:dx + W]
        elif self.view:
            x = view(x, self.view)
        x = x[None] if x.ndim == 2 else x.transpose(2, 0, 1)
        x = torch.from_numpy(np.ascontiguousarray(x)).float().div_(255)
        y = torch.tensor(self.targets[i]) if self.targets is not None else torch.tensor(float("nan"))
        return x, torch.from_numpy(self.extra[i]), y


def tone(x: np.ndarray, strength: float) -> np.ndarray:
    """uint8 image with a random contrast, gamma and brightness change (`strength` 0.3: about +-30 %).

    The test photographs, by other people with other phones, are more
    contrasty than the training ones, with darker darks (src/features.py
    measurements: a classifier tells the two sets apart from them almost
    perfectly). An OCR engine thresholds the page, so a moderate change of tone
    leaves what it reads, and the label, nearly as it was; blur and resolution,
    which it does depend on, are untouched.
    """
    s = strength
    c, g = np.exp(np.random.uniform(-s, s, 2))          # contrast and gamma factors, around 1
    b = np.random.uniform(-s, s) * 0.25                 # brightness shift, a quarter of that
    v = np.arange(256) / 255.0
    lut = np.clip((v ** g - 0.5) * c + 0.5 + b, 0, 1) * 255
    return lut.round().astype(np.uint8)[x]


def worker_init(worker_id: int) -> None:
    # each DataLoader worker gets its own numpy stream, derived from torch's seed
    np.random.seed(torch.initial_seed() % 2**32)
