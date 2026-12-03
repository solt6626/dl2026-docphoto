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


def letterbox(path: Path, size, colour: bool = False) -> np.ndarray:
    """The photograph as grey uint8 (height, width): scaled to fit the canvas, centred on mid-grey.

    `size` is one number (a square) or (height, width). Area averaging when
    shrinking, so that fine blur survives the resize as well as it can; that
    blur is what the label is mostly about. Grey, as in labs 3 and 4; with
    `colour`, RGB (height, width, 3) from the colour the cache keeps.
    """
    H, W = canvas(size)
    im = cv2.imread(str(path), cv2.IMREAD_COLOR if colour else cv2.IMREAD_GRAYSCALE)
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
                 tiles: int = 0, overview: bool = False):
        self.paths = list(paths)
        self.tone = tone            # with augment: random contrast, gamma and brightness of this strength (`tone`)
        self.tiles = tiles          # > 0: that many square tiles of `size` px at full resolution (`text_tiles`)
        self.overview = overview    # with tiles: the whole page shrunk into one more square, the first
        self.targets = None if targets is None else np.asarray(targets, np.float32)
        self.extra = (np.zeros((len(self.paths), 0), np.float32) if extra is None
                      else np.asarray(extra, np.float32))
        self.size, self.augment, self.max_shift, self.view = size, augment, max_shift, view
        self.colour = colour
        self.hw = canvas(size)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        if self.tiles:
            return self._tiles(i)
        x = letterbox(self.paths[i], self.size, self.colour)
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

    def _tiles(self, i: int):
        """(tiles, 1, size, size): the page's most inked squares, cut without any resizing.

        The page comes from a cache that keeps its resolution in the photograph
        (`cache_size: 2048`), so a tile shows the strokes, the noise and the
        JPEG blocks exactly as the OCR engine met them. Training draws the tiles
        at random among the inked ones and turns or mirrors each on its own;
        prediction takes the most inked ones, every tile in view `view`.

        With `overview` the whole page, shrunk to fit one square, comes first:
        the tiles show how sharp the text is, but not that a hand, a fold or
        the photo's edge hides half of it, which the OCR also paid for.
        """
        x = cv2.imread(str(self.paths[i]), cv2.IMREAD_GRAYSCALE)
        t = self.hw[0]
        if x.shape[0] < t or x.shape[1] < t:
            x = np.pad(x, ((0, max(0, t - x.shape[0])), (0, max(0, t - x.shape[1]))), constant_values=GREY)
        if self.augment and self.tone:
            x = tone(x, self.tone)
        crops = []
        if self.overview:
            h, w = x.shape
            s = t / max(h, w)
            small = cv2.resize(x, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
            g = np.full((t, t), GREY, np.uint8)
            top, left = (t - small.shape[0]) // 2, (t - small.shape[1]) // 2
            g[top:top + small.shape[0], left:left + small.shape[1]] = small
            if self.augment:
                g = view(g, np.random.randint(8))
            elif self.view:
                g = view(g, self.view)
            crops.append(np.ascontiguousarray(g))
        for r, c in text_tiles(x, self.tiles, t, random=bool(self.augment)):
            p = x[r:r + t, c:c + t]
            if self.augment:
                p = view(p, np.random.randint(8))
            elif self.view:
                p = view(p, self.view)
            crops.append(np.ascontiguousarray(p))
        x = torch.from_numpy(np.stack(crops)[:, None]).float().div_(255)
        y = torch.tensor(self.targets[i]) if self.targets is not None else torch.tensor(float("nan"))
        return x, torch.from_numpy(self.extra[i]), y


def text_tiles(x: np.ndarray, n: int, t: int, random: bool = False) -> list[tuple[int, int]]:
    """Top-left corners (row, column) of `n` squares of `t` px over the most ink, overlapping by a quarter at most.

    Ink is found on a copy shrunk 4 times (area averaging), where pixel noise
    has averaged out and lines of text are still darker than the paper around
    them: the paper is that copy with the text closed away (a 5 px maximum,
    then a 9 px mean). Squares are scored on a grid of a quarter tile and taken
    greedily, best first. With `random`, the grid starts at a random offset and
    every score is scaled by a random factor (about x/÷1.6), so training sees
    other inked squares each time. A page with too few gets its tiles repeated.
    """
    f = 4
    h, w = x.shape
    small = cv2.resize(x, (w // f, h // f), interpolation=cv2.INTER_AREA)
    paper = cv2.blur(cv2.dilate(small, np.ones((5, 5), np.uint8)), (9, 9))
    dark = cv2.subtract(paper, small)
    ink = (dark > max(12.0, 0.5 * float(np.percentile(dark, 99.5)))).astype(np.float32)
    ii = cv2.integral(ink)
    ts, step = t // f, t // (4 * f)
    hs, ws = small.shape

    def starts(length):
        s = list(range(np.random.randint(step) if random else 0, length - ts + 1, step))
        return s if s and s[-1] == length - ts else s + [max(0, length - ts)]

    R, C = np.meshgrid(starts(hs), starts(ws), indexing="ij")
    R, C = R.ravel(), C.ravel()
    score = ii[R + ts, C + ts] - ii[R, C + ts] - ii[R + ts, C] + ii[R, C]
    if random:
        score = score * np.exp(np.random.normal(0, 0.5, len(score)))
    chosen: list[tuple[int, int]] = []
    for j in np.argsort(-score, kind="stable"):
        r, c = min(int(R[j]) * f, h - t), min(int(C[j]) * f, w - t)
        if all(max(0, t - abs(r - a)) * max(0, t - abs(c - b)) <= t * t // 4 for a, b in chosen):
            chosen.append((r, c))
            if len(chosen) == n:
                break
    return [chosen[k % len(chosen)] for k in range(n)]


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


DEGRADATIONS = ("blur", "motion", "resolution", "noise", "jpeg")


def degrade(x: np.ndarray, kind: str, level: float, angle: float = 0.0, noise=None) -> np.ndarray:
    """uint8 grey page made harder to read: `kind` of DEGRADATIONS at `level` in [0, 1] (0: unchanged).

    Each is something that makes an OCR engine misread strokes, and each only
    gets worse as the level rises, for the same page: a Gaussian blur (sigma up
    to 2.4 px), a straight motion streak (up to 12 px, at `angle` degrees), a
    lower resolution (shrunk up to 3.5 times and enlarged back), sensor noise
    (the same `noise` pattern, scaled up to 25 grey levels) and JPEG blocks
    (quality down to 10).
    """
    if level <= 0:
        return x
    if kind == "blur":
        return cv2.GaussianBlur(x, (0, 0), 0.4 + 2.0 * level)
    if kind == "motion":
        n = int(round(2 + 10 * level)) | 1                       # odd kernel length
        k = np.zeros((n, n), np.float32)
        k[n // 2] = 1.0
        k = cv2.warpAffine(k, cv2.getRotationMatrix2D((n / 2 - 0.5, n / 2 - 0.5), angle, 1.0), (n, n))
        return cv2.filter2D(x, -1, k / k.sum())
    if kind == "resolution":
        h, w = x.shape[:2]
        s = 1.0 + 2.5 * level
        small = cv2.resize(x, (max(1, round(w / s)), max(1, round(h / s))), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if kind == "noise":
        return np.clip(x + noise * 25.0 * level, 0, 255).round().astype(np.uint8)
    if kind == "jpeg":
        _, buf = cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, int(round(90 - 80 * level))])
        return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    raise ValueError(kind)


class RankPairs(Photos):
    """Pairs of the same page for src/pretrain.py's ranking task, no labels: (easier, harder).

    The page goes through the same random view and shift as in training, then
    one degradation of DEGRADATIONS at two levels, the second at least `gap`
    above the first; half the time the first is the page itself. Only the
    degradation tells the two apart, so ranking them asks the network what
    makes strokes hard to read.
    """

    def __init__(self, paths, size=768, max_shift: int = 16, gap: float = 0.15):
        super().__init__(paths, size=size, augment="dihedral", max_shift=max_shift)
        self.gap = gap

    def __getitem__(self, i: int):
        x = letterbox(self.paths[i], self.size)
        H, W = self.hw
        x = view(x, int(np.random.choice(views(self.size))))
        s = self.max_shift
        pad = np.pad(x, ((s, s), (s, s)), constant_values=GREY)
        dy, dx = np.random.randint(0, 2 * s + 1, size=2)
        x = np.ascontiguousarray(pad[dy:dy + H, dx:dx + W])
        kind = DEGRADATIONS[np.random.randint(len(DEGRADATIONS))]
        lo = 0.0 if np.random.rand() < 0.5 else np.random.uniform(0, 1 - self.gap)
        hi = np.random.uniform(lo + self.gap, 1.0)
        angle = np.random.uniform(0, 180)
        noise = np.random.randn(H, W).astype(np.float32) if kind == "noise" else None
        a, b = (torch.from_numpy(degrade(x, kind, lv, angle, noise)[None].copy()).float().div_(255) for lv in (lo, hi))
        return a, b, DEGRADATIONS.index(kind)


def worker_init(worker_id: int) -> None:
    # each DataLoader worker gets its own numpy stream, derived from torch's seed
    np.random.seed(torch.initial_seed() % 2**32)
