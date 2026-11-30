"""Find the printed page in a photograph and flatten it: crop to the page, undo the perspective.

The labelling located every page by four fiducial markers near its corners
(since painted out) before the OCR engine read it, so the label is about the
page itself, seen square on. This module does the same without the markers:

1. `find_page`: on a 640 px copy, the text is wiped out with a morphological
   closing (the page turns into a plain bright sheet), its outline is found
   with Canny edges, and the largest convex four-cornered outline that looks
   like a sheet of paper is kept. When none qualifies, the brightest large
   region's minimum-area rectangle is tried. Both fail -> None, and the caller
   uses the whole photograph.
2. `flatten_page`: the corners are scaled back to the original photograph and
   the page is warped to a portrait rectangle at about its own resolution in
   the photograph (cubic interpolation at roughly 1:1, so the warp itself adds
   next to no blur). Shrinking to the training size happens afterwards with
   area averaging, like every other resize in this project.

The page's long side always ends up vertical. Whether the text is upright or
upside down is not decided here: a page photographed sideways can come out
either way, and the network sees both (augmentation and test-time views).
"""
from __future__ import annotations

import cv2
import numpy as np

DETECT = 640               # long side of the copy the outline is searched on
A4 = 297 / 210             # height / width of the printed pages


def _order(q: np.ndarray) -> np.ndarray:
    """Four points as top-left, top-right, bottom-right, bottom-left."""
    q = q.reshape(4, 2).astype(np.float32)
    s, d = q.sum(1), np.diff(q, axis=1).ravel()
    return np.array([q[np.argmin(s)], q[np.argmin(d)], q[np.argmax(s)], q[np.argmax(d)]], np.float32)


def _plausible(q: np.ndarray, shape) -> bool:
    """Convex, big enough, corners not too far from right angles, sides roughly in A4 proportion."""
    h, w = shape
    q = _order(q)
    if len({tuple(p) for p in q.round(1)}) < 4 or not cv2.isContourConvex(q.reshape(-1, 1, 2)):
        return False
    if cv2.contourArea(q) < 0.12 * h * w:
        return False
    for i in range(4):
        a, b, c = q[i - 1], q[i], q[(i + 1) % 4]
        v1, v2 = a - b, c - b
        cos = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6))
        if abs(cos) > 0.5:                                  # corner outside 60-120 degrees
            return False
    side = [np.linalg.norm(q[i] - q[(i + 1) % 4]) for i in range(4)]
    long, short = max(side[0] + side[2], side[1] + side[3]), min(side[0] + side[2], side[1] + side[3])
    return 1.05 < long / short < 2.0


def _quad_from_contour(c: np.ndarray) -> np.ndarray | None:
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    for eps in (0.01, 0.02, 0.03, 0.05, 0.08):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4:
            return ap.reshape(4, 2).astype(np.float32)
        if len(ap) < 4:
            break
    return None


def find_page(grey: np.ndarray) -> np.ndarray | None:
    """The page's four corners in the coordinates of `grey` (top-left, top-right, bottom-right, bottom-left), or None."""
    h0, w0 = grey.shape
    s = DETECT / max(h0, w0)
    g = cv2.resize(grey, (round(w0 * s), round(h0 * s)), interpolation=cv2.INTER_AREA)
    g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
    g = cv2.GaussianBlur(g, (5, 5), 0)
    h, w = g.shape
    candidates = []

    # 1. outlines from edges
    med = float(np.median(g))
    e = cv2.Canny(g, max(10, 0.4 * med), max(30, 1.0 * med))
    e = cv2.dilate(e, np.ones((3, 3), np.uint8))
    cs, _ = cv2.findContours(e, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(cs, key=cv2.contourArea, reverse=True)[:10]:
        q = _quad_from_contour(c)
        if q is not None and _plausible(q, (h, w)):
            candidates.append(q)

    # 2. the brightest large region (Otsu), when no outline qualified
    if not candidates:
        _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cs:
            c = max(cs, key=cv2.contourArea)
            q = _quad_from_contour(c)
            if q is None or not _plausible(q, (h, w)):
                q = cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32)
                q[:, 0], q[:, 1] = q[:, 0].clip(0, w - 1), q[:, 1].clip(0, h - 1)
            if _plausible(q, (h, w)):
                candidates.append(q)

    if not candidates:
        return None
    q = max(candidates, key=lambda q: cv2.contourArea(_order(q)))
    return _order(q) / s


def quad_from_mask(mask: np.ndarray) -> tuple[np.ndarray | None, float]:
    """Four corners fitted to a binary mask, and how well they cover it (intersection over union)."""
    m = mask.astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None, 0.0
    c = max(cs, key=cv2.contourArea)
    q = _quad_from_contour(c)
    if q is None:
        q = cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32)
    q = _order(q)
    poly = np.zeros_like(m)
    cv2.fillConvexPoly(poly, q.round().astype(np.int32), 1)
    inter, union = np.logical_and(poly, m).sum(), np.logical_or(poly, m).sum()
    return q, float(inter / max(union, 1))


class SamPageFinder:
    """The page as Segment Anything (ViT-B) sees it, prompted at five points around the photograph's centre.

    SAM returns three nested masks per point (a part, a bigger part, the whole
    object). Candidates must be convex like a sheet of paper, A4-shaped, and
    covered well by their fitted corners. Of those, the page is the mask that
    holds the most of the photograph's ink (dark strokes on a lighter ground)
    for the least area: ink share inside minus area share. A white wall holds
    no ink, the page plus the wall or hand around it holds the same ink in
    more area, a part of the page misses ink. Unlike edges or brightness, SAM
    tells a sheet of paper from a white wall or the hand holding it.

    `min_ink` > 0 first drops the candidates that hold less than that fraction
    of the ink of the inkiest candidate. A shadow or a fold across a sunlit
    page makes SAM offer its blank half as a mask of its own, with the same A4
    proportions; on a textured rug or cork board that blank half wins on ink
    minus area, and the text is cut away. Holding at least half the ink of the
    whole page rules it out (`data.page_ink` in the config; 0, the default,
    keeps the old choice).
    """

    def __init__(self, device: str = "cuda", min_ink: float = 0.0):
        self.min_ink = min_ink
        from huggingface_hub import hf_hub_download
        from segment_anything import SamPredictor, sam_model_registry
        ckpt = hf_hub_download("ybelkada/segment-anything", "checkpoints/sam_vit_b_01ec64.pth")
        self.predictor = SamPredictor(sam_model_registry["vit_b"](checkpoint=ckpt).to(device).eval())

    # prompt points, as fractions of width and height: the centre first, then four around it
    POINTS = ((0.5, 0.5), (0.5, 0.3), (0.5, 0.7), (0.3, 0.5), (0.7, 0.5))

    def __call__(self, rgb: np.ndarray) -> tuple[np.ndarray | None, dict]:
        """Corners in the coordinates of `rgb`, or None; and what the choice was based on."""
        h, w = rgb.shape[:2]
        grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        k = max(9, round(max(h, w) / 70)) | 1
        ink = cv2.morphologyEx(grey, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))) > 25
        total_ink = max(int(ink.sum()), 1)
        self.predictor.set_image(rgb)
        none = {"lift": -1.0, "area": 0.0, "ink_share": 0.0, "fit": 0.0, "sam_score": 0.0}
        cands = []                              # (corners, what the choice is based on) of every plausible mask
        for fx, fy in self.POINTS:
            masks, scores, _ = self.predictor.predict(point_coords=np.array([[w * fx, h * fy]]),
                                                      point_labels=np.array([1]), multimask_output=True)
            for m, sc in zip(masks, scores, strict=True):
                area = float(m.mean())
                if not 0.08 < area < 0.985 or sc < 0.6:
                    continue
                q, fit = quad_from_mask(m)
                if q is None or fit < 0.85 or not _plausible(q, (h, w)):
                    continue
                share = float(ink[m].sum()) / total_ink
                cands.append((q, {"lift": share - area, "area": area, "ink_share": share, "fit": fit,
                                  "sam_score": float(sc)}))
        if not cands:
            return None, none
        most = max(c[1]["ink_share"] for c in cands)
        return max((c for c in cands if c[1]["ink_share"] >= self.min_ink * most), key=lambda c: c[1]["lift"])


def flatten_page(img: np.ndarray, quad: np.ndarray | None) -> np.ndarray:
    """The page warped to an upright-or-upside-down portrait rectangle at about its own resolution.

    Without a quad, the whole photograph, turned a quarter if it is landscape.
    """
    if quad is None:
        return np.ascontiguousarray(np.rot90(img)) if img.shape[1] > img.shape[0] else img
    tl, tr, br, bl = quad
    wa, wb = np.linalg.norm(tr - tl), np.linalg.norm(br - bl)
    ha, hb = np.linalg.norm(bl - tl), np.linalg.norm(br - tr)
    width, height = max(wa, wb), max(ha, hb)
    if width > height:                       # the page lies sideways: start the outline one corner later
        quad = np.roll(quad, -1, axis=0)
        width, height = height, width
    height = max(height, width * A4 * 0.9)   # keep roughly A4 even if a hand hides a corner
    W, H = int(round(height / A4)), int(round(height))
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
    M = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    return cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
