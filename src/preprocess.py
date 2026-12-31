"""Image preprocessing (proposal §3.4).

Every image: 8-bit grayscale -> trim edges (scanner labels) -> [full mammograms: breast
segmentation + crop] -> right breasts flipped -> CLAHE -> pad to square -> resize 512x512.
For CBIS-DDSM lesion classification and Grad-CAM evaluation, a square patch around the
expert lesion outline is cut from the full mammogram, and the outline is cut the same way.
"""
from __future__ import annotations

import cv2
import numpy as np


def to_uint8(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = img.astype(np.float32)
    lo, hi = np.percentile(img, 0.5), np.percentile(img, 99.5)
    img = np.clip((img - lo) / (hi - lo + 1e-8), 0, 1)
    return (img * 255).astype(np.uint8)


def trim_edges(img: np.ndarray, frac: float = 0.02) -> np.ndarray:
    """Remove a thin border where scanner labels and film edges usually are."""
    h, w = img.shape[:2]
    dy, dx = int(h * frac), int(w * frac)
    return img[dy:h - dy, dx:w - dx]


def breast_mask(img: np.ndarray) -> np.ndarray:
    """Largest bright connected component after Otsu thresholding = breast."""
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(th)
    if n <= 1:
        return np.ones_like(img, dtype=np.uint8)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == largest).astype(np.uint8)


def is_right(laterality) -> bool:
    return str(laterality).strip().upper().startswith("R")


def clahe(img: np.ndarray, clip: float = 2.0, tiles: int = 8) -> np.ndarray:
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(img)


def pad_square_resize(img: np.ndarray, size: int, interp=cv2.INTER_AREA) -> np.ndarray:
    h, w = img.shape[:2]
    s = max(h, w)
    out = np.zeros((s, s), dtype=img.dtype)
    out[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = img
    return cv2.resize(out, (size, size), interpolation=interp)


def preprocess_full(img: np.ndarray, laterality="L", size: int = 512) -> np.ndarray:
    """Full mammogram -> breast-cropped, flipped, CLAHE, 512x512."""
    img = trim_edges(to_uint8(img))
    m = breast_mask(img)
    img = img * m
    ys, xs = np.where(m > 0)
    if len(ys):
        img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    if is_right(laterality):
        img = cv2.flip(img, 1)
    return pad_square_resize(clahe(img), size)


def lesion_patch(img: np.ndarray, mask: np.ndarray, laterality="L", size: int = 512,
                 margin: float = 0.5, min_side: int = 256):
    """Square patch around the lesion outline (with context margin) and the matching mask."""
    img = to_uint8(img)
    if mask.shape[:2] != img.shape[:2]:
        mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    mask = (mask > 0).astype(np.uint8)
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return preprocess_full(img, laterality, size), np.zeros((size, size), np.uint8)
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    side = int(max(ys.max() - ys.min(), xs.max() - xs.min()) * (1 + margin))
    side = max(side, min_side)
    y0, x0 = max(cy - side // 2, 0), max(cx - side // 2, 0)
    y1, x1 = min(y0 + side, img.shape[0]), min(x0 + side, img.shape[1])
    pi, pm = img[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    if is_right(laterality):
        pi, pm = cv2.flip(pi, 1), cv2.flip(pm, 1)
    return pad_square_resize(clahe(pi), size), pad_square_resize(pm * 255, size, cv2.INTER_NEAREST)
