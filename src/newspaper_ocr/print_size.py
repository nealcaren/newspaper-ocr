"""How large the print in a crop is, and how far to enlarge it for Tesseract.

Tesseract's line finder expects an x-height of 10 px or more by default.  Body
type on a 2,800 px newspaper page is about that size: the lines come out cut
loosely, and ``news_combo_fast`` skips half of them: on 229 article blocks it returned 52% of the words, and 101% with
the print enlarged to the height in ``TARGET``.
"""
from __future__ import annotations

import cv2
import numpy as np

#: x-height (px) to enlarge the print to, by Tesseract model.
TARGET = {"news_combo_fast": 28.0}
DEFAULT_TARGET = 16.0
MAX_SCALE = 3.0
#: Tesseract refuses an image with a longer side than 32,767 px.
MAX_SIDE = 32000
#: Fewer letter-like pieces of ink than this give no estimate.
MIN_PIECES = 20


def ink_mask(gray: np.ndarray, window: int = 41) -> np.ndarray:
    """1 where a pixel is clearly darker than the paper around it."""
    paper = cv2.blur(gray, (window, window)).astype(np.int16)       # 16 bits: a page can be 100 megapixels
    ink = gray.astype(np.int16)
    return ((paper - ink > 14) & (10 * ink < 9 * paper)).astype(np.uint8)


def x_height(gray: np.ndarray) -> float | None:
    """Median height (px) of the letter-like pieces of ink in *gray*; None with too few to tell."""
    h = None
    for _ in range(2):              # the second pass, near the first's height, leaves out specks and headings
        window = 41 if h is None else int(max(41, 4 * h)) | 1
        s = cv2.connectedComponentsWithStats(ink_mask(gray, window), connectivity=8)[2][1:]
        W, H, area = s[:, 2], s[:, 3], s[:, 4]
        ok = (H >= 5) & (H <= 120) & (W >= .25 * H) & (W <= 4 * H) & (area >= .15 * H * W)
        if h is not None:
            ok &= (H >= .5 * h) & (H <= 2.2 * h)
        if ok.sum() < MIN_PIECES:
            return h
        h = float(np.median(H[ok]))
    return h


def scale_for(gray: np.ndarray, target: float) -> float:
    """How many times to enlarge *gray* so its print is *target* px high: 1 to ``MAX_SCALE``."""
    h = x_height(gray)
    if h is None:
        return 1.0
    return max(1.0, min(MAX_SCALE, target / h, MAX_SIDE / max(gray.shape)))


def enlarge(image: np.ndarray, scale: float) -> np.ndarray:
    if scale <= 1:
        return image
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
