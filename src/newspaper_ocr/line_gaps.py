"""Where a tall crop can be cut without cutting a line of print.

Bands cut at a fixed height go through lines, so they have to overlap, and the overlap is then read twice and has to be
found again in the text.  A cut that runs between two lines needs none of that: each line is in one band only.
"""
from __future__ import annotations

import numpy as np

#: The most a line of print rises or falls across a crop, as a share of its width (a tilted scan).
MAX_TILT = 0.02
#: Ink allowed along the cut, as a share of the crop's width: specks, not letters.
SPECKS = 0.004
#: The least height of white, in page px, that counts as the space between two lines.
MIN_GAP = 2
#: Blocks of columns a tilted cut is stepped in.
_BLOCKS = 32


def _ink(a: np.ndarray) -> np.ndarray:
    """The dark px of *a* (grey), without the columns that are dark nearly all the way down (a printed rule)."""
    paper, dark = np.percentile(a, (60, 1))
    ink = a < paper - max(20.0, 0.35 * (paper - dark))
    return ink & (ink.mean(axis=0) < 0.7)


def cut_between_lines(grey: np.ndarray, lo: int, hi: int, side: int = 12) -> tuple[int, int] | None:
    """The widest white gap across *grey* (rows x columns) between rows *lo* and *hi*: (row at the middle of the
    width, px it falls from the left edge to the right), or None where there isn't one.  The outer *side* columns
    don't count: they are margin, where the next column's print shows."""
    h, w = grey.shape
    if w <= 4 * side:
        side = 0
    reach = int(MAX_TILT * w / 2) + 1
    top, end = max(0, lo - reach), min(h, hi + reach)
    ink = _ink(grey[top:end, side:w - side])
    edges = np.linspace(0, ink.shape[1], _BLOCKS + 1).astype(int)
    blocks = np.stack([ink[:, a:b].sum(axis=1) for a, b in zip(edges, edges[1:])], axis=1)
    centre = (edges[:-1] + edges[1:]) / 2 + side - w / 2
    rows = np.arange(lo, hi)
    best = None
    for fall in sorted(range(-2 * reach + 2, 2 * reach - 1), key=abs):
        at = rows[:, None] + np.rint(centre * fall / w).astype(int)[None] - top
        inside = (at >= 0) & (at < end - top)
        along = np.where(inside, blocks[np.clip(at, 0, end - top - 1), np.arange(_BLOCKS)[None]], 0).sum(axis=1)
        clean = np.concatenate([[False], along <= SPECKS * w, [False]])
        starts, stops = np.flatnonzero(clean[1:] & ~clean[:-1]), np.flatnonzero(~clean[1:] & clean[:-1])
        if len(starts):
            k = int(np.argmax(stops - starts))
            size = int(stops[k] - starts[k])
            if size >= MIN_GAP and (best is None or size > best[0]):
                best = size, lo + int(starts[k] + stops[k]) // 2, fall
    return best and best[1:]
