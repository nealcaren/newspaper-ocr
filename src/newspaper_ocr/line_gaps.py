"""The bands a tall crop is read in, cut between two lines of print where that can be done.

A band that ends at a fixed height goes through a line, so the next one has to overlap it, and what both read has to be
found again in the text; where the two reads differ by a few letters it stays there twice.  A cut that runs between two
lines needs none of that: each line is in one band only.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

#: How far above a band's end a gap is looked for, as shares of the band: near it, and only then further up.
SEARCH = (0.15, 0.4)

#: The most a line of print rises or falls across a crop, as a share of its width (a tilted scan).
MAX_TILT = 0.02
#: Ink allowed along the cut, as a share of the crop's width: specks, not letters.
SPECKS = 0.004
#: The least height of white, in page px, that counts as the space between two lines.
MIN_GAP = 2
#: The next line must be printed in this share of the crop's width: GLM-OCR often skips a short line ("opinion.") that
#: a band starts with.
FULL_LINE = 0.8
#: A block of the width has the line's print if it starts within this share of the line's height.
_LINE_PART = 0.6
#: How far under a gap, in page px, the next line is looked for.
_LINE = 60
#: Paper darker than this is no paper (a black page edge): no cut there.
DARKEST_PAPER = 80
#: Blocks of columns a tilted cut is stepped in.
_BLOCKS = 32


class Band(NamedTuple):
    """Rows *y0* to *y1* of a crop, at the middle of its width.  An end cut between two tilted lines falls *fall0* (the
    top) or *fall1* px from the left edge to the right.  *cut*: it starts at such a cut, not in an overlap."""
    y0: int
    y1: int
    fall0: int = 0
    fall1: int = 0
    cut: bool = False


def bands(grey: np.ndarray, height: int, overlap: int) -> list[Band]:
    """The bands of at most about *height* px that *grey* (rows x columns) is read in: the next one starts at the cut
    between two lines, or, where there is no such cut, *overlap* px above the end of this one."""
    h, w = grey.shape
    height = max(2, height)
    overlap = max(0, min(overlap, height - 1))
    out, y, fall, after = [], 0, 0, False                        # after: y is a cut
    while h - y > height:
        end = y + height
        hi = min(end - max(3, w // 100), h - overlap)            # a tilted cut stays in the band; no sliver is left
        cut = next((c for share in SEARCH if (c := cut_between_lines(grey, end - int(share * height), hi))), None)
        if cut:
            out.append(Band(y, cut[0], fall, cut[1], after))
            (y, fall), after = cut, True
        else:
            out.append(Band(y, end, fall, 0, after))
            y, fall, after = end - overlap, 0, False
    return [*out, Band(y, h, fall, 0, after)]


def _ink(a: np.ndarray) -> np.ndarray | None:
    """The dark px of *a* (grey), without the columns that are dark nearly all the way down (a printed rule); None where
    there is no paper."""
    paper, dark = np.percentile(a, (60, 1))
    if paper < DARKEST_PAPER:
        return None
    ink = a < paper - max(20.0, 0.35 * (paper - dark))
    return ink & (ink.mean(axis=0) < 0.7)


def _full_line(ink: np.ndarray) -> bool:
    """Whether the line that *ink* (rows x blocks of the width) starts with goes across the crop.  Only the line itself
    counts: in tight print the gap under a short one can be a single px, and the full line below it would pass for it."""
    if not ink.any():
        return False
    first = np.where(ink.any(axis=0), ink.argmax(axis=0), np.inf)          # where each block's print starts
    lead = np.flatnonzero(first <= first.min() + 3)                        # the blocks the line surely has
    runs = [int(np.argmin(np.append(ink[int(first[k]):, k], False))) for k in lead]
    height = max(6, np.percentile(runs, 75))
    return bool((first <= first.min() + _LINE_PART * height).mean() >= FULL_LINE)


def cut_between_lines(grey: np.ndarray, lo: int, hi: int, side: int = 12) -> tuple[int, int] | None:
    """The widest white gap across *grey* (rows x columns) between rows *lo* and *hi* with a full line of print under
    it: (row at the middle of the width, px it falls from the left edge to the right), or None where there isn't one.
    The outer *side* columns don't count: they are margin, where the next column's print shows."""
    if hi <= lo:
        return None
    h, w = grey.shape
    if w <= 4 * side:
        side = 0
    reach = int(MAX_TILT * w / 2) + 1
    top, end = max(0, lo - reach), min(h, hi + _LINE + reach)
    ink = _ink(grey[top:end, side:w - side])
    if ink is None:
        return None
    edges = np.linspace(0, ink.shape[1], _BLOCKS + 1).astype(int)
    blocks = np.stack([ink[:, a:b].sum(axis=1) for a, b in zip(edges, edges[1:])], axis=1)
    centre = (edges[:-1] + edges[1:]) / 2 + side - w / 2
    rows = np.arange(lo, min(h, hi + _LINE))
    best = None
    step = max(1, w // 400)                                       # a wide crop's tilt needn't be found to the px
    for fall in sorted(range(-(2 * reach // step) * step, 2 * reach + 1, step), key=abs):
        at = rows[:, None] + np.rint(centre * fall / w).astype(int)[None] - top
        inside = (at >= 0) & (at < end - top)
        lines = np.where(inside, blocks[np.clip(at, 0, end - top - 1), np.arange(_BLOCKS)[None]], 0)
        clean = np.concatenate([[False], lines.sum(axis=1) <= SPECKS * w, [False]])
        starts, stops = np.flatnonzero(clean[1:] & ~clean[:-1]), np.flatnonzero(~clean[1:] & clean[:-1])
        gap = stops - starts >= MIN_GAP
        starts, stops = starts[gap], stops[gap]
        for a, b in zip(starts, stops):
            y = lo + int(a + b) // 2
            if y < hi and (best is None or b - a > best[0]) and _full_line(lines[b:b + _LINE] > 0):
                best = b - a, y, fall
    return best and best[1:]
