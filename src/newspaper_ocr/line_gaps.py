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
#: Paper darker than this is no paper (a black page edge): no cut there.
DARKEST_PAPER = 80
#: Blocks of columns a tilted cut is stepped in.
_BLOCKS = 32


class Band(NamedTuple):
    """Rows *y0* to *y1* of a crop, at the middle of its width.  An end cut between two tilted lines falls *fall0* (the
    top) or *fall1* px from the left edge to the right."""
    y0: int
    y1: int
    fall0: int = 0
    fall1: int = 0


def bands(grey: np.ndarray, height: int, overlap: int) -> list[Band]:
    """The bands of at most about *height* px that *grey* (rows x columns) is read in: the next one starts at the cut
    between two lines, or, where there is no such cut, *overlap* px above the end of this one."""
    h, w = grey.shape
    out, y, fall = [], 0, 0
    while h - y > height:
        end = y + height
        hi = min(end - max(3, w // 100), h - overlap)            # a tilted cut stays in the band; no sliver is left
        cut = next((c for share in SEARCH if (c := cut_between_lines(grey, end - int(share * height), hi))), None)
        if cut:
            out.append(Band(y, cut[0], fall, cut[1]))
            y, fall = cut
        else:
            out.append(Band(y, end, fall, 0))
            y, fall = end - overlap, 0
    return [*out, Band(y, h, fall, 0)]


def _ink(a: np.ndarray) -> np.ndarray | None:
    """The dark px of *a* (grey), without the columns that are dark nearly all the way down (a printed rule); None where
    there is no paper."""
    paper, dark = np.percentile(a, (60, 1))
    if paper < DARKEST_PAPER:
        return None
    ink = a < paper - max(20.0, 0.35 * (paper - dark))
    return ink & (ink.mean(axis=0) < 0.7)


def cut_between_lines(grey: np.ndarray, lo: int, hi: int, side: int = 12) -> tuple[int, int] | None:
    """The widest white gap across *grey* (rows x columns) between rows *lo* and *hi*: (row at the middle of the
    width, px it falls from the left edge to the right), or None where there isn't one.  The outer *side* columns
    don't count: they are margin, where the next column's print shows."""
    if hi <= lo:
        return None
    h, w = grey.shape
    if w <= 4 * side:
        side = 0
    reach = int(MAX_TILT * w / 2) + 1
    top, end = max(0, lo - reach), min(h, hi + reach)
    ink = _ink(grey[top:end, side:w - side])
    if ink is None:
        return None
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
