"""Print shown by one crop only: rules for boxes that overlap, from the page's boxes and its image alone.

American Stories' boxes are kept as detected (``overlaps="keep"``), so print inside two of them is read twice.
:func:`join_boxes` puts together boxes on the same print before the layout is made, and :func:`owned_print` gives the
print that two regions still share to one of them, and whites it out of the other's crop.  Both are off in the named
profiles (``join_boxes``, ``mask_owned``).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from newspaper_ocr.crops import AD, HEADS
from newspaper_ocr.models import BBox

#: Labels of whole blocks of print, as against headings and the page's furniture.
BODY = {"article", AD, "table", "image_caption"}

#: :func:`join_boxes`: the smaller of two body boxes goes when this share of it is inside the larger...
JOIN_INSIDE = 0.7
#: ...unless the larger would grow to more than this many times its width (over the next column)...
JOIN_WIDTH = 1.15
#: ...or over more than this share of a third body box.
JOIN_THIRD = 0.3
#: The smaller of two heading boxes goes when this share of it is inside the larger.
JOIN_HEADS = 0.8

#: :func:`owned_print`: an edge of shared print moves up to this many px to a blank strip, or the print stays.
REACH = 30
#: Shared print narrower or lower than this, in px, stays.
SMALL = 8
#: A region left with less than this share of its ink goes.
LEFT = 0.04


def _area(b) -> int:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _shared(a, b) -> tuple:
    return max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])


def join_boxes(regions: list, width: int, height: int, image=None) -> list:
    """*regions* as detected, in their order, less the boxes that show print another box shows.

    The smaller of two body boxes goes when most of it is inside the larger, which grows to take in what stuck out;
    not sideways past its column, nor over a third box.  Then the smaller of two heading boxes on the same print goes.
    Boxes are clipped to the page.  Regions that change are new ones (with their crop of *image*); the rest are as
    given."""
    boxes = [[max(0, r.bbox.x0), max(0, r.bbox.y0), min(width, r.bbox.x1), min(height, r.bbox.y1)] for r in regions]
    conf = [r.confidence for r in regions]
    live = list(range(len(regions)))

    def body():
        return [i for i in live if regions[i].label in BODY]

    def join_one() -> bool:
        for i in sorted(body(), key=lambda i: _area(boxes[i])):
            b = boxes[i]
            larger = [j for j in body() if j != i and _area(boxes[j]) >= _area(b)]
            for j in sorted(larger, key=lambda j: -_area(_shared(b, boxes[j]))):
                q = boxes[j]
                if _area(_shared(b, q)) < JOIN_INSIDE * _area(b):
                    break
                u = [min(b[0], q[0]), min(b[1], q[1]), max(b[2], q[2]), max(b[3], q[3])]
                if u[2] - u[0] > JOIN_WIDTH * (q[2] - q[0]) or any(
                        _area(_shared(u, boxes[k])) - _area(_shared(q, boxes[k])) > JOIN_THIRD * _area(boxes[k])
                        for k in body() if k not in (i, j)):
                    continue
                boxes[j], conf[j] = u, max(conf[i], conf[j])
                live.remove(i)
                return True
        return False

    while join_one():
        pass
    for i in sorted((i for i in live if regions[i].label in HEADS), key=lambda i: _area(boxes[i])):
        b = boxes[i]
        if any(j != i and regions[j].label in HEADS and _area(boxes[j]) >= _area(b)
               and _area(_shared(b, boxes[j])) >= JOIN_HEADS * _area(b) for j in live):
            live.remove(i)

    out = []
    for i in live:
        r, b = regions[i], tuple(boxes[i])
        if b != r.bbox.to_tuple():
            r = replace(r, bbox=BBox(*b), confidence=conf[i], source="" if r.source == "weak" else r.source,
                        image=None if image is None else image.crop(b))
        out.append(r)
    return out


class _Ink:
    """Where a page has print: darker than its surroundings' paper, told in 256-px tiles (each with 64 px around it)."""

    def __init__(self, page):
        g = np.asarray(page.convert("L")).astype(np.int16)
        h, w = g.shape
        self.ink = np.zeros((h, w), bool)
        for y in range(0, h, 256):
            for x in range(0, w, 256):
                dark, paper = np.percentile(g[max(0, y - 64):y + 320, max(0, x - 64):x + 320], (2, 60))
                if paper - dark > 30:
                    self.ink[y:y + 256, x:x + 256] = g[y:y + 256, x:x + 256] < paper - 0.35 * (paper - dark)
        self._sum = np.pad(self.ink.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))

    def count(self, b) -> int:
        h, w = self.ink.shape
        x0, y0, x1, y1 = max(0, b[0]), max(0, b[1]), min(w, b[2]), min(h, b[3])
        if x1 <= x0 or y1 <= y0:
            return 0
        s = self._sum
        return int(s[y1, x1] - s[y0, x1] - s[y1, x0] + s[y0, x0])

    def share(self, b, parts) -> float:
        """The share of *b*'s ink inside any of *parts*."""
        n = self.count(b)
        if not n:
            return 0.0
        x0, y0, x1, y1 = b
        inside = np.zeros((y1 - y0, x1 - x0), bool)
        for q in parts:
            c = _shared(b, q)
            if c[2] > c[0] and c[3] > c[1]:
                inside[c[1] - y0:c[3] - y0, c[0] - x0:c[2] - x0] = True
        return float((self.ink[y0:y1, x0:x1] & inside).sum() / n)

    def clean_cut(self, part, region):
        """*part* of *region* with each edge that lies inside the region moved inward to 3 blank rows or columns, so
        that whiting it out cuts no print; None when there are none within reach."""
        x0, y0, x1, y1 = part

        def move(edge, step, strip, length):
            for d in range(REACH + 1):
                if self.count(strip(edge + step * d)) <= max(3, 0.004 * length * 3):
                    return edge + step * d
            return None

        if y0 > region[1] + 3:
            y0 = move(y0, 1, lambda v: (x0, v, x1, v + 3), x1 - x0)
        if y0 is None:
            return None
        if y1 < region[3] - 3:
            y1 = move(y1, -1, lambda v: (x0, v - 3, x1, v), x1 - x0)
        if y1 is None or y1 - y0 < SMALL:
            return None
        if x0 > region[0] + 6:
            x0 = move(x0, 1, lambda v: (v, y0, v + 3, y1), y1 - y0)
        if x0 is None:
            return None
        if x1 < region[2] - 6:
            x1 = move(x1, -1, lambda v: (v - 3, y0, v, y1), y1 - y0)
        if x1 is None or x1 - x0 < SMALL:
            return None
        return x0, y0, x1, y1


def owned_print(page, articles: list[list]) -> tuple[list[list], dict[int, list[tuple]]]:
    """Which region reads print that two of them show: *articles* less the regions left with no print of their own,
    and, by ``id()`` of a region, the boxes to white out of its crop.

    A region gives way to a surely detected one if it is a gap the layout filled in or a weak box, a body to a heading, and otherwise the
    larger to the smaller.  An article's own headlines are left to ``mask``.  Shared print is whited out only where the
    cut runs through blank paper; elsewhere both keep it.  Doing it again to its own result changes nothing."""
    def box(g):
        return g.bbox.to_tuple()

    def rank(g):
        return g.label == "text" or g.source == "weak", g.label not in HEADS, _area(box(g)), box(g)

    ink = _Ink(page)
    every = [(i, g) for i, art in enumerate(articles) for g in art]
    masks, gone = {}, set()
    for i, r in sorted(every, key=lambda t: rank(t[1])):
        b, cut = box(r), []
        for j, o in every:
            if o is r or id(o) in gone or rank(o) >= rank(r) or (i == j and o.label in HEADS):
                continue
            q = _shared(b, box(o))
            if q[2] - q[0] < SMALL or q[3] - q[1] < SMALL:
                continue
            q = ink.clean_cut(q, b)
            if q:
                cut.append(q)
        if cut:
            own = [box(h) for h in articles[i] if h is not r and h.label in HEADS]
            if 1 - ink.share(b, cut + own) < LEFT:
                gone.add(id(r))
            else:
                masks[id(r)] = cut
    kept = [[g for g in art if id(g) not in gone] for art in articles]
    return [art for art in kept if art], masks
