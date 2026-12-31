"""Boxes on the same print put together, before the layout is made (``join_boxes``, off in the named profiles).

American Stories' boxes are kept as detected (``overlaps="keep"``), so print inside two of them is read twice.
``repeats`` takes that out once both are read, but not where one box lies over several columns with smaller boxes in it:
:func:`join_boxes` puts those together first.
"""
from __future__ import annotations

from dataclasses import replace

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
