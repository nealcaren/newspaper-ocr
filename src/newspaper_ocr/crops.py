"""American Stories articles: the scheme's layout units, and their crops (as-reocr's ``gated/hfpages.py``).

The layout is AS YOLO with its boxes kept as detected (:class:`~newspaper_ocr.layout_processor.LayoutProcessor`
``overlaps="keep"``, #83).  :func:`group_as` groups its regions into American Stories' units, and :func:`crops` cuts
each region's crop, whiting out an article's own headlines inside its article box: they are read from their own
crops, and on the keep-boxes pilot reading them twice put 3.0% of LoC's words in the text twice.
"""
from __future__ import annotations

import io
from dataclasses import dataclass

from PIL import Image

from newspaper_ocr.verdict import CROP_PAD

#: px of page around a region in its crop.
PAD = CROP_PAD

#: Labels that aren't read (as American Stories drops them); ads are read when asked for, one article each.
SKIP = {"abandon", "figure", "masthead", "newspaper_header", "page_number", "photograph", "cartoon_or_advertisement"}
AD = "cartoon_or_advertisement"
#: The page's furniture, of those: read when asked for, each an article of its own.
FURNITURE = {"masthead", "newspaper_header", "page_number"}
#: The part of it with words worth reading: the layout model puts real headings and notices in these too.
MASTHEADS = {"masthead", "newspaper_header"}
#: Labels whose crops are headlines (the article's ``headline`` text).
OPENS = {"title", "headline"}
#: Columns whose tops are this near in height, as a share of the headline's, start level under it.
LEVEL = 0.25
#: Labels that join the article box below them.
HEADS = {"headline", "title", "author"}


def group_as(regions: list, ads: bool = True, reach: float = 150, span_headlines: bool = False,
             furniture: bool = False, mastheads: bool = False, page_order: bool = False) -> list[list]:
    """American Stories' units, in reading order: every article box is an article of its own; each headline or byline
    joins the nearest article box below it in its column (top within *reach* px of its bottom, or the headline nested
    in the box's top), or the headline right below it, so a stacked deck of headlines joins what its lowest joins; a
    deck with no box below stands together.  Tables, captions and (with *ads*) ads are articles of their own;
    pictures aren't read, nor (without *furniture*) mastheads, running headers and page numbers; *mastheads* reads the
    first two and not page numbers.  Each article lists its headlines (top first, a byline after a
    headline at the same height) and then its box.

    With *span_headlines*, a headline over several columns that start right below it
    (:func:`~newspaper_ocr.layout_processor.headline_spans`) joins the first of them, not the one it covers most.

    With *page_order*, the boxes of the page's heading (:func:`~newspaper_ocr.layout_processor.heading_rows`) stay
    articles of their own, before the columns, and of columns side by side (or their own headings) that start
    equally near under a headline (within :data:`LEVEL` of its height) it joins the leftmost: a few px of difference in the boxes don't decide.

    On 1,200 pilot pages, against AS's own articles: 97% of same-article box pairs were one AS article and 93% of AS's
    were one of these.
    """
    def xov(a, b):
        w = min(a.bbox.x1, b.bbox.x1) - max(a.bbox.x0, b.bbox.x0)
        return w / max(1, min(a.bbox.x1 - a.bbox.x0, b.bbox.x1 - b.bbox.x0))

    def area(r):
        return (r.bbox.x1 - r.bbox.x0) * (r.bbox.y1 - r.bbox.y0)

    def holds(a, b):               # whether the article box *a* has the smaller box *b* in it
        if a.label != "article" or area(a) <= area(b):
            return False
        w = min(a.bbox.x1, b.bbox.x1) - max(a.bbox.x0, b.bbox.x0)
        high = min(a.bbox.y1, b.bbox.y1) - max(a.bbox.y0, b.bbox.y0)
        return min(w, high) > 0 and w * high >= 0.8 * area(b)

    read = FURNITURE if furniture else MASTHEADS if mastheads else ()
    bodies = [g for g in regions if g.label == "article"]
    top = set()                    # the page's heading: no column's headlines
    if page_order:
        from newspaper_ocr.layout_processor import heading_rows
        top = {id(regions[i]) for row in heading_rows(regions) for i in row}
    heads = sorted((g for g in regions if g.label in HEADS and id(g) not in top), key=lambda g: -g.bbox.y1)  # bottom first
    first = {}                     # headline -> the first of the columns it stands over
    if span_headlines:
        from newspaper_ocr.layout_processor import headline_spans
        first = {id(regions[h]): regions[under[0]] for h, under in headline_spans(regions).items()
                 if regions[under[0]].label == "article"}
    place = {id(g): i for i, g in enumerate(regions)}
    owner = {}                     # headline -> the article box it joins, or the lowest headline of a box-less stack
    for h in heads:
        if id(h) in first:
            owner[id(h)] = first[id(h)]
            continue
        near = []
        for c in bodies + [x for x in heads if id(x) in owner]:          # article boxes, headlines already placed
            if c is h or xov(h, c) < 0.5 or c.bbox.y1 <= h.bbox.y1 or c.bbox.y0 < h.bbox.y0 - 10:
                continue
            gap = max(0, c.bbox.y0 - h.bbox.y1)
            if gap <= reach:
                near.append((gap, c))
        gap, best = min(near, key=lambda n: n[0], default=(0, None))
        if page_order and best is not None:
            # how near the columns are: a box inside one of them doesn't decide it
            gap = min(g for g, c in near if not any(holds(o, c) for _, o in near))
            level = [c for g, c in near if g <= gap + LEVEL * max(0, h.bbox.y1 - h.bbox.y0)]
            left = min(level, key=lambda c: c.bbox.x0)     # the leftmost of the columns level with it: the box read first
            best = min((c for c in level if xov(c, left) >= 0.1), key=lambda c: place[id(c)])
        # with a headline below, join what that joins
        owner[id(h)] = best if best is None or best.label == "article" else owner[id(best)] or best
    arts = []
    for g in regions:                                   # reading order of the article boxes and loose items
        if g.label in SKIP and not (ads and g.label == AD) and g.label not in read:
            continue
        if g.label in HEADS and owner.get(id(g)) is not None:
            continue
        mine = sorted((h for h in regions if owner.get(id(h)) is g), key=lambda h: (h.bbox.y0, h.label == "author"))
        arts.append(mine + [g])
    return arts


def layout(image, detector=None, processor=None, *, span_headlines: bool = False, join_boxes: bool = False,
           page_order: bool = False):
    """The page's regions in reading order: AS YOLO (regions only) with its boxes kept as detected
    (``LayoutProcessor(overlaps="keep")``: its filter, rescue, gap filling and reading order).  *span_headlines* and
    *page_order* are the default processor's.  With *join_boxes*, boxes on the same print are put together first
    (:func:`~newspaper_ocr.print_once.join_boxes`)."""
    if detector is None:
        from newspaper_ocr.detectors.as_yolo import AsYoloDetector
        detector = AsYoloDetector(skip_lines=True)
    if processor is None:
        from newspaper_ocr.layout_processor import LayoutProcessor
        processor = LayoutProcessor(overlaps="keep", span_headlines=span_headlines, page_order=page_order)
    found = detector.detect(image)
    if join_boxes:
        from newspaper_ocr.print_once import join_boxes as join
        found.regions = join(found.regions, found.width, found.height, found.image)
    return processor.process(found).regions


def kind(label: str) -> str:
    """A region's part in its article: ``headline``, ``ad`` or ``article`` (body)."""
    return "headline" if label in OPENS else "ad" if label == AD else "article"


def jpeg_bytes(img: Image.Image, quality: int) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def crop_jpeg(page: Image.Image, box, pad: int = PAD, mask=(), quality: int = 90,
              neighbours=()) -> bytes:
    """A region's crop as read: *box* (x0, y0, x1, y1) with *pad* px of page around it (inside the page), grey,
    JPEG.  Boxes in *mask* (page px) are whited out in it (an article's own headlines inside its article box).
    Boxes in *neighbours* (other regions) are whited out where they fall in the pad, never inside *box* itself,
    so the crop keeps its white margin but can't show the next region's first line."""
    from PIL import ImageDraw
    bx = (max(0, int(box[0]) - pad), max(0, int(box[1]) - pad),
          min(page.width, int(box[2]) + pad), min(page.height, int(box[3]) + pad))
    c = page.crop(bx).convert("L")
    if neighbours:
        own = (int(box[0]) - bx[0], int(box[1]) - bx[1], int(box[2]) - bx[0], int(box[3]) - bx[1])
        inside = c.crop(own)                         # the region itself, put back after: only the pad is masked
        draw = ImageDraw.Draw(c)
        for h in neighbours:
            x0, y0 = max(h[0], bx[0]) - bx[0], max(h[1], bx[1]) - bx[1]
            x1, y1 = min(h[2], bx[2]) - bx[0], min(h[3], bx[3]) - bx[1]
            if x1 > x0 and y1 > y0:
                draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=255)
        c.paste(inside, own[:2])
    if mask:
        draw = ImageDraw.Draw(c)
        for h in mask:
            x0, y0 = max(h[0], bx[0]) - bx[0], max(h[1], bx[1]) - bx[1]
            x1, y1 = min(h[2], bx[2]) - bx[0], min(h[3], bx[3]) - bx[1]
            if x1 > x0 and y1 > y0:
                draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=255)
    return jpeg_bytes(c, quality)


@dataclass
class Crop:
    """One region to read: its article (index on the page) and place in it, the region, and its JPEG crop."""
    article: int
    box: int
    region: object
    kind: str
    jpeg: bytes


#: :func:`nested_furniture`: a page number is inside a box when this share of its area is...
NESTED_INSIDE = 0.8
#: ...the box is at least this many times its size...
NESTED_LARGER = 1.3
#: ...and its edges run through blank paper: at most this share of 3 rows of pixels along an edge is ink (or 3 px of the
#: top and bottom and 1 px of a column at the sides, for specks).
NESTED_EDGE_INK = 0.005


def _clean_edges(page, box, region) -> bool:
    """Whether a small box (a page number's) cuts no print of the box around it (*region*), as far as its edges show.  Three blank rows
    must run together within 3 px of the top edge and of the bottom one.  Beside it a strip a third of its height (4 to
    24 px), wider than most gaps between letters, must be blank, as far as *region* goes.  Ink is
    told from the paper by the box's own contrast, so faded print counts; a box too faint to tell, printed light
    on dark, or on a ground darker than the page's paper is never clean."""
    import numpy as np
    x0, x1 = max(0, box.x0), min(page.width, box.x1)
    y0, y1 = max(0, box.y0), min(page.height, box.y1)
    if x1 <= x0 or y1 <= y0:
        return False
    side = min(24, max(4, round(0.35 * (y1 - y0))))
    left, right = max(0, min(x0, max(region.x0, x0 - side))), min(page.width, max(x1, min(region.x1, x1 + side)))
    top, bottom = max(0, y0 - 3), min(page.height, y1 + 3)
    a = np.asarray(page.crop((left, top, right, bottom)).convert("L"))
    small = page.resize((min(200, page.width), min(300, page.height)), 0).convert("L")       # nearest: a sample of it
    if np.median(a) < max(64, 0.7 * np.percentile(np.asarray(small), 90)):
        return False
    dark, ground, light = np.percentile(a, (2, 50, 98))
    if ground - dark < 30 or light - ground > ground - dark:
        return False
    ink = a < ground - 0.35 * (ground - dark)
    rows = ink[:, x0 - left:x1 - left].sum(axis=1)
    for y in (y0 - top, y1 - top):
        near = rows[max(0, y - 3):y + 3]
        if min((near[k:k + 3].sum() for k in range(max(1, len(near) - 2))), default=0) > max(
                3, NESTED_EDGE_INK * (x1 - x0)):
            return False
    beside = ink[y0 - top:y1 - top]
    return all(strip.sum(axis=0).max(initial=0) <= max(1, NESTED_EDGE_INK * (y1 - y0))
               for strip in (beside[:, :x0 - left], beside[:, x1 - left:]))


def nested_furniture(page, region, others) -> list[tuple[int, int, int, int]]:
    """The boxes among *others* (regions of other articles) that are page numbers, running headers or mastheads inside
    *region*, itself one of these (else none): each is read from its own crop, so *region*'s would read it a second time.  Only one
    whose edges are clear of print counts: blanking a box that cuts through a line or a word would lose it."""
    if region.label not in FURNITURE:
        return []
    b, out = region.bbox, []
    size = (b.x1 - b.x0) * (b.y1 - b.y0)
    for h in others:
        if h.label not in FURNITURE:
            continue
        c = h.bbox
        area = max(1, (c.x1 - c.x0) * (c.y1 - c.y0))
        inside = max(0, min(b.x1, c.x1) - max(b.x0, c.x0)) * max(0, min(b.y1, c.y1) - max(b.y0, c.y0))
        if inside >= NESTED_INSIDE * area and size >= NESTED_LARGER * area and _clean_edges(page, c, b):
            out.append((c.x0, c.y0, c.x1, c.y1))
    return out


def crops(page, articles: list[list], pad: int = PAD, mask: bool = True,
          mask_neighbours: bool = False, reach: float = 150, *, only=None) -> list[Crop]:
    """Every region's crop, article by article (*page* a PIL image, in the regions' px).  With *mask*, an article
    box's crop has the same article's headline, title and byline boxes whited out (unrelated boxes are left).
    With *mask_neighbours*, every other region read on the page is whited out where it falls in a crop's pad (never
    inside the crop's own box): a thin heading's crop then can't take in the first line of the region below it.
    A headline that *span_headlines* or *page_order* gave to another column's article, or to the page's heading, is
    still whited out (with *mask*) of the box it would have joined without them, within *reach* px as in
    :func:`group_as`, so it isn't read there.
    A page number or running header inside a masthead is whited out of the masthead's crop (:func:`nested_furniture`).
    *only* (a test on a region) leaves out the crops of the others."""
    every = [g for art in articles for g in art] if mask_neighbours else []
    moved = {}                     # article box -> the headlines it would have without span_headlines and page_order
    if mask:
        # in the order they would have without it, which settles which of two boxes equally near a headline has it
        from newspaper_ocr.layout_processor import LayoutProcessor
        before = LayoutProcessor(overlaps="keep")._reading_order([g for art in articles for g in art])
        moved = {id(art[-1]): art[:-1] for art in group_as(before, reach=reach)}
    out = []
    for i, art in enumerate(articles):
        for j, g in enumerate(art):
            if only is not None and not only(g):
                continue
            b = g.bbox
            heads = ([(h.bbox.x0, h.bbox.y0, h.bbox.x1, h.bbox.y1) for h in art if h is not g and h.label in HEADS]
                     if mask and g.label == "article" else [])
            if g.label == "article":
                heads += [(h.bbox.x0, h.bbox.y0, h.bbox.x1, h.bbox.y1) for h in moved.get(id(g), ())
                          if not any(h is x for x in art)]
            heads += nested_furniture(page, g, (h for other in articles if other is not art for h in other))
            others = [(h.bbox.x0, h.bbox.y0, h.bbox.x1, h.bbox.y1) for h in every if h is not g]
            out.append(Crop(i, j, g, kind(g.label), crop_jpeg(page, (b.x0, b.y0, b.x1, b.y1), pad, heads,
                                                                neighbours=others)))
    return out


def article_texts(articles: list[list], texts: dict) -> list[dict]:
    """Each article's headline (its headline crops' texts, one per line) and body (the rest, a blank line between
    boxes), from *texts* {(article, box): text}, as as-reocr's ocr.py joins them."""
    out = []
    for i, art in enumerate(articles):
        parts = [(kind(g.label), (texts.get((i, j)) or "")) for j, g in enumerate(art)]
        out.append(dict(headline="\n".join(t for k, t in parts if k == "headline"),
                        text="\n\n".join(t for k, t in parts if k != "headline")))
    return out
