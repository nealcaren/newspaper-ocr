"""American Stories articles: the scheme's layout units, and their crops (as-reocr's ``gated/hfpages.py``).

The layout is AS YOLO with its boxes kept as detected (:class:`~newspaper_ocr.layout_processor.LayoutProcessor`
``overlaps="keep"``, #83).  :func:`group_as` groups its regions into American Stories' units, and :func:`crops` cuts
each region's crop, whiting out an article's own headlines inside its article box: they are read from their own
crops, and on the keep-boxes pilot reading them twice put 3.0% of LoC's words in the text twice.
"""
from __future__ import annotations

from dataclasses import dataclass

from newspaper_ocr.scheme.reader import PAD, crop_jpeg

#: Labels that aren't read (as American Stories drops them); ads are read when asked for, one article each.
SKIP = {"abandon", "figure", "masthead", "newspaper_header", "page_number", "photograph", "cartoon_or_advertisement"}
AD = "cartoon_or_advertisement"
#: Labels whose crops are headlines (the article's ``headline`` text).
OPENS = {"title", "headline"}
#: Labels that join the article box below them.
HEADS = {"headline", "title", "author"}


def group_as(regions: list, ads: bool = True, reach: float = 150, span_headlines: bool = False) -> list[list]:
    """American Stories' units, in reading order: every article box is an article of its own; each headline or byline
    joins the nearest article box below it in its column (top within *reach* px of its bottom, or the headline nested
    in the box's top), or the headline right below it, so a stacked deck of headlines joins what its lowest joins; a
    deck with no box below stands together.  Tables, captions and (with *ads*) ads are articles of their own;
    mastheads, page numbers and pictures aren't read.  Each article lists its headlines (top first, a byline after a
    headline at the same height) and then its box.

    With *span_headlines*, a headline over several columns that start right below it
    (:func:`~newspaper_ocr.layout_processor.headline_spans`) joins the first of them, not the one it covers most.

    On 1,200 pilot pages, against AS's own articles: 97% of same-article box pairs were one AS article and 93% of AS's
    were one of these.
    """
    def xov(a, b):
        w = min(a.bbox.x1, b.bbox.x1) - max(a.bbox.x0, b.bbox.x0)
        return w / max(1, min(a.bbox.x1 - a.bbox.x0, b.bbox.x1 - b.bbox.x0))

    bodies = [g for g in regions if g.label == "article"]
    heads = sorted((g for g in regions if g.label in HEADS), key=lambda g: -g.bbox.y1)   # bottom first
    first = {}                     # headline -> the first of the columns it stands over
    if span_headlines:
        from newspaper_ocr.layout_processor import headline_spans
        first = {id(regions[h]): regions[under[0]] for h, under in headline_spans(regions).items()
                 if regions[under[0]].label == "article"}
    owner = {}                     # headline -> the article box it joins, or the lowest headline of a box-less stack
    for h in heads:
        if id(h) in first:
            owner[id(h)] = first[id(h)]
            continue
        best = None
        for c in bodies + [x for x in heads if id(x) in owner]:          # article boxes, headlines already placed
            if c is h or xov(h, c) < 0.5 or c.bbox.y1 <= h.bbox.y1 or c.bbox.y0 < h.bbox.y0 - 10:
                continue
            gap = max(0, c.bbox.y0 - h.bbox.y1)
            if gap <= reach and (best is None or gap < best[0]):
                best = (gap, c)
        if best is None:
            owner[id(h)] = None
        elif best[1].label == "article":
            owner[id(h)] = best[1]
        else:                      # a headline below: join what it joins
            owner[id(h)] = owner[id(best[1])] or best[1]
    arts = []
    for g in regions:                                   # reading order of the article boxes and loose items
        if g.label in SKIP and not (ads and g.label == AD):
            continue
        if g.label in HEADS and owner.get(id(g)) is not None:
            continue
        mine = sorted((h for h in regions if owner.get(id(h)) is g), key=lambda h: (h.bbox.y0, h.label == "author"))
        arts.append(mine + [g])
    return arts


def layout(image, detector=None, processor=None, span_headlines: bool = False):
    """The page's regions in reading order: AS YOLO (regions only) with its boxes kept as detected
    (``LayoutProcessor(overlaps="keep")``: its filter, rescue, gap filling and reading order).  *span_headlines* is the
    default processor's."""
    if detector is None:
        from newspaper_ocr.detectors.as_yolo import AsYoloDetector
        detector = AsYoloDetector(skip_lines=True)
    if processor is None:
        from newspaper_ocr.layout_processor import LayoutProcessor
        processor = LayoutProcessor(overlaps="keep", span_headlines=span_headlines)
    return processor.process(detector.detect(image)).regions


def kind(label: str) -> str:
    """A region's part in its article: ``headline``, ``ad`` or ``article`` (body)."""
    return "headline" if label in OPENS else "ad" if label == AD else "article"


@dataclass
class Crop:
    """One region to read: its article (index on the page) and place in it, the region, and its JPEG crop."""
    article: int
    box: int
    region: object
    kind: str
    jpeg: bytes


def crops(page, articles: list[list], pad: int = PAD, mask: bool = True, pad_frac: float | None = None,
          mask_neighbours: bool = False, span_headlines: bool = False, reach: float = 150) -> list[Crop]:
    """Every region's crop, article by article (*page* a PIL image, in the regions' px).  With *mask*, an article
    box's crop has the same article's headline, title and byline boxes whited out (unrelated boxes are left).
    *pad_frac* limits the pad above and below to that share of each box's height (see :func:`.reader.crop_jpeg`).
    With *mask_neighbours*, every other region read on the page is whited out where it falls in a crop's pad (never
    inside the crop's own box): a thin heading's crop then can't take in the first line of the region below it.
    With *span_headlines*, a headline can join another column's article than it would without; it is still whited out
    (with *mask*) of the box it would have joined, within *reach* px as in :func:`group_as`, so it isn't read there."""
    every = [g for art in articles for g in art] if mask_neighbours else []
    moved = {}                     # article box -> the headlines it would have without span_headlines
    if span_headlines and mask:
        # in the order they would have without it, which settles which of two boxes equally near a headline has it
        from newspaper_ocr.layout_processor import LayoutProcessor
        before = LayoutProcessor(overlaps="keep")._reading_order([g for art in articles for g in art])
        moved = {id(art[-1]): art[:-1] for art in group_as(before, reach=reach)}
    out = []
    for i, art in enumerate(articles):
        for j, g in enumerate(art):
            b = g.bbox
            heads = ([(h.bbox.x0, h.bbox.y0, h.bbox.x1, h.bbox.y1) for h in art if h is not g and h.label in HEADS]
                     if mask and g.label == "article" else [])
            if g.label == "article":
                heads += [(h.bbox.x0, h.bbox.y0, h.bbox.x1, h.bbox.y1) for h in moved.get(id(g), ())
                          if not any(h is x for x in art)]
            others = [(h.bbox.x0, h.bbox.y0, h.bbox.x1, h.bbox.y1) for h in every if h is not g]
            out.append(Crop(i, j, g, kind(g.label), crop_jpeg(page, (b.x0, b.y0, b.x1, b.y1), pad, heads,
                                                                pad_frac=pad_frac, neighbours=others)))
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
