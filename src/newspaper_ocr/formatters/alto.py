"""ALTO v2 in the NDNP profile: the format Chronicling America and Open ONI sites
(DigitalNC and other state newspaper projects) index for search and hit
highlighting.

Structure and units follow NDNP's ALTO: ``inch1200`` measurement on the page
image (or ``pixel``), ``Page/PrintSpace/TextBlock/TextLine/String`` with ``SP``
between words, and a word hyphenated across a line end as ``HypPart1`` +
``HYP`` + ``HypPart2`` with the whole word in ``SUBS_CONTENT``.  ``WC`` is how
the word's box was found (:data:`newspaper_ocr.word_geometry.CONFIDENCE`):
1.0 a detected word that reads the same, 0.8 aligned between those, 0.5 placed
on its line, 0.2 laid out in its region.

Word boxes come from ``Pipeline(word_geometry="doctr")``.  Without them, a
region's words are spread over its line boxes or, with none, in rows over the
region (WC 0.2), so the file is valid and searchable but highlights are rough.

Open ONI builds its search text from each ``String``'s ``CONTENT``, line by
line in file order, and ignores ``SUBS_CONTENT``.
"""
from __future__ import annotations

from xml.sax.saxutils import escape, quoteattr

from newspaper_ocr.formatters.base import Formatter
from newspaper_ocr.models import BBox, Line, PageLayout, Word

NS = "http://www.loc.gov/standards/alto/ns-v2#"


class AltoFormatter(Formatter):
    """ALTO v2 (NDNP profile).

    *units* is ``"inch1200"`` (NDNP) or ``"pixel"``; *dpi* is the page image's
    resolution, for inch1200.  *file_name* and *physical_img_nr* fill
    ``sourceImageInformation`` and ``Page/@PHYSICAL_IMG_NR`` (match the batch's
    when replacing a file).
    """

    def __init__(self, units: str = "inch1200", dpi: float = 300, file_name: str = "",
                 physical_img_nr: int | str = 1, language: str = "eng", software: str = "newspaper-ocr"):
        if units not in ("inch1200", "pixel"):
            raise ValueError("units must be 'inch1200' or 'pixel'")
        self.units, self.dpi, self.file_name = units, dpi, file_name
        self.physical_img_nr, self.language, self.software = physical_img_nr, language, software

    def format(self, layout: PageLayout) -> str:
        from importlib.metadata import PackageNotFoundError, version
        try:
            ver = version("newspaper-ocr")
        except PackageNotFoundError:  # pragma: no cover
            ver = ""
        k = 1200 / self.dpi if self.units == "inch1200" else 1.0
        q = lambda v: str(int(round(v * k)))
        W, H = layout.width or layout.image.size[0], layout.height or layout.image.size[1]
        settings = ("Word positions: WC is how each word's box was found: 1.0 a detected word that reads the same, "
                    "0.8 aligned between those, 0.5 placed on its printed line, 0.2 laid out in its region.")
        out = ['<?xml version="1.0" encoding="UTF-8"?>',
               f'<alto xmlns="{NS}" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
               f'xsi:schemaLocation="{NS} http://www.loc.gov/standards/alto/alto-v2.0.xsd">',
               f'<Description><MeasurementUnit>{self.units}</MeasurementUnit>',
               f'<sourceImageInformation><fileName>{escape(self.file_name)}</fileName></sourceImageInformation>',
               '<OCRProcessing ID="OCR.0"><ocrProcessingStep>',
               f'<processingStepSettings>{escape(settings)}</processingStepSettings>',
               f'<processingSoftware><softwareCreator>{escape(self.software)}</softwareCreator>'
               f'<softwareName>newspaper-ocr</softwareName><softwareVersion>{escape(ver)}</softwareVersion>'
               '</processingSoftware></ocrProcessingStep></OCRProcessing></Description>',
               '<Styles><TextStyle ID="TS_10.0" FONTSIZE="10.0"/></Styles>',
               f'<Layout><Page ID="PAGE.0" HEIGHT="{q(H)}" WIDTH="{q(W)}" PHYSICAL_IMG_NR="{self.physical_img_nr}" '
               f'PROCESSING="OCR.0">',
               f'<PrintSpace ID="PS.0" HEIGHT="{q(H)}" WIDTH="{q(W)}" HPOS="0" VPOS="0">']
        cw = max(4.0, W / 600)
        for bi, region in enumerate(layout.regions, 1):
            lines = region_lines(region, cw)
            if not lines:
                continue
            bx = _union([ln.bbox for ln in lines])
            out.append(f'<TextBlock ID="TB.{bi}" HPOS="{q(bx.x0)}" VPOS="{q(bx.y0)}" WIDTH="{q(bx.x1 - bx.x0)}" '
                       f'HEIGHT="{q(bx.y1 - bx.y0)}" language="{self.language}">')
            for li, ln in enumerate(lines):
                lb = ln.bbox
                out.append(f'<TextLine ID="TB.{bi}_{li}" HPOS="{q(lb.x0)}" VPOS="{q(lb.y0)}" '
                           f'WIDTH="{q(lb.x1 - lb.x0)}" HEIGHT="{q(lb.y1 - lb.y0)}">')
                prev = None
                for si, w in enumerate(ln.words):
                    b = w.bbox
                    if prev is not None and b.x0 > prev.x1:
                        out.append(f'<SP WIDTH="{q(b.x0 - prev.x1)}" HPOS="{q(prev.x1)}" VPOS="{q(b.y0)}"/>')
                    last = si == len(ln.words) - 1
                    hyp = w.hyphen == 1 and last
                    text, x1 = w.text, b.x1
                    if hyp:                       # the printed hyphen: the last third of a character
                        hw = min(cw, (b.x1 - b.x0) / 3)
                        x1 = b.x1 - hw
                    sub = ""
                    if w.hyphen in (1, 2) and w.full and (w.hyphen == 2 or hyp):
                        sub = f' SUBS_TYPE="HypPart{w.hyphen}" SUBS_CONTENT={quoteattr(w.full)}'
                    out.append(f'<String ID="TB.{bi}_{li}_{si}" STYLEREFS="TS_10.0" HEIGHT="{q(b.y1 - b.y0)}" '
                               f'WIDTH="{q(max(1, x1 - b.x0))}" HPOS="{q(b.x0)}" VPOS="{q(b.y0)}" '
                               f'CONTENT={quoteattr(text)}{sub} WC="{w.confidence:.2f}"/>')
                    if hyp:
                        out.append(f'<HYP WIDTH="{q(b.x1 - x1)}" HPOS="{q(x1)}" VPOS="{q(b.y0)}" CONTENT="-"/>')
                    prev = b
                out.append('</TextLine>')
            out.append('</TextBlock>')
        out.append('</PrintSpace></Page></Layout></alto>')
        return "\n".join(out) + "\n"


def _union(boxes: list[BBox]) -> BBox:
    return BBox(min(b.x0 for b in boxes), min(b.y0 for b in boxes), max(b.x1 for b in boxes), max(b.y1 for b in boxes))


def region_lines(region, cw: float) -> list[Line]:
    """The region's printed lines with words: its own (word geometry), else its
    line boxes with the line's words spread over each, else rows over the region."""
    if any(ln.words for ln in region.lines):
        return [ln for ln in region.lines if ln.words]
    from newspaper_ocr.word_geometry import region_words
    if region.lines and any((ln.text or "").strip() for ln in region.lines):
        out = []
        for ln in region.lines:
            toks = (ln.text or "").split()
            if not toks:
                continue
            b = ln.bbox
            room = b.x1 - b.x0
            total = sum(len(t) for t in toks) + 0.5 * (len(toks) + 1)
            x, words = b.x0 + 0.5 * room / total, []
            for t in toks:
                w = room * len(t) / total
                words.append(Word(BBox(int(x), b.y0, max(int(x) + 1, int(x + w)), b.y1), t, 0.5, "interp"))
                x += w + 0.5 * room / total
            out.append(Line(bbox=b, image=None, text=ln.text, confidence=0.5, words=words))
        return out
    text = (region.text or "").strip()
    if not text:
        return []
    rb = (region.bbox.x0, region.bbox.y0, region.bbox.x1, region.bbox.y1)
    return region_words(text, rb, [], cw)
