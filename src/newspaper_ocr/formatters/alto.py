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

import re
from dataclasses import replace
from xml.sax.saxutils import escape as _escape, quoteattr as _quoteattr

from newspaper_ocr.formatters.base import Formatter
from newspaper_ocr.models import BBox, Line, PageLayout, Word

NS = "http://www.loc.gov/standards/alto/ns-v2#"

#: Code points XML 1.0 forbids (C0 controls but tab/newline/CR, surrogates, U+FFFE/U+FFFF).
_XML_BAD = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")


def xml_text(s) -> str:
    return _XML_BAD.sub("", str(s))


def escape(s) -> str:
    return _escape(xml_text(s))


def quoteattr(s) -> str:
    return _quoteattr(xml_text(s))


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
        try:
            physical_img_nr = int(physical_img_nr)
        except (TypeError, ValueError):
            raise ValueError(f"physical_img_nr must be an integer (ALTO xs:int); got {physical_img_nr!r}") from None
        if not 0 <= physical_img_nr <= 2 ** 31 - 1:
            raise ValueError(f"physical_img_nr must be in 0..2147483647 (xs:int); got {physical_img_nr}")
        if dpi <= 0:
            raise ValueError("dpi must be positive")
        if not re.fullmatch(r"[A-Za-z]{1,8}(-[A-Za-z0-9]{1,8})*", language or ""):
            raise ValueError(f"language must be a language tag (xs:language), e.g. 'eng'; got {language!r}")
        self.units, self.dpi, self.file_name = units, dpi, file_name
        self.physical_img_nr, self.language, self.software = physical_img_nr, language, software

    def format(self, layout: PageLayout) -> str:
        from importlib.metadata import PackageNotFoundError, version
        try:
            ver = version("newspaper-ocr")
        except PackageNotFoundError:  # pragma: no cover
            ver = ""
        k = 1200 / self.dpi if self.units == "inch1200" else 1.0
        q = lambda v: str(max(0, int(round(v * k))))
        span = lambda a, b: str(max(1, int(round(b * k)) - int(round(a * k))))   # extent from rounded ends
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
        lang = quoteattr(self.language)
        for bi, region in enumerate(layout.regions, 1):
            lines = [ln for ln in region_lines(region, cw) if ln.words]
            if not lines:
                continue
            _pair_hyphens(lines)
            bx = _union([w.bbox for ln in lines for w in ln.words])
            out.append(f'<TextBlock ID="TB.{bi}" HPOS="{q(bx.x0)}" VPOS="{q(bx.y0)}" WIDTH="{span(bx.x0, bx.x1)}" '
                       f'HEIGHT="{span(bx.y0, bx.y1)}" language={lang}>')
            for li, ln in enumerate(lines):
                lb = _union([w.bbox for w in ln.words])
                out.append(f'<TextLine ID="TB.{bi}_{li}" HPOS="{q(lb.x0)}" VPOS="{q(lb.y0)}" '
                           f'WIDTH="{span(lb.x0, lb.x1)}" HEIGHT="{span(lb.y0, lb.y1)}">')
                prev = None
                for si, w in enumerate(ln.words):
                    b = w.bbox
                    if prev is not None and int(round(b.x0 * k)) > int(round(prev.x1 * k)):
                        out.append(f'<SP WIDTH="{span(prev.x1, b.x0)}" HPOS="{q(prev.x1)}" VPOS="{q(b.y0)}"/>')
                    hyp = w.hyphen == 1 and si == len(ln.words) - 1
                    x1 = b.x1
                    if hyp:                       # the printed hyphen: the end of the box
                        x1 = b.x1 - min(cw, (b.x1 - b.x0) / 3)
                    sub = f' SUBS_TYPE="HypPart{w.hyphen}" SUBS_CONTENT={quoteattr(w.full)}' if w.hyphen in (1, 2) else ""
                    out.append(f'<String ID="TB.{bi}_{li}_{si}" STYLEREFS="TS_10.0" HEIGHT="{span(b.y0, b.y1)}" '
                               f'WIDTH="{span(b.x0, x1)}" HPOS="{q(b.x0)}" VPOS="{q(b.y0)}" '
                               f'CONTENT={quoteattr(w.text)}{sub} WC="{min(1.0, max(0.0, w.confidence)):.2f}"/>')
                    if hyp:
                        out.append(f'<HYP WIDTH="{span(x1, b.x1)}" HPOS="{q(x1)}" VPOS="{q(b.y0)}" CONTENT="-"/>')
                    prev = b
                out.append('</TextLine>')
            out.append('</TextBlock>')
        out.append('</PrintSpace></Page></Layout></alto>')
        return "\n".join(out) + "\n"


def _union(boxes: list[BBox]) -> BBox:
    return BBox(min(b.x0 for b in boxes), min(b.y0 for b in boxes), max(b.x1 for b in boxes), max(b.y1 for b in boxes))


def _pair_hyphens(lines: list[Line]) -> None:
    """Keep a hyphenated pair only as HypPart1 ending one line and HypPart2 starting
    the next; any other part is written as a plain word (no orphan halves)."""
    for i, ln in enumerate(lines):
        for j, w in enumerate(ln.words):
            if w.hyphen == 1:
                nxt = lines[i + 1].words[0] if i + 1 < len(lines) and lines[i + 1].words else None
                if not (j == len(ln.words) - 1 and nxt is not None and nxt.hyphen == 2 and nxt.full == w.full):
                    w.hyphen, w.full = 0, ""
            elif w.hyphen == 2:
                prv = lines[i - 1].words[-1] if i > 0 and lines[i - 1].words else None
                if not (j == 0 and prv is not None and prv.hyphen == 1 and prv.full == w.full):
                    w.hyphen, w.full = 0, ""


def _spread(text: str, b: BBox, conf: float, source: str) -> list[Word]:
    toks = [t for t in (xml_text(t) for t in (text or "").split()) if t]
    if not toks:
        return []
    room = b.x1 - b.x0
    total = sum(len(t) for t in toks) + 0.5 * (len(toks) + 1)
    x, words = b.x0 + 0.5 * room / total, []
    for t in toks:
        w = room * len(t) / total
        words.append(Word(BBox(int(x), b.y0, max(int(x) + 1, int(x + w)), b.y1), t, conf, source))
        x += w + 0.5 * room / total
    return words


#: Region statuses whose text is not written: a blanked read, a failure, a placeholder.
UNWRITTEN = frozenset({"hallucination", "error", "timeout"})


def _same_text(a: str, b: str) -> bool:
    n = lambda t: re.sub(r"[^a-z0-9]", "", (t or "").lower())
    return n(a) == n(b)


def region_lines(region, cw: float) -> list[Line]:
    """The region's printed lines with words, in order, for its final text.

    Nothing for a region whose final status is blanked or failed (hallucination,
    error, timeout) or whose text is empty.  Otherwise its lines when they
    carry that text (word geometry builds them from it; a line recognizer's
    lines unless cleanup changed the text): a line's own words, else its text
    spread over its box.  When the lines don't match the final text, that text
    is laid out over the region (WC 0.2).  Words with no XML-writable text are
    dropped.
    """
    from newspaper_ocr.word_geometry import region_words
    text = xml_text(region.text or "").strip()
    if region.status in UNWRITTEN or not text:
        return []
    out = []
    if region.lines and any(ln.words or (ln.text or "").strip() for ln in region.lines):
        for ln in region.lines:
            words = ([replace(w) for w in ln.words if xml_text(w.text).strip()] if ln.words   # copies: pairing edits them
                     else _spread(ln.text, ln.bbox, 0.5, "interp"))
            if words:
                out.append(Line(bbox=ln.bbox, image=None, text=" ".join(w.text for w in words),
                                confidence=min(w.confidence for w in words), words=words))
        if _same_text(" ".join(ln.text for ln in out), text) or _same_text(
                " ".join(w.full if w.hyphen == 1 else ("" if w.hyphen == 2 else w.text) for ln in out for w in ln.words), text):
            return out
    rb = (region.bbox.x0, region.bbox.y0, region.bbox.x1, region.bbox.y1)
    return region_words(text, rb, [], cw)
