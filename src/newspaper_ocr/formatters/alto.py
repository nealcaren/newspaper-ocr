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


def _bare(t: str) -> str:
    """Case-folded, without trailing punctuation: how a hyphenated word's halves are compared."""
    return re.sub(r"[^\w]+$", "", t).lower()


def region_lines(region, cw: float) -> list[Line]:
    """The region's final text as printed lines of words.

    Nothing for a region whose final status is blanked or failed (hallucination,
    error, timeout) or whose text is empty.  The words written are always the
    region's final text: its lines only say where they are.  Final tokens are
    aligned to the lines' words (a line without word boxes has its text spread
    over its box), case-insensitively, a hyphenated pair as one word; a token
    that matches takes that word's box, one that doesn't (cleanup or a
    correction changed it) is placed on its neighbour's line (WC 0.5).  With no
    lines, the text is laid out over the region (WC 0.2).
    """
    from difflib import SequenceMatcher
    from newspaper_ocr.word_geometry import region_words
    text = xml_text(region.text or "").strip()
    if region.status in UNWRITTEN or not text:
        return []
    rb = (region.bbox.x0, region.bbox.y0, region.bbox.x1, region.bbox.y1)
    lines = [ln for ln in region.lines if ln.words or (ln.text or "").strip()]
    if not lines:
        return region_words(text, rb, [], cw)
    # the lines' words as units: a word, or a hyphenated pair (its halves on two lines)
    units = []                                    # [kind, key, [(Word, line index)]]
    for li, ln in enumerate(lines):
        for w in (ln.words or _spread(ln.text, ln.bbox, 0.5, "interp")):
            if (w.hyphen == 2 and units and units[-1][0] == "pair" and len(units[-1][2]) == 1
                    and units[-1][2][0][0].full == w.full):
                units[-1][2].append((w, li))
            elif w.hyphen == 1 and w.full:
                units.append(["pair", _bare(w.full), [(w, li)]])
            else:
                units.append(["word", w.text.lower(), [(w, li)]])
    for u in units:
        if u[0] == "pair" and len(u[2]) < 2:
            u[0], u[1] = "word", u[2][0][0].text.lower()
    pairs = {u[1] for u in units if u[0] == "pair"}
    toks = [t for t in (xml_text(t) for t in text.split()) if t]
    fin, i = [], 0                                # [key, [tokens]]
    while i < len(toks):
        if i + 1 < len(toks) and _bare(toks[i].rstrip("-") + toks[i + 1]) in pairs:
            fin.append([_bare(toks[i].rstrip("-") + toks[i + 1]), toks[i:i + 2]])
            i += 2
            continue
        fin.append([_bare(toks[i]) if _bare(toks[i]) in pairs else toks[i].lower(), [toks[i]]])
        i += 1
    placed = [None] * len(fin)                    # per final unit: [(Word, line index)]
    sm = SequenceMatcher(None, [f[0] for f in fin], [u[1] for u in units], autojunk=False)
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            f, u = fin[blk.a + k], units[blk.b + k]
            if u[0] == "pair":
                (w1, l1), (w2, l2) = u[2]
                if len(f[1]) == 2:
                    t1, t2 = f[1][0].rstrip("-"), f[1][1]
                else:
                    t1, t2 = w1.text, w2.text
                full = re.sub(r"[^\w]+$", "", "".join(f[1]).replace("-", "") if len(f[1]) == 2 else f[1][0])
                placed[blk.a + k] = [(replace(w1, text=t1, full=full), l1), (replace(w2, text=t2, full=full), l2)]
            else:
                w, li = u[2][0]
                placed[blk.a + k] = [(replace(w, text=f[1][0], hyphen=0, full=""), li)]
    # unmatched final tokens: on the line of the word before them (or after), between the two
    i = 0
    while i < len(fin):
        if placed[i] is not None:
            i += 1
            continue
        j = i
        while j < len(fin) and placed[j] is None:
            j += 1
        run = [t for f in fin[i:j] for t in f[1]]
        prev = placed[i - 1][-1] if i > 0 else None
        nxt = placed[j][0] if j < len(fin) else None
        if prev is None and nxt is None:
            return region_words(text, rb, [], cw)
        if prev is not None and (nxt is None or nxt[1] != prev[1] or nxt[0].bbox.x0 <= prev[0].bbox.x1):
            li = prev[1]
            x0, x1 = prev[0].bbox.x1, lines[li].bbox.x1
        else:
            li = nxt[1]
            x0 = prev[0].bbox.x1 if prev is not None and prev[1] == li else lines[li].bbox.x0
            x1 = nxt[0].bbox.x0
        lb = lines[li].bbox
        if x1 - x0 < 2 * len(run):                # no room beside it: share the line's box
            x0, x1 = lb.x0, lb.x1
        room = BBox(int(x0), lb.y0, max(int(x0) + 1, int(x1)), lb.y1)
        ws = _spread(" ".join(run), room, 0.5, "interp")
        for k in range(i, j):
            placed[k] = []
        placed[i] = [(w, li) for w in ws]
        i = j
    by_line: dict = {}
    for unit in placed:
        for w, li in unit or []:
            by_line.setdefault(li, []).append(w)
    out = []
    for li in sorted(by_line, key=lambda li: next(k for k, unit in enumerate(placed) if any(x[1] == li for x in unit or []))):
        ws = by_line[li]
        out.append(Line(bbox=_union([w.bbox for w in ws]), image=None, text=" ".join(w.text for w in ws),
                        confidence=min(w.confidence for w in ws), words=ws))
    return out
