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
line in file order, and ignores ``SUBS_CONTENT``.  It keys word positions by
the whole ``CONTENT``, so words joined by a dash with no space
(``Journal—Devoted``) are written as separate ``String`` elements, as ABBYY
writes them.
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
    when replacing a file).  *page_size*, ``(WIDTH, HEIGHT)`` in *units*, writes
    the page at exactly that size, scaling across and down separately, in place
    of *dpi*: for replacing a file whose page size isn't an exact multiple of
    the image's.
    """

    def __init__(self, units: str = "inch1200", dpi: float = 300, file_name: str = "",
                 physical_img_nr: int | str = 1, language: str = "eng", software: str = "newspaper-ocr",
                 page_size: tuple[float, float] | None = None):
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
        if page_size is not None and not (len(page_size) == 2 and all(v > 0 for v in page_size)):
            raise ValueError(f"page_size must be a positive (WIDTH, HEIGHT); got {page_size!r}")
        if not re.fullmatch(r"[A-Za-z]{1,8}(-[A-Za-z0-9]{1,8})*", language or ""):
            raise ValueError(f"language must be a language tag (xs:language), e.g. 'eng'; got {language!r}")
        self.units, self.dpi, self.file_name = units, dpi, file_name
        self.physical_img_nr, self.language, self.software = physical_img_nr, language, software
        self.page_size = page_size

    def format(self, layout: PageLayout) -> str:
        from importlib.metadata import PackageNotFoundError, version
        try:
            ver = version("newspaper-ocr")
        except PackageNotFoundError:  # pragma: no cover
            ver = ""
        W, H = layout.width or layout.image.size[0], layout.height or layout.image.size[1]
        kx = ky = 1200 / self.dpi if self.units == "inch1200" else 1.0
        if self.page_size is not None:
            kx, ky = self.page_size[0] / W, self.page_size[1] / H
        qx = lambda v: str(max(0, int(round(v * kx))))
        qy = lambda v: str(max(0, int(round(v * ky))))
        sx = lambda a, b: str(max(1, int(round(b * kx)) - int(round(a * kx))))   # extent from rounded ends
        sy = lambda a, b: str(max(1, int(round(b * ky)) - int(round(a * ky))))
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
               f'<Layout><Page ID="PAGE.0" HEIGHT="{qy(H)}" WIDTH="{qx(W)}" PHYSICAL_IMG_NR="{self.physical_img_nr}" '
               f'PROCESSING="OCR.0">',
               f'<PrintSpace ID="PS.0" HEIGHT="{qy(H)}" WIDTH="{qx(W)}" HPOS="0" VPOS="0">']
        cw = max(4.0, W / 600)
        lang = quoteattr(self.language)
        for bi, region in enumerate(layout.regions, 1):
            lines = [ln for ln in region_lines(region, cw) if ln.words]
            if not lines:
                continue
            lines = [replace(ln, words=[p for w in ln.words for p in _split_dashes(w)]) for ln in lines]
            _pair_hyphens(lines)
            bx = _union([w.bbox for ln in lines for w in ln.words])
            out.append(f'<TextBlock ID="TB.{bi}" HPOS="{qx(bx.x0)}" VPOS="{qy(bx.y0)}" WIDTH="{sx(bx.x0, bx.x1)}" '
                       f'HEIGHT="{sy(bx.y0, bx.y1)}" language={lang}>')
            for li, ln in enumerate(lines):
                lb = _union([w.bbox for w in ln.words])
                out.append(f'<TextLine ID="TB.{bi}_{li}" HPOS="{qx(lb.x0)}" VPOS="{qy(lb.y0)}" '
                           f'WIDTH="{sx(lb.x0, lb.x1)}" HEIGHT="{sy(lb.y0, lb.y1)}">')
                prev = None
                for si, w in enumerate(ln.words):
                    b = w.bbox
                    if prev is not None and int(round(b.x0 * kx)) > int(round(prev.x1 * kx)):
                        out.append(f'<SP WIDTH="{sx(prev.x1, b.x0)}" HPOS="{qx(prev.x1)}" VPOS="{qy(b.y0)}"/>')
                    hyp = w.hyphen == 1 and si == len(ln.words) - 1
                    x1 = b.x1
                    if hyp:                       # the printed hyphen: the end of the box
                        x1 = b.x1 - min(cw, (b.x1 - b.x0) / 3)
                    sub = f' SUBS_TYPE="HypPart{w.hyphen}" SUBS_CONTENT={quoteattr(w.full)}' if w.hyphen in (1, 2) else ""
                    out.append(f'<String ID="TB.{bi}_{li}_{si}" STYLEREFS="TS_10.0" HEIGHT="{sy(b.y0, b.y1)}" '
                               f'WIDTH="{sx(b.x0, x1)}" HPOS="{qx(b.x0)}" VPOS="{qy(b.y0)}" '
                               f'CONTENT={quoteattr(w.text)}{sub} WC="{min(1.0, max(0.0, w.confidence)):.2f}"/>')
                    if hyp:
                        out.append(f'<HYP WIDTH="{sx(x1, b.x1)}" HPOS="{qx(x1)}" VPOS="{qy(b.y0)}" CONTENT="-"/>')
                    prev = b
                out.append('</TextLine>')
            out.append('</TextBlock>')
        out.append('</PrintSpace></Page></Layout></alto>')
        return "\n".join(out) + "\n"


#: A dash joining two words with no space: em dash, en dash, or two or more hyphens.
_JOINING_DASH = re.compile(r"(?<=\S)(?:\u2014|\u2013|-{2,})+(?=\S)")


def _split_dashes(w: Word) -> list[Word]:
    """``Journal—Devoted`` as ``Journal—`` and ``Devoted``, the box divided by
    characters.  Open ONI keys word positions by the whole ``CONTENT`` (less
    end punctuation), so a joined pair would be found and highlighted by
    neither word; ABBYY splits them too.  Line-end hyphenation is left alone."""
    if w.hyphen in (1, 2) or not _JOINING_DASH.search(w.text):
        return [w]
    cuts = [m.end() for m in _JOINING_DASH.finditer(w.text)] + [len(w.text)]
    b, n = w.bbox, len(w.text)
    out, start = [], 0
    for end in cuts:
        piece = w.text[start:end]
        if piece.strip():
            out.append(replace(w, text=piece, bbox=BBox(b.x0 + (b.x1 - b.x0) * start / n, b.y0,
                                                         b.x0 + (b.x1 - b.x0) * end / n, b.y1)))
        start = end
    return out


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
    """Case-folded, without surrounding punctuation or a line-end hyphen."""
    return re.sub(r"^[^\w]+|[^\w]+$", "", t).lower()


def _pair_cut(tok: str, w) -> tuple[str, str, str]:
    """A token's two printed parts for a hyphenated pair whose first line word is *w*, and the whole (the token,
    as transcribed): cut after as many letters/digits as *w* has ('“well-known”' over 'well' 'known' -> '“well'
    'known”'), punctuation before a hyphen staying with the first part ('U.S.-based' -> 'U.S.' 'based'), the
    hyphen printed at the break dropped (ALTO writes it as HYP)."""
    al = [i for i, c in enumerate(tok) if c.isalnum()]
    n = sum(c.isalnum() for c in w.text)
    cut = al[min(max(n, 1), len(al) - 1) - 1] + 1 if len(al) > 1 else max(1, len(tok) - 1)
    first, rest = tok[:cut], tok[cut:]
    lead = re.match(r"[^\w-]*(?=-)", rest).group(0) if re.match(r"[^\w-]*-", rest) else ""
    first, rest = first + lead, rest[len(lead):]           # only punctuation leading to the break hyphen
    if rest.startswith("-") and any(c.isalnum() for c in rest):
        rest = rest[1:]
    return first, rest, tok


def region_lines(region, cw: float) -> list[Line]:
    """The region's final text as printed lines of words.

    Nothing for a region whose final status is blanked or failed (hallucination,
    error, timeout) or whose text is empty.  Otherwise every final token becomes
    exactly one word, with exactly its text; the region's lines only say where.
    Tokens are matched to the lines' words in order (case and surrounding
    punctuation aside).  Between matches, a token that is the whole of a word
    hyphenated across a line end takes both halves (a HypPart1/HypPart2 pair
    whose SUBS_CONTENT is the token), and two tokens that make one line word
    ('with in' / 'within') share its box.  Tokens still unplaced go on their
    neighbour's line (WC 0.5).  With no lines, the text is laid out over the
    region (WC 0.2).
    """
    from difflib import SequenceMatcher
    from newspaper_ocr.word_geometry import region_words
    text = xml_text(region.text or "").strip()
    if region.status in UNWRITTEN or not text:
        return []
    rb = (region.bbox.x0, region.bbox.y0, region.bbox.x1, region.bbox.y1)
    lines = [ln for ln in region.lines if ln.words or (ln.text or "").strip()]
    toks = text.split()
    if not lines:
        return _plain_tokens(region_words(text, rb, [], cw), toks)
    parts = [(w, li) for li, ln in enumerate(lines) for w in (ln.words or _spread(ln.text, ln.bbox, 0.5, "interp"))]
    got: list = [None] * len(toks)          # per token: [(Word, line)], one word or a hyphenated pair
    owner: list = [None] * len(parts)       # per line word: the token that took it
    sm = SequenceMatcher(None, [_bare(t) for t in toks], [_bare(w.text) for w, _ in parts], autojunk=False)
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            w, li = parts[blk.b + k]
            got[blk.a + k] = [(replace(w, text=toks[blk.a + k], hyphen=0, full=""), li)]
            owner[blk.b + k] = blk.a + k
    # between matches: a token over two halves of a hyphenated word, or two tokens in one word
    i = 0
    while i < len(toks):
        if got[i] is not None:
            i += 1
            continue
        j = i
        while j < len(toks) and got[j] is None:
            j += 1
        lo = max((b for b in range(len(parts)) if owner[b] is not None and owner[b] < i), default=-1)
        hi = min((b for b in range(len(parts)) if owner[b] is not None and owner[b] >= j), default=len(parts))
        free = [b for b in range(lo + 1, hi) if owner[b] is None]
        t = i
        while t < j and free:
            b = free[0]
            w, li = parts[b]
            nxt = free[1] if len(free) > 1 else None
            if (nxt == b + 1 and parts[nxt][1] != li
                    and any(c.isalnum() for c in w.text) and any(c.isalnum() for c in parts[nxt][0].text)
                    and _bare(w.text + parts[nxt][0].text).replace("-", "") == _bare(toks[t]).replace("-", "")):
                w2, l2 = parts[nxt]                     # hyphens aside: 'well' 'known' for 'well-known'
                first, rest, whole = _pair_cut(toks[t], w)
                got[t] = [(replace(w, text=first, hyphen=1, full=whole), li),
                          (replace(w2, text=rest, hyphen=2, full=whole), l2)]
                owner[b] = owner[nxt] = t
                free = free[2:]
                t += 1
            elif t + 1 < j and _bare(toks[t] + toks[t + 1]) == _bare(w.text):
                ws = _spread(toks[t] + " " + toks[t + 1], w.bbox, w.confidence, w.source)
                got[t], got[t + 1] = [(ws[0], li)], [(ws[1], li)] if len(ws) > 1 else [(replace(ws[0], text=toks[t + 1]), li)]
                owner[b] = t
                free = free[1:]
                t += 2
            else:
                t += 1
        i = j
    # still unplaced: on the line of the token before them (or after), between the two
    i = 0
    while i < len(toks):
        if got[i] is not None:
            i += 1
            continue
        j = i
        while j < len(toks) and got[j] is None:
            j += 1
        prev = got[i - 1][-1] if i > 0 else None
        nxt = got[j][0] if j < len(toks) else None
        if prev is None and nxt is None:
            return _plain_tokens(region_words(text, rb, [], cw), toks)
        if prev is not None and (nxt is None or nxt[1] != prev[1] or nxt[0].bbox.x0 <= prev[0].bbox.x1):
            li = prev[1]
            x0, x1 = prev[0].bbox.x1, lines[li].bbox.x1
        else:
            li = nxt[1]
            x0 = prev[0].bbox.x1 if prev is not None and prev[1] == li else lines[li].bbox.x0
            x1 = nxt[0].bbox.x0
        lb = lines[li].bbox
        if x1 - x0 < 2 * (j - i):
            x0, x1 = lb.x0, lb.x1
        ws = _spread(" ".join(toks[i:j]), BBox(int(x0), lb.y0, max(int(x0) + 1, int(x1)), lb.y1), 0.5, "interp")
        for k, w in zip(range(i, j), ws):
            got[k] = [(replace(w, text=toks[k]), li)]
        i = j
    # a pair stands only as HypPart1 ending its line and HypPart2 starting the next; otherwise
    # it is one word (the token) on the first half's box
    seq = [(k, x, li) for k, unit in enumerate(got) for x, (w, li) in enumerate(unit)]
    first, last = {}, {}
    for n, (k, x, li) in enumerate(seq):
        first.setdefault(li, n)
        last[li] = n
    line_order = sorted(first, key=first.get)
    where = {(k, x): n for n, (k, x, li) in enumerate(seq)}
    for k, unit in enumerate(got):
        if len(unit) == 2:
            (_, l1), (_, l2) = unit
            ok = (last[l1] == where[(k, 0)] and first[l2] == where[(k, 1)]
                  and line_order.index(l2) == line_order.index(l1) + 1)
            if not ok:
                got[k] = [(replace(unit[0][0], text=toks[k], hyphen=0, full=""), l1)]
    by_line: dict = {}
    order: list = []
    for unit in got:
        for w, li in unit:
            if li not in by_line:
                by_line[li] = []
                order.append(li)
            by_line[li].append(w)
    return [Line(bbox=_union([w.bbox for w in by_line[li]]), image=None, text=" ".join(w.text for w in by_line[li]),
                 confidence=min(w.confidence for w in by_line[li]), words=by_line[li]) for li in order]


def _plain_tokens(lines: list[Line], toks: list[str]) -> list[Line]:
    """Lines laid out from the text, written as its tokens: hyphenated pairs made by the
    layout become one word each (box of the first half), so tokens and words match."""
    flat = [w for ln in lines for w in ln.words]
    out_words, k = {}, 0
    i = 0
    while i < len(flat) and k < len(toks):
        w = flat[i]
        if w.hyphen == 1 and i + 1 < len(flat) and flat[i + 1].hyphen == 2:
            out_words[id(w)] = replace(w, text=toks[k], hyphen=0, full="")
            out_words[id(flat[i + 1])] = None
            i += 2
        else:
            out_words[id(w)] = replace(w, text=toks[k], hyphen=0, full="")
            i += 1
        k += 1
    res = []
    for ln in lines:
        ws = [out_words.get(id(w)) for w in ln.words]
        ws = [w for w in ws if w is not None]
        if ws:
            res.append(Line(bbox=_union([w.bbox for w in ws]), image=None, text=" ".join(w.text for w in ws),
                            confidence=min(w.confidence for w in ws), words=ws))
    return res
