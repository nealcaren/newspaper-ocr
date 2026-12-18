from __future__ import annotations

import re
from xml.sax.saxutils import escape, quoteattr

from newspaper_ocr.formatters.base import Formatter
from newspaper_ocr.models import BBox, PageLayout

#: How a word's box was found (see newspaper_ocr.word_boxes), plus "region" for
#: a region with text but no word boxes.
SOURCES = {
    "exact": "Tesseract's box for this word",
    "fuzzy": "Tesseract's box for a word it read slightly differently",
    "hyphen": "Tesseract's box for one printed part of a hyphenated word",
    "snapped": "the ink run between word gaps on its printed line",
    "estimated": "on its printed line, placed by character count",
    "block": "no printed line found; laid out inside the region",
    "region": "no word position; the text of the whole block",
}


def _pos(b: BBox) -> str:
    return (f'HPOS="{b.x0}" VPOS="{b.y0}" WIDTH="{max(1, b.width)}" '
            f'HEIGHT="{max(1, b.height)}"')


def _tag_id(prefix: str, name: str) -> str:
    return prefix + re.sub(r"[^A-Za-z0-9_.-]", "_", name)


class AltoFormatter(Formatter):
    """ALTO v4 XML, in pixels of the page image.

    Regions become ``TextBlock`` elements, their lines ``TextLine`` and words
    ``String``.  A block's ``TAGREFS`` points at a ``LayoutTag`` naming its
    layout label (``text``, ``paragraph_title``, ...).  Word geometry comes from
    ``Pipeline(word_boxes=True)``: each ``String`` carries ``WC`` (the placement
    confidence) and ``TAGREFS`` pointing at an ``OtherTag`` that names how its
    box was found (see :mod:`newspaper_ocr.word_boxes`), so a viewer can
    highlight only trusted positions.  A word hyphenated at a line end is
    ``HypPart1`` + ``HYP`` + (next line) ``HypPart2``, with the whole word in
    ``SUBS_CONTENT``.  A region without word boxes is a ``TextBlock`` with its
    text as one unpositioned ``String`` per word on one line.
    """

    def __init__(self, filename: str = "", **kwargs):
        self.filename = filename

    def format(self, layout: PageLayout) -> str:
        regions = [r for r in layout.regions if (r.text or "").strip() or r.lines]
        labels = sorted({r.label for r in regions})
        tags = ("<Tags>"
                + "".join(f'<LayoutTag ID="{_tag_id("LT_", l)}" LABEL={quoteattr(l)}/>' for l in labels)
                + "".join(f'<OtherTag ID="{_tag_id("WS_", k)}" LABEL="{k}" DESCRIPTION={quoteattr(v)}/>'
                          for k, v in SOURCES.items())
                + "</Tags>")
        out = ['<?xml version="1.0" encoding="UTF-8"?>',
               '<alto xmlns="http://www.loc.gov/standards/alto/ns-v4#">',
               '<Description><MeasurementUnit>pixel</MeasurementUnit>'
               f'<sourceImageInformation><fileName>{escape(self.filename)}</fileName></sourceImageInformation>'
               '<OCRProcessing ID="ocr"><ocrProcessingStep><processingSoftware>'
               '<softwareName>newspaper-ocr</softwareName></processingSoftware>'
               '</ocrProcessingStep></OCRProcessing></Description>',
               tags,
               f'<Layout><Page ID="p1" WIDTH="{layout.width}" HEIGHT="{layout.height}" '
               'PHYSICAL_IMG_NR="1"><PrintSpace>']
        used: set[str] = {"ocr", "p1"} | {_tag_id("LT_", l) for l in labels} \
            | {_tag_id("WS_", k) for k in SOURCES}

        def issue(candidate: str) -> str:
            """A document-unique ID (xs:ID: starts with a letter or _)."""
            uid, n = candidate, 1
            while uid in used:
                n += 1
                uid = f"{candidate}_{n}"
            used.add(uid)
            return uid

        for i, r in enumerate(regions):
            bid = issue(_tag_id("TB_", r.id or f"r{i}"))
            out.append(f'<TextBlock ID="{bid}" {_pos(r.bbox)} '
                       f'TAGREFS="{_tag_id("LT_", r.label)}">')
            lines = [ln for ln in r.lines if getattr(ln, "words", None)]
            if lines:
                for j, ln in enumerate(lines):
                    out.append(f'<TextLine ID="{issue(f"{bid}_l{j}")}" {_pos(ln.bbox)}>')
                    last = len(ln.words) - 1
                    for k, w in enumerate(ln.words):
                        if k:
                            out.append("<SP/>")
                        attrs = (f'{_pos(w.bbox)} WC="{w.confidence:.2f}" '
                                 f'TAGREFS="{_tag_id("WS_", w.source or "region")}"')
                        if w.hyphen == 1 and k == last:
                            out.append(f'<String CONTENT={quoteattr(w.text.rstrip("-"))} SUBS_TYPE="HypPart1" '
                                       f'SUBS_CONTENT={quoteattr(w.full)} {attrs}/><HYP CONTENT="-"/>')
                        elif w.hyphen == 2 and k == 0:
                            out.append(f'<String CONTENT={quoteattr(w.text)} SUBS_TYPE="HypPart2" '
                                       f'SUBS_CONTENT={quoteattr(w.full)} {attrs}/>')
                        else:
                            out.append(f'<String CONTENT={quoteattr(w.text)} {attrs}/>')
                    out.append("</TextLine>")
            else:
                out.append(f'<TextLine ID="{issue(f"{bid}_l0")}" {_pos(r.bbox)}>')
                ref = _tag_id("WS_", "region")
                out.append("<SP/>".join(f'<String CONTENT={quoteattr(w)} TAGREFS="{ref}"/>'
                                        for w in (r.text or "").split()))
                out.append("</TextLine>")
            out.append("</TextBlock>")
        out.append("</PrintSpace></Page></Layout></alto>")
        return "\n".join(out)
