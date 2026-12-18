"""Searchable PDFs: the page scan with an invisible text layer.

Each word from ``Pipeline(word_boxes=True)`` is written in invisible text
(render mode 3) stretched to its box, so search hits and text selection land on
the printed word.  A word hyphenated across a line end is written whole on its
first part, so a search for the whole word finds it (only that part lights
up).  A region with text but no word boxes gets its text spread invisibly over
the region, findable but highlighted only roughly.

Needs PyMuPDF: ``pip install "newspaper-ocr[pdf]"``.

    layout = Pipeline(detector="ovis", recognizer="ovis", word_boxes=True).analyze("page.jpg")
    write_pdf([(layout, "page.jpg")], "page.pdf")
"""
from __future__ import annotations

import io
import unicodedata
import warnings
from pathlib import Path

from PIL import Image

from newspaper_ocr.models import PageLayout


#: PyMuPDF's built-in Droid Sans Fallback: covers Latin (ligatures, dashes,
#: currency), Greek, Cyrillic and CJK, unlike the base-14 fonts, whose text
#: extracts as dots beyond Latin-1.  Subset on save, so only used glyphs ship.
_FONT_NAME = "cjk"


def write_pdf(pages: list[tuple[PageLayout, str | Path | None]], path: str | Path,
              dpi: int = 300, min_confidence: float = 0.0,
              font_file: str | Path | None = None) -> None:
    """Write one PDF page per ``(layout, scan)``.

    *scan* is the page image file, embedded as is (no recompression) when given;
    otherwise ``layout.image`` is embedded as JPEG.  Page size follows the
    image at *dpi*.  Words with ``confidence`` below *min_confidence* are left
    out of the text layer.

    The text layer's font is PyMuPDF's built-in Droid Sans Fallback (Latin,
    Greek, Cyrillic, CJK), or *font_file* for other scripts (Hebrew, Arabic).
    A character the font lacks is written in its compatibility form when that
    has a glyph (long s ``ſ`` as ``s``, the form a reader searches for);
    characters still missing are left out.  Both are reported in a warning.

    Right-to-left scripts (Hebrew, Arabic) are not supported in the text layer:
    words are written in logical order, which most viewers extract reversed.
    A warning says so when such text is present.
    """
    import pymupdf

    font = pymupdf.Font(fontfile=str(font_file)) if font_file else pymupdf.Font(_FONT_NAME)
    missing: set[str] = set()
    substituted: set[str] = set()
    rtl = False
    doc = pymupdf.open()
    for layout, scan in pages:
        k = 72 / dpi
        page = doc.new_page(width=layout.width * k, height=layout.height * k)
        if scan is not None:
            page.insert_image(page.rect, filename=str(scan))
        else:
            buf = io.BytesIO()
            img: Image.Image = layout.image
            img.convert("RGB").save(buf, "JPEG", quality=90)
            page.insert_image(page.rect, stream=buf.getvalue())
        page.insert_font(fontname="F0", fontbuffer=font.buffer)
        for region in layout.regions:
            lines = [ln for ln in region.lines if getattr(ln, "words", None)]
            if not lines:
                if (region.text or "").strip():
                    _put_region(page, pymupdf, _coverable(region.text, font, missing, substituted), region, k)
                continue
            for line in lines:
                for w in getattr(line, "words", None) or []:
                    if w.hyphen == 2 or w.confidence < min_confidence:
                        continue
                    text = _coverable(w.full if w.hyphen == 1 else w.text, font, missing, substituted)
                    _put_word(page, pymupdf, font, text, w.bbox, k)
        rtl = rtl or any(_is_rtl(r.text or "") or any(_is_rtl(w.text) for ln in r.lines
                                                       for w in getattr(ln, "words", None) or [])
                         for r in layout.regions)
    if substituted:
        warnings.warn("searchable PDF: written in compatibility form (searchable as such): "
                      + " ".join(f"{c}->{unicodedata.normalize('NFKC', c)}" for c in sorted(substituted)))
    if missing:
        warnings.warn("searchable PDF: the text layer's font has no glyph for "
                      + " ".join(sorted(missing)[:20]) + "; pass font_file= with a font "
                      "covering them")
    if rtl:
        warnings.warn("searchable PDF: right-to-left text (Hebrew, Arabic) is written in "
                      "logical order and most viewers extract it reversed; the text layer "
                      "does not support RTL scripts")
    doc.subset_fonts()
    doc.save(str(path), garbage=1, deflate=True)


def _put_word(page, pymupdf, font, text: str, bbox, k: float) -> None:
    r = pymupdf.Rect(bbox.x0 * k, bbox.y0 * k, bbox.x1 * k, bbox.y1 * k)
    if r.width < 0.5 or r.height < 0.5 or not text:
        return
    fs = max(1.0, r.height * 0.85)
    tl = font.text_length(text, fontsize=fs) or 1.0
    pt = pymupdf.Point(r.x0, r.y1 - r.height * 0.18)
    page.insert_text(pt, text, fontsize=fs, fontname="F0", render_mode=3,
                     morph=(pt, pymupdf.Matrix(r.width / tl, 1)))


def _is_rtl(text: str) -> bool:
    return any(unicodedata.bidirectional(c) in ("R", "AL") for c in text)


def _coverable(text: str, font, missing: set[str], substituted: set[str]) -> str:
    """*text* with characters the font lacks replaced by their compatibility
    form (NFKC) when that is covered (noted in *substituted*), else left out
    and noted in *missing*."""
    if all(font.has_glyph(ord(c)) or c.isspace() for c in text):
        return text
    out = []
    for c in text:
        if c.isspace() or font.has_glyph(ord(c)):
            out.append(c)
            continue
        alt = unicodedata.normalize("NFKC", c)
        if alt != c and all(font.has_glyph(ord(a)) for a in alt):
            out.append(alt)
            substituted.add(c)
        else:
            missing.add(c)
    return "".join(out)


def _put_region(page, pymupdf, text: str, region, k: float) -> None:
    """A region's text, invisible, spread over its box; shrunk until it fits.

    ``insert_textbox`` writes nothing when the text overflows, so the size
    steps down until the return value says it fit.
    """
    b = region.bbox
    rect = pymupdf.Rect(b.x0 * k, b.y0 * k, b.x1 * k, b.y1 * k)
    text = " ".join(text.split())
    if not text:
        return
    fs = 6.0
    while fs >= 0.25:
        if page.insert_textbox(rect, text, fontsize=fs, fontname="F0", render_mode=3) >= 0:
            return
        fs /= 1.5
    # Still too much text for the box: one line along its top, so it stays findable.
    page.insert_text(rect.tl + (0, 1), text, fontsize=0.25, fontname="F0", render_mode=3)
