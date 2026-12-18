"""Drop CJK text a VLM invented on a Latin-script page.

Given a tiny or blank crop, MinerU2.5 (trained heavily on Chinese documents)
often answers in Chinese: a single ``信`` or ``表``, an exam question, a stock
code.  On 200 pages of 1900-1932 African American newspapers, 130 pages came
back with CJK characters (5,776 in all) from 685 regions, and the papers have
no CJK text at all (issue #30).

:func:`drop_cjk_hallucinations` decides from the page's own text whether the
page is Latin-script: whether Latin letters outnumber CJK characters across all
of its regions.  If so, a region whose letters are mostly CJK is blanked and its
status set to ``hallucination``, and stray CJK characters in the remaining
regions are removed.  The original read is kept in ``Region.text_primary``.  A
page that is really CJK is left alone.
"""
from __future__ import annotations

import re

from newspaper_ocr.models import PageLayout

# Ideographs, kana, hangul and CJK punctuation.  Fullwidth forms (U+FF00-FFEF)
# are left out: they include fullwidth Latin letters and digits.
_CJK = re.compile(
    "[　-〿぀-ヿ㐀-䶿一-鿿가-힯豈-﫿]"
)
_LATIN = re.compile("[A-Za-zÀ-ɏ]")

#: A region at or above this CJK share of its letters is blanked.
REGION_CJK_MAX = 0.3


def _counts(text: str) -> tuple[int, int]:
    return len(_CJK.findall(text)), len(_LATIN.findall(text))


def is_mostly_cjk(text: str, region_cjk_max: float = REGION_CJK_MAX) -> bool:
    """True if CJK makes up at least *region_cjk_max* of the letters in *text*."""
    c, l = _counts(text or "")
    return c > 0 and c >= region_cjk_max * (c + l)


def strip_cjk(text: str) -> str:
    """Remove CJK characters, collapsing the gaps they leave."""
    return re.sub(r"[ \t]{2,}", " ", _CJK.sub("", text)).strip()


def drop_cjk_hallucinations(layout: PageLayout,
                            region_cjk_max: float = REGION_CJK_MAX) -> PageLayout:
    """Blank mostly-CJK regions and strip stray CJK on a Latin-script page."""
    cjk = latin = 0
    for r in layout.regions:
        c, l = _counts(r.text or "")
        cjk += c
        latin += l
    if cjk == 0 or cjk >= latin:
        return layout

    for r in layout.regions:
        c, l = _counts(r.text or "")
        if c == 0:
            continue
        r.text_primary = r.text_primary or r.text      # keep an earlier raw read (a loop's, a fallback's)
        if is_mostly_cjk(r.text, region_cjk_max):
            r.text, r.status = "", "hallucination"
        else:
            r.text = strip_cjk(r.text)
    return layout


def stray_cjk_regions(layout: PageLayout,
                      region_cjk_max: float = REGION_CJK_MAX) -> list:
    """Regions of a Latin-script page with a few CJK characters in English text.

    These aren't invented regions but a single word swapped for a CJK one:
    GLM-OCR writes the translation of a printed word ("Steam船 are on the way"
    for "Steamers are on the way", "quiet and 甜菜 market" for "steady"). On
    1.6M Chronicling America articles that was 4,416 boxes; stripping the CJK
    loses the word, so the pipeline reads these regions again (as-reocr).
    """
    cjk = latin = 0
    for r in layout.regions:
        c, l = _counts(r.text or "")
        cjk += c
        latin += l
    if cjk == 0 or cjk >= latin:
        return []
    return [r for r in layout.regions
            if _CJK.search(r.text or "") and not is_mostly_cjk(r.text, region_cjk_max)]
