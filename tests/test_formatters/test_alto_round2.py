"""Review round 2 of #81: the formatter respects final text; the merge keeps order, pairs and pages.

Every merge result is validated against the ALTO v2 schema.
"""
import re

import pytest
from PIL import Image

from newspaper_ocr.alto_merge import fill_from_existing
from newspaper_ocr.formatters.alto import AltoFormatter
from newspaper_ocr.models import BBox, Line, PageLayout, Region
from newspaper_ocr.word_geometry import DetWord, has_wordfreq, region_words

from .test_alto import _page, _valid

NS = "http://www.loc.gov/standards/alto/ns-v2#"
needs_wordfreq = pytest.mark.skipif(not has_wordfreq(), reason="needs wordfreq")


def _strings(xml):
    return re.findall(r'<(?:\w+:)?String [^>]*? CONTENT="([^"]*)"', xml)


def _empty_page():
    return AltoFormatter().format(PageLayout(image=Image.new("RGB", (600, 800)), regions=[], width=600, height=800))


def _existing(*lines, extra_pages=""):
    """An older ALTO (inch1200, 600x800 px page): lines of (text, x_px, subs_type, subs_content), from y=100 px."""
    out = []
    for li, words in enumerate(lines):
        ss = ""
        for t, x, st, sc in words:
            sub = (f' SUBS_TYPE="{st}"' if st else "") + (f' SUBS_CONTENT="{sc}"' if sc else "")
            ss += f'<String HPOS="{x * 4}" VPOS="{(100 + 30 * li) * 4}" WIDTH="200" HEIGHT="80" CONTENT="{t}"{sub}/>'
            if st == "HypPart1":
                ss += f'<HYP HPOS="{x * 4 + 200}" VPOS="{(100 + 30 * li) * 4}" WIDTH="20" CONTENT="-"/>'
        out.append(f"<TextLine>{ss}</TextLine>")
    return (f'<?xml version="1.0"?><alto xmlns="{NS}"><Layout><Page WIDTH="2400" HEIGHT="3200"><PrintSpace><TextBlock>'
            + "".join(out) + "</TextBlock></PrintSpace></Page>" + extra_pages + "</Layout></alto>")


def _pairs_whole(xml):
    """Every hyphen annotation is a HypPart1 + HYP + HypPart2 with the same SUBS_CONTENT."""
    p1 = re.findall(r'SUBS_TYPE="HypPart1" SUBS_CONTENT="([^"]+)"', xml)
    p2 = re.findall(r'SUBS_TYPE="HypPart2" SUBS_CONTENT="([^"]+)"', xml)
    hyps = re.findall(r"<(?:\w+:)?HYP ", xml)
    return p1 == p2 and len(hyps) == len(p1)


# --- formatter ---------------------------------------------------------------------

def test_blanked_region_is_not_written():
    """B3: a refusal blanked by the pipeline (status hallucination, text '') stays out."""
    layout = _page()
    r = layout.regions[1]
    r.lines = [Line(BBox(0, 100, 300, 120), None, "The image provided is too blurry to accurately recognize any text.")]
    r.text, r.status = "", "hallucination"
    xml = AltoFormatter().format(layout)
    _valid(xml)
    assert "blurry" not in xml


def test_cleaned_text_wins_over_line_reads():
    """B3: when cleanup changed a region's text, the line reads aren't written."""
    layout = _page()
    r = layout.regions[1]
    r.lines = [Line(BBox(0, 100, 300, 120), None, "See page 4 This image contains no text.")]
    r.text = "See page 4"
    xml = AltoFormatter().format(layout)
    _valid(xml)
    assert "contains" not in xml and 'CONTENT="See"' in xml


def test_wc_and_image_number_ranges():
    """B8: WC at most 1; PHYSICAL_IMG_NR inside xs:int."""
    layout = _page()
    layout.regions[0].lines[0].words[0].confidence = 1.1
    xml = AltoFormatter().format(layout)
    _valid(xml)
    assert 'WC="1.10"' not in xml and 'WC="1.00"' in xml
    with pytest.raises(ValueError):
        AltoFormatter(physical_img_nr=2 ** 31)


# --- merge ---------------------------------------------------------------------------

@needs_wordfreq
def test_merge_into_a_page_without_printspace():
    """B2: a PrintSpace is created; the result validates."""
    page = (f'<alto xmlns="{NS}"><Description><MeasurementUnit>inch1200</MeasurementUnit></Description>'
            '<Layout><Page ID="P" WIDTH="2400" HEIGHT="3200" PHYSICAL_IMG_NR="1"/></Layout></alto>')
    merged, n = fill_from_existing(page, _existing([("Raleigh", 100, None, None)]))
    _valid(merged)
    assert n == 1


@needs_wordfreq
def test_merge_keeps_line_order():
    """B4: 'north and south', with 'and' furthest right, stays in reading order."""
    merged, _ = fill_from_existing(_empty_page(), _existing([("north", 100, None, None), ("and", 400, None, None),
                                                            ("south", 200, None, None)]))
    _valid(merged)
    assert _strings(merged) == ["north", "and", "south"]


@needs_wordfreq
@pytest.mark.parametrize("lines,expected", [
    # another word's pair first, then ours: each pair against the very next line
    ([[("Califor", 100, "HypPart1", "California")],
      [("nia", 100, "HypPart2", "California"), ("North", 300, None, None), ("Caro", 500, "HypPart1", "Carolina")],
      [("lina", 100, "HypPart2", "Carolina"), ("tobacco", 300, None, None)]],
     ["Califor", "nia", "North", "Caro", "lina", "tobacco"]),
    # the second half has no SUBS_CONTENT: no pair; each half kept as a plain word (Caro by its whole word)
    ([[("North", 100, None, None), ("Caro", 300, "HypPart1", "Carolina")], [("lina", 100, "HypPart2", None), ("tobacco", 300, None, None)]],
     ["North", "Caro", "lina", "tobacco"]),
    # no second half: the first half is kept as a plain word
    ([[("North", 100, None, None), ("Caro", 300, "HypPart1", "Carolina")], [("tobacco", 100, None, None)]],
     ["North", "Caro", "tobacco"]),
    # the second half two lines down
    ([[("North", 100, None, None), ("Caro", 300, "HypPart1", "Carolina")], [("tobacco", 100, None, None)],
      [("lina", 100, "HypPart2", "Carolina")]],
     ["North", "Caro", "tobacco", "lina"]),
])
def test_merge_hyphen_pairs_resolve_against_the_next_line(lines, expected):
    """B5: no lost halves, no orphan annotations, no pairing across lines."""
    merged, _ = fill_from_existing(_empty_page(), _existing(*lines))
    _valid(merged)
    assert _strings(merged) == expected and _pairs_whole(merged)


@needs_wordfreq
def test_merge_is_page_by_page():
    """B9: each page's words go into its own page; different page counts are refused."""
    ours = (f'<alto xmlns="{NS}"><Description><MeasurementUnit>inch1200</MeasurementUnit></Description><Layout>'
            '<Page ID="P1" WIDTH="2400" HEIGHT="3200" PHYSICAL_IMG_NR="1"><PrintSpace HPOS="0" VPOS="0" WIDTH="2400" HEIGHT="3200"/></Page>'
            '<Page ID="P2" WIDTH="2400" HEIGHT="3200" PHYSICAL_IMG_NR="2"><PrintSpace HPOS="0" VPOS="0" WIDTH="2400" HEIGHT="3200"/></Page></Layout></alto>')
    page2 = ('<Page WIDTH="2400" HEIGHT="3200"><PrintSpace><TextBlock><TextLine>'
             '<String HPOS="400" VPOS="400" WIDTH="200" HEIGHT="80" CONTENT="South"/></TextLine></TextBlock></PrintSpace></Page>')
    theirs = _existing([("North", 100, None, None)], extra_pages=page2)
    merged, n = fill_from_existing(ours, theirs)
    _valid(merged)
    p1, p2 = re.split(r"<(?:\w+:)?Page ", merged)[1:3]
    assert _strings(p1) == ["North"] and _strings(p2) == ["South"] and n == 2
    with pytest.raises(ValueError):
        fill_from_existing(_empty_page(), theirs)


@needs_wordfreq
def test_recovery_to_alto_to_merge():
    """The whole path: word geometry -> ALTO -> merge with an older file; order and the hyphen kept, valid."""
    det = [DetWord(0, 0, 50, 20, 1, "north", 0), DetWord(50, 0, 100, 20, 1, "south", 0), DetWord(110, 0, 160, 20, 1, "Caro-", 0),
           DetWord(0, 30, 40, 50, 1, "lina", 1)]
    r = Region(bbox=BBox(0, 0, 170, 50), image=None, label="plain_text", text="north and south Caro- lina")
    r.lines = region_words(r.text, (0, 0, 170, 50), det, 8.0)
    layout = PageLayout(image=Image.new("RGB", (600, 800)), regions=[r], width=600, height=800)
    xml = AltoFormatter().format(layout)
    _valid(xml)
    assert _strings(xml) == ["north", "and", "south", "Caro-", "lina"] and _pairs_whole(xml)   # the final tokens
    merged, n = fill_from_existing(xml, _existing([("market", 400, None, None)]))
    _valid(merged)
    assert _strings(merged) == ["north", "and", "south", "Caro-", "lina", "market"] and n == 1 and _pairs_whole(merged)
