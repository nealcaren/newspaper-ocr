"""NDNP-profile ALTO v2 (formatters/alto.py) and keeping an existing file's words (alto_merge.py)."""
import re
from pathlib import Path

import pytest
from PIL import Image

from newspaper_ocr.alto_merge import fill_from_existing
from newspaper_ocr.formatters import FORMATTERS
from newspaper_ocr.formatters.alto import AltoFormatter
from newspaper_ocr.models import BBox, Line, PageLayout, Region, Word

XSD = Path(__file__).parent.parent / "fixtures" / "alto-v2.0.xsd"


def _valid(xml: str):
    etree = pytest.importorskip("lxml.etree")
    schema = etree.XMLSchema(etree.parse(str(XSD)))
    doc = etree.fromstring(xml.encode())
    assert schema.validate(doc), schema.error_log


def _page():
    w = lambda x0, x1, t, **k: Word(BBox(x0, 10, x1, 30), t, 1.0, "anchor", **k)
    line1 = Line(BBox(0, 10, 300, 30), None, "", words=[w(0, 60, "North"), w(70, 120, "Caro", hyphen=1, full="Carolina")])
    line2 = Line(BBox(0, 40, 300, 60), None, "",
                 words=[Word(BBox(0, 40, 40, 60), "lina", 1.0, "anchor", hyphen=2, full="Carolina"),
                        Word(BBox(50, 40, 120, 60), "tobacco", 0.8, "gap")])
    r = Region(bbox=BBox(0, 0, 300, 70), image=None, label="plain_text", text="North Carolina tobacco",
               lines=[line1, line2])
    bare = Region(bbox=BBox(0, 100, 300, 160), image=None, label="plain_text", text="read without word boxes")
    return PageLayout(image=Image.new("RGB", (600, 800), "white"), regions=[r, bare], width=600, height=800)


def test_registered():
    assert FORMATTERS.get("alto") is AltoFormatter


def test_ndnp_alto_structure_and_units():
    xml = AltoFormatter(dpi=300).format(_page())
    _valid(xml)
    assert "<MeasurementUnit>inch1200</MeasurementUnit>" in xml
    assert 'HEIGHT="3200" WIDTH="2400"' in xml                      # 600 x 800 px at 300 dpi
    assert re.search(r'CONTENT="Caro" SUBS_TYPE="HypPart1" SUBS_CONTENT="Carolina"[^>]*/>\s*<HYP ', xml)
    assert 'CONTENT="lina" SUBS_TYPE="HypPart2" SUBS_CONTENT="Carolina"' in xml
    assert '<SP WIDTH="40" HPOS="240"' in xml                       # 60 -> 70 px
    assert 'CONTENT="tobacco" WC="0.80"' in xml


def test_pixel_units():
    xml = AltoFormatter(units="pixel").format(_page())
    _valid(xml)
    assert 'HEIGHT="800" WIDTH="600"' in xml


def test_region_without_words_is_still_written():
    xml = AltoFormatter().format(_page())
    contents = re.findall(r'CONTENT="([^"]*)"', xml)
    assert contents[-4:] == ["read", "without", "word", "boxes"]


def test_open_oni_text_is_reading_order():
    """Open ONI's ocr_extractor: String CONTENTs joined per TextLine, lines in file order."""
    xml = AltoFormatter().format(_page())
    lines = [" ".join(re.findall(r'<String [^>]*? CONTENT="([^"]*)"', tl)) for tl in re.findall(r"<TextLine.*?</TextLine>", xml, re.S)]
    assert lines[:2] == ["North Caro", "lina tobacco"]


def _existing(words):
    """An older ALTO (inch1200, same page) with one line of *words*: (text, x_px)."""
    s = "".join(f'<String HPOS="{x * 4}" VPOS="160" WIDTH="200" HEIGHT="80" CONTENT="{t}"/>' for t, x in words)
    return ('<?xml version="1.0"?><alto xmlns="http://www.loc.gov/standards/alto/ns-v2#"><Layout>'
            '<Page WIDTH="2400" HEIGHT="3200"><PrintSpace><TextBlock><TextLine>' + s +
            '</TextLine></TextBlock></PrintSpace></Page></Layout></alto>')


def test_fill_keeps_existing_dictionary_words_we_lack():
    pytest.importorskip("wordfreq")
    ours = AltoFormatter().format(_page())
    # 'Tobacco' near ours (kept by us already), 'Raleigh' and 'market' where we have nothing, 'xqzt' not a word
    existing = _existing([("tobacco", 50), ("Raleigh", 400), ("market", 470), ("xqzt", 540)])
    merged, n = fill_from_existing(ours, existing)
    _valid(merged)
    assert n == 2
    fill = re.search(r'<TextBlock ID="TB.fill".*?</TextBlock>', merged, re.S).group(0)
    assert re.findall(r'CONTENT="([^"]*)"', fill) == ["Raleigh", "market"]
    assert 'WC="0.30"' in fill and "earlier OCR" in merged


def test_fill_with_nothing_missing_changes_nothing():
    pytest.importorskip("wordfreq")
    ours = AltoFormatter().format(_page())
    assert fill_from_existing(ours, _existing([("xqzt", 540)])) == (ours, 0)
