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


def test_page_size_scales_each_axis():
    xml = AltoFormatter(page_size=(2398, 3203)).format(_page())
    _valid(xml)
    assert 'HEIGHT="3203" WIDTH="2398"' in xml
    assert re.search(r'CONTENT="North"[^>]*/>', xml)
    north = re.search(r'<String [^>]*CONTENT="North"[^>]*/>', xml).group(0)
    assert 'HPOS="0"' in north and 'VPOS="40"' in north and 'WIDTH="240"' in north   # 10 x 3203/800 = 40.04
    with pytest.raises(ValueError):
        AltoFormatter(page_size=(0, 10))


def test_words_joined_by_a_dash_are_split():
    w = lambda x0, x1, t, **k: Word(BBox(x0, 10, x1, 30), t, 1.0, "anchor", **k)
    line = Line(BBox(0, 10, 400, 30), None, "", words=[
        w(0, 150, "Journal\u2014Devoted"), w(160, 260, "well-known"), w(270, 380, "Monarchy--A")])
    r = Region(bbox=BBox(0, 0, 400, 40), image=None, label="plain_text",
               text="Journal\u2014Devoted well-known Monarchy--A", lines=[line])
    xml = AltoFormatter(units="pixel").format(PageLayout(image=None, regions=[r], width=400, height=100))
    _valid(xml)
    strings = re.findall(r'<String [^>]*/>', xml)
    contents = [re.search(r'CONTENT="([^"]*)"', s).group(1) for s in strings]
    assert contents == ["Journal\u2014", "Devoted", "well-known", "Monarchy--", "A"]
    # 'Journal—' is 8 of the 15 characters: 0-80 px of 0-150
    assert 'WIDTH="80" HPOS="0"' in strings[0] and 'WIDTH="70" HPOS="80"' in strings[1]
    assert "<SP " not in xml.split("Devoted")[0]           # no space between the halves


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


def test_xml_safe_text_and_attributes():
    """Review #4: control characters, attribute escaping, PHYSICAL_IMG_NR as int."""
    layout = _page()
    layout.regions[0].lines[1].words[1].text = "to\x01bacco"
    xml = AltoFormatter(language="en-US", physical_img_nr="532").format(layout)
    _valid(xml)
    assert 'CONTENT="tobacco"' in xml and 'language="en-US"' in xml and 'PHYSICAL_IMG_NR="532"' in xml
    with pytest.raises(ValueError):
        AltoFormatter(physical_img_nr="A1")
    with pytest.raises(ValueError):
        AltoFormatter(language="a&b")


def test_no_empty_negative_or_zero_values():
    """Review #14: empty words dropped, coordinates clamped, extents at least 1."""
    layout = _page()
    words = layout.regions[0].lines[1].words
    words.append(Word(BBox(-1, 40, 0, 60), "", 1.0, "anchor"))
    words.append(Word(BBox(200, 40, 201, 60), "x", 1.0, "anchor"))
    xml = AltoFormatter(dpi=2400).format(layout)
    _valid(xml)
    assert 'CONTENT=""' not in xml and 'HPOS="-' not in xml and 'WIDTH="0"' not in xml


def test_orphan_hyphen_parts_are_written_plain():
    """Review #14: a HypPart1 that isn't last on its line loses its partner's annotation too."""
    layout = _page()
    ln1 = layout.regions[0].lines[0]
    ln1.words.append(Word(BBox(130, 10, 160, 30), "extra", 1.0, "anchor"))
    xml = AltoFormatter().format(layout)
    _valid(xml)
    assert "HypPart" not in xml and "<HYP" not in xml
    assert ln1.words[1].hyphen == 1                       # the layout itself is not changed


def test_mixed_word_and_line_geometry_keeps_every_line():
    """Review #9: a word-less line before a line with words is still written."""
    layout = _page()
    r = layout.regions[0]
    r.lines.insert(0, Line(BBox(0, 0, 200, 8), None, "this goes missing"))
    r.text = "this goes missing " + r.text
    xml = AltoFormatter().format(layout)
    _valid(xml)
    assert re.findall(r'<String [^>]*? CONTENT="([^"]*)"', xml)[:3] == ["this", "goes", "missing"]


def _hyphen_existing():
    return ('<?xml version="1.0"?><alto xmlns="http://www.loc.gov/standards/alto/ns-v2#"><Layout>'
            '<Page WIDTH="2400" HEIGHT="3200"><PrintSpace>'
            '<TextBlock><TextLine><String HPOS="2000" VPOS="1600" WIDTH="200" HEIGHT="80" CONTENT="North"/>'
            '<String HPOS="2240" VPOS="1600" WIDTH="120" HEIGHT="80" CONTENT="Caro" SUBS_TYPE="HypPart1" SUBS_CONTENT="Carolina"/>'
            '<HYP HPOS="2360" VPOS="1600" WIDTH="20" CONTENT="-"/></TextLine>'
            '<TextLine><String HPOS="2000" VPOS="1700" WIDTH="120" HEIGHT="80" CONTENT="lina" SUBS_TYPE="HypPart2" SUBS_CONTENT="Carolina"/>'
            '<String HPOS="2140" VPOS="1700" WIDTH="200" HEIGHT="80" CONTENT="tobacco"/></TextLine>'
            '</TextBlock></PrintSpace></Page></Layout></alto>')


def test_fill_carries_hyphen_pairs():
    """Review #5: HypPart2 and the HYP come with a kept HypPart1."""
    pytest.importorskip("wordfreq")
    empty = AltoFormatter().format(PageLayout(image=Image.new("RGB", (600, 800)), regions=[], width=600, height=800))
    merged, n = fill_from_existing(empty, _hyphen_existing())
    _valid(merged)
    contents = re.findall(r'<(?:\w+:)?String [^>]*? CONTENT="([^"]*)"', merged)
    assert contents == ["North", "Caro", "lina", "tobacco"] and n == 4
    assert re.search(r'CONTENT="Caro"[^>]*SUBS_TYPE="HypPart1"[^>]*/>\s*<(?:\w+:)?HYP ', merged)


def test_fill_into_self_closing_or_prefixed_printspace():
    """Review #6: the count is of what was inserted, whatever the PrintSpace looks like."""
    pytest.importorskip("wordfreq")
    ns = "http://www.loc.gov/standards/alto/ns-v2#"
    for page in (f'<alto xmlns="{ns}"><Description><MeasurementUnit>inch1200</MeasurementUnit></Description><Layout>'
                 '<Page ID="P" WIDTH="2400" HEIGHT="3200" PHYSICAL_IMG_NR="1"><PrintSpace/></Page></Layout></alto>',
                 f'<a:alto xmlns:a="{ns}"><a:Layout><a:Page ID="P" WIDTH="2400" HEIGHT="3200" PHYSICAL_IMG_NR="1">'
                 '<a:PrintSpace></a:PrintSpace></a:Page></a:Layout></a:alto>'):
        merged, n = fill_from_existing(page, _existing([("Raleigh", 400), ("market", 470)]))
        assert n == 2 and len(re.findall(r"<(?:\w+:)?String ", merged)) == 2


def test_fill_skips_incomplete_strings_and_stays_unique_when_repeated():
    """Review #7: a String without WIDTH is skipped; merging twice keeps IDs unique."""
    pytest.importorskip("wordfreq")
    ours = AltoFormatter().format(_page())
    existing = _existing([("Raleigh", 300), ("market", 550)]).replace('WIDTH="200" HEIGHT="80" CONTENT="Raleigh"', 'HEIGHT="80" CONTENT="Raleigh"')
    merged, n = fill_from_existing(ours, existing)
    assert n == 1
    again, n2 = fill_from_existing(merged, _existing([("Raleigh", 300), ("market", 550)]))
    _valid(again)
    ids = re.findall(r' ID="([^"]+)"', again)
    assert len(ids) == len(set(ids)) and n2 == 1             # 'market' is already there; 'Raleigh' now added
    with pytest.raises(ValueError):
        fill_from_existing(ours, _existing([("Raleigh", 400)]).replace(' WIDTH="2400"', ""))


def test_fill_scales_x_and_y_separately():
    """Review #12: an existing page at a different aspect ratio."""
    pytest.importorskip("wordfreq")
    empty = AltoFormatter(units="pixel").format(PageLayout(image=Image.new("RGB", (600, 800)), regions=[], width=600, height=800))
    existing = _existing([("Raleigh", 400)]).replace('HEIGHT="3200"', 'HEIGHT="1600"')   # half as tall
    merged, n = fill_from_existing(empty, existing)
    m = re.search(r'<(?:\w+:)?String [^>]*HEIGHT="(\d+)" WIDTH="(\d+)" HPOS="(\d+)" VPOS="(\d+)"', merged)
    h, w, x, y = map(int, m.groups())
    assert (x, y, w, h) == (400, 80, 50, 40)                 # x by 600/2400, y by 800/1600


def test_a_compound_broken_over_lines_keeps_its_pair_in_region_lines():
    # 'well-known' printed 'well' / 'known' over a line end (reads without the hyphen): one HypPart pair
    from newspaper_ocr.formatters.alto import region_lines
    line1 = Line(BBox(0, 10, 300, 30), None, "", words=[Word(BBox(0, 10, 60, 30), "a", 1.0, "anchor"),
                                                         Word(BBox(70, 10, 120, 30), "well", 0.8, "gap", hyphen=1,
                                                              full="well-known")])
    line2 = Line(BBox(0, 40, 300, 60), None, "", words=[Word(BBox(0, 40, 50, 60), "known", 0.8, "gap", hyphen=2,
                                                             full="well-known"),
                                                        Word(BBox(60, 40, 120, 60), "man", 1.0, "anchor")])
    r = Region(bbox=BBox(0, 0, 300, 70), image=None, label="plain_text", text="a well-known man", lines=[line1, line2])
    words = [w for ln in region_lines(r, 8.0) for w in ln.words]
    assert [(w.text, w.hyphen, w.full) for w in words if w.hyphen] == [("well", 1, "well-known"), ("known", 2, "well-known")]
    assert all(w.source != "block" for w in words)


def _pair_region(text, a, b, full=""):
    from newspaper_ocr.formatters.alto import region_lines
    l1 = Line(BBox(0, 10, 300, 30), None, "", words=[Word(BBox(70, 10, 120, 30), a, 0.8, "gap", hyphen=1, full=full)])
    l2 = Line(BBox(0, 40, 300, 60), None, "", words=[Word(BBox(0, 40, 50, 60), b, 0.8, "gap", hyphen=2, full=full)])
    r = Region(bbox=BBox(0, 0, 300, 70), image=None, label="plain_text", text=text, lines=[l1, l2])
    return [(w.text, w.hyphen, w.full) for ln in region_lines(r, 8.0) for w in ln.words]


def test_pair_cuts_follow_the_letters_not_the_punctuation():
    assert _pair_region("“well-known”", "well", "known") == [("“well", 1, "“well-known”"), ("known”", 2, "“well-known”")]
    assert _pair_region("well-known", "“well", "known”")[:2] == [("well", 1, "well-known"), ("known", 2, "well-known")]
    assert [t for t, _, _ in _pair_region("state-of-the-art", "stateof", "the-art")] == ["state-of", "the-art"]


def test_pair_whole_is_the_token_as_transcribed():
    assert _pair_region("to-day", "to", "day", full="today") == [("to", 1, "to-day"), ("day", 2, "to-day")]


def test_pair_keeps_an_abbreviations_period_on_the_first_line():
    assert _pair_region("U.S.-based", "U.S.", "based")[:2] == [("U.S.", 1, "U.S.-based"), ("based", 2, "U.S.-based")]


def test_no_pair_from_a_part_without_letters():
    out = _pair_region("“well-known”", "“", "wellknown”")
    assert not any(t == "“w" for t, _, _ in out)



def test_pair_leaves_a_second_line_apostrophe_on_the_second_line():
    assert [t for t, _, _ in _pair_region("O’Connor", "O-", "’Connor")][:2] == ["O", "’Connor"]
