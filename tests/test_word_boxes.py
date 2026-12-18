"""Tests for word boxes (newspaper_ocr.word_boxes) and the outputs that use them."""

from __future__ import annotations

import shutil
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from newspaper_ocr import word_boxes as wb
from newspaper_ocr.formatters.alto import AltoFormatter
from newspaper_ocr.formatters.hocr import HocrFormatter
from newspaper_ocr.models import BBox, Line, PageLayout, Region, Word

ALTO = "{http://www.loc.gov/standards/alto/ns-v4#}"


def blob_page(lines, w=600, h=300, gutter_col=False):
    """A white page with black 'words' (rectangles): lines = [[(x0, x1), ...], ...]
    at 40 px pitch, 20 px tall.  Returns (gray array, word boxes per line)."""
    img = Image.new("L", (w, h), 255)
    d = ImageDraw.Draw(img)
    boxes = []
    for i, words in enumerate(lines):
        y0 = 20 + 40 * i
        row = []
        for x0, x1 in words:
            d.rectangle((x0, y0, x1, y0 + 20), fill=0)
            row.append((x0, y0, x1, y0 + 20))
        boxes.append(row)
    if gutter_col:                                   # a neighbour column across a gutter
        for i in range(len(lines)):
            d.rectangle((w - 40, 20 + 40 * i, w - 1, 40 + 40 * i), fill=0)
    return np.asarray(img), boxes


def cand(text, box, line=0, k=0):
    return {"t": wb.norm(text), "raw": text, "box": box, "line": ("x", line), "ord": (line, k)}


def test_ink_lines_finds_lines_and_ignores_the_neighbour_column():
    gray, boxes = blob_page([[(20, 100), (130, 200), (230, 330)]] * 3, gutter_col=True)
    lines = wb.ink_lines(gray, (0, 0, 600, 300), lh=20)
    assert len(lines) == 3
    assert all(ln["x1"] <= 340 for ln in lines)                  # stopped at the gutter
    assert len(lines[0]["gaps"]) == 2


def test_place_words_exact_snapped_and_estimated():
    gray, boxes = blob_page([[(20, 100), (130, 200), (230, 330)],
                             [(20, 120), (150, 330)]])
    words = ["alpha", "beta", "gamma", "delta", "epsilon"]
    tess = [cand("alpha", boxes[0][0], 0, 0), cand("gamma", boxes[0][2], 0, 2)]
    placed = wb.place_words(words, tess, (0, 0, 600, 300), gray, lh=20, cw=12)
    src = [p["source"] for p in placed]
    assert src[0] == "exact" and src[2] == "exact"
    assert placed[0]["box"] == boxes[0][0]
    assert src[1] == "snapped" and placed[1]["box"][0] == 130     # the one ink run between them
    # the second line has two runs for two words: snapped one to one
    assert src[3:] == ["snapped", "snapped"]
    assert placed[3]["box"][:3:2] == (20, 121) and placed[4]["box"][0] == 150   # PIL boxes include x1


def test_out_of_order_anchor_is_dropped():
    gray, boxes = blob_page([[(20, 100), (130, 200)], [(20, 100), (130, 200)]])
    words = ["one", "two", "three", "four"]
    # 'four' matched on line 0 (a false match above 'one'): out of order
    tess = [cand("four", boxes[0][1], 0, 0), cand("one", boxes[0][0], 0, 1),
            cand("three", boxes[1][0], 1, 0)]
    tess.sort(key=lambda c: c["ord"])
    placed = wb.place_words(words, tess, (0, 0, 600, 300), gray, lh=20, cw=12)
    assert placed[3]["box"][1] >= boxes[1][0][1] - 2               # 'four' on the second line


def test_hyphenated_word_is_two_parts():
    placed = [{"text": "Commander,", "source": "hyphen", "box": (300, 0, 340, 20), "line": 0,
               "part2": (20, 40, 80, 60), "line2": 1, "split": 3}]
    lines = wb._to_lines(placed)
    # the parts come from the final text: its case and punctuation, not Tesseract's
    assert [ln.words[0].text for ln in lines] == ["Com-", "mander,"]
    assert [ln.words[0].hyphen for ln in lines] == [1, 2]
    assert lines[0].words[0].full == "Commander,"


def layout_with_words():
    img = Image.new("RGB", (600, 300), "white")
    w1 = Word(BBox(20, 20, 100, 40), "The", 1.0, "exact")
    w2 = Word(BBox(130, 20, 200, 40), "com-", 0.9, "hyphen", 1, "commander")
    w3 = Word(BBox(20, 60, 100, 80), "mander", 0.9, "hyphen", 2, "commander")
    r = Region(bbox=BBox(10, 10, 300, 90), image=img.crop((10, 10, 300, 90)), label="text",
               text="The commander", id="r0",
               lines=[Line(BBox(20, 20, 200, 40), None, "The com-", 0.9, [w1, w2]),
                      Line(BBox(20, 60, 100, 80), None, "mander", 0.9, [w3])])
    bare = Region(bbox=BBox(10, 200, 300, 280), image=img.crop((10, 200, 300, 280)),
                  label="paragraph_title", text="A headline", id="r1")
    return PageLayout(image=img, regions=[r, bare], width=600, height=300)


def test_alto_words_hyphen_parts_and_region_fallback():
    root = ET.fromstring(AltoFormatter(filename="p.jpg").format(layout_with_words()))
    blocks = list(root.iter(ALTO + "TextBlock"))
    assert [b.get("TAGREFS") for b in blocks] == ["LT_text", "LT_paragraph_title"]
    strings = list(blocks[0].iter(ALTO + "String"))
    assert [s.get("CONTENT") for s in strings] == ["The", "com", "mander"]
    assert strings[1].get("SUBS_TYPE") == "HypPart1" and strings[1].get("SUBS_CONTENT") == "commander"
    assert strings[0].get("TAGREFS") == "WS_exact" and strings[0].get("HPOS") == "20"
    assert [s.get("CONTENT") for s in blocks[1].iter(ALTO + "String")] == ["A", "headline"]


def test_hocr_word_spans():
    out = HocrFormatter().format(layout_with_words())
    assert out.count('class="ocrx_word"') == 3 and "x_wconf 100" in out


def test_searchable_pdf_finds_words_in_their_boxes(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    from newspaper_ocr.searchable_pdf import write_pdf
    path = tmp_path / "p.pdf"
    write_pdf([(layout_with_words(), None)], path, dpi=72)
    page = pymupdf.open(path)[0]
    hit = page.search_for("commander")
    assert hit and abs(hit[0].x0 - 130) < 3 and abs(hit[0].y0 - 20) < 6
    assert page.search_for("headline")                              # region-only text


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="needs tesseract")
def test_add_word_boxes_end_to_end_with_tesseract():
    font = ImageFont.load_default(size=36)
    img = Image.new("RGB", (1000, 260), "white")
    d = ImageDraw.Draw(img)
    d.text((30, 30), "The quick brown fox jumps", fill="black", font=font)
    d.text((30, 110), "over the lazy sleeping dog", fill="black", font=font)
    region = Region(bbox=BBox(10, 10, 990, 200), image=img.crop((10, 10, 990, 200)), label="text",
                    text="The quick brown fox jumps over the lazy sleeping dog")
    layout = wb.add_word_boxes(PageLayout(image=img, regions=[region], width=1000, height=260))
    words = [w for ln in region.lines for w in ln.words]
    assert [w.text for w in words] == region.text.split()
    assert len(region.lines) == 2
    exact = [w for w in words if w.source == "exact"]
    assert len(exact) >= 7
    fox = next(w for w in words if w.text == "fox")
    assert 30 < fox.bbox.x0 < 600 and fox.bbox.y1 < 100
    assert region.text == "The quick brown fox jumps over the lazy sleeping dog"     # unchanged


# --- review fixes -------------------------------------------------------------

def test_flat_crop_has_no_lines_and_placement_falls_back():
    for value in (0, 128, 255):
        gray = np.full((200, 300), value, dtype=np.uint8)
        assert wb.ink_lines(gray, (0, 0, 300, 200), lh=20) == []
        placed = wb.place_words(["a", "b"], [], (0, 0, 300, 200), gray, lh=20, cw=12)
        assert [p["source"] for p in placed] == ["block", "block"]


def test_every_token_is_kept_including_non_ascii():
    gray, boxes = blob_page([[(20, 100), (130, 200), (230, 330), (360, 420), (450, 560)]])
    words = ["News", "—", "£", "日本語", "café"]
    placed = wb.place_words(words, [cand("News", boxes[0][0], 0, 0)], (0, 0, 600, 300), gray, lh=20, cw=12)
    assert [p["text"] for p in placed] == words


def test_two_part_match_beats_fuzzy_and_same_line_split_is_one_word():
    gray, boxes = blob_page([[(20, 200), (300, 400)], [(20, 80), (130, 300)]])
    # 'international' printed as 'internation-' / 'al' across a line end
    tess = [cand("internation-", boxes[0][1], 0, 1), cand("al", boxes[1][0], 1, 0)]
    placed = wb.place_words(["international"], tess, (0, 0, 600, 300), gray, lh=20, cw=12)
    assert placed[0]["source"] == "hyphen" and placed[0]["split"] == len("internation")
    # 'today' read by Tesseract as 'to' 'day' on one line: one word, one box
    tess = [cand("to", boxes[1][0], 1, 0), cand("day", boxes[1][1], 1, 1)]
    placed = wb.place_words(["today"], tess, (0, 0, 600, 300), gray, lh=20, cw=12)
    assert placed[0]["source"] == "exact" and "part2" not in placed[0]
    assert placed[0]["box"][0] == boxes[1][0][0] and placed[0]["box"][2] == boxes[1][1][2]


def test_boxes_are_clamped_to_region_and_page():
    placed = [{"text": "x", "source": "estimated", "line": 0, "box": (95, 20, 245, 40)},
              {"text": "y", "source": "exact", "line": 0, "box": (-5, 20, 30, 40)}]
    out = wb._clamp(placed, (0, 0, 100, 100), 100, 100)
    assert out[0]["box"] == (95, 20, 100, 40) and out[1]["box"][0] == 0
    # Tesseract's own box too (its crop was padded past the region)
    out = wb._clamp([{"text": "z", "source": "exact", "line": 0, "box": (5, 5, 35, 25)}], (10, 10, 30, 30), 100, 100)
    assert out[0]["box"] == (10, 10, 30, 25)


def test_split_word_keeps_punctuation_with_the_first_part():
    assert wb._split_word("Mr.-Smith", 2) == ("Mr.", "Smith")
    assert wb._split_word("Commander,", 3) == ("Com", "mander,")
    assert wb._split_word("1,000", 1) == ("1,", "000")


def test_alto_references_are_defined_and_filename_escaped():
    xml = AltoFormatter(filename="A&B <1>.jpg").format(layout_with_words())
    root = ET.fromstring(xml)                                       # well-formed
    ids = {e.get("ID") for e in root.iter() if e.get("ID")}
    refs = {ref for e in root.iter() for ref in (e.get("TAGREFS") or "").split()}
    assert refs and refs <= ids
    hyp = [e for e in root.iter() if e.tag == ALTO + "HYP"]
    assert len(hyp) == 1


def test_searchable_pdf_unicode_and_overflowing_region_text(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    from newspaper_ocr.searchable_pdf import write_pdf
    img = Image.new("RGB", (800, 400), "white")
    words = [Word(BBox(20, 20, 200, 50), "News—today", 1.0, "exact"),
             Word(BBox(220, 20, 320, 50), "ﬁsh", 1.0, "exact"),
             Word(BBox(340, 20, 520, 50), "Ελλάδα", 1.0, "exact")]
    r = Region(BBox(10, 10, 600, 60), img, "text", text="x",
               lines=[Line(BBox(20, 20, 520, 50), None, "", 1.0, words)])
    big = Region(BBox(10, 300, 60, 310), img, "text", text="word " * 400 + "needle")
    path = tmp_path / "u.pdf"
    write_pdf([(PageLayout(image=img, regions=[r, big], width=800, height=400), None)], path, dpi=72)
    page = pymupdf.open(path)[0]
    assert all(page.search_for(t) for t in ("News—today", "ﬁsh", "Ελλάδα", "needle"))


# --- PR #63 review ---------------------------------------------------------------

def test_batch_never_overwrites_an_input(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    from newspaper_ocr.batch import run_batch
    img = Image.new("RGB", (200, 100), "white")
    img.save(tmp_path / "page.jpg")
    doc = pymupdf.open(); doc.new_page(); doc.save(tmp_path / "page.pdf")
    before = (tmp_path / "page.pdf").read_bytes()

    class Pipe:
        formatter = None
        def analyze(self, image):
            image = Image.open(image) if not isinstance(image, Image.Image) else image
            return PageLayout(image=image.convert("RGB"), regions=[], width=image.width, height=image.height)

    summary = run_batch(Pipe(), [tmp_path / "page.jpg", tmp_path / "page.pdf"], tmp_path, "pdf")
    assert (tmp_path / "page.pdf").read_bytes() == before        # the input PDF survives
    assert summary.counts["error"] == 1


def test_formatters_accept_lines_without_words():
    from newspaper_ocr.formatters.json_fmt import JsonFormatter
    layout = layout_with_words()
    for ln in layout.regions[0].lines:
        del ln.words                                             # a Line pickled before Line.words
    for fmt in (JsonFormatter(), HocrFormatter(), AltoFormatter()):
        assert fmt.format(layout)


def test_alto_block_ids_are_valid_and_unique():
    for ids_in in (("123", "123"), ("a", "a_l0"), ("a b", "a_b")):
        layout = layout_with_words()
        layout.regions[0].id, layout.regions[1].id = ids_in
        root = ET.fromstring(AltoFormatter().format(layout))
        ids = [e.get("ID") for e in root.iter() if e.get("ID")]
        assert all(i[0].isalpha() or i[0] == "_" for i in ids) and len(set(ids)) == len(ids), ids_in
    # three regions a, a_2, a: the suffixed candidate is rechecked
    layout = layout_with_words()
    img = layout.image
    extra = Region(bbox=BBox(10, 100, 300, 150), image=img.crop((10, 100, 300, 150)), label="text", text="more")
    layout.regions.append(extra)
    for r, rid in zip(layout.regions, ("a", "a_2", "a")):
        r.id = rid
    ids = [e.get("ID") for e in ET.fromstring(AltoFormatter().format(layout)).iter() if e.get("ID")]
    assert len(set(ids)) == len(ids)


def test_searchable_pdf_long_s_and_missing_scripts(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    from newspaper_ocr.searchable_pdf import write_pdf
    img = Image.new("RGB", (800, 200), "white")
    words = [Word(BBox(20, 20, 200, 50), "Congreſs", 1.0, "exact"),
             Word(BBox(220, 20, 320, 50), "שלום", 1.0, "exact")]
    r = Region(BBox(10, 10, 600, 60), img, "text", text="x",
               lines=[Line(BBox(20, 20, 320, 50), None, "", 1.0, words)])
    path = tmp_path / "s.pdf"
    with pytest.warns(UserWarning) as caught:
        write_pdf([(PageLayout(image=img, regions=[r], width=800, height=200), None)], path, dpi=72)
    said = " ".join(str(w.message) for w in caught)
    assert "font_file" in said and "ſ->s" in said and "right-to-left" in said
    page = pymupdf.open(path)[0]
    assert page.search_for("Congress") and "\x00" not in page.get_text()


def test_batch_catches_a_case_variant_of_an_input(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    from newspaper_ocr.batch import run_batch
    probe = tmp_path / "Probe"
    probe.write_text("x")
    if not (tmp_path / "probe").exists():
        pytest.skip("case-sensitive filesystem")
    Image.new("RGB", (200, 100), "white").save(tmp_path / "page.jpg")
    doc = pymupdf.open(); doc.new_page(); doc.save(tmp_path / "PAGE.PDF")
    before = (tmp_path / "PAGE.PDF").read_bytes()

    class Pipe:
        formatter = None
        def analyze(self, image):
            image = Image.open(image) if not isinstance(image, Image.Image) else image
            return PageLayout(image=image.convert("RGB"), regions=[], width=image.width, height=image.height)

    summary = run_batch(Pipe(), [tmp_path / "page.jpg", tmp_path / "PAGE.PDF"], tmp_path, "pdf")
    assert (tmp_path / "PAGE.PDF").read_bytes() == before and summary.counts["error"] >= 1
