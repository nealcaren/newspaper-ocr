from xml.etree import ElementTree

from newspaper_ocr.formatters.hocr import HocrFormatter
from newspaper_ocr.models import BBox, Line, ReadWord, Region, PageLayout
from PIL import Image
import numpy as np

def test_hocr_has_structure():
    img = Image.fromarray(np.zeros((100, 200, 3), dtype=np.uint8))
    line = Line(bbox=BBox(10, 20, 190, 50), image=img, text="Hello world")
    region = Region(bbox=BBox(0, 0, 200, 100), image=img, label="article", lines=[line], text="Hello world")
    layout = PageLayout(image=img, regions=[region], width=200, height=100)
    result = HocrFormatter().format(layout)
    assert 'class="ocr_page"' in result
    assert 'class="ocr_carea"' in result
    assert 'class="ocr_line"' in result
    assert "Hello world" in result
    assert "bbox 10 20 190 50" in result

def test_hocr_escapes_html():
    img = Image.fromarray(np.zeros((100, 200, 3), dtype=np.uint8))
    line = Line(bbox=BBox(0, 0, 200, 30), image=img, text="A & B < C")
    region = Region(bbox=BBox(0, 0, 200, 100), image=img, label="article", lines=[line])
    layout = PageLayout(image=img, regions=[region], width=200, height=100)
    result = HocrFormatter().format(layout)
    assert "A &amp; B &lt; C" in result


def _page(region):
    return PageLayout(image=region.image, regions=[region], width=600, height=400)


def test_hocr_writes_the_text_of_a_region_read_whole():
    """Tesseract on a region-only layout gives a region text and no lines."""
    img = Image.new("RGB", (600, 400))
    region = Region(bbox=BBox(50, 40, 350, 200), image=img, label="plain_text", lines=[],
                    text="CUBA WILL BE FAVORED\nRepublicans decide for reciprocity & more")
    root = ElementTree.fromstring(HocrFormatter().format(_page(region)).split("\n", 2)[2])
    spans = [e for e in root.iter() if e.get("class") == "ocr_line"]
    assert " ".join(s.text for s in spans).split() == region.text.split()
    for s in spans:
        x0, y0, x1, y1 = map(int, s.get("title").split()[1:])
        assert 50 <= x0 < x1 <= 350 and 40 <= y0 < y1 <= 200


def test_hocr_leaves_blanked_text_out():
    img = Image.new("RGB", (600, 400))
    region = Region(bbox=BBox(50, 40, 350, 200), image=img, label="text", lines=[], text="invented", status="hallucination")
    assert "invented" not in HocrFormatter().format(_page(region))


def test_hocr_lines_are_where_tesseract_found_the_words():
    img = Image.new("RGB", (600, 400))
    words = [ReadWord((60, 50, 100, 70), "CUBA", 90, (1, 1, 1)), ReadWord((110, 50, 150, 70), "WILL", 90, (1, 1, 1)),
             ReadWord((60, 150, 120, 170), "smudge", 20, (1, 1, 2)), ReadWord((60, 180, 120, 199), "FAVORED", 90, (1, 1, 3))]
    region = Region(bbox=BBox(50, 40, 350, 200), image=img, label="plain_text", lines=[], text="CUBA WILL\nFAVORED",
                    read_words=words)
    out = HocrFormatter().format(_page(region))
    assert 'title="bbox 60 50 150 70">CUBA WILL<' in out and 'title="bbox 60 180 120 199">FAVORED<' in out
    assert "smudge" not in out                             # dropped from the text since


def test_hocr_keeps_estimated_lines_inside_a_tiny_region():
    img = Image.new("RGB", (600, 400))
    region = Region(bbox=BBox(50, 40, 60, 48), image=img, label="text", lines=[], text="a few words too many for it")
    out = HocrFormatter().format(_page(region))
    for line in out.splitlines():
        if "ocr_line" in line:
            x0, y0, x1, y1 = map(int, line.split('title="bbox ')[1].split('"')[0].split())
            assert 50 <= x0 < x1 <= 60 and 40 <= y0 < y1 <= 48


def test_hocr_keeps_the_hyphen_of_a_word_over_two_lines():
    img = Image.new("RGB", (600, 400))
    words = [ReadWord((60, 50, 100, 70), "a", 90, (1, 1, 1)), ReadWord((110, 50, 150, 70), "well-", 90, (1, 1, 1)),
             ReadWord((60, 80, 120, 99), "known", 90, (1, 1, 2)), ReadWord((130, 80, 160, 99), "man", 90, (1, 1, 2))]
    region = Region(bbox=BBox(50, 40, 350, 200), image=img, label="text", lines=[], text="a well-known man", read_words=words)
    out = HocrFormatter().format(_page(region))
    assert ">a well-<" in out and ">known man<" in out
