import os
import shutil
import subprocess

import cv2
import numpy as np
import pytest
from PIL import Image

from newspaper_ocr import print_size
from newspaper_ocr.models import BBox, PageLayout, ReadWord, Region
from newspaper_ocr.recognizers.tesseract import TesseractRecognizer, set_words
from newspaper_ocr.stray_marks import _cut, drop_stray_marks

TEXT = ["the council met on monday", "and heard seven reports from", "members of the committee on",
        "roads and bridges near town"]
needs_tesseract = pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract not installed")


def _print(scale=1.0, lines=TEXT):
    """Lines of type on paper: x-height about 10 px at scale 1."""
    page = np.full((int(40 * scale) * (len(lines) + 1), int(560 * scale)), 235, np.uint8)
    for i, t in enumerate(lines):
        cv2.putText(page, t, (int(20 * scale), int(40 * scale) * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7 * scale, 20, max(1, round(2 * scale)), cv2.LINE_AA)
    return page


def _region(gray):
    h, w = gray.shape
    return Region(bbox=BBox(0, 0, w, h), image=Image.fromarray(gray), label="text")


def test_print_height_grows_with_the_print():
    one, two = print_size.x_height(_print(1)), print_size.x_height(_print(2))
    assert 1.7 < two / one < 2.3


def test_small_print_is_enlarged_and_large_print_is_not():
    h = print_size.x_height(_print(1))
    assert print_size.scale_for(_print(1), 1.5 * h) == pytest.approx(1.5)
    assert print_size.scale_for(_print(1), 9 * h) == print_size.MAX_SCALE
    assert print_size.scale_for(_print(3), 1.5 * h) == 1.0


def test_blank_paper_is_left_alone():
    assert print_size.scale_for(np.full((50, 50), 240, np.uint8), 28) == 1.0


def test_a_long_side_stays_within_tesseracts_limit(monkeypatch):
    monkeypatch.setattr(print_size, "x_height", lambda gray: 8.0)
    assert print_size.scale_for(np.zeros((20000, 10), np.uint8), 28) == pytest.approx(1.6)


def test_words_come_back_in_page_pixels():
    row = "5\t1\t1\t1\t{}\t{}\t{}\t{}\t30\t20\t91.5\t{}"
    tsv = "\n".join(["level\tpage_num", "4\t1\t1\t1\t1\t0\t0\t0\t9\t9\t-1\t", row.format(1, 1, 30, 60, "one"),
                     row.format(1, 2, 90, 60, " "), row.format(2, 1, 30, 90, 'a"b')])
    region = Region(bbox=BBox(100, 200, 300, 400), image=None, label="text")
    set_words(region, tsv, 3.0)
    assert region.read_words[0] == ReadWord((110, 220, 120, pytest.approx(220 + 20 / 3)), "one", 91.5, (1, 1, 1))
    assert [(w.text, w.line) for w in region.read_words[1:]] == [('a"b', (1, 1, 2))]


def _page():
    """A page with a word at (20..80, 20..38), a column rule at x=100 and a speck at (120, 34)."""
    page = np.full((200, 300), 235, np.uint8)
    cv2.putText(page, "town", (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 20, 2)
    page[5:195, 100:103] = 20
    page[32:35, 120:123] = 20
    return page


def _read(*words):
    """words: (text, x0, x1, confidence), all on one line."""
    r = Region(bbox=BBox(0, 0, 300, 200), image=None, label="text")
    r.read_words = [ReadWord((x0, 20, x1, 38), t, c, (1, 1, 1)) for t, x0, x1, c in words]
    r.text = " ".join(w[0] for w in words)
    return PageLayout(image=Image.fromarray(_page()), regions=[r])


@pytest.mark.parametrize("words, left", [
    ([("town", 20, 80, 95), ("|", 99, 104, 60)], "town"),                  # no letter or digit
    ([("town", 20, 80, 95), ("l", 99, 104, 60)], "town"),                  # a letter, but the ink is a rule
    ([("town", 20, 80, 95), ("i", 119, 124, 60)], "town"),                 # ... or a speck
    ([("town", 20, 80, 95), ("l", 99, 104, 99)], "town l"),                # Tesseract is sure
    ([("town", 20, 80, 40)], "town"),                                      # unsure, but the ink is letters
    ([("town", 20, 80, 95), ("—", 84, 96, 60)], "town —"),                 # a dash beside a word
    ([("town", 20, 80, 95), ("—", 200, 220, 60)], "town"),                 # a dash far from one
    ([("&", 200, 220, 60)], "&"),
])
def test_marks_are_dropped_and_print_is_kept(words, left):
    layout = _read(*words)
    before = layout.regions[0].text
    r = drop_stray_marks(layout, "news_combo_fast").regions[0]
    assert r.text == left
    assert r.text_primary == ("" if left == before else before)


def test_the_new_model_is_checked_even_when_sure():
    layout = _read(("town", 20, 80, 99), ("l", 99, 104, 99))
    assert drop_stray_marks(layout, "news_alto_fast").regions[0].text == "town"


def test_tesserocr_finds_the_bundled_models():
    pytest.importorskip("tesserocr")
    from newspaper_ocr.recognizers.tesserocr_backend import TesserocrRecognizer
    r = _region(_print(1))
    TesserocrRecognizer("news_alto_fast").recognize_region(r)
    assert "council" in r.text


def test_text_that_is_no_longer_tesseracts_words_is_left_alone():
    layout = _read(("|", 99, 104, 60))
    layout.regions[0].text = "read again by another model"
    assert drop_stray_marks(layout).regions[0].text == "read again by another model"


@pytest.mark.parametrize("text, marks, left", [
    ("| one two", "|", "one two"),
    ("one | two", "|", "one two"),
    ("one\n|\ntwo", "|", "one\ntwo"),
    ("one\n\n|\n\ntwo", "|", "one\n\ntwo"),
    ("中华人民|共和国", "|", "中华人民共和国"),               # no space was there, none is added
    ("ABC |中文", "|", "ABC 中文"),
    ("ABC| 中文", "|", "ABC 中文"),
    ("|", "|", ""),
])
def test_cutting_a_word_leaves_the_rest_as_tesseract_wrote_it(text, marks, left):
    i = text.index(marks)
    assert _cut(text, [(i, i + len(marks))]) == left


def test_two_marks_in_a_row_leave_one_space():
    assert _cut("one | | two", [(4, 5), (6, 7)]) == "one two"


def test_a_word_too_faint_for_the_ink_mask_is_kept():
    layout = _read(("town", 200, 260, 40))                   # bare paper, as far as the mask can tell
    assert drop_stray_marks(layout).regions[0].text == "town"


def test_only_the_given_regions_are_filtered():
    layout = _read(("town", 20, 80, 95), ("|", 99, 104, 60))
    assert drop_stray_marks(layout, only=[]).regions[0].text == "town |"
    assert drop_stray_marks(layout, only=layout.regions).regions[0].text == "town"


def test_no_output_from_tesseract_is_an_error(monkeypatch):
    from newspaper_ocr.recognizers import tesseract
    monkeypatch.setattr(TesseractRecognizer, "_check_installed", lambda self: None)
    monkeypatch.setattr(tesseract.subprocess, "run",
                        lambda *a, **kw: subprocess.CompletedProcess(a, 1, b"", b"No space left on device"))
    with pytest.raises(RuntimeError, match="No space left"):
        TesseractRecognizer().recognize_region(_region(_print(1)))


@needs_tesseract
def test_blank_paper_reads_as_nothing():
    r = _region(np.full((60, 60), 240, np.uint8))
    TesseractRecognizer().recognize_region(r)
    assert r.text == "" and r.read_words == []


@needs_tesseract
def test_print_set_off_only_by_its_colour_is_read():
    gray = _print(2)
    ink = (gray < 128)[..., None]
    page = Image.fromarray(np.where(ink, (255, 0, 0), (0, 130, 0)).astype(np.uint8))     # both 76 in grey
    r = Region(bbox=BBox(0, 0, *page.size), image=page, label="text")
    TesseractRecognizer().recognize_region(r)
    assert "council" in r.text


def test_a_grey_scan_goes_in_grey():
    from newspaper_ocr.recognizers.tesseract import region_input
    r = _region(_print(1))
    r.image = r.image.convert("RGB")                          # as the pipeline loads every page
    crop, _ = region_input(r, "eng", False)
    assert np.array_equal(crop, _print(1))


def test_a_nested_picture_is_filtered_on_its_page():
    """Laid out again on its crop, a picture's words are judged by the page's ink once they are back on it."""
    from newspaper_ocr import Pipeline
    text = "town " * 24

    class Boxes:
        def detect(self, image):
            return PageLayout(image=image, regions=[Region(bbox=BBox(0, 0, *image.size), image=image, label="text")])

    class Reader:
        mode, model = "region", ""

        def recognize_region(self, region):
            region.read_words = _read(*[("town", 20, 80, 95)] * 24, ("l", 9, 14, 60)).regions[0].read_words
            region.text = text + "l"
            return region

        recognize = recognize_region

    pipe = Pipeline(detector=Boxes(), recognizer=Reader(), layout_processing=False, residual_ocr=False)
    page = Image.fromarray(_page())
    picture = Region(bbox=BBox(90, 0, 300, 200), image=None, label="image", text=text)
    out = pipe._expand_big_pictures(PageLayout(image=page, regions=[picture])).regions
    assert out[0].source == "census"                         # the rule is at x=100 on the page: 10 on the crop
    assert out[0].read_words[0].box[0] == 110
    assert out[0].text == text.strip()


def test_a_dash_far_from_a_right_to_left_word_is_dropped():
    layout = _read(("שלום", 200, 260, 95), ("—", 119, 124, 60))
    assert drop_stray_marks(layout).regions[0].text == "שלום"


def test_a_picture_read_again_keeps_its_word_boxes():
    from newspaper_ocr import Pipeline
    from newspaper_ocr.recognizers.base import LineRecognizer

    class Reader(LineRecognizer):
        mode = "region"

        def recognize(self, line):
            return line

        def recognize_region(self, region):
            if region.label == "text":                  # the second look at the empty picture
                region.read_words = _read(*[(w, 20, 80, 95) for w in ("town", "council", "meeting")],
                                          ("|", 99, 104, 60)).regions[0].read_words
                region.text = "town council meeting |"
            return region

    class Boxes:
        def detect(self, image):
            return PageLayout(image=image, width=300, height=200, regions=[
                Region(bbox=BBox(0, 0, 300, 200), image=image, label="image")])

    def text(**kw):
        pipe = Pipeline(detector=Boxes(), recognizer=Reader(), layout_processing=False, residual_ocr=False,
                        read_pictures=True, picture_text_filter=False, **kw)
        return pipe.analyze(Image.fromarray(_page())).regions[0].text

    assert text() == "town council meeting"
    assert text(stray_mark_filter=False) == "town council meeting |"


@needs_tesseract
@pytest.mark.parametrize("model", ["eng", "news_combo_fast", "news_alto_fast"])    # the bundled ones have a folder of their own
def test_small_print_is_read_and_placed_on_the_page(model):
    r = _region(_print(1))
    TesseractRecognizer(model).recognize_region(r)
    assert "council" in r.text and "bridges" in r.text
    word = next(w for w in r.read_words if w.text == "council")
    assert 0 < word.box[0] < word.box[2] < 560 and 10 < word.box[1] < word.box[3] < 60


@needs_tesseract
def test_a_region_away_from_the_corner_is_placed_where_it_is_printed():
    def words(x, y):
        r = _region(_print(1))
        r.bbox = BBox(x, y, x + r.image.width, y + r.image.height)
        TesseractRecognizer().recognize_region(r)
        return r.read_words
    for a, b in zip(words(0, 0), words(700, 300), strict=True):
        assert b.text == a.text and b.box == pytest.approx([a.box[0] + 700, a.box[1] + 300, a.box[2] + 700, a.box[3] + 300])


@needs_tesseract
@pytest.mark.parametrize("backend", ["tesseract", "tesserocr"])
def test_the_text_is_tesseracts_own(backend):
    """Its spacing too: its word list puts spaces inside Chinese."""
    if backend == "tesserocr":
        pytest.importorskip("tesserocr")
        from newspaper_ocr.recognizers.tesserocr_backend import TesserocrRecognizer as Recognizer
    else:
        Recognizer = TesseractRecognizer
    langs = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True).stdout.split()
    font = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
    if "chi_sim" not in langs or not os.path.exists(font):
        pytest.skip("needs Tesseract's chi_sim and a Chinese font")
    from PIL import ImageDraw, ImageFont
    page = Image.new("L", (700, 90), 255)
    ImageDraw.Draw(page).text((20, 20), "中华人民共和国中国人民银行", fill=0, font=ImageFont.truetype(font, 40))
    r = _region(np.asarray(page))
    Recognizer("chi_sim").recognize_region(r)
    assert len(r.read_words) > 1
    before = r.text
    assert " " not in before
    assert drop_stray_marks(PageLayout(image=page, regions=[r]), "chi_sim").regions[0].text == before


@needs_tesseract
def test_enlarging_can_be_turned_off(monkeypatch):
    from newspaper_ocr.recognizers import tesseract
    monkeypatch.setattr(tesseract, "scale_for", lambda *a: pytest.fail("measured"))
    r = _region(_print(2))
    TesseractRecognizer(upscale=False).recognize_region(r)
    assert "council" in r.text
