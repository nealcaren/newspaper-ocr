import shutil

import cv2
import numpy as np
import pytest
from PIL import Image

from newspaper_ocr import print_size
from newspaper_ocr.models import BBox, PageLayout, ReadWord, Region
from newspaper_ocr.recognizers.tesseract import TesseractRecognizer, set_words
from newspaper_ocr.stray_marks import drop_stray_marks, join_words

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
    assert region.text == 'one\na"b'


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
    r.text = join_words(r.read_words)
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


def test_text_that_is_no_longer_tesseracts_words_is_left_alone():
    layout = _read(("|", 99, 104, 60))
    layout.regions[0].text = "read again by another model"
    assert drop_stray_marks(layout).regions[0].text == "read again by another model"


@needs_tesseract
@pytest.mark.parametrize("model", ["eng", "news_combo_fast"])          # the bundled model has a tessdata folder of its own
def test_small_print_is_read_and_placed_on_the_page(model):
    r = _region(_print(1))
    TesseractRecognizer(model).recognize_region(r)
    assert "council" in r.text and "bridges" in r.text
    word = next(w for w in r.read_words if w.text == "council")
    assert 0 < word.box[0] < word.box[2] < 560 and 10 < word.box[1] < word.box[3] < 60
