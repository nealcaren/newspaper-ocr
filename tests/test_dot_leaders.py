"""Rows lost to a loop of dot leaders, read again without them (dot_leaders, CropReader(dot_leaders=True))."""
import io

import numpy as np
import pytest

pytest.importorskip("cv2")
from PIL import Image, ImageDraw  # noqa: E402

from newspaper_ocr import dot_leaders as D  # noqa: E402
from newspaper_ocr.recognizers.server import CropReader  # noqa: E402

TABLE = "Teams R. H. E.\nRichmond 3 7 1\nNorfolk 4 9 2\nRoanoke 2 8 3"


def page(height=230, leaders=True):
    im = Image.new("L", (420, height), 255)
    d = ImageDraw.Draw(im)
    for i in range(4):
        for k in range(8):                                 # "letters"
            d.rectangle((20 + 12 * k, 20 + 45 * i, 27 + 12 * k, 35 + 45 * i), fill=0)
        d.rectangle((118, 33 + 45 * i, 120, 35 + 45 * i), fill=0)              # a full stop, no leader
        for x in range(150, 330, 12) if leaders else ():
            d.rectangle((x, 33 + 45 * i, x + 2, 35 + 45 * i), fill=0)
    return im


def jpeg(im):
    b = io.BytesIO()
    im.save(b, "JPEG", quality=95)
    return b.getvalue()


def test_only_leaders_are_painted_out():
    out, gone = D.paint_out(page())
    a = np.asarray(out)
    assert gone == 4 * 15 and a[:, 150:335].min() > 200
    assert a[34, 119] < 100 and a[25, 22] < 100            # the full stop and the letters stay
    assert D.paint_out(page(leaders=False))[1] == 0


def test_stuck_means_dots_only():
    assert D.stuck("Richmond " + ". " * 100) and D.stuck("Richmond " + "." * 300)
    assert not D.stuck("the same words again " * 20)
    assert not D.stuck("Richmond . . . . . . 3 7 1")


def test_lost_rows_go_in_and_nothing_read_changes():
    assert D.fill("Teams  R. H. E.\nRichmond . .", TABLE) == ("Teams  R. H. E.\nRichmond 3 7 1\nNorfolk 4 9 2\nRoanoke 2 8 3", 11)
    # a gap in the middle; the second read's 63% doesn't replace 63½
    first = "Wheat ... 63½\nCorn . .\nTotal sales 400 bushels at close"
    second = "Wheat 63%\nCorn 41 42\nOats 20 21\nRye 50 51\nTotal sales 400 bushels at close"
    assert D.fill(first, second)[0] == "Wheat ... 63½\nCorn 41 42\nOats 20 21\nRye 50 51\nTotal sales 400 bushels at close"


def test_a_minus_after_the_dots_stays():
    first = "Low temperatures today\nBoston . .\n-5 was the lowest mark anywhere"
    second = "Low temperatures today\nBoston 10 12\nAlbany 3 4\nUtica 1 2\n-5 was the lowest mark anywhere"
    assert D.fill(first, second)[0].endswith("Utica 1 2\n-5 was the lowest mark anywhere")


def test_a_stray_word_at_the_cut_takes_no_price_from_the_next_row():
    first = "Hogs at Chicago today\nMixed 7.50@8.40\nHeavy . ."
    second = "Hogs at Chicago today\nMixed 7.50@8.40\nLight 7.90@8.60\nRough 7.10@7.30\nPigs 6.00@7.00"
    got = D.fill(first, second)[0]
    assert got == first[:-4] + "\nLight 7.90@8.60\nRough 7.10@7.30\nPigs 6.00@7.00"


def test_the_same_word_read_two_ways_is_there_once():
    first = "Hogs at Chicago today\nMixed 7.50@8.40\nHeavv . ."
    second = "Hogs at Chicago today\nMixed 7.50@8.40\nHeavy 7.90@8.60\nRough 7.10@7.30\nPigs 6.00@7.00"
    assert D.fill(first, second)[0] == first[:-4] + " 7.90@8.60\nRough 7.10@7.30\nPigs 6.00@7.00"


def test_another_text_or_a_word_or_two_add_nothing():
    for second in ("1928 Seahawk for sale cheap now at the garage", "the cat sat down on the mat"):
        assert D.fill("the cat sat on the mat", second) == ("the cat sat on the mat", 0)
    assert D.fill("", TABLE) == ("", 0)


class Stuck(CropReader):
    """Loops on dots while the picture has leaders."""
    good = TABLE

    def _request(self, data, max_tokens):
        a = np.asarray(Image.open(io.BytesIO(data)).convert("L"))
        if a.min() > 128:                                  # a blank strip
            return "", "stop"
        leaders = a[:, 150:330].min() < 128
        return ("Teams R. H. E.\nRichmond " + ". " * 200 if leaders else self.good), "stop"


@pytest.mark.parametrize("height", [230, 600])             # too short for strips; strips that loop too
def test_a_band_stuck_on_dots_gets_its_rows(height):
    crop = jpeg(page(height))
    off = Stuck(concurrency=2).read_all([crop])[0]
    assert "Norfolk" not in off.text and off.flags == ["repetition:0"]
    on = Stuck(concurrency=2, dot_leaders=True).read_all([crop])[0]
    assert "Norfolk 4 9 2" in on.text and on.flags == ["leaders:0"]


def test_a_second_read_that_fails_changes_nothing():
    r = Stuck(concurrency=2, dot_leaders=True)
    r.good = "no such thing " * 60
    got = r.read_all([jpeg(page())])[0]
    assert got.text == "Teams R. H. E.\nRichmond . ." and got.flags == ["repetition:0"]
