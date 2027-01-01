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


MORE = "\nNorfolk 4 9 2\nRoanoke 2 8 3"


@pytest.mark.parametrize("first, second, want", [
    # the rest of the cut row, then the rows under it
    ("Teams  R. H. E.\nRichmond . .", TABLE, "Teams  R. H. E.\nRichmond 3 7 1" + MORE),
    # a gap in the middle; the second read's 63% doesn't replace 63½
    ("Wheat ... 63½\nCorn . .\nTotal sales 400 bushels at close",
     "Wheat 63%\nCorn 41 42\nOats 20 21\nRye 50 51\nTotal sales 400 bushels at close",
     "Wheat ... 63½\nCorn 41 42\nOats 20 21\nRye 50 51\nTotal sales 400 bushels at close"),
    # a stray word at the cut is its own line, and takes no price from the next
    ("Hogs at Chicago today\nMixed 7.50@8.40\nHeavy . .",
     "Hogs at Chicago today\nMixed 7.50@8.40\nLight 7.90@8.60\nRough 7.10@7.30\nPigs 6.00@7.00",
     "Hogs at Chicago today\nMixed 7.50@8.40\nHeavy\nLight 7.90@8.60\nRough 7.10@7.30\nPigs 6.00@7.00"),
    # North is not South, for all they look alike
    ("Wards of the city\nEast side 12\nNorth . .",
     "Wards of the city\nEast side 12\nSouth 17\nWest 18 19\nCentre 20 21",
     "Wards of the city\nEast side 12\nNorth\nSouth 17\nWest 18 19\nCentre 20 21"),
    # signs on their own, before and after the cut, stay
    ("Lights of the city\nLamps . .\n- 5 was the lowest mark", "Lights of the city\nLamps $ 344 35\nOil - 6 %\nGas $ 12 13"
     "\n- 5 was the lowest mark", "Lights of the city\nLamps $ 344 35\nOil - 6 %\nGas $ 12 13\n- 5 was the lowest mark"),
    # only at the cut: figures read otherwise elsewhere, or twice on the page, change nothing
    ("Corn 5\nErie 8½\nOats 7\nRice . .", "Corn 9\nErie 8%\nOats 7 95\nRice 5 6\nRye 5 9\nHay 5 11",
     "Corn 5\nErie 8½\nOats 7\nRice 5 6\nRye 5 9\nHay 5 11"),
])
def test_lost_rows_go_in_at_the_cut_and_nothing_read_changes(first, second, want):
    got, added, left = D.fill(first, second)
    assert got == want and added >= 5 and left == 0


@pytest.mark.parametrize("first, second, want", [
    # 1. rows much alike (1922 list of gifts): the line above is the one most like it, though four start with J. or A.
    ("J. Young, Biquirrea, Costa Rica .60\nJ. Samuela, Biquirrea, Costa .50\nJ. Bamuela, Biquirrea, Costa Rica . .\n"
     "Belina Wilson, Dayton, O 5 00",
     "J. Young, Biquirrea, Costa Rica .50\nJ. Samuela, Biquirrea, Costa Rica .50\n"
     "J. Bartlett, Biquirrea, Costa Rica .50\nL. Arboyne, Biquirrea, Costa Rica .50\n"
     "William Griffin, Louisville, Ky 500\nBellina Wilson, Dayton, O 500",
     "J. Young, Biquirrea, Costa Rica .60\nJ. Samuela, Biquirrea, Costa .50\nJ. Bamuela, Biquirrea, Costa Rica\n"
     "L. Arboyne, Biquirrea, Costa Rica .50\nWilliam Griffin, Louisville, Ky 500\nBelina Wilson, Dayton, O 5 00"),
    # 2. several rows start like the cut one: the only one with all its words (1912 salaries; C. A. Gordon is another)
    ("L. A. Smith, cases 12 50\nC. R. Wharton, salary . .",
     "L. A. Smith, cases 12 50\nD. L. Turner, salary 85 00\nC. R. Wharton, salary 5 00\nC. A. Gordon, salary 5 00",
     "L. A. Smith, cases 12 50\nC. R. Wharton, salary 5 00\nC. A. Gordon, salary 5 00"),
    # ...or, of two with all its words, the one right below the line above (1919 box score, 1909 train times)
    ("Washington . .\nHarper.", "Washington ... 001 000001-2\nDetroit ... 00113002x-7\nLeft on bases—\n"
     "Washington, 6; Detroit, 6. Losing pitcher—\nHarper.",
     "Washington ... 001 000001-2\nDetroit ... 00113002x-7\nLeft on bases—\n"
     "Washington, 6; Detroit, 6. Losing pitcher—\nHarper."),
    ("Louisville, Cincinnati, east. 3:52 am\nLouisville . .\nCairo, St. Louis, Chicago 7:35 am",
     "Louisville, Cincinnati, east. 3:52 am\nLouisville 4:15 pm\nLouisville, Cincinnati, east 6:10 pm\n"
     "Mayfield and Fulton 7:40 am\nCairo, St. Louis, Chicago 7:35 am\nCairo, St. Louis, Chicago 8:00 pm",
     "Louisville, Cincinnati, east. 3:52 am\nLouisville 4:15 pm\nLouisville, Cincinnati, east 6:10 pm\n"
     "Mayfield and Fulton 7:40 am\nCairo, St. Louis, Chicago 7:35 am"),
    # ...and the cut row is not put in a second time (1906 ad)
    ("IRISH DRESS LINEN.\n36-inch Dress Linen, lot 350, fine quality. .\nPILLOW CASE LINEN.",
     "IRISH DRESS LINEN.\n36-inch Dress Linen, lot 350, fine quality. . . 85c. yd.\n"
     "36-inch Dress Linen, lot 60, only 75 yards 60c. yd.\nPILLOW CASE LINEN.",
     "IRISH DRESS LINEN.\n36-inch Dress Linen, lot 350, fine quality . . 85c. yd.\n"
     "36-inch Dress Linen, lot 60, only 75 yards 60c. yd.\nPILLOW CASE LINEN."),
    # 4. one word is all there is (1919 box score)
    ("Richmond . .", "Richmond 3 0 0-3\nPetersburg 0 1 2-4\nUmpire—Orth.",
     "Richmond 3 0 0-3\nPetersburg 0 1 2-4\nUmpire—Orth."),
    # 5. a row that is printed more than once is no repeat (1908 stocks)
    ("People's Gas 87½\nPressed Steel . .\nUnion Pacific 123\ndo. preferred —",
     "People's Gas 87½\nPullman 150½\nSt. Paul 118½\ndo. preferred —\nUnion Pacific 123\ndo. preferred —",
     "People's Gas 87½\nPressed Steel\nPullman 150½\nSt. Paul 118½\ndo. preferred —\nUnion Pacific 123\n"
     "do. preferred —"),
    # ...and a passage the first read has, begun elsewhere, is left out (1905 ad)
    ("Boys and Girls (weekly) 22\nYoung People (weekly) . .\nGospels. III. CHRIST IN HIS PEOPLE, 30 lessons in the "
     "Acts. Price, 15 cents each.\nPublication Society",
     "Boys and Girls (weekly) 22\nYoung People (weekly)\nYoung Reaper (monthly)\nGood Work (monthly)\n"
     "Biblical Studies, now complete. Gospels. III. CHRIST IN HIS PEOPLE, 30 lessons in the Acts. Price, 15 cents "
     "each.\n"
     "Publication Society",
     "Boys and Girls (weekly) 22\nYoung People (weekly)\nYoung Reaper (monthly)\nGood Work (monthly)\n"
     "Gospels. III. CHRIST IN HIS PEOPLE, 30 lessons in the Acts. Price, 15 cents each.\nPublication Society"),
])
def test_rows_go_in_where_lines_are_much_alike(first, second, want):
    got, added, left = D.fill(first, second)
    assert got == want and added >= 5 and left == 0


def test_a_line_that_is_cut_too_is_found_without_its_end():
    """3. (1912 report): "Total . ." is the second read's "Total $ 876 25"; its own
    rows can't be placed, and it stays cut."""
    first = "Receipts:\nLights . .\nTotal . .\nOnce expense . ."
    second = "Receipts:\nLights $ 344 35\nWater 177 40\nTotal $ 876 25\nFuel $ 290 00\nOffice expense 3 35\n$ 874 06"
    got, added, left = D.fill(first, second)
    assert got.startswith("Receipts:\nLights $ 344 35\nWater 177 40\nTotal . .\n") and added >= 5 and left == 1


def test_a_line_above_that_is_printed_twice_marks_no_place():
    """6. (1888 timetable): which of the two "daily" lines stands above the cut can't be told."""
    first = "Philadelphia accommodation, daily\nexcept Sunday. .\nChester express, daily, 11.14 a m"
    second = ("Philadelphia accommodation, daily\nexcept Sunday 6.15 a.m\nPhiladelphia accommodation, daily\n"
              "except Monday 7.30 a.m\nChester express, daily, 11.14 a m")
    assert D.fill(first, second) == (first, 0, 1)


@pytest.mark.parametrize("first, second", [
    ("the cat sat on the mat . .", "1928 Seahawk for sale cheap now at the garage on Main street"),      # another text
    ("", TABLE),
    ("Teams R. H. E.\nRichmond 3 7 1", TABLE),                                      # not cut
    ("Teams R. H. E.\nRichmond . .", "Teams R. H. E.\nRichmond 3 7 1"),             # a word or two
    # no line around the cut can be found
    ("one two three\nGranby . .", "three one two\nother words\nand more of them here"),
    # nor the line after it, so what was lost can't be told from what is read below
    ("Teams R. H. E.\nRichmond . .\nUmpire, Mr. Jones of this city", TABLE),
    # the rows are there, further down
    ("Teams R. H. E.\nRichmond . .", TABLE + "\nTeams R. H. E."),
    ("<table><tr><td>Teams R. H. E.</td></tr></table>\nRichmond . .", TABLE),
])
def test_where_it_is_not_sure_nothing_is_added(first, second):
    assert D.fill(first, second)[:2] == (first, 0)


def test_rows_read_already_are_not_added_twice():
    first = "Norfolk 4 9 2\nTeams R. H. E.\nRichmond . ."
    assert D.fill(first, TABLE)[:2] == (first, 0)


def test_figures_keep_their_sign_and_point():
    assert len({D._key(k) for k in ("5", ".5", "-5", "(5)", "50")}) == 5 and D._key("5,") == "5"


def test_decimal_points_are_no_leader():
    im = Image.new("L", (420, 60), 255)
    d = ImageDraw.Draw(im)
    for k in range(12):
        x = 20 + 14 * k
        d.rectangle((x, 20, x + 7, 35), fill=0)
        d.rectangle((x + 9, 33, x + 11, 35), fill=0)
    assert D.paint_out(im)[1] == 0


def test_a_leader_is_found_close_above_print_and_where_its_dots_run_together():
    """7. (1890s tax lists)"""
    im = page()
    d = ImageDraw.Draw(im)
    for i in range(4):
        y = 33 + 45 * i
        d.rectangle((198, y, 206, y + 2), fill=0)          # dots run together
        for x in range(150, 330, 24):                      # the next line's print, right under the dots
            d.rectangle((x + 5, y + 7, x + 9, y + 9 + 12), fill=0)
    out, gone = D.paint_out(im)
    a = np.asarray(out)
    assert gone == 4 * 14 and all(a[34 + 45 * i, 151] > 200 and a[34 + 45 * i, 319] > 200 for i in range(4))
    assert all(a[45 + 45 * i, 156] < 100 for i in range(4))                # the print stays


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


def test_an_error_in_the_extra_read_keeps_the_page(monkeypatch):
    monkeypatch.setattr(D, "paint_out", lambda img: 1 / 0)
    got = Stuck(concurrency=2, dot_leaders=True).read_all([jpeg(page())])[0]
    assert got.text == "Teams R. H. E.\nRichmond . ." and got.flags == ["repetition:0"]


def test_the_leaders_are_found_before_a_crop_is_enlarged():
    class Big(Stuck):
        def _request(self, data, max_tokens):
            im = Image.open(io.BytesIO(data)).convert("L")
            return super()._request(jpeg(im.resize((im.width // 2, im.height // 2))), max_tokens)
    got = Big(concurrency=2, scale=2, dot_leaders=True).read_all([jpeg(page())])[0]
    assert "Norfolk 4 9 2" in got.text and got.flags == ["leaders:0"]


def test_the_profile_hands_it_to_the_reader():
    from newspaper_ocr.profiles import PROFILES
    from newspaper_ocr.recognizers.server import ServerReader
    p = PROFILES["newsprint-2026"]
    assert not ServerReader.of(p).dot_leaders and "dot_leaders" not in p.settings()
    on = p.with_(dot_leaders=True)
    assert ServerReader.of(on).dot_leaders and on.settings()["changed"]["dot_leaders"] is True
