"""Tables stuck on their dot leaders, read again at twice the size (stuck_reads, CropReader(enlarge_stuck=True))."""
import io

import pytest
from PIL import Image

from newspaper_ocr import stuck_reads as S
from newspaper_ocr.recognizers.server import CropReader, ServerReader

CUT = "Teams R. H. E.\nRichmond . ."
TABLE = "Teams R. H. E.\nRichmond 3 7 1\nNorfolk 4 9 2\nRoanoke 2 8 3"


def test_stuck_means_dots_only():
    assert S.stuck("Richmond " + ". " * 100) and S.stuck("Richmond " + "." * 300)
    assert not S.stuck("the same words again " * 20)
    assert not S.stuck("Richmond . . . . . . 3 7 1")


@pytest.mark.parametrize("cut, second, want", [
    (CUT, TABLE, True),
    ("", TABLE, False), (". .", "Today will be a sunny day.", False),                # nothing to check it against
    (CUT, CUT, False),
    (TABLE, TABLE + "\nUtica 1 2 3 4", False),                                       # 5 more words, not half as many again
    (CUT, "Lynchburg 3 7 1\nNorfolk 4 9 2\nRoanoke 2 8 3", False),                   # another text
    (CUT, TABLE.replace("Richmond", "Lynchburg"), False),                            # the entry it was cut at is gone
])
def test_only_a_clearly_fuller_read_is_taken(cut, second, want):
    assert S.better(cut, second) is want


MORE = "\nGreen 4\nWhite 5\nBlack 6\nGrey 7"


@pytest.mark.parametrize("was, now", [
    ("Smith 1", "Smith 2"), ("Smith 20", "Smith 26"), ("Smith -10", "Smith 10"), ("Smith .50", "Smith 50"),
    ("Smith 1/2", "Smith 1/4"), ("Smith $10", "Smith $16"), ("Smith 309,492.36", "Smith .86"), ("Smith 7", "Smith"),
    ("Steel - 2", "Steel + 2"), ("Steel 92 ½", "Steel 92 ¼"), ("Boston *8:10", "Boston 8:10"),
    ("Smith 417", "Smith 481\nDavis 417")])                                          # a row put in between
def test_no_figure_may_change_or_go(was, now):
    cut = was + "\nJones and Son\nBrown . ."
    assert S.better(cut, cut.replace(". .", ". . . 3") + MORE)
    assert not S.better(cut, cut.replace(was, now).replace(". .", ". . . 3") + MORE)


def test_amounts_may_not_swap_names():
    assert not S.better("Smith $1\nJones $2\nBrown . .", "Smith $2\nJones $1\nBrown $3" + MORE)


@pytest.mark.parametrize("was, now, want", [
    ("Smith - 2 92½", "Smith -2 92 ½", True), ("Smith 7", "Smlth 7", True), ("Smith - - - 7", "Smith . . . . 7", True),
    ("Smith", "Smyth and Co", True)])
def test_the_same_figures_written_another_way_will_do(was, now, want):
    cut = was + "\nJones and Son\nalso of the same town\nBrown . ."
    assert S.better(cut, cut.replace(". .", ". . . 3").replace(was, now) + MORE + MORE.replace(" ", " 1")) is want


def test_the_words_at_every_cut_must_be_there():
    cut = "Votes by ward\nEast Orange . .\nTotal for the whole of the county"         # a strip read on after the cut
    table = cut.replace(". .", ". . 31")
    assert S.better(cut, table + MORE)
    assert not S.better(cut, table.replace("Orange", "Newark") + MORE)
    assert not S.better(cut, table.replace("East", "South") + MORE)


def test_a_table_written_twice_is_no_gain():
    table = "Smith 1\nJones 2\nGreen 3\nBrown 4"
    assert not S.better(table, table + "\n" + table)


def jpeg(w, h):
    b = io.BytesIO()
    Image.new("L", (w, h), 200).save(b, "JPEG")
    return b.getvalue()


class Stuck(CropReader):
    """A model that is stuck on dots in a picture under 800 px wide, and reads a wider one."""
    big = (TABLE, "stop")

    def _request(self, data, max_tokens):
        w, h = Image.open(io.BytesIO(data)).size
        self.__dict__.setdefault("sizes", []).append((w, h))
        if w >= 800:
            return self.big
        if h < 50:                                         # the last strip of a tall band
            return "", "stop"
        return "Teams R. H. E.\nRichmond " + ". " * 200, "stop"


@pytest.mark.parametrize("height", [230, 400])             # too short for strips; strips that get stuck too
def test_a_stuck_band_is_read_at_twice_the_size(height):
    off = Stuck(concurrency=2).read_all([jpeg(420, height)])[0]
    assert off.text.startswith(CUT) and "Norfolk" not in off.text and off.flags == ["repetition:0"]
    r = Stuck(concurrency=2, enlarge_stuck=True)
    on = r.read_all([jpeg(420, height)])[0]
    assert on.text == TABLE and on.flags == ["enlarged:0"]
    assert r.sizes.count((840, 2 * height)) == 1
    assert len(r.sizes) == (2 if height == 230 else 4)     # with the strips


@pytest.mark.parametrize("big", [
    (TABLE, "length"), ("", "error: no answer"), (TABLE + " ." * 300, "stop"), ("word " * 9000, "stop"), (CUT, "stop")])
def test_a_second_read_that_is_no_better_changes_nothing(big):
    r = Stuck(concurrency=2, enlarge_stuck=True)
    r.big = big
    got = r.read_all([jpeg(420, 230)], max_error_share=0)[0]
    assert got.text == CUT and got.flags == ["repetition:0"]


def test_an_error_in_it_keeps_the_first_read(monkeypatch):
    r = Stuck(concurrency=2, enlarge_stuck=True)
    monkeypatch.setattr(r, "_join", None)
    monkeypatch.setattr(r, "spans", lambda crop, scale=None: 1 / 0 if scale == 2 else [None])
    assert r.read_all([jpeg(420, 230)])[0].text == CUT


def test_a_tall_band_is_read_in_bands_at_twice_the_size():
    class Tall(Stuck):
        def _request(self, data, max_tokens):
            text, finish = super()._request(data, max_tokens)
            n = sum(w >= 800 for w, _ in self.sizes)
            return (f"Teams R. H. E.\nRichmond 1 2 {n}\nrow {n} of more words than there were" if text == TABLE else text), finish
    r = Tall(concurrency=1, enlarge_stuck=True)
    got = r.read_all([jpeg(420, 900)])[0]
    assert got.flags == ["enlarged:0"] and "row 1" in got.text and "row 2" in got.text
    assert all(h <= 1000 for w, h in r.sizes)


def test_the_other_bands_keep_their_text_and_flags():
    class Two(Stuck):
        def _request(self, data, max_tokens):
            text, finish = super()._request(data, max_tokens)
            self.n = getattr(self, "n", 0) + 1
            return ("An article above the table, read in full.", "length") if self.n in (1, 2) else (text, finish)
    got = Two(concurrency=1, enlarge_stuck=True).read_all([jpeg(420, 1200)])[0]
    assert got.text.startswith("An article above") and "Norfolk 4 9 2" in got.text
    assert got.flags == ["truncated:0", "enlarged:1"]


def test_crops_already_enlarged_are_left_alone():
    r = Stuck(concurrency=2, scale=2, enlarge_stuck=True)
    assert r.read_all([jpeg(200, 110)])[0].flags == ["repetition:0"] and all(w < 800 for w, _ in r.sizes)


def test_the_profile_hands_it_to_the_reader():
    from newspaper_ocr.profiles import PROFILES
    p = PROFILES["newsprint-2026"]
    assert not ServerReader.of(p).enlarge_stuck and "enlarge_stuck" not in p.settings()
    on = p.with_(enlarge_stuck=True)
    assert ServerReader.of(on).enlarge_stuck and on.settings()["changed"]["enlarge_stuck"] is True


class Halves(Stuck):
    """A table read at twice the size in two bands, as *parts*."""
    def _request(self, data, max_tokens):
        text, finish = super()._request(data, max_tokens)
        n = sum(w >= 800 for w, _ in self.sizes)
        return (self.parts[n - 1] if text == TABLE else text), finish


def halves(*parts):
    r = Halves(concurrency=1, enlarge_stuck=True)
    r.parts = parts
    return r.read_all([jpeg(420, 900)])[0]


HEAD = "Teams R. H. E.\nRichmond 3 7 1\nNorfolk 4 9 2\nWheat 12"


def test_rows_do_not_run_on_between_its_bands():
    assert "Wheat 12\noats 8" in halves(HEAD, "oats 8\nrye 9\nbarley 10").text
    assert "No award-\noak 8" in halves(HEAD + "\nNo award-", "oak 8\nash 9").text


LOOP = HEAD + "\nBoys wanted" * 7, "\n".join(["Boys wanted"] * 7)            # a loop only once joined


@pytest.mark.parametrize("parts", [(HEAD, ""), (HEAD, "word " * 4000), LOOP])
def test_a_bad_half_leaves_the_first_read(parts):
    assert halves(*parts).text.startswith(CUT) and "Norfolk" not in halves(*parts).text


def test_a_band_whose_strips_failed_is_left_as_failed():
    """So that ``run`` counts it: it stops where too many reads fail."""
    class Down(Stuck):
        def _request(self, data, max_tokens):
            text, finish = super()._request(data, max_tokens)
            return ("", "error: down") if len(self.sizes) in (2, 3) else (text, finish)       # the strips
    r = Down(concurrency=1, enlarge_stuck=True)
    assert r.read_all([jpeg(420, 400)], max_error_share=1.0)[0].failed and all(w < 800 for w, _ in r.sizes)
