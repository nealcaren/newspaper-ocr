"""Duplicate text through overlapping kept boxes (newspaper_ocr.duplicates)."""
import dataclasses

from newspaper_ocr.models import BBox, Region
from newspaper_ocr import duplicates as D
from newspaper_ocr.word_geometry import DetWord, has_wordfreq

LINE1 = "The council met last night and voted bonds".split()
LINE2 = "for the new bridge over the river at last".split()


def _line(words, y, x0=20, wpx=60, gap=10, score=0.9):
    out, x = [], x0
    for t in words:
        out.append(DetWord(x, y, x + wpx, y + 20, score, t))
        x += wpx + gap
    return out


def _r(label, x0, y0, x1, y1):
    return Region(bbox=BBox(x0, y0, x1, y1), image=None, label=label)


def test_overlap_read_twice_is_removed_from_the_larger_box():
    census = _line(LINE1, 100) + _line(LINE2, 130)
    big = _r("article", 10, 90, 700, 160)              # reads both lines
    small = _r("article", 10, 125, 700, 160)           # overlaps it, reads line 2: owns those words
    texts = {(0, 0): " ".join(LINE1) + "\n" + " ".join(LINE2), (1, 0): " ".join(LINE2)}
    out, found = D.remove_duplicates([[big], [small]], texts, census)
    assert [(r["key"], r["owner_key"], r["start"], r["end"]) for r in found["runs"]] == [((0, 0), (1, 0), 8, 17)]
    assert out[(0, 0)] == " ".join(LINE1) + "\n" and out[(1, 0)] == " ".join(LINE2)   # as drop_spans leaves a cut at the end


def test_different_reads_are_kept():
    census = _line(LINE1, 100) + _line(LINE2, 130)
    big, small = _r("article", 10, 90, 700, 160), _r("article", 10, 125, 700, 160)
    other = "for tho new bridgc ovcr the rivcr at last"             # the owner misread: nothing removed
    texts = {(0, 0): " ".join(LINE1) + "\n" + " ".join(LINE2), (1, 0): other}
    out, found = D.remove_duplicates([[big], [small]], texts, census)
    assert not found["runs"] and found["rejected"] and out == texts


def test_own_headline_words_are_left_out_of_the_box():
    head = _r("headline", 10, 95, 700, 125)
    body = _r("article", 10, 90, 700, 160)              # the headline sits in its top (masked in its crop)
    census = _line(LINE1, 100) + _line(LINE2, 130)
    # the body's read has the headline's words too (as a crop without the mask would): they aren't the box's
    # census words, so nothing of the body is taken for a duplicate of the headline
    texts = {(0, 0): " ".join(LINE1), (0, 1): " ".join(LINE1 + LINE2)}
    out, found = D.remove_duplicates([[head, body]], texts, census)
    assert not found["runs"] and out == texts
    out, found = D.remove_duplicates([[head], [body]], texts | {(1, 0): texts[(0, 1)]}, census)
    assert found["runs"]                                         # another article's headline: its words are shared


def test_drop_spans_keeps_breaks():
    assert D.drop_spans("a b c\nd e f g", [(1, 3)]) == ("a\nd e f g", 2)
    assert D.drop_spans("a b c d", [(1, 3)]) == ("a d", 2)
    assert D.drop_spans("a b", [(5, 9), (1, 1)]) == ("a b", 0)


def test_censuses():
    words = _line(LINE1, 100) + _line(LINE1, 101, x0=22, score=0.5)      # the same print, detected twice
    kept = D.detected_census(words)
    assert len(kept) == len(LINE1) and all(k.score == 0.9 for k in kept)
    alto = b"""<alto xmlns="http://www.loc.gov/standards/alto/ns-v2#"><Layout><Page WIDTH="2400" HEIGHT="1200">
<PrintSpace><TextBlock><TextLine><String CONTENT="Hello" HPOS="120" VPOS="240" WIDTH="600" HEIGHT="120"/>
<String CONTENT="bad" HPOS="x"/></TextLine></TextBlock></PrintSpace></Page></Layout></alto>"""
    c = D.alto_census(alto, 600, 300)
    assert [(w.text, w.x0, w.y0, w.x1, w.y1) for w in c] == [("Hello", 30, 60, 180, 90)]
    assert D.strict_key("“Bridge,”") == "bridge" and D.strict_key("$1.40,") == "$1.40,"


def test_one_misread_word_in_a_long_run():
    """E15 1881-03-28: 61 words read twice, "Sumerset" in the column and "Somerset" in the box inside it."""
    fish = ("Ten thousand brook-trout fry have been sent to stock the waters of Somerset county, and the 200 fish "
            "now on hand will be distributed by the end").split()
    lines = [fish[i:i + 8] for i in range(0, len(fish), 8)]
    census = _line(LINE1, 70) + [w for k, ln in enumerate(lines) for w in _line(ln, 100 + 30 * k)]
    big, small = _r("article", 10, 60, 700, 225), _r("article", 10, 95, 700, 225)

    def runs(own, words=fish, census=census):
        texts = {(0, 0): " ".join(LINE1 + own), (1, 0): " ".join(words)}
        out, found = D.remove_duplicates([[big], [small]], texts, census)
        assert out[(1, 0)] == texts[(1, 0)]                                  # the owner keeps its reading
        return [(r["start"], r["end"]) for r in found["runs"]]

    def misread(**kw):
        return [kw.get(w, w) for w in fish]

    whole = [(8, 8 + len(fish))]
    assert runs(fish) == whole
    assert runs(misread(Somerset="Sumerset")) == whole
    assert runs(misread(Somerset="Sumerset", waters="watcrs")) == []         # two words
    assert runs([w.replace("200", "260") for w in fish]) == []               # a number
    assert runs(misread(Somerset="Hudson")) == []                            # another word
    assert not D._same_words(["tho"] + LINE2[1:], LINE2, [""] * len(LINE2))  # a short run
    loc = [dataclasses.replace(w, text="Sumereet" if w.text == "Somerset" else w.text) for w in census]
    assert runs(misread(Somerset="Sumerset"), census=loc) == whole           # LoC's word is neither: the owner's stays
    assert runs(fish, misread(Somerset="Sumerset")) == []                    # LoC reads it as the run does: both stay
    blank = [dataclasses.replace(w, text="") if w.text == "Somerset" else w for w in census]
    if has_wordfreq():                                                       # only the run's is a word: both stay
        assert runs(fish, misread(Somerset="Sumerset"), census=blank) == []
    assert runs(misread(Somerset="Somersct"), misread(Somerset="Sumerset"), census=blank) == whole    # neither is
