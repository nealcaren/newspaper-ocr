"""Word geometry: region reads laid on detected words (newspaper_ocr.word_geometry)."""
import pytest
from PIL import Image

from newspaper_ocr import word_geometry as wg
from newspaper_ocr.models import BBox, PageLayout, Region
from newspaper_ocr.word_geometry import DetWord, align, lines_of, place_region, region_words

needs_wordfreq = pytest.mark.skipif(wg._zipf("the") is None, reason="needs wordfreq")


def _seq(*rows):
    """Detected words: rows of (x0, x1, text), 20 px tall, 30 px apart, line set."""
    out = []
    for li, row in enumerate(rows):
        for x0, x1, t in row:
            out.append(DetWord(x0, li * 30, x1, li * 30 + 20, 0.9, t, li))
    return out


def test_lines_of_groups_by_row_left_to_right():
    words = [DetWord(100, 0, 150, 20, 1, "b"), DetWord(0, 2, 50, 21, 1, "a"), DetWord(0, 40, 50, 60, 1, "c")]
    assert [[w.text for w in ln] for ln in lines_of(words)] == [["a", "b"], ["c"]]


def test_dedup_drops_the_same_word_from_two_tiles():
    words = [DetWord(0, 0, 100, 20, 1, "word"), DetWord(2, 1, 98, 19, 1, "word"), DetWord(200, 0, 260, 20, 1, "x")]
    assert len(wg.dedup(words)) == 2


def test_align_uses_the_detector_reads():
    # boxes of the same width; the rough reads say which is which
    seq = [DetWord(0, 0, 60, 20, 1, "tlie"), DetWord(70, 0, 130, 20, 1, "ofthe"), DetWord(140, 0, 200, 20, 1, "Cfiristmas")]
    out = align(["the", "of", "the", "Christmas"], seq)
    assert out[0] == [0, 0, 60, 20] and out[3] == [140, 0, 200, 20]
    assert 70 <= out[1][0] < out[2][0] < 130          # two words share the 'ofthe' box, in order


def test_place_region_anchors_gaps_and_leftovers():
    seq = _seq([(10, 50, "The"), (60, 120, "quick"), (130, 400, "xx")], [(10, 60, "over"), (300, 360, "dog")])
    toks = "The quick brown fox jumps over the lazy dog".split()
    P = place_region(toks, seq, (0, 0, 400, 60), 8.0)
    src = {t: p["src"] for t, p in zip(toks, P)}
    assert src["The"] == src["quick"] == src["over"] == src["dog"] == "anchor"
    assert src["brown"] == "gap"
    lazy = P[toks.index("lazy")]
    assert lazy["src"] == "interp" and lazy["line"] == 1 and 60 <= lazy["box"][0] < lazy["box"][2] <= 300


def test_region_with_no_detected_words_is_laid_in_rows_inside_it():
    toks = "one two three four five six".split()
    P = place_region(toks, [], (0, 0, 100, 60), 8.0)
    assert all(p["src"] == "block" for p in P)
    assert all(0 <= p["box"][0] < p["box"][2] <= 100 and 0 <= p["box"][1] < p["box"][3] <= 60 for p in P)
    assert len({p["line"] for p in P}) == 2


def test_a_word_split_over_two_lines_is_hyphenated_only_where_the_hyphen_was_seen():
    toks = ["see", "Carolina", "now"]
    hyph = _seq([(0, 40, "see"), (50, 100, "Caro-")], [(0, 40, "lina"), (50, 90, "now")])
    lines = region_words(" ".join(toks), (0, 0, 120, 60), hyph, 8.0)
    words = [w for ln in lines for w in ln.words]
    assert [(w.text, w.hyphen, w.full) for w in words if w.hyphen] == [("Caro", 1, "Carolina"), ("lina", 2, "Carolina")]
    # no hyphen seen: one word, one box
    flat = _seq([(0, 40, "see"), (50, 100, "Caro")], [(0, 40, "lina"), (50, 90, "now")])
    words = [w for ln in region_words(" ".join(toks), (0, 0, 120, 60), flat, 8.0) for w in ln.words]
    assert not any(w.hyphen for w in words)


def test_two_boxes_on_one_line_make_one_word_box():
    seq = _seq([(0, 40, "see"), (50, 75, "Caro"), (78, 100, "lina"), (110, 150, "now")])
    P = place_region(["see", "Carolina", "now"], seq, (0, 0, 160, 20), 8.0)
    assert P[1]["part2"] is None and P[1]["box"][0] == 50 and P[1]["box"][2] == 100


@needs_wordfreq
def test_is_split():
    assert wg.is_split("suc", "cessful") and wg.is_split("dur", "ing") and wg.is_split("prac", "tice.")
    assert not wg.is_split("is", "offered") and not wg.is_split("the", "interest")


@needs_wordfreq
def test_a_word_read_as_two_at_a_line_end_becomes_a_hyphenated_pair():
    seq = _seq([(0, 40, "very"), (50, 90, "suc-")], [(0, 70, "cessful"), (80, 120, "year")])
    lines = region_words("very suc cessful year", (0, 0, 130, 60), seq, 8.0)
    pairs = [(w.text, w.hyphen, w.full) for ln in lines for w in ln.words if w.hyphen]
    assert pairs == [("suc", 1, "successful"), ("cessful", 2, "successful")]


def _layout(regions, size=(400, 200)):
    return PageLayout(image=Image.new("RGB", size, "white"), regions=regions, width=size[0], height=size[1])


def test_add_word_geometry_gives_regions_lines_of_words():
    r = Region(bbox=BBox(0, 0, 400, 60), image=None, label="plain_text", text="The quick brown fox")
    empty = Region(bbox=BBox(0, 100, 400, 160), image=None, label="plain_text", text="")
    det = _seq([(10, 50, "The"), (60, 120, "quick"), (130, 200, "brown"), (210, 250, "fox")])
    layout = wg.add_word_geometry(_layout([r, empty]), det)
    assert [w.text for w in r.lines[0].words] == ["The", "quick", "brown", "fox"]
    assert all(w.source == "anchor" and w.confidence == 1.0 for w in r.lines[0].words)
    assert r.text == "The quick brown fox" and empty.lines == []


class _Reader:
    """A recognizer that reads a crop by where it is: the text of the detected words inside."""
    def __init__(self, words):
        self.words = words

    def recognize(self, region):
        b = region.bbox
        region.text = " ".join(w.text for w in sorted(self.words, key=lambda w: (w.line, w.x0))
                               if b.x0 <= (w.x0 + w.x1) / 2 <= b.x1 and b.y0 <= (w.y0 + w.y1) / 2 <= b.y1)
        return region


def test_census_splits_two_columns_read_as_one():
    left = [DetWord(10 + 40 * (i % 5), 30 * (i // 5), 45 + 40 * (i % 5), 30 * (i // 5) + 20, 1, f"left{i}", i // 5) for i in range(30)]
    right = [DetWord(300 + 40 * (i % 5), 30 * (i // 5), 335 + 40 * (i % 5), 30 * (i // 5) + 20, 1, f"right{i}", i // 5) for i in range(30)]
    det = left + right
    r = Region(bbox=BBox(0, 0, 520, 200), image=None, label="plain_text", text=" ".join(w.text for w in left))
    layout, stats = wg.census_repair(_layout([r], (600, 300)), det, _Reader(det), Image.new("RGB", (600, 300), "white"))
    assert stats.get("split regions") == 1
    assert len(layout.regions) == 2 and all(x.source == "census" for x in layout.regions)
    assert "right29" in layout.regions[1].text


def test_census_leaves_a_picture_region_alone():
    det = [DetWord(10 + 40 * (i % 5), 30 * (i // 5), 45 + 40 * (i % 5), 30 * (i // 5) + 20, 1, f"w{i}", i // 5) for i in range(60)]
    r = Region(bbox=BBox(0, 0, 400, 400), image=None, label="figure", text="a few words here")
    layout, stats = wg.census_repair(_layout([r], (600, 600)), det, _Reader(det), Image.new("RGB", (600, 600), "white"))
    assert "split regions" not in stats


@needs_wordfreq
def test_census_reads_words_outside_every_region():
    body = [DetWord(10, 10, 60, 30, 1, "inside", 0)]
    ad = [DetWord(10, 150, 80, 175, 1, "Boots", 0), DetWord(90, 150, 130, 175, 1, "and", 0), DetWord(140, 150, 220, 175, 1, "Shoes", 0)]
    r = Region(bbox=BBox(0, 0, 400, 40), image=None, label="plain_text", text="inside")
    layout, stats = wg.census_repair(_layout([r]), body + ad, _Reader(body + ad), Image.new("RGB", (400, 200), "white"))
    assert stats.get("blocks added") == 1
    assert layout.regions[-1].text == "Boots and Shoes" and layout.regions[-1].source == "census"


def test_pipeline_word_geometry_option(monkeypatch):
    from newspaper_ocr.pipeline import Pipeline
    det = _seq([(10, 50, "The"), (60, 120, "quick")])
    pipe = Pipeline(detector="as_yolo", recognizer="tesseract", word_geometry=lambda image: det, text_census=False)
    r = Region(bbox=BBox(0, 0, 400, 60), image=None, label="plain_text", text="The quick")
    layout = pipe._word_geometry(_layout([r]))
    assert [w.text for w in layout.regions[0].lines[0].words] == ["The", "quick"]
    with pytest.raises(ValueError):
        Pipeline(detector="as_yolo", recognizer="tesseract", word_geometry="tesseract")


def test_big_picture_is_laid_out_again(monkeypatch):
    from newspaper_ocr.pipeline import Pipeline
    pipe = Pipeline(detector="as_yolo", recognizer="tesseract")
    big = Region(bbox=BBox(100, 100, 300, 200), image=None, label="figure", text=" ".join(["word"] * 25))
    small = Region(bbox=BBox(0, 0, 50, 20), image=None, label="figure", text=" ".join(["word"] * 25))
    inner = Region(bbox=BBox(10, 10, 60, 30), image=None, label="plain_text", text="Imperial Theater")
    monkeypatch.setattr(pipe, "analyze", lambda image: PageLayout(image=image, regions=[inner]))
    layout = pipe._expand_big_pictures(_layout([small, big], (400, 400)))
    assert layout.regions[0] is small
    assert layout.regions[1].text == "Imperial Theater" and layout.regions[1].bbox == BBox(110, 110, 160, 130)
    assert layout.regions[1].source == "census"
