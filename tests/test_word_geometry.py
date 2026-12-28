"""Word geometry: region reads laid on detected words (newspaper_ocr.word_geometry)."""
import pickle

import pytest
from PIL import Image

from newspaper_ocr import word_geometry as wg
from newspaper_ocr.models import BBox, PageLayout, Region
from newspaper_ocr.word_geometry import DetWord, align, lines_of, place_region, region_words

needs_wordfreq = pytest.mark.skipif(not wg.has_wordfreq(), reason="needs wordfreq")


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


@needs_wordfreq
def test_a_word_split_over_two_lines_is_hyphenated_where_the_hyphen_was_seen_or_the_reads_spell_it():
    toks = ["see", "Carolina", "now"]
    hyph = _seq([(0, 40, "see"), (50, 100, "Caro-")], [(0, 40, "lina"), (50, 90, "now")])
    lines = region_words(" ".join(toks), (0, 0, 120, 60), hyph, 8.0)
    words = [w for ln in lines for w in ln.words]
    assert [(w.text, w.hyphen, w.full) for w in words if w.hyphen] == [("Caro", 1, "Carolina"), ("lina", 2, "Carolina")]
    # no hyphen seen but the two reads spell the word (the detector often misses a line-end hyphen): a pair
    flat = _seq([(0, 40, "see"), (50, 100, "Caro")], [(0, 40, "lina"), (50, 90, "now")])
    words = [w for ln in region_words(" ".join(toks), (0, 0, 120, 60), flat, 8.0) for w in ln.words]
    assert [(w.text, w.hyphen) for w in words if w.hyphen] == [("Caro", 1), ("lina", 2)]
    # no hyphen and reads that don't spell it: one word, one box
    noise = _seq([(0, 40, "see"), (50, 100, "Caro")], [(0, 40, "xq"), (50, 90, "now")])
    words = [w for ln in region_words(" ".join(toks), (0, 0, 120, 60), noise, 8.0) for w in ln.words]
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
    # the same two-column words that split a text region (test above) don't split a figure
    left = [DetWord(10 + 40 * (i % 5), 30 * (i // 5), 45 + 40 * (i % 5), 30 * (i // 5) + 20, 1, f"left{i}", i // 5) for i in range(30)]
    right = [DetWord(300 + 40 * (i % 5), 30 * (i // 5), 335 + 40 * (i % 5), 30 * (i // 5) + 20, 1, f"right{i}", i // 5) for i in range(30)]
    det = left + right
    r = Region(bbox=BBox(0, 0, 520, 200), image=None, label="figure", text=" ".join(w.text for w in left))
    layout, stats = wg.census_repair(_layout([r], (600, 300)), det, _Reader(det), Image.new("RGB", (600, 300), "white"))
    assert "split regions" not in stats and layout.regions[0] is r


def test_default_pipeline_never_loads_word_geometry():
    import subprocess, sys
    code = ("import sys; from newspaper_ocr.pipeline import Pipeline; p = Pipeline(detector='as_yolo', recognizer='tesseract'); "
            "assert p.word_detector is None; assert 'newspaper_ocr.word_geometry' not in sys.modules; "
            "assert 'doctr' not in sys.modules; print('ok')")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == "ok", out.stderr


@needs_wordfreq
def test_census_reads_words_outside_every_region():
    body = [DetWord(10, 10, 60, 30, 1, "inside", 0)]
    ad = [DetWord(10, 150, 80, 175, 1, "Boots", 0), DetWord(90, 150, 130, 175, 1, "and", 0), DetWord(140, 150, 220, 175, 1, "Shoes", 0)]
    r = Region(bbox=BBox(0, 0, 400, 40), image=None, label="plain_text", text="inside")
    layout, stats = wg.census_repair(_layout([r]), body + ad, _Reader(body + ad), Image.new("RGB", (400, 200), "white"))
    assert stats.get("blocks added") == 1
    assert layout.regions[-1].text == "Boots and Shoes" and layout.regions[-1].source == "census"


@needs_wordfreq
def test_pipeline_word_geometry_option(monkeypatch):
    from newspaper_ocr.pipeline import Pipeline
    det = _seq([(10, 50, "The"), (60, 120, "quick")])
    pipe = Pipeline(detector="as_yolo", recognizer="tesseract", word_geometry=lambda image: det, text_census=False)
    r = Region(bbox=BBox(0, 0, 400, 60), image=None, label="plain_text", text="The quick")
    layout = pipe._word_geometry(_layout([r]))
    assert [w.text for w in layout.regions[0].lines[0].words] == ["The", "quick"]
    with pytest.raises(ValueError):
        Pipeline(detector="as_yolo", recognizer="tesseract", word_geometry="tesseract")


def _pipe():
    from newspaper_ocr.pipeline import Pipeline
    return Pipeline(detector="as_yolo", recognizer="tesseract")


def test_big_picture_is_laid_out_again(monkeypatch):
    pipe = _pipe()
    words = "Imperial Theater tonight Gary Cooper Pride Yankees " * 4
    big = Region(bbox=BBox(100, 100, 300, 200), image=None, label="figure", text=words)
    small = Region(bbox=BBox(0, 0, 50, 20), image=None, label="figure", text=" ".join(["word"] * 25))
    inner = [Region(bbox=BBox(10, 10, 60, 30), image=None, label="plain_text", text=words + " matinee daily"),
             Region(bbox=BBox(10, 40, 60, 60), image=None, label="plain_text", text="Admission ten cents")]
    monkeypatch.setattr(pipe, "analyze", lambda image: PageLayout(image=image, regions=inner))
    det = [DetWord(120, 120 + i, 130, 125 + i, 1, w, 0) for i, w in enumerate(["matinee", "daily", "Admission", "ten", "cents"])]
    layout = pipe._expand_big_pictures(_layout([small, big], (400, 400)), det)
    assert layout.regions[0] is small
    assert layout.regions[1].bbox == BBox(110, 110, 160, 130) and layout.regions[1].source == "census"
    assert len(layout.regions) == 3


def test_big_picture_is_kept_when_the_relayout_loses_its_text(monkeypatch):
    """Review #1: a nested read that finds nothing must not delete the figure's text."""
    pipe = _pipe()
    big = Region(bbox=BBox(0, 0, 300, 300), image=None, label="figure", text=" ".join(["Easter"] * 20))
    monkeypatch.setattr(pipe, "analyze", lambda image: PageLayout(image=image, regions=[]))
    layout = pipe._expand_big_pictures(_layout([big], (400, 400)))
    assert layout.regions == [big]
    other = Region(bbox=BBox(0, 0, 50, 50), image=None, label="plain_text", text="unrelated words here " * 10)
    monkeypatch.setattr(pipe, "analyze", lambda image: PageLayout(image=image, regions=[other]))
    assert pipe._expand_big_pictures(_layout([big], (400, 400))).regions == [big]


def test_nested_flag_is_per_thread(monkeypatch):
    """Review #11: a nested analysis on one thread doesn't switch word geometry off on another."""
    import threading
    pipe = _pipe()
    seen = []
    pipe._local.nested = True
    t = threading.Thread(target=lambda: seen.append(getattr(pipe._local, "nested", False)))
    t.start(); t.join()
    assert seen == [False]


class _Fixed:
    """A recognizer whose reads are given by crop x-position: {x0: text}."""
    def __init__(self, by_x0, status="ok"):
        self.by_x0, self.status = by_x0, status

    def recognize(self, region):
        region.text = self.by_x0.get(0 if region.bbox.x0 < 150 else 520, "")   # left or right column
        region.status = self.status
        return region


def _two_columns():
    left = [DetWord(10 + 40 * (i % 5), 30 * (i // 5), 45 + 40 * (i % 5), 30 * (i // 5) + 20, 1, f"l{i}", i // 5) for i in range(30)]
    right = [DetWord(300 + 40 * (i % 5), 30 * (i // 5), 335 + 40 * (i % 5), 30 * (i // 5) + 20, 1, f"r{i}", i // 5) for i in range(30)]
    return left + right


def test_census_split_rejects_a_destructive_reread():
    """Review #2: more words, but none of the original text and one column empty."""
    det = _two_columns()
    r = Region(bbox=BBox(0, 0, 520, 200), image=None, label="plain_text", text=" ".join(["old"] * 20))
    reader = _Fixed({0: " ".join(["news"] * 23), 520: ""})
    layout, stats = wg.census_repair(_layout([r], (600, 300)), det, reader, Image.new("RGB", (600, 300), "white"))
    assert layout.regions == [r] and "split regions" not in stats


def test_census_split_crops_span_the_region():
    det = _two_columns()
    parts = wg._split_columns((0, 0, 520, 400), det)
    assert parts and all(p[1] == 0 and p[3] == 400 for p in parts)


@needs_wordfreq
def test_census_block_must_agree_with_the_detector():
    """Review #8: one detected word can't authorize an unrelated reread ('sale' read as 'market')."""
    body = [DetWord(10, 10, 60, 30, 1, "market", 0)]
    loose = [DetWord(10, 150, 80, 175, 1, "sale", 0)]
    r = Region(bbox=BBox(0, 0, 400, 40), image=None, label="plain_text", text="market")
    reader = _Fixed({}, "ok")
    reader.recognize = lambda region: (setattr(region, "text", "market"), region)[1]
    layout, stats = wg.census_repair(_layout([r]), body + loose, reader, Image.new("RGB", (400, 200), "white"))
    assert [x.text for x in layout.regions] == ["market"] and not stats


def test_census_regions_get_the_pipeline_cleanup():
    """Review #8: census reads go through refusal and script filters and page dedup."""
    from newspaper_ocr.pipeline import Pipeline
    pipe = Pipeline(detector="as_yolo", recognizer="tesseract", region_dedup=True)
    keep = Region(bbox=BBox(0, 0, 400, 40), image=None, label="plain_text", text="The market was steady")
    refusal = Region(bbox=BBox(0, 50, 400, 90), image=None, label="text", text="The image provided is too blurry to accurately recognize any text.")
    dup = Region(bbox=BBox(0, 0, 400, 38), image=None, label="text", text="The market was steady")
    layout = pipe._clean_new_regions(_layout([keep, refusal, dup]), [refusal, dup])
    assert [x.text for x in layout.regions] == ["The market was steady"]


def test_word_order_survives_touching_anchors():
    """Review #3: 'north and south' with north [0,50] and south [50,100]."""
    det = [DetWord(0, 0, 50, 20, 1, "north", 0), DetWord(50, 0, 100, 20, 1, "south", 0)]
    lines = region_words("north and south", (0, 0, 100, 20), det, 8.0)
    assert " ".join(w.text for ln in lines for w in ln.words) == "north and south"


@needs_wordfreq
def test_no_hyphen_join_without_a_line_end():
    """Review #10: 'state- and county-wide' stays three words."""
    det = [DetWord(0, 0, 50, 20, 1, "state-", 0), DetWord(60, 0, 90, 20, 1, "and", 0), DetWord(100, 0, 200, 20, 1, "county-wide", 0)]
    words = [w for ln in region_words("state- and county-wide", (0, 0, 200, 20), det, 8.0) for w in ln.words]
    assert [w.text for w in words] == ["state-", "and", "county-wide"] and not any(w.hyphen for w in words)
    # across a line end, into 'and': still no join
    det2 = [DetWord(0, 0, 50, 20, 1, "state-", 0), DetWord(0, 30, 30, 50, 1, "and", 1), DetWord(40, 30, 140, 50, 1, "county-wide", 1)]
    words = [w for ln in region_words("state- and county-wide", (0, 0, 200, 50), det2, 8.0) for w in ln.words]
    assert not any(w.hyphen for w in words)


@needs_wordfreq
def test_kept_hyphen_joins_across_a_line_end():
    det = [DetWord(0, 0, 40, 20, 1, "see", 0), DetWord(50, 0, 100, 20, 1, "Caro-", 0), DetWord(0, 30, 40, 50, 1, "lina", 1)]
    words = [w for ln in region_words("see Caro- lina", (0, 0, 120, 50), det, 8.0) for w in ln.words]
    assert [(w.text, w.hyphen, w.full) for w in words if w.hyphen] == [("Caro", 1, "Carolina"), ("lina", 2, "Carolina")]


def test_census_and_word_geometry_renumber_region_ids():
    """Review #15: page-unique ids after census."""
    pipe = _pipe()
    pipe.word_detector = lambda image: []
    pipe.text_census = False
    a = Region(bbox=BBox(0, 0, 100, 20), image=None, label="text", text="one", id="r0")
    b = Region(bbox=BBox(0, 30, 100, 50), image=None, label="text", text="two", id="r0")
    layout = pipe._word_geometry(_layout([a, b]))
    assert [x.id for x in layout.regions] == ["r0", "r1"]


def test_a_short_gap_box_takes_the_free_fragments_beside_it():
    # 'authorized' (10 chars at 8 px) printed as four detected fragments; alignment takes at most two
    seq = _seq([(0, 30, "was"), (40, 56, "au"), (58, 74, "th"), (76, 92, "ori"), (94, 120, "zed"), (130, 160, "the")])
    P = place_region("was authorized the".split(), seq, (0, 0, 170, 20), 8.0)
    assert P[1]["src"] == "gap" and P[1]["box"][0] == 40 and P[1]["box"][2] == 120
    assert P[2]["src"] == "anchor" and P[2]["box"][0] == 130


def _gap(seq, *idx, src="gap", box=None):
    """A placement on detected boxes *idx* of *seq* (their union), as place_region makes it."""
    bs = [seq[i] for i in idx]
    box = box or [min(b.x0 for b in bs), min(b.y0 for b in bs), max(b.x1 for b in bs), max(b.y1 for b in bs)]
    return dict(box=list(box), line=bs[0].line if bs else 0, src=src, part2=None, read="", read2="",
                det=list(idx))


def test_absorbing_stops_at_a_claimed_box_a_wide_gap_the_width_cap_and_an_unboxed_neighbour():
    toks = ["go", "Washington", "now"]                       # 10 chars at 8 px: wants 80
    seq = _seq([(0, 30, "go"), (40, 60, "Wa"), (62, 80, "sh"), (120, 150, "now")])
    P = [_gap(seq, 0, src="anchor"), _gap(seq, 1), _gap(seq, 3, src="anchor")]
    wg._absorb_fragments(toks, P, seq, 8.0)
    assert P[1]["box"][2] == 80 and P[1]["det"] == [1, 2]
    # the fragment is another word's: not taken
    P = [_gap(seq, 0, src="anchor"), _gap(seq, 1), _gap(seq, 2)]
    wg._absorb_fragments(["go", "Washington", "sh"], P, seq, 8.0)
    assert P[1]["box"][2] == 60
    # more than a character away: another word's
    far = _seq([(0, 30, "go"), (40, 60, "Wa"), (75, 95, "zz"), (120, 150, "now")])
    P = [_gap(far, 0, src="anchor"), _gap(far, 1), _gap(far, 3, src="anchor")]
    wg._absorb_fragments(toks, P, far, 8.0)
    assert P[1]["box"][2] == 60
    # never wider than 115% of the word
    wide = _seq([(0, 30, "go"), (40, 60, "Wa"), (61, 200, "shingtonxxxxxxxxxx"), (210, 240, "now")])
    P = [_gap(wide, 0, src="anchor"), _gap(wide, 1), _gap(wide, 3, src="anchor")]
    wg._absorb_fragments(toks, P, wide, 8.0)
    assert P[1]["box"][2] == 60
    # the next word has no box of its own (laid between neighbours): its space is left to it
    P = [_gap(seq, 0, src="anchor"), _gap(seq, 1), _gap(seq, src="interp", box=[62, 0, 80, 20])]
    wg._absorb_fragments(toks, P, seq, 8.0)
    assert P[1]["box"][2] == 60


def test_fragments_merged_into_another_words_box_are_not_taken():
    toks = ["Wash", "ington"]
    seq = _seq([(40, 60, "zz"), (62, 90, "yy"), (92, 100, "in")])
    P = [_gap(seq, 0, 1), _gap(seq, 2)]
    wg._absorb_fragments(toks, P, seq, 8.0)
    assert P[1]["box"][0] == 92


def test_a_box_shared_by_two_words_is_not_taken_by_a_third():
    # 'in' and 'it' divide the 'init' box; its centre falls between their shares
    seq = _seq([(0, 20, "Wash"), (22, 42, "ington"), (44, 64, "init")])
    P = place_region("Washington in it".split(), seq, (0, 0, 70, 20), 8.0)
    assert P[0]["box"][2] <= 42
    assert P[1]["box"][0] >= 44 and P[2]["box"][2] <= 64


def test_a_widened_box_never_covers_another_words_box():
    # an unread fragment reaches under the next word's box
    seq = [DetWord(0, 0, 14, 20, 0.9, "Wa", 0), DetWord(16, 0, 30, 20, 0.9, "sh", 0),
           DetWord(32, 0, 64, 20, 0.9, "", 0), DetWord(50, 0, 74, 20, 0.9, "now", 0)]
    P = [_gap(seq, 0, 1), _gap(seq, 3, src="anchor")]
    wg._absorb_fragments(["Washington", "now"], P, seq, 8.0)
    assert P[0]["box"][2] <= 50 and P[0]["box"][1:4:2] == [0, 20]


def test_a_contested_fragment_goes_to_the_nearer_word():
    # the free 'Ca' is 6 px from Washington's box and 1 px from Carolina's: Carolina takes it
    seq = _seq([(0, 20, "Wa"), (22, 34, "x"), (40, 47, "Ca"), (48, 80, "rolina")])
    P = [_gap(seq, 0, 1), _gap(seq, 3)]
    wg._absorb_fragments(["Washington", "Carolina"], P, seq, 8.0)
    assert P[1]["box"][0] == 40 and P[0]["box"][2] == 34


def test_a_fragment_reaching_back_past_the_edge_is_not_taken():
    # a speck spanning under the whole word and into the next: never grows the box both ways (Codex B1/B2)
    seq = [DetWord(0, 7, 42, 13, 0.9, "", 0), DetWord(10, 0, 20, 20, 0.9, "Was", 0),
           DetWord(22, 0, 30, 20, 0.9, "hington", 0), DetWord(32, 0, 55, 20, 0.9, "now", 0)]
    words = [w for ln in region_words("Washington now", (0, 0, 100, 30), wg.dedup(seq), 8.0) for w in ln.words]
    wash, now = words[0].bbox, words[-1].bbox
    assert wash.x1 <= now.x0


@needs_wordfreq
def test_an_explicit_text_hyphen_beats_an_inferred_split_of_the_next_token():
    seq = _seq([(0, 40, "Caro-")], [(0, 18, "li")], [(0, 18, "na")])
    lines = region_words("Caro- lina", (0, 0, 100, 90), seq, 8.0)
    pairs = [(w.text, w.hyphen, w.full) for ln in lines for w in ln.words if w.hyphen]
    assert ("li", 1, "lina") not in pairs and ("Caro", 1, "Carolina") in pairs


def test_split_word_cuts_after_the_reads_letters():
    assert wg._split_word('"certain', 30, 40, "cer")[:2] == ('"cer', "tain")
    assert wg._split_word("certain", 30, 40, "cer.")[:2] == ("cer", "tain")
    assert wg._split_word("certain,", 30, 40, "cert...")[:2] == ("cert", "ain,")
    assert wg._split_word("well-known", 30, 40, "well-") == ("well", "known", "well-known")
    assert wg._split_word("well-known", 30, 40, "we") == ("we", "ll-known", "well-known")
    assert wg._split_word("Caro-lina", 30, 40, "") == ("Caro", "lina", "Caro-lina")
    assert wg._split_word("U.S.-based", 30, 40, "U.S.-") == ("U.S.", "based", "U.S.-based")
    assert wg._split_word("O’Connor", 30, 40, "O-")[:2] == ("O", "’Connor")        # no hyphen after the apostrophe
    assert wg._split_word("don't", 30, 40, "don")[:2] == ("don", "'t")
    assert wg._split_word("caféine", 30, 40, "café-")[:2] == ("café", "ine")


def test_a_whole_word_on_one_line_is_not_paired_with_the_next_lines_first_box():
    assert wg._spells("certain", "cer", "tain")
    assert not wg._spells("ARCHITECTS,", "ARCHITECTS,", "A")
    assert not wg._spells("certain", "cer", "xyz")
    assert not wg._spells("certain", "certa", "a")          # the second read makes it worse
    assert not wg._spells("certain", "a", "certaln")         # the second read alone is the word


@needs_wordfreq
def test_a_hyphen_kept_in_the_text_wins_over_an_inferred_split():
    # 'Caro-' 'lina': the text breaks the line after 'Caro-'; no 'Ca' / 'ro-' pair inferred from the reads
    seq = _seq([(0, 40, "see"), (50, 70, "Ca")], [(0, 18, "ro"), (20, 55, "lina"), (65, 100, "now")])
    lines = region_words("see Caro- lina now", (0, 0, 120, 60), seq, 8.0)
    words = [w for ln in lines for w in ln.words]
    assert not any(w.hyphen and w.text in ("Ca", "ro-", "ro") for w in words)


def test_words_after_a_line_break_pair_follow_its_second_part():
    # 'certain' broken cer / tain; 'xyzzy' has no box: it goes after 'tain' on the second line
    seq = _seq([(0, 40, "see"), (50, 74, "cer")], [(0, 32, "tain"), (100, 130, "now")])
    pair = _gap(seq, 1, 2, box=list(seq[1].box))
    pair["part2"] = (seq[2].box, 1)
    P = [_gap(seq, 0, src="anchor"), pair, None, _gap(seq, 3, src="anchor")]
    wg._place_leftovers("see certain xyzzy now".split(), P, seq, (0, 0, 140, 60), 8.0)
    assert P[2]["line"] == 1 and 32 <= P[2]["box"][0] < P[2]["box"][2] <= 100


def test_the_whole_word_keeps_the_transcribed_hyphen():
    # period spellings stay as printed: 'to-day', 'co-operate' (and 'cer-tain' if that is the transcription)
    assert wg._split_word("to-day", 30, 40, "to-") == ("to", "day", "to-day")
    assert wg._split_word("co-operate", 30, 40, "co-") == ("co", "operate", "co-operate")


@needs_wordfreq
def test_a_widened_box_never_covers_a_word_two_lines_away():
    boxes = [(0, 0, 14, 30, "Was"), (16, 10, 30, 20, "hington"), (32, 10, 60, 20, ""),
             (80, 21, 105, 29, "and"), (32, 26, 60, 46, "now")]
    seq = wg.dedup([DetWord(x, y, X, Y, .9, t) for x, y, X, Y, t in boxes])
    words = {w.text: w.bbox for ln in region_words("Washington and now", (0, 0, 160, 100), seq, 8.0) for w in ln.words}
    a, b = words["Washington"], words["now"]
    assert min(a.x1, b.x1) <= max(a.x0, b.x0) or min(a.y1, b.y1) <= max(a.y0, b.y0)


@needs_wordfreq
def test_a_hyphen_on_the_same_line_does_not_block_the_next_words_split():
    seq = [DetWord(0, 0, 48, 20, .9, "state-"), DetWord(60, 0, 100, 20, .9, "spon"), DetWord(0, 30, 40, 50, .9, "sored")]
    words = [w for ln in region_words("state- sponsored", (0, 0, 160, 100), seq, 8.0) for w in ln.words]
    assert [(w.text, w.hyphen) for w in words if w.hyphen] == [("spon", 1), ("sored", 2)]


def test_split_word_keeps_digits():
    assert wg._split_word("COVID-19", 30, 40, "COVID-") == ("COVID", "19", "COVID-19")


# --- custom docTR models ------------------------------------------------------

def _fake_doctr(monkeypatch):
    """A stand-in for docTR's model zoo: records how each model was built and loaded."""
    import json
    import sys
    import types

    class Fake:
        def __init__(self, **kw):
            self.kw, self.loaded = kw, None
            self.cfg = dict(mean=[0.7] * 3, std=[0.3] * 3, input_shape=[3, 1024, 1024])    # the arch defaults

        def from_pretrained(self, path):
            self.loaded = path

    det = types.SimpleNamespace(db_resnet50=lambda **kw: Fake(**kw), fast_base=lambda **kw: Fake(**kw))
    reco = types.SimpleNamespace(crnn_vgg16_bn=lambda **kw: Fake(**kw), parseq=lambda **kw: Fake(**kw))
    built = {}

    pp = types.SimpleNamespace(bin_thresh=0.3, box_thresh=0.1, unclip_ratio=1.5, _opening_kernel=None)

    def ocr_predictor(d, r, **kw):
        built.update(det=d, reco=r, kw=kw, pp=pp)
        det_model = d if hasattr(d, "postprocessor") else types.SimpleNamespace(postprocessor=pp)   # a model passed in
        built["model"] = types.SimpleNamespace(
            det_predictor=types.SimpleNamespace(model=det_model, forward=lambda *a: a),
            reco_predictor=types.SimpleNamespace(forward=lambda *a: a))
        return built["model"]

    fast = types.ModuleType("doctr.models.detection.fast")
    fast.reparameterize = lambda m: setattr(m, "fused", True) or m
    monkeypatch.setitem(sys.modules, "doctr.models.detection", types.ModuleType("doctr.models.detection"))
    monkeypatch.setitem(sys.modules, "doctr.models.detection.fast", fast)
    models = types.ModuleType("doctr.models")
    models.detection, models.recognition, models.ocr_predictor = det, reco, ocr_predictor
    doctr = types.ModuleType("doctr")
    doctr.models = models
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: False, synchronize=lambda: None)
    torch.autocast = lambda *a, **k: __import__("contextlib").nullcontext()
    torch.bfloat16 = "bf16"
    monkeypatch.setitem(sys.modules, "doctr", doctr)
    monkeypatch.setitem(sys.modules, "doctr.models", models)
    monkeypatch.setitem(sys.modules, "torch", torch)

    def save(d, **cfg):
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text(json.dumps(cfg))
        (d / "pytorch_model.bin").write_bytes(b"")
        return d
    return built, save


def test_doctr_names_and_model_objects_pass_through():
    obj = object()
    assert wg.load_doctr_model("db_resnet50", "detection") == "db_resnet50"
    assert wg.load_doctr_model(obj, "recognition") is obj


def test_doctr_model_from_a_local_directory(monkeypatch, tmp_path):
    _, save = _fake_doctr(monkeypatch)
    d = save(tmp_path / "det", arch="db_resnet50", task="detection", mean=[0.5] * 3, std=[0.2] * 3)
    m = wg.load_doctr_model(str(d), "detection")
    assert m.kw == dict(pretrained=False, pretrained_backbone=False)
    assert m.loaded == str(d / "pytorch_model.bin")
    assert m.cfg == dict(mean=[0.5] * 3, std=[0.2] * 3, input_shape=[3, 1024, 1024])   # saved over defaults
    r = save(tmp_path / "reco", arch="crnn_vgg16_bn", task="recognition", vocab="abc½£", input_shape=[3, 32, 128])
    m = wg.load_doctr_model(r, "recognition")                  # a Path works too
    assert m.kw["vocab"] == "abc½£" and m.kw["input_shape"] == [3, 32, 128]


def test_doctr_model_for_the_wrong_task_or_incomplete_is_refused(monkeypatch, tmp_path):
    _, save = _fake_doctr(monkeypatch)
    d = save(tmp_path / "reco", arch="crnn_vgg16_bn", task="recognition", vocab="abc", input_shape=[3, 32, 128])
    with pytest.raises(ValueError, match="recognition model, not detection"):
        wg.load_doctr_model(str(d), "detection")
    (d / "pytorch_model.bin").unlink()
    with pytest.raises(ValueError, match="config.json and pytorch_model.bin"):
        wg.load_doctr_model(str(d), "recognition")
    for missing in ("./nowhere/det", "/no/such/dir", "models/newsprint-det", "C:\\models\\det", "C:/det", "~/no"):
        with pytest.raises(FileNotFoundError):                # a missing local model never goes to the Hub
            wg.load_doctr_model(missing, "detection")


def test_doctr_model_from_the_hub(monkeypatch, tmp_path):
    import huggingface_hub
    _, save = _fake_doctr(monkeypatch)
    snap = save(tmp_path / "snap", arch="parseq", task="recognition", vocab="xyz", input_shape=[3, 32, 128],
                max_length=64)
    asked = []

    def download(repo, revision=None, allow_patterns=None):
        asked.append((repo, revision, tuple(allow_patterns)))
        return str(snap)                                      # one snapshot: config and weights together
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    m = wg.load_doctr_model("hf:someone/newsprint-reco@abc123", "recognition")
    assert m.kw["vocab"] == "xyz" and m.kw["max_length"] == 64 and m.loaded == str(snap / "pytorch_model.bin")
    assert asked == [("someone/newsprint-reco", "abc123", ("config.json", "pytorch_model.bin"))]
    wg.load_doctr_model("hf:someone/newsprint-reco", "recognition")
    assert asked[-1][1] is None
    for bad in ("hf:someone/newsprint-reco@", "hf:", "hf:newsprint-reco", "hf:a/b/c", "hf:/repo"):
        with pytest.raises(ValueError, match="hf:user/repo"):
            wg.load_doctr_model(bad, "recognition")


def test_max_length_only_for_attention_recognizers(monkeypatch, tmp_path):
    _, save = _fake_doctr(monkeypatch)
    d = save(tmp_path / "crnn", arch="crnn_vgg16_bn", task="recognition", vocab="ab", input_shape=[3, 32, 128],
             max_length=64)
    assert "max_length" not in wg.load_doctr_model(str(d), "recognition").kw     # CRNN rejects the keyword


def test_an_existing_bare_directory_is_a_model_not_an_architecture(monkeypatch, tmp_path):
    _, save = _fake_doctr(monkeypatch)
    save(tmp_path / "newsprintdet", arch="db_resnet50", task="detection", mean=[0.5] * 3, std=[0.2] * 3)
    monkeypatch.chdir(tmp_path)
    assert wg.load_doctr_model("newsprintdet", "detection").loaded.endswith("pytorch_model.bin")


def test_doctr_words_builds_the_predictor_from_custom_models(monkeypatch, tmp_path):
    built, save = _fake_doctr(monkeypatch)
    d = save(tmp_path / "det", arch="db_resnet50", task="detection", mean=[0.5] * 3, std=[0.2] * 3)
    assert wg.DoctrWords(device="cpu", det_arch=str(d))._load().det_predictor
    assert built["det"].loaded == str(d / "pytorch_model.bin")
    assert built["reco"] == "crnn_vgg16_bn"                   # the default, by name


def test_cli_word_model_options():
    import click
    from newspaper_ocr.cli import _word_geometry
    assert _word_geometry("none", None, None) is None
    assert _word_geometry("doctr", None, None) == "doctr"
    w = _word_geometry("doctr", None, "hf:someone/newsprint-reco")
    assert isinstance(w, wg.DoctrWords) and w.det_arch == "db_resnet50" and w.reco_arch == "hf:someone/newsprint-reco"
    with pytest.raises(click.UsageError):
        _word_geometry("none", "some/det", None)


def test_doctr_det_params_set_the_postprocessor(monkeypatch):
    import numpy as np
    built, _ = _fake_doctr(monkeypatch)
    wg.DoctrWords(device="cpu", det_params=dict(bin_thresh=0.25, box_thresh=0.05, unclip_ratio=1.8, opening=1))._load()
    assert built["pp"].bin_thresh == 0.3                      # the model's own post-processor is left alone
    pp = built["model"].det_predictor.model.postprocessor._inner
    assert (pp.bin_thresh, pp.box_thresh, pp.unclip_ratio) == (0.25, 0.05, 1.8)
    assert pp._opening_kernel.shape == (1, 1) and pp._opening_kernel.dtype == np.uint8
    for bad in (dict(thresh=0.2), dict(opening=0), dict(opening=2.5), dict(opening=True), dict(opening=None),
                dict(bin_thresh=1.5), dict(box_thresh=True), dict(bin_thresh=float("nan")), dict(unclip_ratio=0)):
        with pytest.raises(ValueError):
            wg.DoctrWords(det_params=bad)


def test_a_fast_detector_from_a_directory_is_reparameterized(monkeypatch, tmp_path):
    _, save = _fake_doctr(monkeypatch)
    d = save(tmp_path / "fast", arch="fast_base", task="detection", mean=[0.5] * 3, std=[0.2] * 3)
    assert getattr(wg.load_doctr_model(str(d), "detection"), "fused", False)
    d = save(tmp_path / "db", arch="db_resnet50", task="detection", mean=[0.5] * 3, std=[0.2] * 3)
    assert not getattr(wg.load_doctr_model(str(d), "detection"), "fused", False)


# --- scope="regions" ------------------------------------------------------------

class _InkModel:
    """A stand-in docTR predictor: one word per black rectangle in each tile (found by projections)."""

    def __call__(self, tiles):
        import types
        import numpy as np
        pages = []
        for t in tiles:
            ink = t[..., 0] < 128
            words = []
            for x0, x1 in _runs(ink.any(0)):
                for y0, y1 in _runs(ink[:, x0:x1].any(1)):
                    T = t.shape[0]
                    words.append(types.SimpleNamespace(geometry=((x0 / T, y0 / T), (x1 / T, y1 / T)),
                                                       confidence=1.0, value="w"))
            line = types.SimpleNamespace(words=words)
            pages.append(types.SimpleNamespace(blocks=[types.SimpleNamespace(lines=[line])]))
        return types.SimpleNamespace(pages=pages)


def _runs(v):
    import numpy as np
    d = np.diff(np.concatenate([[0], v.astype(int), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def test_doctr_regions_scope_reads_each_region_on_its_own():
    from PIL import ImageDraw
    img = Image.new("RGB", (2000, 1400), "white")
    d = ImageDraw.Draw(img)
    inside = [(120, 150, 200, 170), (120, 1300, 220, 1320), (620, 150, 700, 170)]    # in A (low, past 1024), in B
    beside = (1003, 150, 1060, 170)                          # in B's padding, centred outside it
    lost = (1500, 600, 1580, 620)                            # outside every region
    for b in inside + [beside, lost]:
        d.rectangle(b, fill="black")
    regions = [(100, 100, 500, 1350), (600, 100, 1000, 400)]
    w = wg.DoctrWords(scope="regions")
    w._model = _InkModel()
    got = {tuple(round(v) for v in x.box) for x in w(img, regions=regions)}
    assert got == {(x0, y0, x1 + 1, y1 + 1) for x0, y0, x1, y1 in inside}
    got = {tuple(round(v) for v in x.box) for x in w(img, regions=regions, outside=True)}
    assert got == {(x0, y0, x1 + 1, y1 + 1) for x0, y0, x1, y1 in inside + [beside, lost]}   # + all outside
    page = wg.DoctrWords()                                   # the page scope reads everything, regions or not
    page._model = _InkModel()
    assert len(page(img, regions=regions)) == 5
    with pytest.raises(ValueError):
        wg.DoctrWords(scope="columns")
    with pytest.raises(ValueError):
        wg.DoctrWords(batch_size=0)


@needs_wordfreq
def test_pipeline_passes_regions_to_a_regions_detector():
    from newspaper_ocr.pipeline import Pipeline
    det = _seq([(10, 50, "The"), (60, 120, "quick")])
    calls = []

    class Regions:
        scope = "regions"

        def __call__(self, image, regions=None, outside=False):
            calls.append((regions, outside))
            return det

    for census in (False, True):
        pipe = Pipeline(detector="as_yolo", recognizer="tesseract", word_geometry=Regions(), text_census=census)
        r = Region(bbox=BBox(0, 0, 400, 60), image=None, label="plain_text", text="The quick")
        blank = Region(bbox=BBox(0, 100, 400, 160), image=None, label="plain_text", text="")
        pipe._word_geometry(_layout([r, blank]))
        assert calls[-1] == ([(0, 0, 400, 60)], census)       # only regions with text; the page only for the census
    assert Pipeline(detector="as_yolo", recognizer="tesseract", word_geometry="doctr-regions").word_detector.scope \
        == "regions"


def test_doctr_regions_scope_keeps_small_regions_and_prefers_region_words():
    from PIL import ImageDraw
    img = Image.new("RGB", (1200, 600), "white")
    d = ImageDraw.Draw(img)
    d.rectangle((100, 102, 160, 112), fill="black")          # a word in a 19-px-high region
    d.rectangle((300, 0, 380, 14), fill="black")             # a word in a region at the page's top edge
    d.rectangle((560, 200, 700, 220), fill="black")          # a word crossing region C's right edge (centre outside)
    regions = [(95, 98, 400, 117), (290, 0, 400, 16), (450, 180, 600, 240)]
    w = wg.DoctrWords(scope="regions")
    w._model = _InkModel()
    got = w(img, regions=regions, outside=True)
    boxes = {tuple(round(v) for v in x.box) for x in got}
    assert (100, 102, 161, 113) in boxes and (300, 0, 381, 15) in boxes   # small and edge regions keep their words
    # C's cut-off piece of the crossing word stays; the page tile's whole word doesn't come in beside it
    assert any(x.x0 == 560 and x.x1 <= 607 for x in got) and not any(x.x1 > 700 for x in got)


def test_doctr_words_times_detection_and_recognition(monkeypatch):
    built, _ = _fake_doctr(monkeypatch)
    w = wg.DoctrWords(device="cpu", reco_batch_size=64, amp=True)
    model = w._load()
    assert built["kw"]["reco_bs"] == 64
    model.det_predictor.forward("tiles")
    model.reco_predictor.forward("crops")
    assert set(w.timings) == {"detection", "recognition"}
    w2 = wg.DoctrWords(scope="regions")
    w2._model = _InkModel()
    from PIL import ImageDraw
    img = Image.new("RGB", (400, 300), "white")
    ImageDraw.Draw(img).rectangle((20, 20, 80, 40), fill="black")
    w2(img, regions=[(10, 10, 200, 100)])
    assert w2.timings["tiles"] == 1 and w2.timings["words"] == 1 and w2.timings["total"] >= 0
    with pytest.raises(ValueError):
        wg.DoctrWords(reco_batch_size=0)


def test_doctr_words_timings_are_per_thread_and_it_pickles(monkeypatch):
    import pickle
    import threading
    from PIL import ImageDraw
    w = wg.DoctrWords(scope="regions")
    w._model = _InkModel()
    img = Image.new("RGB", (400, 300), "white")
    ImageDraw.Draw(img).rectangle((20, 20, 80, 40), fill="black")
    seen = []
    th = threading.Thread(target=lambda: (w(img, regions=[(10, 10, 200, 100)]), seen.append(dict(w.timings))))
    th.start()
    th.join()
    assert seen[0]["words"] == 1 and w.timings == {}           # the other thread's timings aren't this one's
    q = pickle.loads(pickle.dumps(w))
    assert q._model is None and q.scope == "regions" and q.timings == {}


class _BlobModel(_InkModel):
    """As _InkModel, but one word per connected ink blob (packed tiles hold pieces of many regions)."""

    def __call__(self, tiles):
        import types
        import cv2
        pages = []
        for t in tiles:
            n, _, stats, _ = cv2.connectedComponentsWithStats((t[..., 0] < 128).astype("uint8"))
            T = t.shape[0]
            words = [types.SimpleNamespace(geometry=((x / T, y / T), ((x + w) / T, (y + h) / T)), confidence=1.0,
                                           value="w") for x, y, w, h, _ in stats[1:]]
            pages.append(types.SimpleNamespace(blocks=[types.SimpleNamespace(lines=[types.SimpleNamespace(words=words)])]))
        return types.SimpleNamespace(pages=pages)


def test_packed_regions_find_the_same_words_in_fewer_tiles():
    import random
    from PIL import ImageDraw
    rnd = random.Random(1)
    img = Image.new("RGB", (3400, 2600), "white")
    d = ImageDraw.Draw(img)
    regions = []
    for i in range(40):                                       # small regions: headlines, short items
        x0, y0 = 40 + (i % 8) * 360, 40 + (i // 8) * 300
        regions.append((x0, y0, x0 + 300, y0 + 120))
        for j in range(3):
            wx = x0 + 10 + 90 * j
            d.rectangle((wx, y0 + 20 + 30 * (j % 2), wx + 60 + rnd.randint(0, 15), y0 + 38 + 30 * (j % 2)), fill="black")
    regions.append((2950, 40, 3350, 2560))                    # a tall column: more than one piece
    for y in range(60, 2540, 40):
        d.rectangle((2970, y, 3210, y + 18), fill="black")

    def run(pack):
        w = wg.DoctrWords(scope="regions", pack=pack)
        w._model = _BlobModel()
        got = sorted(tuple(round(v) for v in x.box) for x in w(img, regions=regions))
        return got, w.timings["tiles"]

    loose, n_loose = run(False)
    packed, n_packed = run(True)
    assert packed == loose and len(loose) == 40 * 3 + 62
    assert n_loose == 43 and n_packed <= 8                    # one tile per region (three for the column) vs shared


def test_packing_never_puts_two_pieces_closer_than_the_gutter():
    w = wg.DoctrWords(scope="regions", pack=True)
    seen = []

    class Spy(_BlobModel):
        def __call__(self, tiles):
            seen.extend(tiles)
            return super().__call__(tiles)

    w._model = Spy()
    img = Image.new("RGB", (2000, 2000), (0, 0, 0))           # all ink: every piece is one solid block
    regions = [(x, y, x + 150 + 37 * (i % 5), y + 60 + 23 * (i % 4))
               for i, (x, y) in enumerate((x, y) for x in range(0, 1800, 300) for y in range(0, 1800, 200))]
    words = w(img, regions=regions)
    assert len(words) == len(regions)                         # each block found once, in its own region
    import cv2
    blobs = sum(cv2.connectedComponentsWithStats((t[..., 0] < 128).astype("uint8"))[0] - 1 for t in seen)
    assert blobs == len(regions) and len(seen) < len(regions)  # packed, and no two blocks touch (they'd merge)


def test_a_packed_word_is_clipped_to_its_piece_even_alone_in_its_tile():
    import types
    w = wg.DoctrWords(scope="regions", pack=True)

    class Wide:                                               # one detection running 30 px past the piece's edge
        def __call__(self, tiles):
            T = 1024
            word = types.SimpleNamespace(geometry=((60 / T, 10 / T), (130 / T, 30 / T)), confidence=1.0, value="w")
            line = types.SimpleNamespace(words=[word])
            return types.SimpleNamespace(pages=[types.SimpleNamespace(blocks=[types.SimpleNamespace(lines=[line])])
                                                for _ in tiles])

    w._model = Wide()
    img = Image.new("RGB", (500, 500), "white")
    got = w(img, regions=[(206, 206, 294, 244)])              # a 100 x 50 crop with the pad
    assert len(got) == 1 and got[0].x0 == 260 and got[0].x1 == 300   # clipped to the crop, not 30 px into the page


def test_reusing_a_detector_object_with_det_params(monkeypatch):
    import pickle
    built, _ = _fake_doctr(monkeypatch)
    wg.DoctrWords(device="cpu", det_params=dict(bin_thresh=0.2))._load()
    shared = built["model"].det_predictor.model              # a timed post-processor on a shared detector
    assert isinstance(shared.postprocessor, wg._TimedCall)
    w = wg.DoctrWords(device="cpu", det_arch=shared, det_params=dict(bin_thresh=0.25))
    monkeypatch.setattr(wg, "load_doctr_model", lambda spec, task: spec)
    w._load()                                                 # no recursion copying the proxy
    pp = built["model"].det_predictor.model.postprocessor
    assert not isinstance(pp, wg._TimedCall) and pp.bin_thresh == 0.25   # a model passed in isn't timed
    assert isinstance(shared.postprocessor, wg._TimedCall) and shared.postprocessor.bin_thresh == 0.2   # nor changed
    assert pp is not shared.postprocessor._inner                       # nor shares its post-processor
    assert pickle.loads(pickle.dumps(w)).det_params == dict(bin_thresh=0.25)


def test_region_crops_are_packed_by_default():
    assert wg.DoctrWords(scope="regions").pack and not wg.DoctrWords().pack
    assert not wg.DoctrWords(scope="regions", pack=False).pack


# --- census step 3: text a region's read skipped -----------------------------------

_MAIN = "the council met last night and voted bonds for the new bridge over the river".split()
_PANEL = "corn meal flour candles coffee sugar butter cheese bacon lard".split()


def _ad_page():
    """A region: a main panel GLM read (left), and a price panel beside it (right) the read left out."""
    det = []
    for k, w in enumerate(_MAIN):                             # 3 lines of 5 words on the left
        x, y = 10 + (k % 5) * 70, 10 + (k // 5) * 30
        det.append(DetWord(x, y, x + 60, y + 20, 0.9, w))
    for k, w in enumerate(_PANEL):                            # 5 lines of 2 words on the right
        x, y = 500 + (k % 2) * 90, 10 + (k // 2) * 30
        det.append(DetWord(x, y, x + 80, y + 20, 0.9, w))
    return det


@needs_wordfreq
def test_census_reads_a_panel_the_region_skipped():
    det = _ad_page()
    r = Region(bbox=BBox(0, 0, 700, 170), image=None, label="advertisement", text=" ".join(_MAIN))
    layout, stats = wg.census_repair(_layout([r]), det, _Reader(det), Image.new("RGB", (800, 300), "white"))
    assert stats.get("inside blocks added") == 1
    new = layout.regions[1]
    assert new.source == "census" and new.label == "advertisement" and sorted(new.text.split()) == sorted(_PANEL)
    assert new.bbox.x0 >= 480 and new.bbox.x1 <= 700         # cropped to the panel, inside the region


@needs_wordfreq
def test_census_inside_leaves_text_the_region_already_has():
    det = _ad_page()
    r = Region(bbox=BBox(0, 0, 700, 170), image=None, label="advertisement", text=" ".join(_MAIN + _PANEL))
    calls = []

    class Counting(_Reader):
        def recognize(self, region):
            calls.append(region.bbox)
            return super().recognize(region)

    layout, stats = wg.census_repair(_layout([r]), det, Counting(det), Image.new("RGB", (800, 300), "white"))
    assert len(layout.regions) == 1 and not calls             # nothing missing: no re-read at all


@needs_wordfreq
def test_census_inside_needs_readable_blocks_and_an_agreeing_read():
    junk = [DetWord(500 + (k % 2) * 90, 10 + (k // 2) * 30, 580 + (k % 2) * 90, 30 + (k // 2) * 30, 0.9, t)
            for k, t in enumerate("xq zzv rrk ppw qqx vvb kkj wwq xxz jjq".split())]
    main = [w for w in _ad_page() if w.x0 < 480]
    r = Region(bbox=BBox(0, 0, 700, 170), image=None, label="article", text=" ".join(_MAIN))
    layout, _ = wg.census_repair(_layout([r]), main + junk, _Reader(main + junk), Image.new("RGB", (800, 300), "white"))
    assert len(layout.regions) == 1                           # specks and garble: not text

    det = _ad_page()

    class Wrong(_Reader):
        def recognize(self, region):
            region.text = "Lorem ipsum dolor sit amet consectetur adipiscing elit sed do"
            return region
    layout, _ = wg.census_repair(_layout([r]), det, Wrong(det), Image.new("RGB", (800, 300), "white"))
    assert len(layout.regions) == 1                           # a read that doesn't match the detector's is refused
    layout, stats = wg.census_repair(_layout([r]), det, _Reader(det), Image.new("RGB", (800, 300), "white"),
                                     inside=False)
    assert len(layout.regions) == 1 and "inside blocks read" not in stats


@needs_wordfreq
def test_census_inside_leaves_a_nested_region_its_words():
    det = _ad_page()
    article = Region(bbox=BBox(0, 0, 700, 170), image=None, label="article", text=" ".join(_MAIN))
    nested = Region(bbox=BBox(490, 0, 700, 170), image=None, label="headline", text=" ".join(_PANEL[:7]) + " flour")
    layout, stats = wg.census_repair(_layout([article, nested]), det, _Reader(det), Image.new("RGB", (800, 300), "white"))
    assert len(layout.regions) == 2 and not stats.get("inside blocks added")


@needs_wordfreq
def test_census_inside_refuses_repeated_or_partial_reads():
    det = _ad_page()
    r = Region(bbox=BBox(0, 0, 700, 170), image=None, label="advertisement", text=" ".join(_MAIN))
    for bad in ("corn " * 10, "corn meal"):
        class Bad(_Reader):
            def recognize(self, region, bad=bad):
                region.text = bad.strip()
                return region
        layout, _ = wg.census_repair(_layout([r]), det, Bad(det), Image.new("RGB", (800, 300), "white"))
        assert len(layout.regions) == 1, bad


# --- speed options: GPU preprocessing, threaded post-processing, bf16 recognition -----------------

def _pre(batch_size=4):
    import types
    resize = types.SimpleNamespace(size=(32, 128), preserve_aspect_ratio=True, symmetric_pad=False,
                                   return_padding_mask=False)
    norm = types.SimpleNamespace(mean=(0.694, 0.695, 0.693), std=(0.299, 0.296, 0.301))
    return types.SimpleNamespace(resize=resize, normalize=norm, batch_size=batch_size)


def _doctr_reference(crop, pre):
    """docTR 1.2.0's recognition preprocessing of one crop: uint8 resize (bilinear, antialiased) keeping the
    aspect ratio, zero padding right and bottom, /255, normalise."""
    import numpy as np
    import torch
    import torchvision.transforms.functional as TF
    H, W = pre.resize.size
    t = torch.from_numpy(crop).permute(2, 0, 1)
    ratio = t.shape[1] / t.shape[2]
    if ratio > H / W:
        size = (H, max(int(H / ratio), 1))
    elif ratio < H / W:
        size = (max(int(W * ratio), 1), W)
    else:
        size = (H, W)
    if size != tuple(t.shape[1:]):
        t = TF.resize(t, size, antialias=True)
    t = torch.nn.functional.pad(t, (0, W - t.shape[2], 0, H - t.shape[1])).float().div(255)
    m = torch.tensor(pre.normalize.mean).view(3, 1, 1)
    s = torch.tensor(pre.normalize.std).view(3, 1, 1)
    return (t - m) / s


def test_recognition_crops_prepared_on_device_match_doctr():
    import numpy as np
    import torch
    rng = np.random.default_rng(0)
    pre = _pre()
    shapes = [(30, 90), (45, 400), (12, 20), (32, 128), (60, 30), (25, 300), (8, 200), (40, 41), (32, 2)]
    crops = [rng.integers(0, 256, (h, w, 3), dtype=np.uint8) for h, w in shapes]
    exact = torch.cat(wg._recognition_batches(pre, crops, torch.device("cpu"), exact=True))
    ref = torch.stack([_doctr_reference(c, pre) for c in crops])
    assert exact.shape == ref.shape == (len(crops), 3, 32, 128)
    assert (exact - ref).abs().max() <= 1.01 / 255 / 0.296       # at most one uint8 level of rounding apart
    batched = torch.cat(wg._recognition_batches(pre, crops, torch.device("cpu"), exact=False))
    assert batched.shape == ref.shape
    assert ((batched - ref).abs() * 0.296 * 255).mean() < 25     # resampled differently, the same picture
    pre.resize.symmetric_pad = True
    assert wg._recognition_batches(pre, crops, torch.device("cpu")) is None   # a layout it doesn't reproduce


def test_detection_tiles_prepared_on_device_match_doctr():
    import numpy as np
    import torch
    pre = _pre(batch_size=2)
    pre.resize.size = (64, 64)
    tiles = [np.random.default_rng(i).integers(0, 256, (64, 64, 3), dtype=np.uint8) for i in range(3)]
    got = wg._detection_batches(pre, tiles, torch.device("cpu"))
    assert [b.shape[0] for b in got] == [2, 1]
    m = torch.tensor(pre.normalize.mean).view(1, 3, 1, 1)
    s = torch.tensor(pre.normalize.std).view(1, 3, 1, 1)
    ref = (torch.from_numpy(np.stack(tiles)).permute(0, 3, 1, 2).float().div(255) - m) / s
    assert torch.allclose(torch.cat(got), ref)
    assert wg._detection_batches(pre, [np.zeros((32, 64, 3), np.uint8)], torch.device("cpu")) is None


def test_threaded_post_processing_is_the_same_and_logits_go_float():
    import numpy as np
    import torch

    class Post:
        bin_thresh = 0.3

        def __call__(self, maps):
            return [[np.array([[m.mean(), m.max()]])] for m in maps]

    maps = np.random.default_rng(0).random((5, 8, 8, 1))
    threaded = wg._ThreadedPost(Post(), 3)
    assert all(np.array_equal(a[0], b[0]) for a, b in zip(threaded(maps), Post()(maps)))
    assert threaded.bin_thresh == 0.3
    threaded.bin_thresh = 0.4                                 # settings go to the post-processor itself
    assert threaded._inner.bin_thresh == 0.4
    seen = []
    wg._FloatLogits(lambda x: seen.append(x.dtype))(torch.zeros(2, dtype=torch.bfloat16))
    assert seen == [torch.float32]
    with pytest.raises(ValueError):
        wg.DoctrWords(post_threads=0)
    with pytest.raises(ValueError):
        wg.DoctrWords(gpu_prep="fast")


@needs_wordfreq
def test_census_inside_record_names_the_test_each_block_met():
    det = _ad_page()
    r = Region(bbox=BBox(0, 0, 700, 170), image=None, label="advertisement", text=" ".join(_MAIN), id="r0")
    rec = []
    wg.census_repair(_layout([r]), det, _Reader(det), Image.new("RGB", (800, 300), "white"), inside_record=rec)
    assert [x["stage"] for x in rec] == ["added"]
    assert rec[0]["region"] == "r0" and rec[0]["words"] == 10 and rec[0]["support_share"] == 1.0

    class Half(_Reader):                                     # reads half the panel right, half invented
        def recognize(self, region):
            region.text = " ".join(_PANEL[:5] + ["window", "garden", "people", "letter", "summer"])
            return region
    rec = []
    _, stats = wg.census_repair(_layout([r]), det, Half(det), Image.new("RGB", (800, 300), "white"),
                                inside_record=rec)
    assert rec[0]["stage"] == "read not supported by the detector" and rec[0]["support_share"] == 0.5
    rec = []
    _, stats = wg.census_repair(_layout([r]), det, Half(det), Image.new("RGB", (800, 300), "white"),
                                inside_record=rec, inside_options=dict(support=0.4, cover=0.4))
    assert rec[0]["stage"] == "added"                        # thresholds are the caller's to try

    full = Region(bbox=BBox(0, 0, 700, 170), image=None, label="advertisement", text=" ".join(_MAIN + _PANEL))
    rec = []
    wg.census_repair(_layout([full]), det, _Reader(det), Image.new("RGB", (800, 300), "white"), inside_record=rec)
    assert all(x["stage"] == "few unclaimed words" for x in rec)   # a few placement leftovers, nothing read


def test_detected_words_carry_plain_floats():
    import numpy as np
    from PIL import ImageDraw
    img = Image.new("RGB", (400, 300), "white")
    ImageDraw.Draw(img).rectangle((20, 20, 80, 40), fill="black")

    class Numpy(_InkModel):                                   # docTR's geometry comes as numpy scalars
        def __call__(self, tiles):
            doc = super().__call__(tiles)
            for p in doc.pages:
                for w in p.blocks[0].lines[0].words:
                    (a, b), (c, d) = w.geometry
                    w.geometry = ((np.float64(a), np.float64(b)), (np.float64(c), np.float64(d)))
            return doc
    w = wg.DoctrWords()
    w._model = Numpy()
    got = w(img)
    assert got and all(type(v) is float for b in got for v in (b.x0, b.y0, b.x1, b.y1))


def test_align_floor_never_exceeds_unlike():
    import random
    rnd = random.Random(0)
    words = ["", "a", "the", "thc", "tobacco", "tobaceo", "Carolina", "lina", "x" * 30]
    for _ in range(3000):
        a = "".join(rnd.choice("abcet") for _ in range(rnd.randint(0, 9)))
        b = rnd.choice(words + [a, a[::-1]])
        assert wg._unlike_floor(a, b) <= wg._unlike(a, b)


@needs_wordfreq
def test_census_inside_takes_a_clean_read_of_garbled_small_type():
    """A price panel the detector half garbled: a clean read with 40% of its tokens seen is added; an
    invented one with 20% seen isn't."""
    panel = "corn meal flour sugar butter cheese xqzt vvkr zzpq jjxw".split()  # 60% dictionary words
    det = [w for w in _ad_page() if w.text in _MAIN]
    for k, w in enumerate(panel):
        x, y = 500 + (k % 2) * 90, 10 + (k // 2) * 30
        det.append(DetWord(x, y, x + 80, y + 20, 0.9, w))
    r = Region(bbox=BBox(0, 0, 700, 170), image=None, label="advertisement", text=" ".join(_MAIN), id="r0")
    page = Image.new("RGB", (800, 300), "white")

    class Clean(_Reader):
        said = panel[:6] + "coffee candles bacon lard rice beans soap tea".split()   # 6 of 14 seen
        def recognize(self, region):
            region.text = " ".join(self.said)
            return region
    rec = []
    out, stats = wg.census_repair(_layout([r]), det, Clean(det), page, inside_record=rec)
    assert [x["stage"] for x in rec] == ["added on a clean read"] and stats["inside blocks added on a clean read"] == 1
    assert rec[0]["support_share"] == round(6 / 14, 3) and rec[0]["dictionary_share"] == 0.6

    class Invented(Clean):
        said = panel[:3] + "window garden people letter summer river horse money church school road".split()
    rec = []
    wg.census_repair(_layout([r]), det, Invented(det), page, inside_record=rec)
    assert [x["stage"] for x in rec] == ["read not supported by the detector"]
    rec = []                                     # the detector read it cleanly too: no excuse for low support
    wg.census_repair(_layout([r]), det, Clean(det), page, inside_record=rec, inside_options=dict(clean_read=1.01))
    assert [x["stage"] for x in rec] == ["read not supported by the detector"]


def test_gpu_prep_and_reco_amp_default_to_auto():
    w = wg.DoctrWords()
    assert (w.gpu_prep, w.reco_amp) == ("auto", "auto")
    with pytest.raises(ValueError):
        wg.DoctrWords(reco_amp="yes")
    w2 = pickle.loads(pickle.dumps(w))
    assert (w2.gpu_prep, w2.reco_amp) == ("auto", "auto")


def test_census_drops_a_stuttered_line():
    t = "market at 28@26.\nOffered freely with a weak\nmailket at 28@26.\nCORN MEAL easy at $1.40"
    out, n = wg._drop_repeated_lines(t)
    assert n == 1 and out == "market at 28@26.\nOffered freely with a weak\nCORN MEAL easy at $1.40"
    assert wg._drop_repeated_lines("Lot 1\nLot 1\nthe same the same")[1] == 0      # short lines are left alone
