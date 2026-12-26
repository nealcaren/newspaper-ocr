"""Review round 2 of #81: census recovery judges the text it will keep, from the read it got."""
import pickle

import pytest
from PIL import Image

from newspaper_ocr import word_geometry as wg
from newspaper_ocr.models import BBox, PageLayout, Region
from newspaper_ocr.word_geometry import DetWord, region_words, replacement_ok

needs_wordfreq = pytest.mark.skipif(not wg.has_wordfreq(), reason="needs wordfreq")
WORDS = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()


def _layout(regions, size=(600, 300)):
    return PageLayout(image=Image.new("RGB", size, "white"), regions=regions, width=size[0], height=size[1])


def _two_columns(left_words=WORDS, right_words=None):
    right_words = right_words or [f"right{i}" for i in range(30)]
    det = []
    for i, w in enumerate(list(left_words) + [f"left{i}" for i in range(30 - len(left_words))]):
        det.append(DetWord(10 + 40 * (i % 5), 30 * (i // 5), 45 + 40 * (i % 5), 30 * (i // 5) + 20, 1, w, i // 5))
    for i, w in enumerate(right_words):
        det.append(DetWord(300 + 40 * (i % 5), 30 * (i // 5), 335 + 40 * (i % 5), 30 * (i // 5) + 20, 1, w, i // 5))
    return det


class _ByColumn:
    """Reads a crop by its left edge: {x0: (text, status)}."""
    def __init__(self, reads):
        self.reads = reads

    def recognize(self, region):
        text, status = self.reads.get(0 if region.bbox.x0 < 150 else 520, ("", "ok"))   # left or right column
        return Region(bbox=region.bbox, image=region.image, label=region.label, text=text, status=status)


def _census(reads, det, text=" ".join(WORDS), clean=None):
    # step 1 (column splits) alone: step 3 would read the skipped right column on its own, which it should
    r = Region(bbox=BBox(0, 0, 520, 200), image=None, label="plain_text", text=text)
    return wg.census_repair(_layout([r]), det, _ByColumn(reads), Image.new("RGB", (600, 300), "white"), clean=clean,
                            inside=False)


def test_preservation_is_judged_after_cleanup():
    """B1: a column whose cleaned read loses the original text can't replace it."""
    det = _two_columns()
    left = " ".join(WORDS) + " " + " ".join(["漢字"] * 50)
    reads = {0: (left, "ok"), 520: (" ".join(["bonus"] * 20), "ok")}
    drop_cjk = lambda t: "" if "漢字" in t else t
    layout, stats = _census(reads, det, clean=drop_cjk)
    assert [x.text for x in layout.regions] == [" ".join(WORDS)] and not stats


def test_status_comes_from_the_returned_read():
    """B7: a recognizer that returns a new Region(status='error') with partial text is a failed read."""
    det = _two_columns()
    reads = {0: (" ".join(WORDS), "error"), 520: (" ".join(f"right{i}" for i in range(30)), "ok")}
    layout, stats = _census(reads, det)
    assert [x.text for x in layout.regions] == [" ".join(WORDS)] and not stats


@pytest.mark.parametrize("new_parts", [
    [" ".join(WORDS + WORDS), ""],                           # the passage twice
    [" ".join(WORDS[:16] + ["free", "cash", "call", "now"]), ""],   # 4 lost, 4 invented
    [" ".join(WORDS), " ".join(WORDS)],                       # both columns read the whole passage
])
def test_replacement_rejects_repeats_and_invention(new_parts):
    """B6: duplicated or invented text isn't a recovery."""
    assert not replacement_ok(" ".join(WORDS), new_parts, WORDS + [f"right{i}" for i in range(30)])


def test_replacement_needs_something_to_compare():
    """B6: no qualifying original words: no replacement."""
    assert not replacement_ok("a b c", ["alpha beta gamma delta"], ["alpha", "beta", "gamma", "delta"])


def test_replacement_accepts_a_real_second_column():
    right = [f"right{i}" for i in range(30)]
    assert replacement_ok(" ".join(WORDS), [" ".join(WORDS), " ".join(right)], WORDS + right)


@needs_wordfreq
def test_census_block_skips_text_a_neighbour_has():
    """Loose detection 'markets' + reread 'market' next to an existing 'market': no new region."""
    body = [DetWord(10, 10, 60, 30, 1, "market", 0)]
    loose = [DetWord(10, 40, 90, 60, 1, "markets", 0)]
    r = Region(bbox=BBox(0, 0, 400, 35), image=None, label="plain_text", text="market")
    reader = _ByColumn({})
    reader.recognize = lambda region: Region(bbox=region.bbox, image=None, label="text", text="market")
    layout, stats = wg.census_repair(_layout([r], (400, 200)), body + loose, reader, Image.new("RGB", (400, 200), "white"))
    assert [x.text for x in layout.regions] == ["market"]


def test_pipeline_pickles():
    from newspaper_ocr.pipeline import Pipeline
    p = Pipeline(detector="as_yolo", recognizer="tesseract")
    p.detector = None                       # its ONNX session never pickled; the thread-local is what's new
    p._local.nested = True
    q = pickle.loads(pickle.dumps(p))
    assert getattr(q._local, "nested", False) is False


@needs_wordfreq
def test_existing_ids_survive():
    """Non-blocking: original ids are kept; new and duplicate ones are numbered around them."""
    from newspaper_ocr.pipeline import Pipeline
    pipe = Pipeline(detector="as_yolo", recognizer="tesseract", word_geometry=lambda image: [], text_census=False)
    a = Region(bbox=BBox(0, 0, 100, 20), image=None, label="text", text="one", id="article-9")
    b = Region(bbox=BBox(0, 30, 100, 50), image=None, label="text", text="two", id="r0")
    c = Region(bbox=BBox(0, 60, 100, 80), image=None, label="text", text="three", id="r0")
    layout = pipe._word_geometry(_layout([a, b, c], (200, 100)))
    assert [x.id for x in layout.regions] == ["article-9", "r0", "r1"]


@needs_wordfreq
def test_line_end_joins_need_detected_lines_and_take_real_words():
    """Non-blocking: 'with- / in' joins (a real word); no join from synthetic rows ('state- local')."""
    det = [DetWord(0, 0, 40, 20, 1, "go", 0), DetWord(50, 0, 100, 20, 1, "with-", 0), DetWord(0, 30, 30, 50, 1, "in", 1),
           DetWord(40, 30, 90, 50, 1, "town", 1)]
    words = [w for ln in region_words("go with- in town", (0, 0, 120, 50), det, 8.0) for w in ln.words]
    assert [(w.text, w.hyphen, w.full) for w in words if w.hyphen] == [("with", 1, "within"), ("in", 2, "within")]
    words = [w for ln in region_words("state- local", (0, 0, 20, 60), [], 8.0) for w in ln.words]
    assert not any(w.hyphen for w in words)
