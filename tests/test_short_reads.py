"""Tests for the short-read check (issue #54)."""

import subprocess
from collections import Counter

from PIL import Image

from newspaper_ocr import short_reads
from newspaper_ocr.models import BBox, PageLayout, Region
from newspaper_ocr.recognizers.base import RegionRecognizer

WORDS = "the quick brown fox jumps over lazy dog and runs far away".split()
PAGE = Image.new("RGB", (2000, 2000), "white")


def _region(box, n_words=0, label="text"):
    text = " ".join((WORDS * 50)[:n_words])
    return Region(bbox=BBox(*box), image=PAGE.crop(box), label=label, text=text)


def _page(*short):
    """Four full columns (40 words in 400x300) plus the given regions."""
    full = [_region((x, 0, x + 400, 300), 40) for x in (0, 450, 900, 1350)]
    return full + list(short)


def _evidence(n):
    return lambda image: Counter((WORDS * 50)[:n])


def test_a_sparse_box_is_a_candidate():
    short = _region((0, 400, 400, 700), 8)
    assert short_reads.candidates(_page(short)) == [short]


def test_full_boxes_are_not_candidates():
    assert short_reads.candidates(_page()) == []


def test_a_candidate_tesseract_confirms_is_flagged():
    short = _region((0, 400, 400, 700), 8)
    flagged = short_reads.find_short(_page(short), _evidence(40))
    assert [r for r, _ in flagged] == [short]


def test_a_candidate_tesseract_doesnt_confirm_is_kept():
    """Sparse because it's big type or blank space, not a short read."""
    short = _region((0, 400, 400, 700), 8)
    assert short_reads.find_short(_page(short), _evidence(10)) == []


def test_a_container_is_judged_by_its_items():
    """An empty list box whose items were read as their own regions."""
    outer = _region((0, 400, 400, 1000), 0, label="list")
    items = [_region((0, y, 400, y + 150), 20) for y in (400, 550, 700, 850)]
    assert short_reads.candidates(_page(outer, *items)) == []


def test_pictures_are_not_candidates():
    pic = _region((0, 400, 400, 700), 0, label="figure")
    assert short_reads.candidates(_page(pic)) == []


class VariantReader(RegionRecognizer):
    """Reads a padded crop fully and anything else short, like the boxes on
    the NewsBench pages that a white margin fixed."""

    def __init__(self, full, padded_size):
        self.full, self.padded_size, self.calls = full, padded_size, 0

    def recognize(self, region):
        self.calls += 1
        region.text = self.full if region.image.size == self.padded_size else "the quick"
        region.status = "ok"
        return region


def _layout(regions):
    return PageLayout(image=PAGE, regions=regions, width=2000, height=2000)


def test_the_best_reread_replaces_a_short_read():
    short = _region((0, 400, 400, 700), 8)
    full = " ".join((WORDS * 50)[:40])
    rec = VariantReader(full, (400 + 2 * short_reads.PAD, 300 + 2 * short_reads.PAD))
    short_reads.repair(_layout(_page(short)), rec, _evidence(40))
    assert short.text == full and short.text_primary.startswith("the quick brown")


def test_no_gain_keeps_the_read():
    short = _region((0, 400, 400, 700), 8)
    before = short.text
    rec = VariantReader("unused", (1, 1))       # every variant reads short too
    short_reads.repair(_layout(_page(short)), rec, _evidence(40))
    assert short.text == before and not short.text_primary
    assert rec.calls >= len(short_reads.VARIANTS)


def test_missing_tesseract_returns_none(monkeypatch):
    def boom(*a, **k):
        raise FileNotFoundError
    monkeypatch.setattr(subprocess, "run", boom)
    assert short_reads.tesseract_words(Image.new("RGB", (50, 50), "white")) is None


def test_a_page_too_sparse_for_a_median_is_still_checked():
    """Codex repro: one short box and nothing else read."""
    short = _region((0, 400, 400, 700), 8)
    assert short_reads.candidates([short]) == [short]


def test_an_empty_container_is_not_reread_over_its_items():
    outer = _region((0, 400, 400, 1000), 0, label="list")
    items = [_region((0, y, 400, y + 150), 0) for y in (400, 550, 700, 850)]
    assert outer not in short_reads.candidates(_page(outer, *items))


def test_a_repaired_read_is_ok():
    short = _region((0, 400, 400, 700), 8)
    short.status = "repetition"
    full = " ".join((WORDS * 50)[:40])
    rec = VariantReader(full, (400 + 2 * short_reads.PAD, 300 + 2 * short_reads.PAD))
    short_reads.repair(_layout(_page(short)), rec, _evidence(40))
    assert short.text == full and short.status == "ok"


def test_list_boxes_are_reread_as_text():
    seen = []

    class Labels(RegionRecognizer):
        def recognize(self, region):
            seen.append(region.label)
            region.text, region.status = "the quick", "ok"
            return region

    short = _region((0, 400, 400, 700), 8, label="list")
    short_reads.repair(_layout(_page(short)), Labels(), _evidence(40))
    assert seen and set(seen) == {"text"}


def test_a_sparse_page_checks_a_bounded_number_of_boxes():
    boxes = [_region((x * 20, y * 20, x * 20 + 18, y * 20 + 18), 0)
             for x in range(10) for y in range(10)]
    assert len(short_reads.candidates(boxes)) == short_reads.MAX_UNBASED


def test_masked_crops_get_no_page_context():
    r = _region((0, 400, 400, 700), 8)
    r.engine = "residual"
    names = [n for n, _ in short_reads._variants(r, PAGE)]
    assert "context" not in names and "pad" in names


def test_auto_is_on_for_region_recognizers_with_tesseract(monkeypatch):
    import shutil
    from newspaper_ocr import Pipeline
    from newspaper_ocr.detectors.base import Detector

    class D(Detector):
        def detect(self, image):
            return PageLayout(image=image, regions=[], width=1, height=1)

    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/tesseract")
    rec = VariantReader("x", (1, 1))
    assert Pipeline(detector=D(), recognizer=rec, output="text").short_read_check
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert not Pipeline(detector=D(), recognizer=rec, output="text").short_read_check


def test_tesseract_runs_single_threaded(monkeypatch):
    """Each call is one thread: the crops are already read in a thread pool."""
    seen = {}

    def fake_run(cmd, **kw):
        seen.update(kw.get("env") or {})
        return subprocess.CompletedProcess(cmd, 0, stdout="level\tconf\ttext\n", stderr="")
    monkeypatch.setattr(subprocess, "run", fake_run)
    short_reads.tesseract_words(Image.new("RGB", (50, 50), "white"))
    assert seen.get("OMP_THREAD_LIMIT") == "1"
