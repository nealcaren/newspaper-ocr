"""Tests for bench.py's read cache and span measures.

    PYTHONPATH=src python -m pytest benchmarks/regression/test_bench.py
"""
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import bench  # noqa: E402
from newspaper_ocr.models import BBox, Region  # noqa: E402
from newspaper_ocr.recognizers.base import RegionRecognizer  # noqa: E402


def _region(shade):
    return Region(bbox=BBox(0, 0, 10, 10), image=Image.new("RGB", (10, 10), (shade,) * 3),
                  label="text")


class Plain(RegionRecognizer):
    def __init__(self, prompt="read", status="ok"):
        self.prompt, self.status, self.calls = prompt, status, 0

    def recognize(self, region):
        self.calls += 1
        region.text, region.status = f"{self.prompt}-{region.image.getpixel((0, 0))[0]}", self.status
        return region


class BatchCallsRecognize(Plain):
    """Like OpenAiCompatRecognizer: the batch reads each region via recognize()."""

    def recognize_regions(self, page_image, regions):
        with ThreadPoolExecutor(4) as pool:
            return list(pool.map(self.recognize, regions))


class RecognizeCallsBatch(Plain):
    """Like MineruRecognizer: recognize() goes through the batch."""

    def recognize_regions(self, page_image, regions):
        for r in regions:
            Plain.recognize(self, r)
        return regions

    def recognize(self, region):
        return self.recognize_regions(None, [region])[0]


def test_second_read_is_a_hit(tmp_path):
    rec = Plain()
    stats = bench.install_cache(rec, tmp_path / "c.sqlite", "cfg")
    assert rec.recognize(_region(1)).text == "read-1"
    assert rec.recognize(_region(1)).text == "read-1"
    assert rec.calls == 1 and (stats["hit"], stats["miss"]) == (1, 1)


def test_settings_change_misses(tmp_path):
    bench.install_cache(a := Plain(prompt="read"), tmp_path / "c.sqlite", "cfg")
    a.recognize(_region(1))
    bench.install_cache(b := Plain(prompt="other"), tmp_path / "c.sqlite", "cfg")
    assert b.recognize(_region(1)).text == "other-1" and b.calls == 1


def test_failures_are_not_cached(tmp_path):
    bench.install_cache(a := Plain(status="timeout"), tmp_path / "c.sqlite", "cfg")
    a.recognize(_region(1))
    a.recognize(_region(1))
    assert a.calls == 2


def test_batch_that_calls_recognize_counts_once(tmp_path):
    rec = BatchCallsRecognize()
    stats = bench.install_cache(rec, tmp_path / "c.sqlite", "cfg")
    rec.recognize_regions(None, [_region(i) for i in range(6)])
    assert rec.calls == 6 and (stats["hit"], stats["miss"]) == (0, 6)
    rec.recognize_regions(None, [_region(i) for i in range(6)])
    assert rec.calls == 6 and stats["hit"] == 6


def test_recognize_that_calls_batch_counts_once(tmp_path):
    rec = RecognizeCallsBatch()
    stats = bench.install_cache(rec, tmp_path / "c.sqlite", "cfg")
    rec.recognize(_region(3))
    assert rec.calls == 1 and (stats["hit"], stats["miss"]) == (0, 1)
    assert rec.recognize(_region(3)).text == "read-3" and stats["hit"] == 1


def test_repeated_passage_read_once_is_a_miss():
    passage = "the council met on tuesday evening to debate the road".split()
    gold = passage + ["and"] + passage
    hyp = passage
    assert bench._uncovered_runs(gold, Counter(bench._ngrams(hyp, 2))) >= len(passage) - 1


def test_misread_words_are_not_a_miss():
    gold = "the council met on tuesday evening to debate the new road".split()
    hyp = "the c0uncil met on tuesday evenlng to debate the new road".split()
    assert bench._uncovered_runs(gold, Counter(bench._ngrams(hyp, 2))) == 0


def test_server_address_is_not_in_the_key(tmp_path):
    a, b = Plain(), Plain()
    a.base_url, b.base_url = "http://127.0.0.1:21001/v1", "http://127.0.0.1:34567/v1"
    bench.install_cache(a, tmp_path / "c.sqlite", "cfg")
    a.recognize(_region(1))
    bench.install_cache(b, tmp_path / "c.sqlite", "cfg")
    b.recognize(_region(1))
    assert b.calls == 0


def test_mineru_layout_is_cached(tmp_path):
    """A MinerU layout is detected once and rebuilt from the cache, with crops
    re-cut from the page; the hole-fill wrapper's own detector isn't cached."""
    from types import SimpleNamespace
    from newspaper_ocr.detectors.mineru import MineruDetector
    from newspaper_ocr.models import PageLayout

    calls = []
    det = object.__new__(MineruDetector)
    det.backend, det.device, det.split_retry, det.last_tiles = "vllm", "cuda", True, 1

    def detect(image):
        calls.append(1)
        r = Region(bbox=BBox(2, 2, 8, 8), image=image.crop((2, 2, 8, 8)), label="text",
                   confidence=0.9)
        return PageLayout(image=image, regions=[r], width=10, height=10, ordered=True)

    det.detect = detect
    union = SimpleNamespace(primary=det)
    page = Image.new("RGB", (10, 10), (7, 7, 7))
    stats = bench.install_layout_cache(union, tmp_path / "c.sqlite", "mineru-dl")
    first = det.detect(page)
    again = det.detect(page)
    assert calls == [1] and (stats["hit"], stats["miss"]) == (1, 1)
    assert again.ordered and again.regions[0].label == "text"
    assert again.regions[0].image.tobytes() == first.regions[0].image.tobytes()


def test_layout_cache_ignores_other_detectors(tmp_path):
    assert bench.install_layout_cache(object(), tmp_path / "c.sqlite", "x") is None


def test_detector_text_passes_through_the_recognizer_uncached(tmp_path):
    from newspaper_ocr.recognizers.ovis import OvisOcr3Recognizer

    class NoServer:
        def chat(self, *a, **k):
            raise AssertionError("no server call expected")

    rec = OvisOcr3Recognizer(client=NoServer())
    bench.install_cache(rec, tmp_path / "c.sqlite", "t")
    looped = _region(9)
    looped.text, looped.engine = "the end of the war " * 40, "ovis"
    rec.recognize_regions(None, [looped])
    assert looped.status == "repetition"                  # the recognizer's check ran


def test_layout_cache_keeps_region_status(tmp_path):
    from newspaper_ocr.detectors.ovis import OvisOcr3Detector
    from newspaper_ocr.models import PageLayout

    class Det(OvisOcr3Detector):
        def __init__(self):
            self.model, self.max_tokens, self.dense_tokens, self.band_overlap = "m", 1, 1, 0.0
            self.last_bands, self.last_incomplete = 1, False

        def detect(self, image):
            r = Region(bbox=BBox(0, 0, 10, 10), image=image.crop((0, 0, 10, 10)), label="text",
                       text="cut", engine="ovis", status="chunked_partial")
            self.last_incomplete = True
            return PageLayout(image=image, regions=[r], width=20, height=20, ordered=True)

    img = Image.new("RGB", (20, 20), "white")
    for _ in range(2):                                     # miss, then hit
        det = Det()
        bench.install_layout_cache(det, tmp_path / "c.sqlite", "t")
        layout = det.detect(img)
        assert layout.regions[0].status == "chunked_partial" and det.last_incomplete
