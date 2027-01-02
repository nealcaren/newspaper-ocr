"""Faults of 0.17.0 that passed for success: an unreachable GLM-OCR server, and a review page saved as .txt."""
import base64
import io
import json
import re
from unittest.mock import patch

import pytest
from click.testing import CliRunner
from PIL import Image, ImageDraw

from newspaper_ocr import Pipeline
from newspaper_ocr.batch import output_path, run_batch
from newspaper_ocr.cli import main
from newspaper_ocr.formatters.viewer import ViewerFormatter
from newspaper_ocr.models import BBox, Line, PageLayout, Region
from newspaper_ocr.recognizers import glm_ocr
from newspaper_ocr.recognizers.base import LineRecognizer
from newspaper_ocr.recognizers.glm_ocr import GlmOcrRecognizer
from newspaper_ocr.recognizers.server import ServerFailing
from newspaper_ocr.spell_checker import SpellChecker


class _Detector:
    layout_overlaps = "keep"

    def detect(self, image):
        region = Region(bbox=BBox(10, 10, 130, 140), image=image, label="text", confidence=0.9)
        return PageLayout(image=image, regions=[region], width=image.width, height=image.height)


class _NoBoxes(_Detector):
    """Finds nothing, so the whole page is left to the second pass over missed print."""

    def detect(self, image):
        layout = super().detect(image)
        layout.regions = []
        return layout


def _dead_server():
    pytest.importorskip("httpx")
    return GlmOcrRecognizer(api_url="http://127.0.0.1:9/v1/chat/completions")       # nothing listens on port 9


def _scans(tmp_path, *names):
    for n in names:
        scan = Image.new("RGB", (300, 200), "white")
        ImageDraw.Draw(scan).text((20, 20), "CUBA WILL BE FAVORED\n" * 8, fill="black")      # a blank box isn't read
        scan.save(tmp_path / n)
    return [tmp_path / n for n in names]


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch):
    monkeypatch.setattr(glm_ocr, "RECONNECT_WAITS", (0,))


@pytest.mark.parametrize("detector", [_Detector, _NoBoxes])
def test_a_page_raises_when_no_server_answers(tmp_path, detector):
    pipe = Pipeline(detector=detector(), recognizer=_dead_server())
    with pytest.raises(ServerFailing, match="no GLM-OCR server answers at http://127.0.0.1:9"):
        pipe.ocr(_scans(tmp_path, "a.png")[0])


def test_a_batch_stops_and_writes_no_empty_page(tmp_path):
    pipe = Pipeline(detector=_Detector(), recognizer=_dead_server())
    with pytest.raises(ServerFailing):
        run_batch(pipe, _scans(tmp_path, "a.png", "b.png"), tmp_path / "out")
    assert not [p for p in (tmp_path / "out").glob("*") if p.is_file()]


def test_a_fallback_reads_the_page_when_no_server_answers(tmp_path):
    pipe = Pipeline(detector=_Detector(), recognizer=_dead_server(), fallback=lambda im: "read by the fallback")
    assert "read by the fallback" in pipe.ocr(_scans(tmp_path, "a.png")[0])


def test_a_fallback_reads_what_the_layout_missed_when_no_server_answers(tmp_path):
    pipe = Pipeline(detector=_NoBoxes(), recognizer=_dead_server(), fallback=lambda im: "read by the fallback")
    assert "read by the fallback" in pipe.ocr(_scans(tmp_path, "a.png")[0])


class _TwoBoxes(_Detector):
    def detect(self, image):
        boxes = [BBox(10, 10, 130, 70), BBox(10, 75, 130, 140)]
        regions = [Region(bbox=b, image=image.crop(b.to_tuple()), label="text", confidence=0.9) for b in boxes]
        return PageLayout(image=image, regions=regions, width=image.width, height=image.height)


def test_a_region_lost_while_the_server_was_away_is_not_passed_over(tmp_path):
    rec = _dead_server()
    pipe = Pipeline(detector=_TwoBoxes(), recognizer=rec, residual_ocr=False, short_read_check=False)
    with _replies(rec, *[ConnectionRefusedError()] * 3, "the second box"), pytest.raises(ServerFailing):
        pipe.ocr(_scans(tmp_path, "a.png")[0])


def test_a_band_lost_while_the_server_was_away_is_not_passed_over(tmp_path):
    rec = _dead_server()
    pipe = Pipeline(detector=_Detector(), recognizer=rec, residual_ocr=False, short_read_check=False,
                    band_tall_regions=150, chunk_overlap=20)
    with _replies(rec, "the first band", *[ConnectionRefusedError()] * 3), pytest.raises(ServerFailing):
        pipe.ocr(_scans(tmp_path, "a.png")[0])


def test_an_optional_second_read_that_finds_no_server_keeps_the_page():
    rec = _dead_server()
    page = Image.new("RGB", (900, 900), "white")
    region = Region(bbox=BBox(0, 0, 900, 900), image=page, label="text", text="a short read")
    layout = PageLayout(image=page, regions=[region], width=900, height=900)
    from collections import Counter
    from newspaper_ocr import short_reads
    words = Counter({f"word{i}": 1 for i in range(60)})
    with patch.object(short_reads, "candidates", lambda regions: list(regions)):
        out = short_reads.repair(layout, rec, evidence=lambda im: words)
    assert (out.regions[0].text, out.regions[0].status, out.regions[0].error) == ("a short read", "ok", "")


def _region():
    return Region(bbox=BBox(0, 0, 9, 9), image=Image.new("RGB", (9, 9)), label="text")


def _replies(rec, *replies):
    """The server's replies, one a request; an exception is raised."""
    return patch.object(rec, "_recognize_api", side_effect=list(replies))


def test_a_server_that_comes_back_is_read_from():
    rec = _dead_server()
    with _replies(rec, ConnectionRefusedError(), ConnectionRefusedError(), "text"):
        region = rec.recognize(_region())
    assert (region.status, region.text, region.error) == ("ok", "text", "")


def test_a_server_known_to_be_down_is_tried_once_a_region():
    rec = _dead_server()
    with _replies(rec, *[ConnectionRefusedError()] * 4) as api:
        rec.recognize(_region())
        second = rec.recognize(_region())
    assert api.call_count == 4 and second.error


def test_an_earlier_looped_read_is_kept_when_the_server_goes_away():
    rec = _dead_server()
    looped = "Some good words first. " + "and so on and so on " * 30
    with _replies(rec, looped, ConnectionRefusedError(), ConnectionRefusedError()):
        region = rec.recognize(_region())
    assert region.status == "repetition" and region.text.startswith("Some good words first.")


def test_the_message_has_no_password():
    pytest.importorskip("httpx")
    rec = GlmOcrRecognizer(api_url="http://me:secret@127.0.0.1:9/v1?key=secret", max_retries=0)
    error = rec.recognize(_region()).error
    assert "http://127.0.0.1:9/v1. " in error and "secret" not in error


def test_other_server_errors_still_mark_only_the_region():
    rec = _dead_server()
    with _replies(rec, *[ValueError("no content")] * 3):
        region = rec.recognize(_region())
    assert (region.status, region.text, region.error) == ("error", "", "")


class _Lines(LineRecognizer):
    """Reads like Tesseract: a region whole, or its lines with low confidence."""

    def recognize(self, line):
        line.text, line.confidence = "first read", 0.1
        return line

    def recognize_region(self, region):
        region.text, region.confidence = "the whole region", 0.9
        return region


class _LineDetector(_Detector):
    def detect(self, image):
        layout = super().detect(image)
        layout.regions[0].lines = [Line(bbox=BBox(10, 10, 200, 40), image=image)]
        return layout


def test_a_region_read_whole_keeps_its_text_when_a_fallback_is_set(tmp_path):
    pipe = Pipeline(detector=_Detector(), recognizer=_Lines(), fallback=lambda im: "x")
    assert pipe.ocr(_scans(tmp_path, "a.png")[0]).strip() == "the whole region"


class _WholeRegions(_Lines):
    mode = "region"


@pytest.mark.parametrize("fallback, text", [(None, "the whole region"), (lambda im: "", "the whole region"),
                                            (lambda im: "better", "better")])
def test_a_region_with_line_boxes_read_whole_keeps_its_text(tmp_path, fallback, text):
    pipe = Pipeline(detector=_LineDetector(), recognizer=_WholeRegions(), fallback=fallback, residual_ocr=False)
    assert pipe.ocr(_scans(tmp_path, "a.png")[0]).strip() == text


def test_an_unreachable_fallback_leaves_the_first_read(tmp_path):
    pipe = Pipeline(detector=_LineDetector(), recognizer=_Lines(), fallback=_dead_server())
    with pytest.warns(UserWarning, match="did not read every line it was given: no GLM-OCR server"):
        assert pipe.ocr(_scans(tmp_path, "a.png")[0]).strip() == "first read"


def _page_data(path):
    page = path.read_text()
    return page, json.loads(re.search(r"const PAGE = (.*);", page).group(1))


@pytest.mark.parametrize("fmt", ["html", "viewer"])
def test_a_review_page_is_one_html_file_with_its_scan(tmp_path, fmt):
    source = _scans(tmp_path, "page #1.png")[0]
    pipe = Pipeline(detector=_Detector(), recognizer=lambda im: "text", output=fmt)
    summary = run_batch(pipe, [source], tmp_path / "out", fmt)
    assert summary.counts == {"ok": 1}
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["page #1.html"]
    page, data = _page_data(tmp_path / "out" / "page #1.html")
    head, scan = data["image"].split(",")
    assert head == "data:image/jpeg;base64"
    assert Image.open(io.BytesIO(base64.b64decode(scan))).size == (300, 200) == (data["width"], data["height"])
    assert "<title>page #1</title>" in page and pipe.formatter.image_url == "page.jpg"


def test_a_callers_own_viewer_formatter_keeps_its_settings(tmp_path):
    pipe = Pipeline(detector=_Detector(), recognizer=lambda im: "text",
                    output=ViewerFormatter(image_url="scans/a.jpg", title="Mine", openseadragon_url="osd.js"))
    run_batch(pipe, _scans(tmp_path, "a.png"), tmp_path / "out", "html")
    page, data = _page_data(tmp_path / "out" / "a.html")
    assert data["image"] == "scans/a.jpg" and "<title>Mine</title>" in page and 'src="osd.js"' in page


def test_other_outputs_keep_their_names(tmp_path):
    names = [output_path(tmp_path / "a.png", None, tmp_path, f).name for f in ("text", "json", "hocr", "alto")]
    assert names == ["a.txt", "a.json", "a.hocr", "a.xml"]


def test_spell_check_says_what_to_install():
    with patch.dict("sys.modules", {"symspellpy": None}):
        with pytest.raises(ImportError, match=r"newspaper-ocr\[spell\]"):
            SpellChecker()


def test_spell_check_on_the_command_line_has_no_traceback(tmp_path):
    with patch.dict("sys.modules", {"symspellpy": None}), \
            patch("newspaper_ocr.recognizers.tesseract.TesseractRecognizer.__init__", lambda self, **kw: None), \
            patch("newspaper_ocr.detectors.as_yolo.AsYoloDetector.__init__", lambda self, **kw: None):
        result = CliRunner().invoke(main, [str(_scans(tmp_path, "a.png")[0]), "--spell-check"])
    assert result.exit_code == 1 and result.output.startswith("Error: ")
