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


def _region():
    return Region(bbox=BBox(0, 0, 9, 9), image=Image.new("RGB", (9, 9)), label="text")


def _replies(rec, *replies):
    """The server's replies, one a request; an exception is raised."""
    return patch.object(rec, "_recognize_api", side_effect=list(replies))


def test_a_server_that_comes_back_is_read_from():
    rec = _dead_server()
    with _replies(rec, ConnectionRefusedError(), ConnectionRefusedError(), "text"):
        region = rec.recognize(_region())
    assert (region.status, region.text, rec.unreachable) == ("ok", "text", "")


def test_a_server_known_to_be_down_is_tried_once_a_region():
    rec = _dead_server()
    with _replies(rec, *[ConnectionRefusedError()] * 4) as api:
        rec.recognize(_region())
        rec.recognize(_region())
    assert api.call_count == 4 and rec.unreachable


def test_an_earlier_looped_read_is_kept_when_the_server_goes_away():
    rec = _dead_server()
    looped = "Some good words first. " + "and so on and so on " * 30
    with _replies(rec, looped, ConnectionRefusedError(), ConnectionRefusedError()):
        region = rec.recognize(_region())
    assert region.status == "repetition" and region.text.startswith("Some good words first.")


def test_the_message_has_no_password():
    pytest.importorskip("httpx")
    rec = GlmOcrRecognizer(api_url="http://me:secret@127.0.0.1:9/v1", max_retries=0)
    rec.recognize(_region())
    assert "127.0.0.1:9" in rec.unreachable and "secret" not in rec.unreachable


def test_other_server_errors_still_mark_only_the_region():
    rec = _dead_server()
    with _replies(rec, *[ValueError("no content")] * 3):
        region = rec.recognize(_region())
    assert (region.status, region.text, rec.unreachable) == ("error", "", "")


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


def test_an_unreachable_fallback_leaves_the_first_read(tmp_path):
    pipe = Pipeline(detector=_LineDetector(), recognizer=_Lines(), fallback=_dead_server())
    with pytest.warns(UserWarning, match="fallback recognizer was not used: no GLM-OCR server"):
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
