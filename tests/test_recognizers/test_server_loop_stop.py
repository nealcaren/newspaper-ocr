"""A read the vLLM server ends with finish_reason "repetition" (its per-request
repetition_detection) is a loop, even when the text is too short for the client's
own detector to call it one (issue #69)."""

from PIL import Image

from newspaper_ocr.models import Region
from newspaper_ocr.recognizers.glm_ocr import GlmOcrRecognizer
from newspaper_ocr.recognizers.openai_compat import OpenAiCompatRecognizer


def _region():
    return Region(bbox=None, image=Image.new("RGB", (40, 15), "white"), label="text")


class _Resp:
    status_code = 200
    text = ""

    def __init__(self, content, finish):
        self.content, self.finish = content, finish

    def raise_for_status(self):
        pass

    def json(self):
        return {"choices": [{"message": {"content": self.content}, "finish_reason": self.finish}]}


class _Client:
    def __init__(self, replies):
        self.replies = list(replies)
        self.bodies = []

    def post(self, url, headers=None, json=None):
        self.bodies.append(json)
        return _Resp(*self.replies.pop(0))


# a spaced dot leader the server stopped after 32 tokens: 64 characters, under
# repetition.LOOP_MIN_CHARS, so is_runaway alone would pass it as a clean read
SHORT_LOOP = "Thomas Somerville" + " ." * 32


def _compat(replies, **kw):
    r = OpenAiCompatRecognizer(model="m", api_key="k", **kw)
    r._client = _Client(replies)
    return r


def test_server_stopped_read_is_a_loop_after_retries():
    rec = _compat([(SHORT_LOOP, "repetition")] * 3, max_retries=2)
    out = rec.recognize(_region())
    assert out.status == "repetition"
    assert out.text_primary == SHORT_LOOP
    assert out.text.startswith("Thomas Somerville")
    assert len(rec._client.bodies) == 3


def test_server_stopped_then_clean_retry_is_ok():
    rec = _compat([(SHORT_LOOP, "repetition"), ("Thomas Somerville 23", "stop")], max_retries=1)
    out = rec.recognize(_region())
    assert out.status == "ok"
    assert out.text == "Thomas Somerville 23"


def test_same_text_with_a_normal_finish_is_ok():
    out = _compat([(SHORT_LOOP, "stop")], max_retries=0).recognize(_region())
    assert out.status == "ok"


def test_flag_does_not_leak_into_the_next_read():
    rec = _compat([(SHORT_LOOP, "repetition"), ("clean", "stop")], max_retries=0)
    assert rec.recognize(_region()).status == "repetition"
    assert rec.recognize(_region()).status == "ok"


def test_extra_body_carries_repetition_detection():
    rd = {"repetition_detection": {"max_pattern_size": 64, "min_pattern_size": 1, "min_count": 32}}
    rec = _compat([("x", "stop")], max_retries=0, extra_body=rd)
    rec.recognize(_region())
    assert rec._client.bodies[0]["repetition_detection"] == rd["repetition_detection"]


def test_glm_ocr_api_mode_treats_server_stop_as_loop():
    rec = GlmOcrRecognizer(mode="api", max_retries=0)
    rec._client = _Client([(SHORT_LOOP, "repetition")])
    out = rec.recognize(_region())
    assert out.status == "repetition"
    rec._client = _Client([(SHORT_LOOP, "stop")])
    assert rec.recognize(_region()).status == "ok"
