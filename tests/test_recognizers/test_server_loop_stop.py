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


def test_short_server_loop_cut_after_two_units():
    out = _compat([(SHORT_LOOP, "repetition")], max_retries=0).recognize(_region())
    assert out.text == "Thomas Somerville . ."


def test_repeated_text_before_a_short_loop_is_kept():
    # truncate_repetition would cut at the page's most repeated phrase, well
    # before the loop; the server's loop is cut at its own start instead
    text = "Public sale to be held at noon.\n" * 4 + "UNIQUE LOT 47 sold for $356.50." + " ." * 32
    out = _compat([(text, "repetition")], max_retries=0).recognize(_region())
    assert "UNIQUE LOT 47 sold for $356.50." in out.text
    assert out.text.count("Public sale") == 4


def test_tail_not_periodic_in_characters_is_kept_whole():
    text = "A list of names and places, nothing periodic at the end"
    out = _compat([(text, "repetition")], max_retries=0).recognize(_region())
    assert out.status == "repetition"
    assert out.text == text


def test_no_retry_of_a_server_stop_at_temperature_zero():
    rec = _compat([(SHORT_LOOP, "repetition")] * 3, max_retries=2, extra_body={"temperature": 0})
    assert rec.recognize(_region()).status == "repetition"
    assert len(rec._client.bodies) == 1


def test_looped_read_kept_when_the_retry_errors():
    class _Then(_Client):
        def post(self, url, headers=None, json=None):
            self.bodies.append(json)
            if len(self.bodies) > 1:
                raise RuntimeError("connection reset")
            return _Resp(SHORT_LOOP, "repetition")

    rec = OpenAiCompatRecognizer(model="m", api_key="k", max_retries=1)
    rec._client = _Then([])
    out = rec.recognize(_region())
    assert out.status == "repetition"
    assert out.text_primary == SHORT_LOOP


def test_glm_flags_are_per_thread():
    import threading
    rec = GlmOcrRecognizer(mode="api", max_retries=0)
    gate = threading.Barrier(2)

    class _ByThread:
        def post(self, url, json=None, **kw):
            loop = threading.current_thread().name == "loop"
            return _Resp(SHORT_LOOP if loop else "clean", "repetition" if loop else "stop")

    rec._client = _ByThread()
    real = rec._recognize_api

    def api(image):
        text = real(image)
        gate.wait()          # both responses parsed before either is classified
        return text

    rec._recognize_api = api
    out = {}
    ts = [threading.Thread(name=n, target=lambda n=n: out.__setitem__(n, rec.recognize(_region())))
          for n in ("loop", "clean")]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert out["loop"].status == "repetition"
    assert out["clean"].status == "ok"


def test_glm_null_content_is_retried_as_before():
    rec = GlmOcrRecognizer(mode="api", max_retries=1)
    rec._client = _Client([(None, "stop"), ("clean", "stop")])
    out = rec.recognize(_region())
    assert out.status == "ok" and out.text == "clean"


def test_long_loop_cut_at_its_own_unit_not_a_shorter_suffix():
    text = "First line" + " Greenwich . . ." * 32
    out = _compat([(text, "repetition")], max_retries=0).recognize(_region())
    assert out.text.count("Greenwich") == 2


def test_empty_retry_does_not_replace_a_looped_read():
    rec = _compat([(SHORT_LOOP, "repetition"), ("", "stop")], max_retries=1)
    out = rec.recognize(_region())
    assert out.status == "repetition"
    assert out.text_primary == SHORT_LOOP


def test_glm_empty_retry_does_not_replace_a_looped_read():
    rec = GlmOcrRecognizer(mode="api", max_retries=1)
    rec._client = _Client([(SHORT_LOOP, "repetition"), ("", "stop")])
    out = rec.recognize(_region())
    assert out.status == "repetition"


def test_empty_looped_retry_does_not_replace_a_real_one():
    for rec in (_compat([(SHORT_LOOP, "repetition"), ("\n" * 32, "repetition")], max_retries=1),
                GlmOcrRecognizer(mode="api", max_retries=1)):
        if isinstance(rec, GlmOcrRecognizer):
            rec._client = _Client([(SHORT_LOOP, "repetition"), ("\n" * 32, "repetition")])
        out = rec.recognize(_region())
        assert out.status == "repetition"
        assert out.text_primary == SHORT_LOOP


def test_whole_text_loop_is_cut_quickly():
    import time
    from newspaper_ocr import repetition
    t = time.perf_counter()
    assert repetition.truncate_server_loop("x" * 16384) == "xx"
    assert time.perf_counter() - t < 0.05


def test_default_request_has_no_repetition_detection():
    rec = _compat([("x", "stop")], max_retries=0)
    rec.recognize(_region())
    assert "repetition_detection" not in rec._client.bodies[0]
