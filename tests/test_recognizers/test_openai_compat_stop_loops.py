"""OpenAiCompatRecognizer(stop_loops=True): streamed reads that stop once a loop settles (issue #69)."""

import itertools
import json

from PIL import Image

from newspaper_ocr import repetition
from newspaper_ocr.models import Region
from newspaper_ocr.recognizers.openai_compat import STOP_LOOP_CHARS, OpenAiCompatRecognizer


def _region():
    return Region(bbox=None, image=Image.new("RGB", (40, 15), "white"), label="text")


class _FakeStream:
    """An ``httpx`` streaming response yielding SSE lines from its owner's pieces."""

    def __init__(self, owner):
        self.owner = owner
        self.status_code = owner.status_code
        self.text = "server error" if owner.status_code >= 400 else ""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.owner.closed = True

    def read(self):
        return b""

    def iter_lines(self):
        for p in self.owner.pieces:
            self.owner.consumed += 1
            if isinstance(p, dict):          # a raw event
                yield "data: " + json.dumps(p)
                continue
            yield "data: " + json.dumps({"choices": [{"delta": {"content": p}, "finish_reason": None}]})
            yield ""
        if self.owner.truncated:
            return                           # connection dropped: no finish, no [DONE]
        yield "data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]})
        if self.owner.usage:
            yield "data: " + json.dumps({"choices": [], "usage": self.owner.usage})
        yield "data: [DONE]"


class _FakeStreamClient:
    def __init__(self, pieces, usage=None, status_code=200, truncated=False):
        self.pieces, self.usage, self.status_code = pieces, usage, status_code
        self.truncated = truncated
        self.consumed, self.closed, self.bodies = 0, False, []

    def stream(self, method, url, headers, json):
        self.bodies.append(json)
        return _FakeStream(self)

    def post(self, *a, **k):
        raise AssertionError("stop_loops must stream")


def _rec(client, **kw):
    r = OpenAiCompatRecognizer(model="m", api_key="k", stop_loops=True, max_retries=0, **kw)
    r._client = client
    return r


def test_off_by_default():
    assert OpenAiCompatRecognizer(model="m", api_key="k").stop_loops is False


def test_normal_read_streams_whole_text():
    client = _FakeStreamClient(["The quick ", "brown fox ", "jumps."])
    out = _rec(client).recognize(_region())
    assert out.text == "The quick brown fox jumps."
    assert out.status == "ok"
    assert client.bodies[0]["stream"] is True
    assert client.consumed == 3


def test_usage_recorded_from_final_chunk():
    client = _FakeStreamClient(["x"], usage={"prompt_tokens": 10, "completion_tokens": 3})
    rec = _rec(client)
    rec.recognize(_region())
    assert rec.usage_totals["completion_tokens"] == 3


def test_loop_stops_reading_early():
    head = ["Thomas Somerville, grocer, Main street. "]
    client = _FakeStreamClient(itertools.chain(head, itertools.repeat("dealer in goods, ")))  # endless
    out = _rec(client).recognize(_region())
    assert out.status == "repetition"
    assert out.text.startswith("Thomas Somerville")
    assert out.text.count("dealer in goods") == 2     # cut after two units, as truncate_runaway does
    assert client.closed
    assert client.consumed * len("dealer in goods, ") < STOP_LOOP_CHARS + 300


def test_same_text_as_a_full_read_of_the_loop():
    unit = "do do do. "
    client = _FakeStreamClient(["Smith, J.  "] + [unit] * 400)
    out = _rec(client).recognize(_region())
    assert out.text == repetition.truncate_runaway("Smith, J.  " + unit * 400)
    assert client.consumed < 400


def test_repeated_content_under_the_threshold_reads_through():
    # dot leaders are tail loops by repetition's own measure mid-read, but far
    # shorter than STOP_LOOP_CHARS: the read continues to the end
    pieces = ["Prices ", "." * 150, " $1.25\n", "Butter, per lb ", "." * 100, " 30c"]
    client = _FakeStreamClient(pieces)
    out = _rec(client).recognize(_region())
    assert out.status == "ok"
    assert out.text.endswith("30c")


def test_http_error_is_an_error_read():
    client = _FakeStreamClient([], status_code=500)
    out = _rec(client).recognize(_region())
    assert out.status == "error"


def test_error_event_mid_stream_is_an_error_not_ok():
    client = _FakeStreamClient(["partial text ", {"error": {"message": "engine died", "code": 500}}])
    out = _rec(client).recognize(_region())
    assert out.status == "error"


def test_stream_ending_without_finish_is_an_error():
    client = _FakeStreamClient(["partial text"], truncated=True)
    out = _rec(client).recognize(_region())
    assert out.status == "error"


def test_redirect_is_an_error():
    client = _FakeStreamClient([], status_code=307)
    out = _rec(client).recognize(_region())
    assert out.status == "error"


def test_only_the_first_choice_is_kept():
    ev = lambda i, t: {"choices": [{"index": i, "delta": {"content": t}, "finish_reason": None}]}
    client = _FakeStreamClient([ev(0, "Hel"), ev(1, "Wor"), ev(0, "lo"), ev(1, "ld")])
    out = _rec(client).recognize(_region())
    assert out.text == "Hello"


def test_caller_stream_options_kept():
    client = _FakeStreamClient(["x"])
    _rec(client, extra_body={"stream_options": {"continuous_usage_stats": True}}).recognize(_region())
    assert client.bodies[0]["stream_options"] == {"continuous_usage_stats": True, "include_usage": True}
