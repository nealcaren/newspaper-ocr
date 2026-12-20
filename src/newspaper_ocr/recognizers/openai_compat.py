"""Region recognizer for any OpenAI-compatible chat-completions endpoint.

This is the "bring your own OCR device" backend.  It talks the OpenAI vision
chat-completions protocol, so it works unchanged against OpenAI, OpenRouter,
Together, Groq, a local vLLM/LM-Studio/Ollama server, or anything else that
speaks that API — you just point ``base_url`` at it and name a ``model``.

Unlike the built-in VLM backends (glm-ocr, lightonocr, paddleocr-vl), nothing
is downloaded or run locally: the model lives behind the endpoint, so this stays
useful as hosted models come and go.

Example
-------
>>> from newspaper_ocr import Pipeline
>>> from newspaper_ocr.recognizers.openai_compat import OpenAiCompatRecognizer
>>> rec = OpenAiCompatRecognizer(
...     base_url="https://openrouter.ai/api/v1",
...     model="openai/gpt-4o-mini",
...     api_key_env="OPENROUTER_API_KEY",
... )
>>> Pipeline(recognizer=rec, output="text").run("page.jp2")

The ``openai`` and ``openrouter`` registry presets wire up the two most common
endpoints; supply the model via ``--model`` on the CLI or ``recognizer_model=``
in :class:`~newspaper_ocr.Pipeline`.
"""
from __future__ import annotations

import base64
import io
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

from newspaper_ocr import repetition
from newspaper_ocr.errors import is_timeout
from newspaper_ocr.markup import strip_code_fences, strip_html
from newspaper_ocr.models import Region
from newspaper_ocr.recognizers.base import RegionRecognizer

#: Placeholder text written when a region exhausts its retries on a timeout.
#: Matches the other VLM backends so downstream reports can grep for it.
TIMEOUT_TEXT = "[OCR timeout]"

#: ``finish_reason`` of a read the server stopped because its output looped
#: (vLLM's per-request ``repetition_detection``). Such a read is a runaway
#: whatever its text looks like: the server cut it before the loop grew long
#: enough for :func:`newspaper_ocr.repetition.is_runaway` to see.
SERVER_LOOP_FINISH = "repetition"
#: With ``stop_loops``, a streamed read is cut once its text ends in a loop
#: (see :func:`newspaper_ocr.repetition.tail_loop`) spanning this many
#: characters and at least STOP_LOOP_REPS units: far past
#: ``repetition.LOOP_MIN_CHARS``, so real repeated content (dot leaders, ditto
#: columns) doesn't trip it.
STOP_LOOP_CHARS = 600
STOP_LOOP_REPS = 12
#: How much new text arrives between loop checks while streaming.
STOP_LOOP_CHECK_EVERY = 200

#: Default instruction sent alongside each region crop.
DEFAULT_PROMPT = (
    "Transcribe all text in this image exactly as it appears, preserving line "
    "breaks and reading order. Return only the transcribed text with no "
    "commentary, labels, or markdown fences."
)


def _settled_loop(text: str) -> bool:
    """True when *text* ends in a loop long past any real repeated content."""
    plain = strip_html(text)
    loop = repetition.tail_loop(plain)
    if loop is None:
        return False
    start, period = loop
    span = len(plain.rstrip()) - start
    return span >= STOP_LOOP_CHARS and span >= STOP_LOOP_REPS * period


class _StreamedResponse:
    """The bits of an ``httpx.Response`` ``_recognize_api`` uses, for a
    streamed read collected into one chat-completions body."""

    def __init__(self, status_code: int, text: str, body: dict | None):
        self.status_code, self.text, self._body = status_code, text, body

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}: {self.text[:200]}")

    def json(self) -> dict:
        return self._body


class OpenAiCompatRecognizer(RegionRecognizer):
    """Recognize regions via an OpenAI-compatible ``/chat/completions`` endpoint.

    Parameters
    ----------
    model:
        Model identifier passed through to the endpoint (e.g. ``"gpt-4o-mini"``
        for OpenAI, ``"openai/gpt-4o-mini"`` for OpenRouter).
    base_url:
        API root **without** the trailing ``/chat/completions`` (that path is
        appended). Defaults to OpenAI's public endpoint.
    api_key:
        Bearer token. If ``None`` (the default), it is read from the environment
        variable named by ``api_key_env`` at construction time, so keys never
        have to be hard-coded.
    api_key_env:
        Name of the environment variable to read the key from when ``api_key``
        is not given. Defaults to ``"OPENAI_API_KEY"``.
    prompt:
        Instruction sent with each image. Override to tune for a language or
        document type.
    timeout:
        Per-region wall-clock budget (seconds) handed to the HTTP client. A
        region that exhausts its retries on a timeout is left with
        :data:`TIMEOUT_TEXT` and ``status="timeout"`` rather than empty text.
    max_retries:
        Extra attempts after the first on error, timeout, or a looping response.
    max_tokens:
        Upper bound on generated tokens per region.
    token_param:
        Name of the token-limit request field. Left as ``None`` (the default) it
        auto-detects: it sends ``max_tokens`` and, if the endpoint rejects that
        with a 400 asking for ``max_completion_tokens`` (o1 / gpt-5 family),
        flips once and remembers the choice. Pass an explicit name to pin it and
        skip the probe.
    extra_headers:
        Additional HTTP headers merged into every request — handy for
        OpenRouter's optional ``HTTP-Referer`` / ``X-Title`` attribution.
    repetition_min_len / repetition_min_reps:
        Loop-detector thresholds, shared with the other VLM backends. A read
        that stopped at ``max_tokens`` with a repeated phrase also counts as a
        loop.
    concurrency:
        How many of a page's regions to send at once. The pipeline reads a
        page through :meth:`recognize_regions`, which keeps that many requests
        in flight, e.g. against one ``vllm serve`` (issue #35: 4
        client workers sending regions concurrently took GLM-OCR from 10.7 to
        4.2 s/page on an L40S).
    stop_loops:
        Stream the response and stop reading once the model is plainly looping:
        the text ends in a unit repeated over at least
        :data:`STOP_LOOP_CHARS` characters (and :data:`STOP_LOOP_REPS` times).
        Closing the stream makes a ``vllm serve`` abort the request, so a loop
        costs a few hundred tokens instead of running to ``max_tokens``. The
        read is then a runaway like any other (truncated, retried or flagged
        ``repetition``). It is a heuristic: when the model would have left the
        loop and gone on, the rest of that read is lost, and a loop's cut point
        can differ from a full read's. Off by default; the endpoint must
        support ``"stream": true`` (issue #69). Usage totals miss the tokens of
        a stopped read.

    A ``vllm serve`` (0.31+) can stop a looping read itself, so a loop no
    longer runs to ``max_tokens``: pass its ``repetition_detection`` request
    field through ``extra_body``, e.g. ``extra_body={"repetition_detection":
    {"max_pattern_size": 64, "min_pattern_size": 1, "min_count": 32}}``. A
    read the server ends that way (``finish_reason == "repetition"``) is
    treated as a loop like one the client detected (issue #69): retried
    (except at ``temperature`` 0 in ``extra_body``, where the server would stop
    it again), cut after two units of the loop its text ends in (kept whole
    if the tail isn't periodic), and flagged ``repetition``.

    Attributes
    ----------
    last_usage:
        The ``usage`` block from the most recent response, or ``None``.
    usage_totals:
        Running token/request totals across this instance. Pair with
        :meth:`cost` and the model's published per-1M-token prices to estimate
        spend — e.g. ``rec.cost(0.20, 1.20)`` for a model at $0.20/$1.20.
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        prompt: str = DEFAULT_PROMPT,
        timeout: float = 60,
        max_retries: int = 2,
        max_tokens: int = 4096,
        token_param: str | None = None,
        extra_headers: dict[str, str] | None = None,
        extra_body: dict | None = None,
        repetition_min_len: int = repetition.MIN_LEN,
        repetition_min_reps: int = repetition.MIN_REPS,
        concurrency: int = 1,
        stop_loops: bool = False,
    ):
        try:
            import httpx
        except ImportError:
            raise ImportError(
                "httpx is not installed. Install with:\n"
                "  pip install httpx\n"
                "or install the API extra:\n"
                "  pip install 'newspaper-ocr[api]'"
            )

        self.model = model
        self.base_url = base_url.rstrip("/")
        self.endpoint = f"{self.base_url}/chat/completions"
        self.api_key = api_key if api_key is not None else os.environ.get(api_key_env)
        self.api_key_env = api_key_env
        self.prompt = prompt
        self.timeout = timeout
        self.max_retries = max_retries
        self.max_tokens = max_tokens
        # Name of the token-limit field. Newer OpenAI models (o1, gpt-5 family)
        # reject "max_tokens" and require "max_completion_tokens"; older models
        # and many third-party endpoints only accept "max_tokens". Default to
        # "max_tokens" and auto-switch on the first 400 that asks for the other.
        self._token_param = token_param or "max_tokens"
        self._token_param_locked = token_param is not None
        self.extra_headers = dict(extra_headers or {})
        # Extra top-level fields merged into every request body — e.g.
        # ``{"temperature": 0}`` or OpenRouter's ``{"usage": {"include": True}}``
        # to get per-request cost accounting back in the usage block.
        self.extra_body = dict(extra_body or {})
        self.repetition_min_len = repetition_min_len
        self.repetition_min_reps = repetition_min_reps
        if concurrency < 1:
            raise ValueError(f"concurrency must be at least 1; got {concurrency}")
        self.concurrency = concurrency
        self.stop_loops = stop_loops
        # Per-thread finish flag from the last response, and a lock for the
        # usage totals, so concurrent requests don't trample each other.
        self._local = threading.local()
        self._usage_lock = threading.Lock()

        #: The ``usage`` block from the most recent response (or ``None``).
        self.last_usage: dict | None = None
        #: Running totals across every billed response this instance made.
        #: ``requests`` counts responses that reported usage; the token fields
        #: sum the corresponding ``usage`` values.
        self.usage_totals: dict[str, float] = {
            "requests": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "cached_prompt_tokens": 0,
            # Actual spend when the endpoint reports it (OpenRouter puts a
            # ``cost`` field in usage). Stays 0.0 for endpoints that don't —
            # use :meth:`cost` with published prices in that case.
            "reported_cost": 0.0,
        }

        self._client = httpx.Client(timeout=timeout)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        headers.update(self.extra_headers)
        return headers

    def _body(self, b64: str) -> dict:
        return {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{b64}"
                            },
                        },
                        {"type": "text", "text": self.prompt},
                    ],
                }
            ],
            self._token_param: self.max_tokens,
            **self.extra_body,
        }

    def _stream(self, body: dict) -> "_StreamedResponse":
        """POST *body* as a streamed request and collect it, stopping early if
        the text settles into a loop (``stop_loops``).

        Only the first choice is kept. A non-2xx response, an ``error`` event,
        or a stream that ends without a finish reason or ``[DONE]`` raises, so
        the read is retried or flagged like any failed request rather than
        passing a partial text as ``ok``.
        """
        body = {**body, "stream": True,
                "stream_options": {**(body.get("stream_options") or {}),
                                   "include_usage": True}}
        parts: list[str] = []
        size = checked = 0
        finish = usage = None
        done = False
        with self._client.stream(
            "POST", self.endpoint, headers=self._headers(), json=body
        ) as resp:
            if not 200 <= resp.status_code < 300:
                resp.read()
                return _StreamedResponse(resp.status_code, resp.text, None)
            for line in resp.iter_lines():
                if done or not line.startswith("data:"):
                    continue          # after [DONE], drain so the connection is reused
                data = line[5:].strip()
                if data == "[DONE]":
                    done = True
                    continue
                chunk = json.loads(data)
                if chunk.get("error"):
                    raise RuntimeError(f"stream error: {chunk['error']}")
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for choice in chunk.get("choices") or []:
                    if choice.get("index", 0) != 0:
                        continue
                    piece = (choice.get("delta") or {}).get("content")
                    if piece:
                        parts.append(piece)
                        size += len(piece)
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
                if size - checked >= STOP_LOOP_CHECK_EVERY:
                    checked = size
                    if _settled_loop("".join(parts)):
                        finish = "loop"   # leaving the block closes the stream
                        break
        if finish is None and not done:
            raise RuntimeError("stream ended without a finish reason")
        return _StreamedResponse(200, "", {
            "choices": [{"message": {"content": "".join(parts)},
                         "finish_reason": finish}],
            **({"usage": usage} if usage else {}),
        })

    def _recognize_api(self, image: Image.Image) -> str:
        """POST one region crop and return the model's text."""
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()

        def _post():
            body = self._body(b64)
            if self.stop_loops:
                return self._stream(body)
            return self._client.post(
                self.endpoint, headers=self._headers(), json=body
            )

        resp = _post()
        # Newer OpenAI models reject "max_tokens" and want "max_completion_tokens"
        # (and vice-versa for some endpoints). On that specific 400, flip the
        # field name once, remember it, and retry — so the switch costs one round
        # trip on the first call and nothing thereafter.
        if (
            resp.status_code == 400
            and not self._token_param_locked
            and "max_completion_tokens" in resp.text
        ):
            self._token_param = (
                "max_completion_tokens"
                if self._token_param == "max_tokens"
                else "max_tokens"
            )
            self._token_param_locked = True
            resp = _post()

        resp.raise_for_status()
        data = resp.json()
        self._record_usage(data.get("usage"))
        choice = data["choices"][0]
        # "loop": stop_loops cut a streamed read that looped (see _stream).
        self._local.hit_limit = choice.get("finish_reason") in ("length", "loop")
        # vLLM's repetition_detection request field ends a read whose output
        # tokens repeat with finish_reason "repetition" (vLLM >= 0.31).
        self._local.server_loop = choice.get("finish_reason") == SERVER_LOOP_FINISH
        # Some providers/models return content: null (empty completion) with a
        # 200; treat that as empty text rather than crashing on .strip().
        content = choice["message"].get("content")
        # GLM-OCR wraps reads in ```markdown fences and answers an empty crop
        # with only the fence (issue #75): drop fence-only lines so an empty
        # crop reads as "" (and the empty-read retry/rescue logic sees it).
        return strip_code_fences((content or "").strip()).strip()

    def _record_usage(self, usage: dict | None) -> None:
        """Accumulate the ``usage`` block from a response, if present.

        Providers vary in what they report; missing fields are treated as zero
        and unknown extras are ignored. ``cached_prompt_tokens`` is read from the
        nested ``prompt_tokens_details.cached_tokens`` that OpenAI-style
        responses use.
        """
        if not usage:
            return
        with self._usage_lock:
            self._add_usage(usage)

    def _add_usage(self, usage: dict) -> None:
        self.last_usage = usage
        self.usage_totals["requests"] += 1
        self.usage_totals["prompt_tokens"] += usage.get("prompt_tokens", 0) or 0
        self.usage_totals["completion_tokens"] += usage.get("completion_tokens", 0) or 0
        self.usage_totals["total_tokens"] += usage.get("total_tokens", 0) or 0
        details = usage.get("prompt_tokens_details") or {}
        self.usage_totals["cached_prompt_tokens"] += details.get("cached_tokens", 0) or 0
        self.usage_totals["reported_cost"] += usage.get("cost", 0) or 0

    def cost(self, input_per_mtok: float, output_per_mtok: float,
             cached_input_per_mtok: float | None = None) -> float:
        """Estimate spend so far from :attr:`usage_totals` and per-1M-token prices.

        Cached prompt tokens are billed at ``cached_input_per_mtok`` when given
        (they are otherwise counted at the full input rate). Prices are the
        published per-1M-token figures for the model.
        """
        totals = self.usage_totals
        cached = totals["cached_prompt_tokens"]
        uncached_in = totals["prompt_tokens"] - cached
        rate_in = uncached_in / 1_000_000 * input_per_mtok
        rate_cached = (
            cached / 1_000_000
            * (cached_input_per_mtok if cached_input_per_mtok is not None else input_per_mtok)
        )
        rate_out = totals["completion_tokens"] / 1_000_000 * output_per_mtok
        return rate_in + rate_cached + rate_out

    def recognize_regions(self, page_image, regions: list[Region]) -> list[Region]:
        """Read a page's regions, ``concurrency`` requests at a time."""
        if self.concurrency == 1 or len(regions) < 2:
            return [self.recognize(r) for r in regions]
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            return list(pool.map(self.recognize, regions))

    def recognize(self, region: Region) -> Region:
        looped = None  # the last read that looped: (text, stopped by the server)
        for attempt in range(self.max_retries + 1):
            self._local.hit_limit = False
            self._local.server_loop = False
            try:
                text = self._recognize_api(region.image)
            except Exception as exc:
                if attempt < self.max_retries:
                    continue
                if looped is not None:
                    break  # a looped read beats none
                timed_out = is_timeout(exc)
                region.text = TIMEOUT_TEXT if timed_out else ""
                region.status = "timeout" if timed_out else "error"
                return region

            server_loop = self._local.server_loop
            if not server_loop and not repetition.is_runaway(
                text, self.repetition_min_len, self.repetition_min_reps,
                hit_limit=self._local.hit_limit,
            ):
                if text.strip() or looped is None:
                    region.text = text
                    region.status = "ok"
                    return region
                # an empty read is no better than the earlier looped one
                if attempt < self.max_retries:
                    continue
                break
            if text.strip() or looped is None:
                looped = (text, server_loop)  # an empty loop doesn't replace a real one
            # At temperature 0 the server would stop the same read again.
            if server_loop and self.extra_body.get("temperature") == 0:
                break
            if attempt < self.max_retries:
                continue
        text, server_loop = looped
        region.text_primary = text  # the untruncated read, for auditing
        region.text = (repetition.truncate_server_loop(text) if server_loop
                       else repetition.truncate_runaway(text, self.repetition_min_len))
        region.status = "repetition"
        return region


class OpenRouterRecognizer(OpenAiCompatRecognizer):
    """:class:`OpenAiCompatRecognizer` preset for OpenRouter.

    Points ``base_url`` at OpenRouter and reads the key from
    ``OPENROUTER_API_KEY``. A subclass (rather than a lambda) so the CLI's
    ``--model`` and :class:`~newspaper_ocr.Pipeline`'s ``recognizer_model`` still
    route to ``model`` via signature introspection.
    """

    def __init__(
        self,
        model: str = "openai/gpt-4o-mini",
        base_url: str = "https://openrouter.ai/api/v1",
        api_key_env: str = "OPENROUTER_API_KEY",
        **kwargs,
    ):
        super().__init__(
            model=model, base_url=base_url, api_key_env=api_key_env, **kwargs
        )
