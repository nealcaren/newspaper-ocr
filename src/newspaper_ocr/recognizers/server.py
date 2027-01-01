"""Read region crops on an OCR server the way as-reocr's production does (its ``gated/ocr.py``).

A crop is a greyscale JPEG (quality 90) of a region with 12 px of page around it.  :class:`ServerReader` reads many of
them at once against an OpenAI-compatible server (GLM-OCR on vLLM: ``"Text Recognition:"``, temperature 0, one retry):

- **Bands.**  A crop taller than *band* px (1000) is read in bands, cut between two lines of print
  (:mod:`~newspaper_ocr.line_gaps`) or, where no gap is found, overlapping by *overlap* (60), and joined with
  :func:`~newspaper_ocr.chunking.merge_chunk_texts`.
- **Reply cap.**  A read can't hold more text than its crop: the reply is capped at 1 token per 40 px of crop (as
  served, before enlargement), 96 to 4096.  A loop or an invented read on a speck then ends early (Dangerous Press:
  4.4% of boxes looped, and flat 4096-token replies made reading 3-4x slower).  A read that hits the cap without
  looping is read once more at 4096, so no real text is cut short.
- **Loops.**  A band whose read runs away (:func:`~newspaper_ocr.repetition.is_runaway`) is read again in *small*-px
  strips (250, overlapping 30): lists (tax sales, prices, directories) often look like loops, and the old
  ``has_repetition`` cut 60-66% of list reads that weren't loops.  Only a strip that still loops is cut.  A band too
  short to split (unless the server stopped it: below), or whose re-read fails or comes back empty, keeps its first read, cut.
- **Enlargement.**  With *scale* > 1, each crop is enlarged that many times (Lanczos) before it is read, and bands are
  measured in enlarged px.  Dangerous Press print is ~6 px tall: GLM-OCR invents fluent text on it at 1x and rarely
  at 2x (type F1 against silver 0.803 -> 0.829 on 47 pages).

  With *stop_loops*, the server itself ends a reply once its tokens repeat that many times in a row (vLLM's
  ``repetition_detection``), rather than at the cap; the band is then read again in strips like any other loop.  Rows of dot leaders can look like
  one, so a strip it stops, or a band too short to split, is read once more without the stop.  If that fails, comes
  back empty or loops with no loop at its end to cut, the stopped read is kept, cut where its loop starts.

Each region gets its text and *flags*, one per band that needed attention: ``error:<band>`` (the read failed),
``reread:<band>`` (it looped and read cleanly in strips, or whole without the stop), ``repetition:<band>`` (still looping: cut),
``truncated:<band>`` (a strip or read hit the token limit).  :func:`implausible` is the test for invented text.

- **Doubt.**  With *unsure* set, the server is asked how likely each token was, and a region's :attr:`Read.doubt` is that
  of its least sure 10 words in a row (:func:`least_sure`); over *unsure* it is flagged ``unsure``.  A damaged spot that
  GLM-OCR filled in reads fluently, but the model was guessing there.
"""
from __future__ import annotations

import base64
import io
import json
import re
import threading
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw

from newspaper_ocr import line_gaps
from newspaper_ocr import repetition as rep
from newspaper_ocr.chunking import chunk_spans, merge_chunk_texts
from newspaper_ocr.crops import PAD, crop_jpeg, jpeg_bytes  # noqa: F401 - the first two re-exported
from newspaper_ocr.markup import strip_code_fences, strip_html, to_plain
from newspaper_ocr.verdict import CROP_PAD, IMPLAUSIBLE_CHARS_PER_PX, implausible  # noqa: F401 - re-exported

MAX_TOKENS = 4096
#: Characters searched first, by the strict rule, for the overlap of two bands (then more, where the text is dense).
SEAM_WINDOW = 160
MIN_TOKENS = 96
#: px of crop (as served) per token of reply.
PX_PER_TOKEN = 40
#: The longest run of tokens the server looks for when it stops a loop (*stop_loops*).
LOOP_TOKENS = 64
#: Words in a row that :func:`least_sure` averages over.
UNSURE_WORDS = 10


class ServerFailing(RuntimeError):
    """Too many of a batch's requests failed: the server is down or failing."""


@dataclass
class Read:
    """One region's read: its text and its flags (see the module docstring)."""
    text: str
    flags: list = field(default_factory=list)
    doubt: float | None = None                             # of its least sure words, where the reader was asked for it

    @property
    def failed(self) -> bool:
        return any(f.startswith("error:") for f in self.flags)


def least_sure(tokens: list, n: int = UNSURE_WORDS) -> float | None:
    """How unsure the model was of a reply at its worst: the highest mean of *n* words in a row (all of a shorter
    reply), each word counting minus the sum of its tokens' log-probabilities.  0 is certain; 0.7 is a coin toss on every
    word.  *tokens* are a chat reply's ``logprobs.content``; None without any words."""
    data, owner = b"", []                                  # joined as bytes: a token can hold part of a character
    for t in tokens or ():
        if t["token"].startswith("<|") and t["token"].endswith("|>"):
            continue
        b = bytes(t["bytes"]) if t.get("bytes") is not None else t["token"].encode()
        at = len(b) - len(b.lstrip())                      # on its first letter: a token can be a space and a word
        data += b
        owner += [t["logprob"] if k == at else 0.0 for k in range(len(b))]
    words = [-sum(owner[m.start():m.end()]) for m in re.finditer(rb"\S+", data)]
    if not words:
        return None
    return max(sum(words[i:i + n]) / len(words[i:i + n]) for i in range(max(1, len(words) - n + 1)))


class RecentReads:
    """The last 500 regions' reads, failed or not: how ``run`` and ``--profile`` tell a server that is down from a few
    bad crops.  *share* is the reader's ``max_error_share``."""

    def __init__(self, share: float):
        self.share, self._failed = share, deque(maxlen=500)

    def add(self, failed: bool) -> bool:
        """One more region's read; whether the reads are now failing: over *share* of them, from 20 on."""
        self._failed.append(failed)
        return len(self._failed) >= 20 and self.failed > self.share * len(self._failed)

    @property
    def failed(self) -> int:
        return sum(self._failed)

    def __len__(self) -> int:
        return len(self._failed)


def _looped(text: str, finish: str | None) -> bool:
    """Whether a read ran away: the server stopped it for that, or its text shows it."""
    return finish == "repetition" or rep.is_runaway(text, hit_limit=finish == "length")


def _cut_loop(text: str, finish: str | None) -> str:
    return rep.truncate_server_loop(text) if finish == "repetition" else rep.truncate_runaway(text)


def _cut_out(im: Image.Image, band, k: int) -> Image.Image:
    """*band* of *im* (a crop enlarged *k* times); what lies beyond a tilted end is painted as paper."""
    y0, y1, fall0, fall1 = (v * k for v in band[:4])
    top, end = max(0, y0 - (abs(fall0) + 1) // 2), min(im.height, y1 + (abs(fall1) + 1) // 2)
    out = im.crop((0, top, im.width, end))
    if fall0 or fall1:
        w, draw = out.width, ImageDraw.Draw(out)
        paper = tuple(int(v) for v in np.atleast_1d(np.percentile(np.asarray(out), 60, axis=(0, 1))))
        for y, fall, edge in ((y0 - top, fall0, -1), (y1 - top, fall1, out.height)):
            if fall:
                draw.polygon([(0, edge), (0, y - fall / 2), (w, y + fall / 2), (w, edge)], fill=paper)
    return out


class CropReader:
    """Reads crops (JPEG bytes from :func:`~newspaper_ocr.crops.crop_jpeg`) with a page model, in bands, with the reply
    capped by crop area and looping bands read again in strips.  Where the model runs is a subclass's :meth:`_request`:
    :class:`ServerReader`, or :class:`~newspaper_ocr.recognizers.local.LocalReader` in this process.

    *prompt* is the text sent with each image.  *plain* passes reads through :func:`~newspaper_ocr.markup.to_plain`
    (a page model that answers in Markdown or HTML).  *concurrency* is the number of requests kept in flight.
    """

    def __init__(self, prompt: str = "Text Recognition:", scale: int = 1, band: int = 1000, overlap: int = 60,
                 small: int = 250, small_overlap: int = 30, concurrency: int = 192, plain: bool = False,
                 max_error_share: float = 0.05, unsure: float = 0.0):
        if scale < 1 or int(scale) != scale:
            raise ValueError(f"scale must be a whole number >= 1; got {scale!r}")
        if not (band > overlap >= 0 and small > small_overlap >= 0):
            raise ValueError("band and small must be positive and larger than their overlaps")
        self.prompt, self.scale = prompt, int(scale)
        self.band, self.overlap, self.small, self.small_overlap = band, overlap, small, small_overlap
        self.concurrency, self.plain = concurrency, plain
        self.max_error_share, self.unsure = max_error_share, unsure
        self._doubts = threading.local()                   # .seen: least_sure of each request of the band being read

    @staticmethod
    def settings_of(profile) -> dict:
        """The settings a :class:`~newspaper_ocr.profiles.Profile` has for any reader (with ``scale="auto"`` each
        page brings its own)."""
        return dict(prompt=profile.prompt, scale=1 if profile.scale == "auto" else profile.scale, band=profile.band,
                    overlap=profile.overlap, small=profile.small, small_overlap=profile.small_overlap)

    def _request(self, jpeg: bytes, max_tokens: int) -> tuple[str, str | None]:
        """One image read once: (text, why it stopped: "stop", "length" at *max_tokens*, "repetition" where the server
        stopped a loop, or "error: ...")."""
        raise NotImplementedError

    def clean(self, text: str) -> str:
        text = strip_code_fences(text or "").strip()
        if self.plain:
            text = to_plain(text).strip()
        return text

    def max_tokens_for(self, jpeg: bytes, scale: int | None = None) -> int:
        """The reply cap for a crop: 1 token per 40 px of it as served (an enlarged crop counts its px before
        enlargement), 96 to 4096."""
        try:
            w, h = Image.open(io.BytesIO(jpeg)).size
        except Exception:  # noqa: BLE001
            return MAX_TOKENS
        k = self.scale if scale is None else scale
        return max(MIN_TOKENS, min(MAX_TOKENS, w * h // (PX_PER_TOKEN * k * k)))

    def read(self, jpeg: bytes, scale: int | None = None, stop: bool = True) -> tuple[str, str | None]:
        """One crop -> (raw text, finish_reason), with the reply cap; a read that hits it without running away is
        read again at 4096 (a failed retry keeps the capped read).  Without *stop*, the server isn't asked to end a
        loop (*stop_loops*)."""
        cap = self.max_tokens_for(jpeg, scale)
        how = {} if stop else {"stop": False}              # only a reader that can stop loops is told not to
        text, finish = self._request(jpeg, cap, **how)
        if finish == "length" and cap < MAX_TOKENS and not rep.is_runaway(self.clean(text), hit_limit=True):
            t2, f2 = self._request(jpeg, MAX_TOKENS, **how)
            if not (f2 and f2.startswith("error")):
                text, finish = t2, f2
        return text, finish

    # --- bands and strips ----------------------------------------------------------------------------------------

    def spans(self, crop: bytes, scale: int | None = None) -> list:
        """The :class:`~newspaper_ocr.line_gaps.Band` s a crop is read in, in its px before enlargement, or [None]: all
        of it."""
        k = self.scale if scale is None else scale
        im = Image.open(io.BytesIO(crop))
        if im.height * k <= self.band:
            return [None]
        return line_gaps.bands(np.asarray(im.convert("L")), self.band // k, self.overlap // k)

    def band_jpeg(self, crop: bytes, span, scale: int | None = None) -> bytes:
        """The JPEG read for a band of *crop* (all of it with span None): enlarged when *scale* > 1 (grey, Lanczos,
        quality 90); otherwise the crop itself, or the band re-encoded at quality 92."""
        k = self.scale if scale is None else scale
        if k == 1 and span is None:
            return crop
        im = Image.open(io.BytesIO(crop))
        if k > 1:
            im = im.convert("L")
            im = im.resize((im.width * k, im.height * k), Image.LANCZOS)
        return jpeg_bytes(im if span is None else _cut_out(im, span, k), 90 if k > 1 else 92)

    def bands(self, crop: bytes) -> list[bytes]:
        """The JPEGs a crop is read as."""
        return [self.band_jpeg(crop, s) for s in self.spans(crop)]

    def _with_doubt(self, read, *a):
        """What *read* gives, and the highest doubt among the requests it made (None: not asked for)."""
        self._doubts.seen = seen = []
        return read(*a), max(seen, default=None)

    def _read_band(self, crop: bytes, span, scale):
        return self.read(self.band_jpeg(crop, span, scale), scale)

    def _reread_band(self, crop: bytes, span, scale, stopped: str | None = None):
        """A looping band read again: in strips, or, where it is too short for them and the server stopped it (its text
        then is *stopped*), whole without the stop.  As :meth:`strip_reread`."""
        jpeg = self.band_jpeg(crop, span, scale)
        res = self.strip_reread(jpeg, scale)
        return self._unstopped(jpeg, scale, stopped) if res is None and stopped is not None else res

    def _unstopped(self, jpeg: bytes, scale: int | None, stopped: str) -> tuple[str, str]:
        """An image whose read the server stopped at the text *stopped*, read without the stop: (text, status) as
        :meth:`strip_reread`.  "error" or "empty": nothing better than *stopped*, cut right where its loop starts."""
        text, finish = self.read(jpeg, scale, stop=False)
        if finish and finish.startswith("error"):
            return "", "error"
        text = self.clean(text)
        bare = strip_html(text).rstrip()
        if not re.search(r"\w", bare):                     # nothing, or markup alone
            return "", "empty"
        if self._loops_on(bare, strip_html(stopped)):
            cut = rep.truncate_server_loop(text)
            return ("", "empty") if cut == text.strip() else (cut, "loop")       # uncut: its loop is inside markup
        if rep.is_runaway(text, hit_limit=finish == "length"):
            return "", "empty"                             # no loop at its end to cut: a cut elsewhere takes real text
        return text, "length" if finish == "length" else "ok"

    @staticmethod
    def _loops_on(text: str, stopped: str) -> bool:
        """Whether *text* ends in a loop: the one *stopped* ends in, however few times, or any that would pass for one in
        :func:`~newspaper_ocr.repetition.tail_loop`, at any length the server looks for."""
        tail, was = rep._server_tail(text), rep._server_tail(stopped)
        if tail is None:
            return False
        start, period = tail
        if len(text) - start >= max(rep.LOOP_MIN_REPS * period, rep.LOOP_MIN_CHARS):
            return True
        return was is not None and was[1] == period and text[start:start + period] in stopped[was[0]:was[0] + 2 * period]

    def strip_reread(self, jpeg: bytes, scale: int | None = None):
        """A band whose read ran away, read again in strips: (text, status), status "ok", "loop" (a strip still ran
        away and was cut), "length" (a strip hit the token limit), "error" (a strip's read failed) or "empty"; None
        when the band is too short to split."""
        img = Image.open(io.BytesIO(jpeg))
        if img.height <= self.small:
            return None
        parts, at, status = [], [], "ok"
        seen = getattr(self._doubts, "seen", [])
        for y0, y1 in chunk_spans(img.height, self.small, self.small_overlap):
            strip, start = jpeg_bytes(img.crop((0, y0, img.width, y1)), 92), len(seen)
            t, f = self.read(strip, scale)
            if f and f.startswith("error"):
                return "", "error"
            t, how = self.clean(t), "length" if f == "length" else "ok"
            if f == "repetition":
                mid = len(seen)
                again, how = self._unstopped(strip, scale, t)
                if how in ("error", "empty"):              # the stopped read, cut; only the doubt of the one kept counts
                    t, how = _cut_loop(t, f), "loop"
                    del seen[mid:]
                else:
                    t = again
                    del seen[start:mid]
            elif _looped(t, f):
                t, how = _cut_loop(t, f), "loop"
            if how == "loop" or status == "ok":
                status = how
            if t:
                parts.append(t)
                at.append((y0, y1))
        text = merge_chunk_texts(parts, spans=at, strict_window=SEAM_WINDOW)
        return (text, status) if text.strip() else ("", "empty")

    @staticmethod
    def _join(bands: list, texts: list[str], flags: list[str]) -> str:
        """A region's text from its bands'.  A sentence runs on across a cut unless either band was read badly
        (failed, looped or cut short; not where it was only ``unsure``)."""
        bad = {int(f.split(":")[1]) for f in flags if ":" in f}
        cuts = {j for j in range(1, len(bands)) if bands[j].cut and not {j - 1, j} & bad}
        return merge_chunk_texts(texts, spans=[b[:2] for b in bands], strict_window=SEAM_WINDOW, cuts=cuts)

    # --- many regions --------------------------------------------------------------------------------------------

    def read_all(self, crops: list[bytes], executor: ThreadPoolExecutor | None = None,
                 scales: list[int] | None = None, max_error_share: float | None = None) -> list[Read]:
        """Read every crop (regions of any number of pages), *concurrency* requests in flight: one :class:`Read`
        each, in order.  Bands are cut (and enlarged) in the request threads, so only the crops are held.  Raises
        :class:`ServerFailing` when more than *max_error_share* of the requests failed (a dead server's empty reads
        must not pass for done).  An *executor* passed in must not be one whose threads are calling this.
        *scales* gives each crop its own enlargement (default: the reader's *scale* for all)."""
        own = executor is None
        ex = executor or ThreadPoolExecutor(self.concurrency)
        try:
            keys, futs, kept = [], [], {}
            bands = []
            for i, c in enumerate(crops):
                k = self.scale if scales is None else int(scales[i])
                spans = self.spans(c, k)
                bands.append(spans)
                for j, span in enumerate(spans):
                    keys.append((i, j))
                    futs.append(ex.submit(self._with_doubt, self._read_band, c, span, k))
                    kept[i, j] = (c, span, k)
            texts, flags, retry, doubt = {}, [[] for _ in crops], {}, {}
            for k, f in zip(keys, futs):
                (text, finish), doubt[k] = f.result()
                text = self.clean(text)
                if finish and finish.startswith("error"):
                    flags[k[0]].append(f"error:{k[1]}")
                elif _looped(text, finish):
                    retry[k] = ex.submit(self._with_doubt, self._reread_band, *kept.pop(k), *([text] if finish == "repetition" else []))
                    text = _cut_loop(text, finish)              # kept if the band can't be re-read
                elif finish == "length":
                    flags[k[0]].append(f"truncated:{k[1]}")
                texts[k] = text
                kept.pop(k, None)
            for k, f in retry.items():
                res, again = f.result()
                if res is None or res[1] in ("error", "empty"):
                    if res is not None and res[1] == "error":
                        flags[k[0]].append(f"error:{k[1]}")
                    flags[k[0]].append(f"repetition:{k[1]}")
                    continue
                (texts[k], status), doubt[k] = res, again
                flags[k[0]].append(f"repetition:{k[1]}" if status == "loop" else f"reread:{k[1]}")
                if status == "length":
                    flags[k[0]].append(f"truncated:{k[1]}")
            share = self.max_error_share if max_error_share is None else max_error_share
            n_err = sum(1 for fl in flags for f in fl if f.startswith("error"))
            if n_err > share * max(1, len(keys)):
                raise ServerFailing(f"{n_err} of {len(keys)} requests failed (> {share:.0%})")
            worst = [max((d for j in range(len(at)) if (d := doubt[i, j]) is not None), default=None)
                     for i, at in enumerate(bands)]
            for fl, d in zip(flags, worst):
                if self.unsure and d is not None and round(d, 3) > self.unsure:         # as the page has it
                    fl.append("unsure")
            return [Read(texts[i, 0] if len(at) == 1 else self._join(at, [texts[i, j] for j in range(len(at))], flags[i]),
                         flags[i], worst[i]) for i, at in enumerate(bands)]
        finally:
            if own:
                ex.shutdown()


class ServerReader(CropReader):
    """A :class:`CropReader` on an OpenAI-compatible chat server.  *url* is the server's base
    (``http://host:port/v1``); *model* its served model name; the rest are :class:`CropReader`'s settings."""

    def __init__(self, url: str = "http://localhost:8000/v1", model: str = "glm-ocr",
                 prompt: str = "Text Recognition:", scale: int = 1, band: int = 1000, overlap: int = 60,
                 small: int = 250, small_overlap: int = 30, concurrency: int = 192, timeout: float = 300,
                 plain: bool = False, max_error_share: float = 0.05, unsure: float = 0.0, stop_loops: int = 0):
        super().__init__(prompt, scale, band, overlap, small, small_overlap, concurrency, plain, max_error_share, unsure)
        self.url = url.rstrip("/") + "/chat/completions"
        self.model, self.timeout, self.stop_loops = model, timeout, stop_loops
        self._count = threading.Lock()
        self.in_flight = 0                                 # requests sent and not yet answered

    @classmethod
    def of(cls, profile, url: str = "http://localhost:8000/v1") -> "ServerReader":
        """The reader with *profile*'s settings."""
        return cls(url, model=profile.model, concurrency=profile.concurrency, unsure=profile.unsure,
                   stop_loops=profile.stop_loops, **cls.settings_of(profile))

    def _post(self, body: dict) -> dict:
        req = urllib.request.Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def _request(self, jpeg: bytes, max_tokens: int, stop: bool = True) -> tuple[str, str | None]:
        """One crop -> (text, finish_reason); ("", "error: ...") after two failures.  *stop*: see :meth:`read`."""
        body = {"model": self.model, "temperature": 0.0, "max_tokens": max_tokens, "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}},
            *([{"type": "text", "text": self.prompt}] if self.prompt else [])]}]}
        if self.unsure:
            body.update(logprobs=True, top_logprobs=0)     # ~4% more reading time; alternatives cost far more
        if self.stop_loops and stop:
            body["repetition_detection"] = {"max_pattern_size": LOOP_TOKENS, "min_pattern_size": 1,
                                            "min_count": self.stop_loops}
        err = None
        with self._count:
            self.in_flight += 1
        try:
            for _ in range(2):
                try:
                    c = self._post(body)["choices"][0]
                    if self.unsure:
                        d = least_sure((c.get("logprobs") or {}).get("content"))
                        if d is not None and hasattr(self._doubts, "seen"):
                            self._doubts.seen.append(d)
                    finish = c.get("finish_reason")
                    if finish == "repetition" and "repetition_detection" not in body:
                        finish = "stop"                    # not asked for: a read like any other
                    return c["message"]["content"] or "", finish
                except Exception as e:  # noqa: BLE001
                    err = repr(e)[:200]
            return "", "error: " + str(err)
        finally:
            with self._count:
                self.in_flight -= 1
