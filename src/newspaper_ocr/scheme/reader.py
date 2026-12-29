"""Read region crops on an OCR server the way as-reocr's production does (its ``gated/ocr.py``).

A crop is a greyscale JPEG (quality 90) of a region with 12 px of page around it.  :class:`ServerReader` reads many of
them at once against an OpenAI-compatible server (GLM-OCR on vLLM: ``"Text Recognition:"``, temperature 0, one retry):

- **Bands.**  A crop taller than *band* px (1000) is read in bands overlapping by *overlap* (60) and joined with
  :func:`~newspaper_ocr.chunking.merge_chunk_texts`.
- **Reply cap.**  A read can't hold more text than its crop: the reply is capped at 1 token per 40 px of crop (as
  served, before enlargement), 96 to 4096.  A loop or an invented read on a speck then ends early (Dangerous Press:
  4.4% of boxes looped, and flat 4096-token replies made reading 3-4x slower).  A read that hits the cap without
  looping is read once more at 4096, so no real text is cut short.
- **Loops.**  A band whose read runs away (:func:`~newspaper_ocr.repetition.is_runaway`) is read again in *small*-px
  strips (250, overlapping 30): lists (tax sales, prices, directories) often look like loops, and the old
  ``has_repetition`` cut 60-66% of list reads that weren't loops.  Only a strip that still loops is cut.  A band too
  short to split, or whose re-read fails or comes back empty, keeps its first read, cut.
- **Enlargement.**  With *scale* > 1, each crop is enlarged that many times (Lanczos) before it is read, and bands are
  measured in enlarged px.  Dangerous Press print is ~6 px tall: GLM-OCR invents fluent text on it at 1x and rarely
  at 2x (type F1 against silver 0.803 -> 0.829 on 47 pages).

Each region gets its text and *flags*, one per band that needed attention: ``error:<band>`` (the read failed),
``reread:<band>`` (it looped and the strips read cleanly), ``repetition:<band>`` (still looping: cut),
``truncated:<band>`` (a strip or read hit the token limit).  :func:`implausible` is the test for invented text.
"""
from __future__ import annotations

import base64
import io
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from PIL import Image

from newspaper_ocr import repetition as rep
from newspaper_ocr.chunking import chunk_spans, merge_chunk_texts

#: GLM-OCR wraps the read of an empty crop in a ```markdown fence.
FENCE = re.compile(r"^```[a-z]*[ \t]*$\n?", re.M)
#: px of page around a region in its crop.
PAD = 12
MAX_TOKENS = 4096
MIN_TOKENS = 96
#: px of crop (as served) per token of reply.
PX_PER_TOKEN = 40
#: Region text over this many characters per px of its padded crop is invented (status "implausible").
IMPLAUSIBLE_CHARS_PER_PX = 0.03


def crop_jpeg(page: Image.Image, box, pad: int = PAD, mask=(), quality: int = 90,
              pad_frac: float | None = None, neighbours=()) -> bytes:
    """A region's crop as read: *box* (x0, y0, x1, y1) with *pad* px of page around it (inside the page), grey,
    JPEG.  Boxes in *mask* (page px) are whited out in it (an article's own headlines inside its article box).
    With *pad_frac*, the pad above and below is at most that share of the box's height (a 16-px one-line heading
    gets 8 px, not 12, so the body line under it stays out of its crop); the pad at the sides stays *pad*.
    Boxes in *neighbours* (other regions) are whited out where they fall in the pad, never inside *box* itself,
    so the crop keeps its white margin but can't show the next region's first line."""
    from PIL import ImageDraw
    py = pad if pad_frac is None else min(pad, round(pad_frac * (int(box[3]) - int(box[1]))))
    bx = (max(0, int(box[0]) - pad), max(0, int(box[1]) - py),
          min(page.width, int(box[2]) + pad), min(page.height, int(box[3]) + py))
    c = page.crop(bx).convert("L")
    if neighbours:
        own = (int(box[0]) - bx[0], int(box[1]) - bx[1], int(box[2]) - bx[0], int(box[3]) - bx[1])
        inside = c.crop(own)                         # the region itself, put back after: only the pad is masked
        draw = ImageDraw.Draw(c)
        for h in neighbours:
            x0, y0 = max(h[0], bx[0]) - bx[0], max(h[1], bx[1]) - bx[1]
            x1, y1 = min(h[2], bx[2]) - bx[0], min(h[3], bx[3]) - bx[1]
            if x1 > x0 and y1 > y0:
                draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=255)
        c.paste(inside, own[:2])
    if mask:
        draw = ImageDraw.Draw(c)
        for h in mask:
            x0, y0 = max(h[0], bx[0]) - bx[0], max(h[1], bx[1]) - bx[1]
            x1, y1 = min(h[2], bx[2]) - bx[0], min(h[3], bx[3]) - bx[1]
            if x1 > x0 and y1 > y0:
                draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=255)
    buf = io.BytesIO()
    c.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def implausible(text: str, box, pad: int = PAD) -> bool:
    """Whether *text* is more than a region's crop can hold (20+ characters, over 0.03 per px of the crop with *pad*
    px each side): GLM-OCR invented it, mostly on speck-sized boxes."""
    t = (text or "").strip()
    area = (box[2] - box[0] + 2 * pad) * (box[3] - box[1] + 2 * pad)
    return len(t) >= 20 and len(t) / max(1, area) > IMPLAUSIBLE_CHARS_PER_PX


class ServerFailing(RuntimeError):
    """Too many of a batch's requests failed: the server is down or failing."""


@dataclass
class Read:
    """One region's read: its text and its flags (see the module docstring)."""
    text: str
    flags: list = field(default_factory=list)

    @property
    def failed(self) -> bool:
        return any(f.startswith("error:") for f in self.flags)


def _jpeg(img: Image.Image, quality: int) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


class ServerReader:
    """Reads crops (JPEG bytes from :func:`crop_jpeg`) on an OpenAI-compatible chat server.

    *url* is the server's base (``http://host:port/v1``); *model* its served model name; *prompt* the text sent with
    each image.  *plain* passes reads through :func:`~newspaper_ocr.markup.to_plain` (a page model that answers in
    Markdown or HTML).  *concurrency* is the number of requests kept in flight.
    """

    def __init__(self, url: str = "http://localhost:8000/v1", model: str = "glm-ocr",
                 prompt: str = "Text Recognition:", scale: int = 1, band: int = 1000, overlap: int = 60,
                 small: int = 250, small_overlap: int = 30, concurrency: int = 192, timeout: float = 300,
                 plain: bool = False, max_error_share: float = 0.05):
        if scale < 1 or int(scale) != scale:
            raise ValueError(f"scale must be a whole number >= 1; got {scale!r}")
        if not (band > overlap >= 0 and small > small_overlap >= 0):
            raise ValueError("band and small must be positive and larger than their overlaps")
        self.url = url.rstrip("/") + "/chat/completions"
        self.model, self.prompt, self.scale = model, prompt, int(scale)
        self.band, self.overlap, self.small, self.small_overlap = band, overlap, small, small_overlap
        self.concurrency, self.timeout, self.plain = concurrency, timeout, plain
        self.max_error_share = max_error_share
        import threading
        self._count = threading.Lock()
        self.in_flight = 0                                 # requests sent and not yet answered

    # --- one request ---------------------------------------------------------------------------------------------

    def _post(self, body: dict) -> dict:
        req = urllib.request.Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def _request(self, jpeg: bytes, max_tokens: int) -> tuple[str, str | None]:
        """One crop -> (text, finish_reason); ("", "error: ...") after two failures."""
        body = {"model": self.model, "temperature": 0.0, "max_tokens": max_tokens, "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}},
            {"type": "text", "text": self.prompt}]}]}
        err = None
        with self._count:
            self.in_flight += 1
        try:
            for _ in range(2):
                try:
                    c = self._post(body)["choices"][0]
                    return c["message"]["content"] or "", c.get("finish_reason")
                except Exception as e:  # noqa: BLE001
                    err = repr(e)[:200]
            return "", "error: " + str(err)
        finally:
            with self._count:
                self.in_flight -= 1

    def clean(self, text: str) -> str:
        text = FENCE.sub("", text or "").strip()
        if self.plain:
            from newspaper_ocr.markup import to_plain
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

    def read(self, jpeg: bytes, scale: int | None = None) -> tuple[str, str | None]:
        """One crop -> (raw text, finish_reason), with the reply cap; a read that hits it without running away is
        read again at 4096 (a failed retry keeps the capped read)."""
        cap = self.max_tokens_for(jpeg, scale)
        text, finish = self._request(jpeg, cap)
        if finish == "length" and cap < MAX_TOKENS and not rep.is_runaway(self.clean(text), hit_limit=True):
            t2, f2 = self._request(jpeg, MAX_TOKENS)
            if not (f2 and f2.startswith("error")):
                text, finish = t2, f2
        return text, finish

    # --- bands and strips ----------------------------------------------------------------------------------------

    def spans(self, crop: bytes, scale: int | None = None) -> list:
        """The bands a crop is read in, as (y0, y1) of it (enlarged px when *scale* > 1), or [None]: all of it."""
        h = Image.open(io.BytesIO(crop)).height * (self.scale if scale is None else scale)
        return list(chunk_spans(h, self.band, self.overlap)) if h > self.band else [None]

    def band_jpeg(self, crop: bytes, span, scale: int | None = None) -> bytes:
        """The JPEG read for a band of *crop* (all of it with span None): enlarged when *scale* > 1 (grey, Lanczos,
        quality 90); otherwise the crop itself, or the band re-encoded at quality 92."""
        k = self.scale if scale is None else scale
        if k > 1:
            im = Image.open(io.BytesIO(crop)).convert("L")
            im = im.resize((im.width * k, im.height * k), Image.LANCZOS)
            return _jpeg(im if span is None else im.crop((0, span[0], im.width, span[1])), 90)
        if span is None:
            return crop
        im = Image.open(io.BytesIO(crop))
        return _jpeg(im.crop((0, span[0], im.width, span[1])), 92)

    def bands(self, crop: bytes) -> list[bytes]:
        """The JPEGs a crop is read as."""
        return [self.band_jpeg(crop, s) for s in self.spans(crop)]

    def _read_band(self, crop: bytes, span, scale):
        return self.read(self.band_jpeg(crop, span, scale), scale)

    def _reread_band(self, crop: bytes, span, scale):
        return self.strip_reread(self.band_jpeg(crop, span, scale), scale)

    def strip_reread(self, jpeg: bytes, scale: int | None = None):
        """A band whose read ran away, read again in strips: (text, status), status "ok", "loop" (a strip still ran
        away and was cut), "length" (a strip hit the token limit), "error" (a strip's read failed) or "empty"; None
        when the band is too short to split."""
        img = Image.open(io.BytesIO(jpeg))
        if img.height <= self.small:
            return None
        parts, status = [], "ok"
        for y0, y1 in chunk_spans(img.height, self.small, self.small_overlap):
            t, f = self.read(_jpeg(img.crop((0, y0, img.width, y1)), 92), scale)
            if f and f.startswith("error"):
                return "", "error"
            t = self.clean(t)
            if rep.is_runaway(t, hit_limit=f == "length"):
                t, status = rep.truncate_runaway(t), "loop"
            elif f == "length" and status == "ok":
                status = "length"
            parts.append(t)
        text = merge_chunk_texts([p for p in parts if p])
        return (text, status) if text.strip() else ("", "empty")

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
            nbands = []
            for i, c in enumerate(crops):
                k = self.scale if scales is None else int(scales[i])
                spans = self.spans(c, k)
                nbands.append(len(spans))
                for j, span in enumerate(spans):
                    keys.append((i, j))
                    futs.append(ex.submit(self._read_band, c, span, k))
                    kept[i, j] = (c, span, k)
            texts, flags, retry = {}, [[] for _ in crops], {}
            for k, f in zip(keys, futs):
                text, finish = f.result()
                text = self.clean(text)
                if finish and finish.startswith("error"):
                    flags[k[0]].append(f"error:{k[1]}")
                elif rep.is_runaway(text, hit_limit=finish == "length"):
                    retry[k] = ex.submit(self._reread_band, *kept.pop(k))
                    text = rep.truncate_runaway(text)           # kept if the band can't be re-read
                elif finish == "length":
                    flags[k[0]].append(f"truncated:{k[1]}")
                texts[k] = text
                kept.pop(k, None)
            for k, f in retry.items():
                res = f.result()
                if res is None or res[1] in ("error", "empty"):
                    if res is not None and res[1] == "error":
                        flags[k[0]].append(f"error:{k[1]}")
                    flags[k[0]].append(f"repetition:{k[1]}")
                    continue
                texts[k], status = res
                flags[k[0]].append(f"repetition:{k[1]}" if status == "loop" else f"reread:{k[1]}")
                if status == "length":
                    flags[k[0]].append(f"truncated:{k[1]}")
            share = self.max_error_share if max_error_share is None else max_error_share
            n_err = sum(1 for fl in flags for f in fl if f.startswith("error"))
            if n_err > share * max(1, len(keys)):
                raise ServerFailing(f"{n_err} of {len(keys)} requests failed (> {share:.0%})")
            return [Read(merge_chunk_texts([texts[i, j] for j in range(nbands[i])]), flags[i])
                    for i in range(len(crops))]
        finally:
            if own:
                ex.shutdown()
