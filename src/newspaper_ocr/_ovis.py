"""OvisOCR3 behind an OpenAI-compatible server (vLLM, ``mlx_vlm.server``, ...).

OvisOCR3 (ATH-MaaS/OvisOCR3, 0.8B) parses a whole page into JSON blocks
``{bbox, category, content}`` in reading order, with ``bbox`` on a 0-1000 grid.
This module holds the HTTP client, the model's own prompts and the parsing
shared by :mod:`newspaper_ocr.detectors.ovis` and
:mod:`newspaper_ocr.recognizers.ovis`.

Serve the model, e.g.::

    vllm serve ATH-MaaS/OvisOCR3 --gdn-prefill-backend triton --max-model-len 49152 \\
        --mm-processor-kwargs '{"images_kwargs":{"min_pixels":200704,"max_pixels":8294400}}'
    python -m mlx_vlm.server --model ATH-MaaS/OvisOCR3 --port 8090      # Apple Silicon

and point ``OVIS_SERVER_URL`` (or ``server_url=``) at its ``/v1`` root.
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import urllib.request
from dataclasses import dataclass

import numpy as np
from PIL import Image

DEFAULT_MODEL = "ATH-MaaS/OvisOCR3"
DEFAULT_URL = "http://127.0.0.1:8000/v1"

# The model's prompts, verbatim from the ATH-MaaS/OvisOCR3 repository (prompts/).
STRUCTURED_PROMPT = """Analyze the document structure and extract text content. Return a single JSON array in natural reading order.

Each element follows this schema:
`{"bbox": [x_min, y_min, x_max, y_max], "category": "string", "content": "string"}`

Rules:
1. The bbox coordinates are integers scaled to [0, 1000).
2. The category is exactly one of:
["abstract", "algorithm", "aside_text", "chart", "content", "display_formula", "doc_title", "figure_title", "footer", "footer_image", "footnote", "formula_number", "header", "header_image", "image", "inline_formula", "number", "paragraph_title", "reference_content", "seal", "table", "text", "vertical_text", "vision_footnote"].
3. The content formatting depends on category:
- For "footer_image", "header_image", "image", or "chart": write as an HTML image tag <img src="images/bbox_{x_min}_{y_min}_{x_max}_{y_max}.jpg" />.
- For "display_formula" or "inline_formula": write in LaTeX.
- For "table": write as a standard HTML `<table>...</table>`.
- Otherwise: write in Markdown.
4. Output must be strictly valid JSON. Properly escape quotes and special characters inside content."""

PLAIN_OCR_PROMPT = """Read all the text in the image. Directly output the content.

Rules:
1. Preserve the original text exactly without translation, paraphrasing, correction, or completion.
2. Follow the natural human reading order.
3. Output plain text only. Use spaces and line breaks only to preserve text separation and reading order.
4. Do not output Markdown, HTML, JSON, bounding boxes, category labels, explanations, or code fences."""

#: Categories whose ``content`` is an image tag, not text.
PICTURE_CATEGORIES = frozenset({"image", "chart", "header_image", "footer_image", "seal"})

#: OvisOCR3 reads up to 2880 x 2880 pixels (8.3 MP) without downscaling.
MAX_PIXELS = 2880 * 2880
#: A band read with its overlap may exceed MAX_PIXELS by this factor (a <=6%
#: linear downscale): holding every band strictly under the limit doubles the
#: band count on NewsBench broadsheets -- about one column per band, cutting
#: more stories -- for no gain in resolution worth having.
BAND_SLACK = 1.25


@dataclass
class Reply:
    text: str
    completion_tokens: int = 0
    truncated: bool = False          # stopped at max_tokens


class OvisClient:
    """Minimal OpenAI-compatible chat client for OvisOCR3 (stdlib only)."""

    def __init__(self, server_url: str | None = None, model: str = DEFAULT_MODEL,
                 timeout: float = 1800.0):
        self.url = (server_url or os.environ.get("OVIS_SERVER_URL") or DEFAULT_URL).rstrip("/")
        if not self.url.endswith("/v1"):
            self.url += "/v1"
        self.model = model
        self.timeout = timeout

    def chat(self, image: Image.Image, prompt: str, max_tokens: int) -> Reply:
        buf = io.BytesIO()
        image.convert("RGB").save(buf, "JPEG", quality=92)
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {
                    "url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}},
                {"type": "text", "text": prompt}]}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(f"{self.url}/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            out = json.load(r)
        choice = out["choices"][0]
        tokens = (out.get("usage") or {}).get("completion_tokens") or 0
        return Reply(text=choice["message"].get("content") or "", completion_tokens=tokens,
                     truncated=choice.get("finish_reason") == "length" or tokens >= max_tokens)


def parse_blocks(raw: str) -> tuple[list[dict], bool]:
    """The JSON blocks of a structured reply, and whether the JSON was whole.

    A reply cut off at the token cap still yields every block it completed:
    the array is decoded element by element, so braces inside text (LaTeX,
    ``{two}``) don't confuse it.  A whole reply that isn't a block array (or an
    object holding one) counts as not whole.
    """
    body = re.sub(r"^```(?:json)?|```$", "", raw.strip()).strip()
    try:
        recs, whole = json.loads(body), True
    except json.JSONDecodeError:
        recs, whole = _salvage(body), False
    if isinstance(recs, dict):
        if "bbox" in recs:                       # a single block
            recs = [recs]
        else:                                    # {"blocks": [...]} and the like
            recs = next((v for v in recs.values() if isinstance(v, list)), None)
    if not isinstance(recs, list):
        return [], False
    blocks = [r for r in recs if isinstance(r, dict) and isinstance(r.get("bbox"), list)
              and len(r["bbox"]) == 4 and all(isinstance(v, (int, float)) for v in r["bbox"])]
    return blocks, whole


def _salvage(body: str) -> list:
    """The complete elements of a JSON array cut off partway."""
    start = body.find("[")
    if start < 0:
        return []
    dec, out, i = json.JSONDecoder(), [], start + 1
    while i < len(body):
        while i < len(body) and body[i] in " \t\r\n,":
            i += 1
        if i >= len(body) or body[i] == "]":
            break
        try:
            obj, i = dec.raw_decode(body, i)
        except json.JSONDecodeError:
            break
        out.append(obj)
    return out


def to_pixels(bbox, x0: int, y0: int, w: int, h: int) -> tuple[int, int, int, int]:
    """A 0-1000 box inside the (x0, y0, w, h) tile, in page pixels, corners sorted.

    The model occasionally returns a box with its corners swapped (bottom above
    top); sorting keeps the region and leaves its exact place to later stages.
    """
    xs = sorted((x0 + bbox[0] / 1000 * w, x0 + bbox[2] / 1000 * w))
    ys = sorted((y0 + bbox[1] / 1000 * h, y0 + bbox[3] / 1000 * h))
    return (max(x0, round(xs[0])), max(y0, round(ys[0])),
            min(x0 + w, round(xs[1])), min(y0 + h, round(ys[1])))


def gutter_score(image: Image.Image) -> np.ndarray:
    """Per x at quarter scale: the share of rows blank across a narrow strip at x.

    Gutters, and the white beside column rules, score near 1; columns of text low.
    """
    w, h = image.size
    ink = (np.asarray(image.convert("L").resize((max(1, w // 4), max(1, h // 4)))) < 140).astype(np.int32)
    s = max(2, ink.shape[1] // 600)
    if ink.shape[1] <= 2 * s:
        return np.zeros(ink.shape[1])
    cs = np.pad(np.cumsum(ink, 1), ((0, 0), (1, 0)))
    score = ((cs[:, 2 * s:] - cs[:, :-2 * s]) == 0).mean(0)
    return np.pad(score, (s, ink.shape[1] - len(score) - s))


def band_cuts(image: Image.Image, k: int | None = None, overlap: int = 0) -> list[int]:
    """x positions cutting *image* into *k* vertical bands, each cut at the most
    gutter-like strip within 35% of a band's width of an even split.

    With *k* unset, enough bands that every band, read with *overlap* pixels
    beyond each cut, stays within :data:`MAX_PIXELS` (times :data:`BAND_SLACK`) -- possible while the page
    is shorter than about ``MAX_PIXELS / (2 * overlap)`` (bands are vertical
    strips of the full height); a taller page gets the thinnest useful bands.
    """
    w, h = image.size
    score = gutter_score(image)

    def cut(k: int) -> list[int]:
        if k <= 1:
            return [0, w]
        cuts = [0]
        for j in range(1, k):
            t, win = j * w / k / 4, 0.35 * w / k / 4
            lo, hi = max(1, int(t - win)), min(len(score) - 1, int(t + win))
            cuts.append(int(lo + np.argmax(score[lo:hi])) * 4 if hi > lo else round(j * w / k))
        return cuts + [w]

    if k is not None:
        return cut(k)
    k = max(1, math.ceil(w * h / MAX_PIXELS))
    while True:
        cuts = cut(k)
        widest = max(min(w, b + overlap) - max(0, a - overlap) for a, b in zip(cuts, cuts[1:]))
        # Stop once every crop fits -- or when nothing can: the overlap strips
        # alone are too big for the page's height, or bands would be thinner
        # than the overlap.
        if k == 1 and w * h <= MAX_PIXELS or k > 1 and widest * h <= BAND_SLACK * MAX_PIXELS \
                or 2 * overlap * h >= MAX_PIXELS or k >= w / max(1, overlap):
            return cuts
        k += 1
