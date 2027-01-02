"""Drop Tesseract words that are only a smudge, a speck or a column rule.

Tesseract reads marks as letters: a column rule comes out as ``|`` or ``l``, a
speck as ``.`` or ``'``.  Its trainer refuses examples without text, so a model
can't be taught that a lone mark says nothing.  :func:`drop_stray_marks` looks
at each word Tesseract placed (``Region.read_words``) and at the ink under it,
and drops

* a word with no letter or digit, unless it is one of ``KEEP`` (``&``, ``$``,
  fractions, rows of dots), stands between two words, or is a dash beside one;
* a word Tesseract is less than sure of, when all the ink under it is a line or
  a speck.

docs/guide.md has what it drops and loses on 72 held-out pages.  The ink and the
type size are measured on the whole page: on single crops of the tuning pages it
lost 20 times as many good words.  Only the dropped words are cut from Tesseract's
text; its spacing stays.
"""
from __future__ import annotations

import re

import cv2
import numpy as np

from newspaper_ocr.models import PageLayout
from newspaper_ocr.print_size import ink_mask

_DASH = re.compile(r"[-–—~_=]+")
KEEP = re.compile(r"[&$½¼¾]|^\.{2,}$")
#: A word is judged by its ink only below this Tesseract confidence (0-100), by model; 101 is always.
CUTOFF = {"news_alto_fast": 101.0, "news_combo_fast": 90.0, "eng": 96.0}
DEFAULT_CUTOFF = 90.0
#: Type height (px) assumed on a page with no word of three letters.
DEFAULT_HEIGHT = 18.0


def _has_text(text: str) -> bool:
    return any(c.isalnum() for c in text)


def _ink_pieces(gray: np.ndarray) -> np.ndarray:
    s = cv2.connectedComponentsWithStats(ink_mask(gray), connectivity=8)[2][1:]
    return np.c_[s[:, 0], s[:, 1], s[:, 0] + s[:, 2], s[:, 1] + s[:, 3]]


def _only_marks(pieces: np.ndarray, box, h: float) -> bool:
    """Whether there is ink in *box* and no piece of it could be a letter of type *h* px high.  No ink found
    is no evidence: print too faint for the mask can still be read."""
    x0, y0, x1, y1 = box
    c = pieces[(np.minimum(pieces[:, 2], x1) > np.maximum(pieces[:, 0], x0))
               & (np.minimum(pieces[:, 3], y1) > np.maximum(pieces[:, 1], y0))]
    w, t = c[:, 2] - c[:, 0], c[:, 3] - c[:, 1]
    upright = (t > 2.5 * h) & (w < .6 * h)
    flat = (w > 3 * h) & (t < .4 * h)
    speck = (t < .4 * h) & (w < .6 * h)
    return len(c) > 0 and bool((upright | flat | speck).all())


def _keep(words, pieces, h: float, cutoff: float) -> list[bool]:
    """For each of *words* (one region's, in reading order), whether to keep it."""
    def beside(i, j):
        if not 0 <= j < len(words) or words[j].line != words[i].line or not _has_text(words[j].text):
            return False
        a, b = words[i].box, words[j].box
        return max(a[0] - b[2], b[0] - a[2]) < 1.5 * h        # either order: Hebrew runs right to left

    out = []
    for i, w in enumerate(words):
        if _has_text(w.text):
            out.append(not (w.confidence < cutoff and _only_marks(pieces, w.box, h)))
        else:
            left, right = beside(i, i - 1), beside(i, i + 1)
            out.append(bool(KEEP.search(w.text) or (left and right)
                            or (_DASH.fullmatch(w.text) and (left or right))))
    return out


def word_spans(text: str, words) -> list[tuple[int, int]] | None:
    """Where each of *words* is in *text*; None unless the text is these words, in this order, and nothing else."""
    spans, end = [], 0
    for w in words:
        start = text.find(w.text, end)
        if start < 0 or text[end:start].strip():
            return None
        end = start + len(w.text)
        spans.append((start, end))
    return None if text[end:].strip() else spans


def cut_words(text: str, spans) -> str:
    """*text* without *spans*, and without the space or the empty line each leaves."""
    out, end = [], 0
    for a, b in spans:
        out += [text[end:a], "\0"]
        end = b
    lines = []
    for line in ("".join(out) + text[end:]).split("\n"):
        if "\0" in line:
            line = re.sub(r" *(?:\0 *)+", lambda m: " " if " " in m[0] else "", line).strip()
            if not line:
                continue
        elif not line.strip() and (not lines or not lines[-1].strip()):
            continue                                    # the blank line after a paragraph that went
        lines.append(line)
    return "\n".join(lines).strip()


def drop_stray_marks(layout: PageLayout, model: str = "", only: list | None = None) -> PageLayout:
    """Drop the stray marks from every region with ``read_words``; the read stays in ``text_primary``.

    Regions whose text is no longer the words Tesseract placed are left alone, and with *only* (a list of the
    layout's regions) every region not in it.
    """
    regions = [(r, s) for r in layout.regions if r.read_words and (s := word_spans(r.text or "", r.read_words))]
    if not regions:
        return layout
    pieces = _ink_pieces(np.asarray(layout.image.convert("L")))
    heights = [w.box[3] - w.box[1] for r, _ in regions for w in r.read_words
               if sum(c.isalnum() for c in w.text) >= 3]
    h = float(np.median(heights)) if heights else DEFAULT_HEIGHT
    cutoff = CUTOFF.get(model, DEFAULT_CUTOFF)
    for r, spans in regions:
        if only is not None and not any(r is o for o in only):
            continue
        keep = _keep(r.read_words, pieces, h, cutoff)
        if all(keep):
            continue
        r.text_primary = r.text_primary or r.text
        r.text = cut_words(r.text, [s for s, k in zip(spans, keep) if not k])
        r.read_words = [w for w, k in zip(r.read_words, keep) if k]
        if not r.text:
            r.confidence = 0.0
    return layout
