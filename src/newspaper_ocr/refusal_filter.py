"""Drop the sentences a VLM writes about the image instead of a reading.

Given a tiny, blank or blurry crop, VLMs answer about the image rather than
transcribing it: "The image provided is too blurry to accurately recognize any
text.", "Therefore, no text can be extracted from this image.", "I'm sorry, but
I can't read the text in this image."  On NewsBench (15 pages) gemini-3.5-flash-lite
wrote 162 words of this, deepseek-v4.1-flash 355 and gpt-5.6-luna 26 (#36); on
6.3M GLM-OCR boxes from Chronicling America (as-reocr), ~12,000 sentences.

Matching is by list, not by pattern.  The words these sentences use are all
over real newspaper prose ("any case of Catarrh that cannot be cured", "Boston
Transcript", "the image of God", "We are sorry to learn that Mr.", "unable to
recognize the prisoner"), and every pattern tried cut some of it.  The model
sentences, on the other hand, recur word for word, so
:data:`~newspaper_ocr.refusal_sentences.REFUSALS` lists the ones seen in real
output, and a sentence is cut only if it is one of them (compared ignoring case,
spacing and punctuation).  A region left with no real text is blanked and its
status set to ``hallucination``; the original read is kept in
``Region.text_primary``.
"""
from __future__ import annotations

import logging
import re

from newspaper_ocr.models import PageLayout
from newspaper_ocr.refusal_sentences import REFUSALS

logger = logging.getLogger(__name__)

#: Blank the region when fewer than this many letters/digits survive.
MIN_KEPT = 4

_BREAK = re.compile(r"(?<=[.!?:])\s+")
# Not a sentence end: a title, an abbreviation or an initial ("Mr. Smith at No. 4").
_ABBREV = re.compile(
    r"(?:\b(?:Mr|Mrs|Messrs|Dr|St|No|Nos|Co|Jr|Sr|Gen|Col|Capt|Lieut|Hon|Rev|Prof|Gov|Mt|Ft|Ave|Bro|Esq|vs|etc)"
    r"|\b[A-Z])\.$")
# A list marker left alone on its line once its item was cut ("1.", "-"): not a year.
_MARKER = re.compile(r"^\s*(?:[-*•]|\d{1,2}[.)])\s*$")


def normalize(sentence: str) -> str:
    """Lower case, letters and digits only, single spaces."""
    return " ".join(re.sub(r"[^\w\s]", " ", sentence.lower()).split())


_KNOWN = frozenset(normalize(s) for s in REFUSALS)


def _sentences(line: str) -> list[str]:
    out: list[str] = []
    for piece in _BREAK.split(line):
        if out and _ABBREV.search(out[-1]):
            out[-1] += " " + piece
        else:
            out.append(piece)
    return out


def is_refusal(sentence: str) -> bool:
    return normalize(sentence) in _KNOWN


def strip_refusals(text: str) -> tuple[str, int]:
    """Return ``text`` without the listed sentences, and how many were cut."""
    if not text:
        return text, 0
    out, cut = [], 0
    for line in text.split("\n"):
        parts = _sentences(line)
        kept = [p for p in parts if not is_refusal(p)]
        if len(kept) != len(parts):
            cut += len(parts) - len(kept)
            line = " ".join(kept).strip()
            if not line or _MARKER.match(line):
                continue
        out.append(line)
    if not cut:
        return text, 0
    return "\n".join(out).strip(" \n\r"), cut       # not tabs: a table's empty first cell


def drop_refusals(layout: PageLayout, min_kept: int = MIN_KEPT) -> PageLayout:
    """Cut listed sentences; blank regions that held nothing else. Logs how many
    were cut, and keeps each changed region's read in ``text_primary``, so a
    batch's removals can be counted and checked."""
    sentences = regions = blanked = 0
    for r in layout.regions:
        text, cut = strip_refusals(r.text or "")
        if not cut:
            continue
        sentences += cut
        regions += 1
        r.text_primary = r.text_primary or r.text
        if sum(c.isalnum() for c in text) < min_kept:
            r.text, r.status = "", "hallucination"
            blanked += 1
        else:
            r.text = text
    if sentences:
        logger.info("refusal filter: cut %d sentence(s) from %d region(s), %d blanked",
                    sentences, regions, blanked)
    return layout
