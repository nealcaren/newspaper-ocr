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
spacing and punctuation, except that a ":" ending matches only a ":").  A region
left with nothing but punctuation is blanked and its status set to
``hallucination``; the original read is kept in ``Region.text_primary``.

The one pattern: a line that is nothing but a bracketed picture description,
``[Image of a man with a mustache and a suit]`` (an optional trailing ``.``
allowed), is a VLM describing a portrait cut, not reading it (GLM-OCR on the
Dangerous Press, gemma and gemini on NewsBench).  Only a whole line goes: a
bracket inside a sentence, or a line with text after the bracket, stays.  A
whole bracketed line that a paper did print ("[Image of the late Bishop
appears on page 4]") would go too; none turned up in the NewsBench gold or the
Dangerous Press reads checked.  ``[Image: ...]`` is left alone: gemini writes a
picture's printed caption that way ("[Image: Hopkins House, Where Washington
Stayed on First Visit to Providence.]"), so it holds text that is on the page.
"""
from __future__ import annotations

import logging
import re

from newspaper_ocr.models import PageLayout
from newspaper_ocr.refusal_sentences import REFUSALS

logger = logging.getLogger(__name__)

_BREAK = re.compile(r"(?<=[.!?:])(\s+)")
# Not a sentence end: a title, an abbreviation or an initial ("Mr. Smith at No. 4").
_ABBREV = re.compile(
    r"(?:\b(?:Mr|Mrs|Messrs|Dr|St|No|Nos|Co|Jr|Sr|Gen|Col|Capt|Lieut|Hon|Rev|Prof|Gov|Mt|Ft|Ave|Bro|Esq|vs|etc)"
    r"|\b[A-Z])\.$")
# A line that is only a picture description: "[Image of a man in a suit]".
_IMAGE_LINE = re.compile(r"^\s*\[\s*image[ \t]+of\b[^\[\]\n]*?[^\W_][^\[\]\n]*\]\s*\.?\s*$",
                         re.IGNORECASE)
# A list marker that is all a region has left once its item was cut ("1.", "-").
_MARKER = re.compile(r"^\s*(?:[-*•]|\d{1,2}[.)])\s*$")


def normalize(sentence: str) -> str:
    """Lower case, letters and digits only, single spaces."""
    return " ".join(re.sub(r"[^\w\s]", " ", sentence.lower()).split())


def _key(sentence: str) -> tuple[str, bool]:
    # A listed sentence ending in ":" (a preamble: "The text in the image is:")
    # matches only one ending in ":", and the rest only sentences that don't:
    # "The image contains a single line of text: John Smith, grocer" isn't a
    # listed "... text." sentence.
    return normalize(sentence), sentence.rstrip().endswith(":")


_KNOWN = frozenset(_key(s) for s in REFUSALS)


def known_messages() -> dict:
    """The listed sentences for a word-by-word search: ``keys`` as :func:`_key`
    gives them, the first three words of each (``heads``) and the ``longest``."""
    words = [k.split() for k, _ in _KNOWN]
    return dict(keys=_KNOWN, heads={tuple(w[:3]) for w in words}, longest=max(map(len, words)))


def _sentences(line: str) -> list[tuple[str, str]]:
    """(sentence, the whitespace after it) for each sentence of *line*."""
    parts = _BREAK.split(line)                    # sentence, gap, sentence, gap, ...
    out: list[list[str]] = []
    for k in range(0, len(parts), 2):
        piece, gap = parts[k], parts[k + 1] if k + 1 < len(parts) else ""
        if out and _ABBREV.search(out[-1][0]):
            out[-1][0] += out[-1][1] + piece
            out[-1][1] = gap
        else:
            out.append([piece, gap])
    return [(p, g) for p, g in out]


def is_refusal(sentence: str) -> bool:
    return _key(sentence) in _KNOWN


def strip_refusals(text: str) -> tuple[str, int]:
    """Return ``text`` without the listed sentences (and picture-description
    lines), and how many were cut.

    Everything else stays as read, including the whitespace between the
    sentences that remain (a table's tabs)."""
    if not text:
        return text, 0
    out, cut = [], 0
    for line in text.split("\n"):
        if _IMAGE_LINE.match(line):
            cut += 1
            continue
        parts = _sentences(line)
        kept = [(p, g) for p, g in parts if not is_refusal(p)]
        if len(kept) != len(parts):
            cut += len(parts) - len(kept)
            line = "".join(p + g for p, g in kept).rstrip(" ")
            if not line.strip():
                continue
        out.append(line)
    if not cut:
        return text, 0
    rest = "\n".join(out).strip(" \n\r")        # not tabs: a table's empty first cell
    return ("" if _MARKER.match(rest) else rest), cut


def drop_refusals(layout: PageLayout) -> PageLayout:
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
        if not any(c.isalnum() for c in text):    # nothing real left ("$25" is real)
            r.text, r.status = "", "hallucination"
            blanked += 1
        else:
            r.text = text
    if sentences:
        logger.info("refusal filter: cut %d sentence(s) from %d region(s), %d blanked",
                    sentences, regions, blanked)
    return layout
