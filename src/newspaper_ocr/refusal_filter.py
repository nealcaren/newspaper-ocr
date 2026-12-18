"""Drop the refusals (and, opt-in, image descriptions) a VLM writes instead of a reading.

Given a tiny, blank or blurry crop, chat-tuned VLMs answer about the image
rather than transcribing it: "There is no legible text in this image", "I'm
sorry, but I can't read the text in this image", "The image has been rotated
90 degrees clockwise".  On NewsBench (15 pages) gemini-3.5-flash-lite wrote
162 words of this, deepseek-v4.1-flash 355 and gpt-5.6-luna 26, all scored as
page text (#36).  GLM-OCR does it too: on 1.6M Chronicling America articles
(as-reocr), "This image contains no text.", "The text in the image is too blurry
to be accurately transcribed.", "1. The image contains a blank space where text
should be placed."

:func:`drop_refusals` removes each sentence that talks about the image or the
transcription task.  A sentence counts when it names the image ("this image",
"the picture", but not "the image of God") and also uses a word about reading
it (text, legible, blurry, rotated, transcribe ...), or when it is one of a few
fixed refusal phrases ("no legible text", "unable to transcribe").  Words that
describe a picture (shows, depicts, appears) aren't reading cues: newspapers
print "This photograph shows the enlarged figures for the colossal group"; with
``descriptions=True`` a line opening "The image shows ..." is cut too.  Prose
that merely opens like a refusal ("I am sorry to say that the council...",
"There are no words to express our grief") names no image and is kept.  Once a
short region (``META_REGION`` chars) holds a refusal, its other sentences that
only talk about the image go too ("It appears to be a blank or partially
obscured page.").  A region left with no real text is blanked and its status
set to ``hallucination``; otherwise only the matching sentences are cut.  The
original read is kept in ``Region.text_primary``.
"""
from __future__ import annotations

import re

from newspaper_ocr.models import PageLayout

# "the image", "this picture", "provided crop" -- but not "the image of God".
_IMAGE = re.compile(
    r"\b(?:the|this|that|provided|given|an?|your)\s+"
    r"(?:image|picture|photo|photograph|crop|scan)\b(?!\s+of\b)",
    re.I,
)
# Words about reading the image (not describing it).
_CUE = re.compile(
    r"\b(?:text|legible|illegible|readable|visible|blank|blurr\w*|blurred|pixelated|rotated|"
    r"flipped|transcri\w*|resolution|recogni[sz]e|clearer|characters)\b",
    re.I,
)
_PHRASES = re.compile(
    r"\bno\s+(?:discernible|legible|readable|visible|transcribable|recogni[sz]able)"
    r"\s+text\b"
    r"|\bno\s+text\s+(?:is\s+)?(?:visible|present|found|content|to\s+(?:transcribe|recogni[sz]e))\b"
    r"|\b(?:unable|not\s+able)\s+to\s+(?:transcribe|make\s+out|recogni[sz]e)\b"
    r"|\b(?:cannot|can['’]?t|can\s+not|could\s+not|couldn['’]?t)\s+"
    r"(?:transcribe|make\s+out\s+any|read\s+any\s+text|read\s+the\s+text|provide\s+the\s+text)\b"
    r"|\bcannot\s+be\s+(?:accurately\s+)?(?:transcribed|recogni[sz]ed)\b"
    r"|^\W*the\s+text\s+is\s+cut\s+off\b"
    r"|\bI['’]?m\s+sorry,?\s+but\s+I\b"
    r"|\bI\s+am\s+sorry,\s+I\s+cannot\b",
    re.I,
)
_DESCRIPTION = re.compile(r"^\s*(?:This|The) image (?:shows|depicts|features|appears to show)\b", re.I)
# Talk about the image around a refusal, in a short region.
_META = re.compile(
    r"\b(?:image|picture|blurry|blurred|pixelated|grayscale|low-resolution|legible|illegible|readable|"
    r"discernible|transcri\w*|blank space|background|the prompt|sample (?:image|text)|"
    r"the (?:text|content) (?:is|should|appears|seems)|"
    r"appears to be (?:a|an) (?:blank|list|page|document|paragraph|header|heading|title|standard|grayscale|section))\b",
    re.I,
)
_ENUM = re.compile(r"^\s*(?:\d+[.)]?|---+|[-*])\s*$")
# Sentence ends and line breaks.  A description tacked on with a dash ("no
# legible text in this image -- it appears to be ...") goes with its sentence.
_SPLIT = re.compile(r"(?<=[.!?:])\s+|\n+")

#: Blank the region when fewer than this many letters/digits survive.
MIN_KEPT = 4
#: A refusal found by image + cue is one short sentence (the fixed phrases needn't be).
MAX_SENTENCE = 200
#: Only a region this short loses the image talk around a refusal.
META_REGION = 300


def _is_refusal(sentence: str) -> bool:
    if _PHRASES.search(sentence):
        return True
    return len(sentence) <= MAX_SENTENCE and bool(_IMAGE.search(sentence) and _CUE.search(sentence))


def strip_refusals(text: str, descriptions: bool = False) -> tuple[str, bool]:
    """Return ``text`` with refusal sentences cut, and whether any were."""
    if not text:
        return text, False
    lines, cut = text.split("\n"), False
    if descriptions:
        i = 0
        while i < len(lines) and (not lines[i].strip() or _DESCRIPTION.match(lines[i])):
            i += 1
        if any(_DESCRIPTION.match(ln) for ln in lines[:i]):
            lines, cut = lines[i:], True
    meta = len(text) <= META_REGION and any(_is_refusal(p) for ln in lines for p in _SPLIT.split(ln))
    out = []
    for line in lines:
        parts = _SPLIT.split(line)
        kept = [p for p in parts if not (_is_refusal(p) or (meta and _META.search(p)))]
        if len(kept) != len(parts):
            cut = True
            line = " ".join(kept).strip()
            if not line or _ENUM.match(line):
                continue
        out.append(line)
    return ("\n".join(out).strip() if cut else text), cut


def drop_refusals(layout: PageLayout, min_kept: int = MIN_KEPT,
                  descriptions: bool = False) -> PageLayout:
    """Cut refusal sentences; blank regions that held nothing else."""
    for r in layout.regions:
        text, cut = strip_refusals(r.text or "", descriptions)
        if not cut:
            continue
        r.text_primary = r.text_primary or r.text
        if sum(c.isalnum() for c in text) < min_kept:
            r.text, r.status = "", "hallucination"
        else:
            r.text = text
    return layout
