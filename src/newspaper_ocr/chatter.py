"""Drop a VLM's chatter: refusals (and, opt-in, image descriptions) read as page text.

Given a blank or picture crop, a document VLM sometimes answers instead of
transcribing: "I am sorry, I cannot provide the text content of the image.",
"This image contains no text.", or a description, "The image shows a ship
with a steering wheel, navigating through rough waters." followed by the
caption it did read ("ED STATES NAVY."). On 1.6M Chronicling America articles
read with GLM-OCR (as-reocr), 534 boxes were such answers in full.

Newspapers print plenty of sentences that start the same way ("I am sorry to
say that the council has again refused to act", "There are no words to express
our grief", "I cannot see any reason why the bill should not pass"), and GLM-OCR
returns a paragraph as one line, so matching a line's opening would delete
paragraphs. A refusal is therefore matched only as a whole sentence of at most
``MAX_SENTENCE`` characters that names what a VLM is asked about (the image,
picture, crop, its text, a transcription) and what it was asked to do (provide,
read, transcribe, "contains no text"), and only in a region of at most
``MAX_REGION`` characters; only that sentence is removed. Descriptions ("The
image shows ...") are removed only with ``descriptions=True``.
"""
from __future__ import annotations

import re

MAX_SENTENCE = 160
MAX_REGION = 300

_SENTENCE = re.compile(r"[^.!?\n]+[.!?]*")
_OBJECT = re.compile(r"\b(?:image|picture|photo(?:graph)?|crop|scan|transcri\w*|OCR|text content)\b", re.I)
_REFUSAL = re.compile(
    r"^\s*(?:"
    r"I(?: am|'m) sorry|Sorry|Unfortunately|I (?:cannot|can't|am unable to|'m unable to|was unable to)|"
    r"(?:This|The) (?:provided )?(?:image|picture|crop|scan) (?:contains|does not contain|has|is (?:blank|empty|too))|"
    r"There (?:is|are) no (?:visible |readable |legible |discernible )?(?:text|words|characters)|"
    r"No (?:visible |readable |legible |discernible )?text|"
    r"The text (?:is cut off|in (?:the|this) (?:image|picture|crop)|is (?:too|not) )"
    r")",
    re.IGNORECASE,
)
# ...and says what a VLM is asked to do with it.
_TASK = re.compile(r"\b(?:provide|transcrib\w*|read|recogni[sz]e|extract\w*|process|contains?|visible|legible|"
                   r"readable|discernible|cut off|blank|empty)\b", re.I)
_DESCRIPTION = re.compile(
    r"^\s*(?:This|The) (?:image|photograph|photo) (?:shows|depicts|features|appears to show)\b", re.IGNORECASE)
_WORD = re.compile(r"[A-Za-z0-9]{2,}")


def _is_refusal(sentence: str) -> bool:
    s = sentence.strip()
    return (len(s) <= MAX_SENTENCE and bool(_REFUSAL.match(s)) and bool(_OBJECT.search(s))
            and bool(_TASK.search(s)))


def strip_chatter(text: str, descriptions: bool = False) -> tuple[str, bool]:
    """Remove refusal sentences (and with *descriptions*, leading description
    lines) from *text*; return (text, whether anything was removed). A blank
    result means the whole read was chatter."""
    original = text = text or ""
    changed = False
    if descriptions:
        lines = text.split("\n")
        i = 0
        while i < len(lines) and (not lines[i].strip() or _DESCRIPTION.match(lines[i])):
            i += 1
        if any(_DESCRIPTION.match(ln) for ln in lines[:i]):
            text, changed = "\n".join(lines[i:]).strip(), True
    if text and len(text) <= MAX_REGION:
        kept = []
        for line in text.split("\n"):
            parts = _SENTENCE.findall(line)
            drop = [p for p in parts if _is_refusal(p)]
            if drop:
                changed = True
                line = "".join(p for p in parts if p not in drop).strip()
            kept.append(line)
        text = "\n".join(kept).strip()
    if not changed:
        return original, False
    return (text if _WORD.search(text) else ""), True
