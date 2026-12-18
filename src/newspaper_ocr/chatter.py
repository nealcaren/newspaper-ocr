"""Drop a VLM's chatter: refusals and image descriptions read as page text.

Given a blank or picture crop, a document VLM sometimes answers instead of
transcribing: "I am sorry, I cannot provide the text content of the image.",
"This image contains no text.", or a description, "The image shows a ship
with a steering wheel, navigating through rough waters." followed by the
caption it did read ("ED STATES NAVY."). On 1.6M Chronicling America articles
read with GLM-OCR (as-reocr), 534 boxes were such answers in full.

Only phrasings a 19th/early-20th-century newspaper doesn't print are matched,
and only at the start of a line: "This picture shows one of the daintiest of
spring models" (a fashion caption) and "I cannot speak for other States" (a
speech) are real text and are kept.
"""
from __future__ import annotations

import re

_CHATTER = re.compile(
    r"^\W*(?:"
    r"I(?: am|'m) sorry\b|Sorry, I\b|"
    r"I (?:cannot|can't|am unable to|'m unable to) (?:provide|read|recognize|transcribe|extract|process|see any)\b|"
    r"I(?: am|'m) unable to\b|Unfortunately, I\b|As an AI\b|"
    r"(?:This|The) (?:image|provided image) (?:shows|depicts|features|contains|does not contain|appears|is (?:a|an|blank|too|of))\b|"
    r"(?:The )?(?:image|crop) (?:is|appears) (?:blank|empty)\b|"
    r"There (?:is|are) no (?:visible |readable |legible |discernible )?(?:text|words|characters)\b|"
    r"No (?:visible |readable |legible |discernible )?text (?:is |was |can be )?(?:visible|found|detected|present|extracted|in the)\b|"
    r"The text (?:is cut off|in (?:the|this) image|is (?:too|not) (?:blurry|faint|legible|readable|clear))\b"
    r")",
    re.IGNORECASE,
)
_WORD = re.compile(r"[A-Za-z0-9]{2,}")


def is_chatter(line: str) -> bool:
    return bool(_CHATTER.match(line))


def strip_chatter(text: str) -> tuple[str, bool]:
    """Remove leading chatter lines from *text*; return (text, whether any was removed).

    Lines are dropped from the top while they are chatter; the rest, such as a
    caption read after a description, is kept. A blank result means the whole
    read was chatter.
    """
    lines = (text or "").split("\n")
    i = 0
    while i < len(lines) and (not lines[i].strip() or is_chatter(lines[i])):
        i += 1
    if not any(is_chatter(ln) for ln in lines[:i]):
        return text, False
    rest = "\n".join(lines[i:]).strip()
    return (rest if _WORD.search(rest) else ""), True
