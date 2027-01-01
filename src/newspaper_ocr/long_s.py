"""The old long s (ſ) that a model read as f ("fuch", "firft", "bufinefs"), put back as s.

English print used ſ everywhere but at a word's end until about 1800-1810, and it differs from f only by half a
crossbar.  GLM-OCR mostly reads it as s, but not always.  :func:`fix_page` changes such an f to s on a page that shows
the long s, and nothing on any other:

1. **The page** is one with the long s if it has :data:`MIN_WORDS` different words that are no words as read and are
   common ones with s for f.  Later print has an f for an s now and then, but hardly ever two such words on a page.
2. **No word as read** ("fuch", "affortment"): changed if it is a word with s for f.
3. **A word either way** ("fold", "fame"): changed only between neighbours that go with the s-word and hardly ever with
   the f-word ("to be fold", "the fame time"): ``long_s_phrases.json``, counted in newspapers of 1770-1810 by
   ``benchmarks/long_s/phrases.py``.

An s is only ever put where an f was, never at a word's end, where the long s wasn't used, and never for a capital F.
Text in another language is left alone (Fraktur has the same trouble, but the word list is English).
"""
from __future__ import annotations

import itertools
import json
import re
from functools import lru_cache
from pathlib import Path

#: Different misread words a page must have to be one with the long s, and how long they must be.
MIN_WORDS, MIN_LETTERS = 2, 5
#: Zipf frequency under which a word as read is no word, and from which one with s is common enough to show a long s.
NO_WORD, COMMON = 2.0, 3.0
#: The same for a word to be changed: one of under MIN_LETTERS, and a longer one.
SHORT_WORD, LONG_WORD = 2.5, 1.5
#: How much more frequent the word with s must be, in Zipf units.
MORE = 1.0

_WORD = re.compile(r"[^\W\d_]+")
_ENGLISH = frozenset("the and of to that is was for with which by be this are from have has his".split())
# not "die", "den" or "on", words in English too
_FOREIGN = frozenset("der und das ist von mit nicht dem des sich ein eine zu auf für im dass werden wurde "
                     "le la les et du une qui que dans pour est au aux sur par el los las del y en se por con su".split())


@lru_cache(maxsize=1)
def phrases() -> dict:
    """{f-word: (s-word, words before it, words after it, "before after" pairs)}, in lower case, the neighbours with s
    for every f."""
    read = json.loads((Path(__file__).parent / "long_s_phrases.json").read_text(encoding="utf-8"))
    return {w: (s, *map(frozenset, sides)) for w, (s, *sides) in read.items()}


@lru_cache(maxsize=200_000)
def _zipf(w: str) -> float:
    from wordfreq import zipf_frequency
    return zipf_frequency(w, "en")


@lru_cache(maxsize=200_000)
def with_s(word: str) -> tuple[str, float, float]:
    """The commonest word that *word* is with s for one or more of its f's, that word's frequency and *word*'s; "" if
    it has no f that could be a long s."""
    at = [i for i, c in enumerate(word[:-1]) if c == "f"]
    if not at or len(at) > 5 or not word[1:].islower():
        return "", 0.0, 0.0
    best = ("", 0.0)
    for n in range(1, len(at) + 1):
        for some in itertools.combinations(at, n):
            w = "".join("s" if i in some else c for i, c in enumerate(word))
            if (z := _zipf(w.lower())) > best[1]:
                best = (w, z)
    return *best, _zipf(word.lower())


def no_word(w: str, common: float) -> str:
    """*w* with s for f, if it is no word as read and one of at least *common* frequency so; else ""."""
    new, z, was = with_s(w)
    return new if was < NO_WORD and z >= max(common, was + MORE) else ""


def _in_english(text: str) -> bool:
    """False for a text with more of the commonest German, French and Spanish words than of the English ones."""
    ws = [w.lower() for w in _WORD.findall(text)]
    return sum(w in _FOREIGN for w in ws) <= sum(w in _ENGLISH for w in ws)


def shown_by(texts) -> set:
    """The different words that show the long s in a page's English texts."""
    return {w.lower() for t in texts if t and "f" in t for w in _WORD.findall(t)
            if len(w) >= MIN_LETTERS and no_word(w, COMMON)}


def fix_text(text: str) -> str:
    """*text*, English and of a page with the long s, with the f's that are misread long s's as s."""
    found = list(_WORD.finditer(text))
    near = [""] + [m[0].lower().replace("f", "s") for m in found] + [""]
    out, at = [], 0
    for i, m in enumerate(found):
        w = m[0]
        new = no_word(w, LONG_WORD if len(w) >= MIN_LETTERS else SHORT_WORD)
        if not new and w in phrases():
            s, before, after, both = phrases()[w]
            b, a = near[i], near[i + 2]
            if b in before or a in after or f"{b} {a}" in both:
                new = s
        if new:
            out += [text[at:m.start()], new]
            at = m.end()
    return "".join(out) + text[at:]


def fix_page(texts: dict) -> dict:
    """{key: new text} for the regions of a page (*texts*: {key: text}) with a misread long s."""
    english = {k: t for k, t in texts.items() if t and _in_english(t)}
    if len(shown_by(english.values())) < MIN_WORDS:
        return {}
    out = {k: fix_text(t) for k, t in english.items()}
    return {k: t for k, t in out.items() if t != texts[k]}
