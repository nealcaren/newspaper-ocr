"""The old long s (ſ) that a model read as f ("fuch", "firft", "bufinefs"), put back as s.

English print used ſ everywhere but at a word's end until about 1800-1810, and it differs from f only by half a
crossbar.  GLM-OCR mostly reads it as s, but not always.  :func:`fix_page` changes such an f to s on a page that shows
the long s, and nothing on any other:

1. **The page**: it is one with the long s if it has :data:`MIN_WORDS` different words that are no words as read and
   are common ones with s for f.  Of 500 pages from 1900-1933, none had more than one.
2. **No word as read** ("fuch", "affortment"): changed if it is a word with s for f.
3. **A word either way** ("fold", "fame"): changed only between neighbours that go with the s-word and hardly ever with
   the f-word ("to be fold", "the fame time"; :data:`PHRASES`, counted in the period's newspapers by
   ``benchmarks/long_s/phrases.py``).

The s is only ever put where an f was, never at a word's end, where a long s wasn't used, and never for a capital F.
"""
from __future__ import annotations

import itertools
import re
from functools import lru_cache

#: Different misread words a page must have to be one with the long s.
MIN_WORDS = 2
#: Zipf frequency under which a word as read is no word, and from which one with s is a word, or a common one.
NO_WORD, A_WORD, COMMON = 2.0, 1.5, 3.0
#: How much more frequent the word with s must be, in Zipf units.
MORE = 1.0

#: {f-word: (s-word, words before it, words after it)}, all in lower case, the neighbours with s for every f.
PHRASES: dict = {}

_WORD = re.compile(r"[^\W\d_]+")


@lru_cache(maxsize=200_000)
def _zipf(w: str) -> float:
    from wordfreq import zipf_frequency
    return zipf_frequency(w, "en")


@lru_cache(maxsize=200_000)
def _with_s(word: str) -> tuple[str, float, float]:
    """The commonest word that *word* is with s for one or more of its f's, that word's frequency and *word*'s; "" if
    it has no f that could be a long s."""
    at = [i for i, c in enumerate(word[:-1]) if c == "f"]
    if not at or len(at) > 5 or not (word[1:].islower() or len(word) == 1):
        return "", 0.0, 0.0
    best = ("", 0.0)
    for n in range(1, len(at) + 1):
        for some in itertools.combinations(at, n):
            w = "".join("s" if i in some else c for i, c in enumerate(word))
            if (z := _zipf(w.lower())) > best[1]:
                best = (w, z)
    return *best, _zipf(word.lower())


def _no_word(w: str, common: float) -> str:
    """*w* with s for f, if it is no word as read and one of at least *common* frequency so; else ""."""
    new, z, was = _with_s(w)
    return new if was < NO_WORD and z >= max(common, was + MORE) else ""


def has_long_s(texts) -> bool:
    """Whether a page's texts show the long s read as f."""
    kinds = set()
    for t in texts:
        for w in _WORD.findall(t or ""):
            if _no_word(w, COMMON):
                kinds.add(w.lower())
                if len(kinds) >= MIN_WORDS:
                    return True
    return False


def fix_text(text: str) -> str:
    """*text*, of a page with the long s, with the f's that are misread long s's as s."""
    found = list(_WORD.finditer(text))
    near = [""] + [m[0].lower().replace("f", "s") for m in found] + [""]
    out, at = [], 0
    for i, m in enumerate(found):
        w = m[0]
        new = _no_word(w, A_WORD)
        if not new and w.lower() in PHRASES and w[1:].islower():
            s, before, after = PHRASES[w.lower()]
            if not w[0].isupper() and (near[i] in before or near[i + 2] in after):
                new = s
        if new:
            out += [text[at:m.start()], new]
            at = m.end()
    return "".join(out) + text[at:]


def fix_page(texts: dict) -> dict:
    """{key: new text} for the regions of a page (*texts*: {key: text}) with a misread long s."""
    if not has_long_s(texts.values()):
        return {}
    out = {k: fix_text(t) for k, t in texts.items() if t}
    return {k: t for k, t in out.items() if t != texts[k]}
