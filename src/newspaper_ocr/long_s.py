"""The old long s (ſ) that a model read as f ("fuch", "firft", "bufinefs"), put back as s.

English print used ſ everywhere but at a word's end until about 1800-1810, and it differs from f only by half a
crossbar.  GLM-OCR mostly reads it as s, but not always.  :func:`fix_page` changes such an f to s on a page that shows
the long s, and nothing on any other:

1. **The page**: it is one with the long s if it has enough different words that are no words as read and are common
   ones with s for f (:data:`MIN_WORDS`, :data:`MIN_SHARE`).  An f for an s is a rare slip on later print.
2. **The word**: with *p* the share of the page's s's that were read as f, a word is a misread s-word rather than the
   f-word it looks like by ``p * freq(s-word) / freq(f-word)`` to 1, on wordfreq's frequencies.  It is changed at
   :data:`ODDS` to 1 or more: "fuch" always is, "fame" (same) only on a page where most s's were read as f, and "found"
   (sound) never.

The s is only ever put where an f was, never at a word's end, where a long s wasn't used, and never for a capital F.
"""
from __future__ import annotations

import itertools
import re
from functools import lru_cache

#: Different misread words a page must have to be one with the long s.
MIN_WORDS = 3
#: And the share of its words with an s before their end that they must be.
MIN_SHARE = 0.01
#: How much likelier the s-word must be.
ODDS = 20
#: Zipf frequency under which a word as read is no word, and over which one with s is a common one.
NO_WORD, COMMON = 2.0, 3.5
#: The frequency a word that isn't in the list is given.
UNLISTED = 1.0

_WORD = re.compile(r"[^\W\d_]+")
_INNER_S = re.compile(r"s(?=[^\W\d_])")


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


def share_misread(texts) -> float:
    """The share of the page's long s's that were read as f, or 0 if it isn't a page with the long s."""
    wrong, right, kinds = 0, 0, set()
    for t in texts:
        for w in _WORD.findall(t or ""):
            new, z, was = _with_s(w)
            if z >= COMMON and was < NO_WORD:
                wrong += 1
                kinds.add(w.lower())
            elif _INNER_S.search(w):
                right += 1
    share = wrong / max(1, wrong + right)
    return share if len(kinds) >= MIN_WORDS and share >= MIN_SHARE else 0.0


def fix_text(text: str, share: float) -> str:
    """*text* with the f's that are misread long s's as s, on a page where *share* of them were."""
    def fix(m):
        new, z, was = _with_s(m[0])
        return new if new and share * 10 ** (z - max(was, UNLISTED)) >= ODDS else m[0]
    return _WORD.sub(fix, text) if share else text


def fix_page(texts: dict) -> dict:
    """{key: new text} for the regions of a page (*texts*: {key: text}) with a misread long s."""
    share = share_misread(texts.values())
    out = {k: fix_text(t, share) for k, t in texts.items() if t} if share else {}
    return {k: t for k, t in out.items() if t != texts[k]}
