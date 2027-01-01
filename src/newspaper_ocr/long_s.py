"""The old long s (ſ) that a model read as f ("fuch", "firft", "bufinefs"), put back as s.

English print used ſ everywhere but at a word's end until about 1800-1810, and it differs from f only by half a
crossbar.  GLM-OCR mostly reads it as s, but not always.  :func:`fix_page` changes such an f to s on a page that shows
the long s, and nothing on any other:

1. **The page** is one with the long s if it has three different words that aren't in the word list as read and are
   common ones with s for f, or two with a long one among them (:func:`shows`).  Later print has an f for an s now and
   then, and dialect ("profe-shun") or a rare word ("fauces") can look like one, but hardly ever so many on a page.
2. **No word as read** ("fuch", "affortment"): changed if it is a word with s for f.
3. **A word either way** ("fold", "fame"): changed only beside a neighbour that goes with the s-word and hardly ever
   with the f-word ("to be fold", "the fame time"), and none that goes with the f-word ("the fame of"):
   ``long_s_phrases.json``, counted in newspapers of 1770-1810 by ``benchmarks/long_s/phrases.py``.

A few real f-words are changed by their neighbours all the same ("made of fir").
An s is only ever put where an f was, never at a word's end, where the long s wasn't used, and never for a capital F.
Text in another language is left alone (Fraktur has the same trouble, but the word list is English).
"""
from __future__ import annotations

import itertools
import json
import re
from functools import lru_cache
from pathlib import Path

#: A misread word must have this many letters to show the long s; this many make it a long one.
MIN_LETTERS, LONG = 5, 7
#: Zipf frequency under which a word as read is no word, and from which one with s is common enough to show a long s.
NO_WORD, COMMON = 2.0, 3.0
#: The same for a word to be changed: one of under MIN_LETTERS, and a longer one.
SHORT_WORD, LONG_WORD = 2.5, 1.5
#: How much more frequent the word with s must be, in Zipf units.
MORE = 1.0

#: English words rare enough to be taken for none.
_REAL = frozenset("""chafer chafers chafes confort cruft fagging fauces fealty feeing ferial fettle fettled fettler fettlers
    fettling finless fizzling flaxen floppily flayer flayers fledge fletching gaffed gaffing leafing refection refold resift
    resifted resifting unfought unfound unlifted wefts
    sifter sifters wifely""".split())

#: A word, or one cut at a line's end ("bufi-" / "nefs"); and one cut so that a model wrote on one line ("bufi- nefs"),
#: which may be two words as well ("for fale- a large"), or the first a piece of its own ("re- in-" / "fection"): :func:`_found`.
_WORD = re.compile(r"[^\W\d_]+(?:[-‐¬\u00ad][^\S\n]*\n[^\S\n]*[^\W\d_]+)?")
_ONE_LINE = re.compile(r"[^\W\d_]+[-‐¬\u00ad][^\S\n]+[^\W\d_]+(?![^\W\d_]|[-‐¬\u00ad][^\S\n]*\n)")
_CUT = re.compile(r"[-‐¬\u00ad]\s+")
#: What can't stand between two neighbours: a full stop, a number (nor a new paragraph: :func:`_near`).
_APART = re.compile(r"[^\s,'’\"“”*_-]")
_ENGLISH = frozenset("the and of to that for with which by be this are from have has his her at it its not "
                     "been would will he we my any all".split())
# not "die", "den" or "on", words in English too
_FOREIGN = frozenset("der sie ihn ich wir aus bei nach und das ist von mit nicht dem des sich ein eine zu auf für im dass "
                     "werden wurde "
                     "le la les et du une qui que dans pour est au aux sur par el los las del y en se por con su "
                     "voor hij zijn niet dat og det som til af paa er ikke har het van een".split())


@lru_cache(maxsize=1)
def phrases() -> dict:
    """{f-word: (s-word, words before it and after it that go with the s-word, before and after that may be the
    f-word's)}, in lower case, the neighbours with s for every f."""
    read = json.loads((Path(__file__).parent / "long_s_phrases.json").read_text(encoding="utf-8"))
    return {w: (s, *map(frozenset, sides)) for w, (s, *sides) in read.items()}


@lru_cache(maxsize=200_000)
def _zipf(w: str) -> float:
    from wordfreq import zipf_frequency
    return zipf_frequency(w, "en")


@lru_cache(maxsize=200_000)
def with_s(word: str) -> tuple[str, float, float]:                      # (whole: letters alone)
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
    return "" if w.lower() in _REAL else new if was < NO_WORD and z >= max(common, was + MORE) else ""


def _found(text: str) -> list[re.Match]:
    """The words of *text*; two on one line with a hyphen and a space between are one if they make a word together."""
    out, at = [], 0
    while m := _WORD.search(text, at):
        if one := _ONE_LINE.match(text, m.start()):
            w = _CUT.sub("", one[0])
            if w[1:].islower() and max(_zipf(w.lower()), with_s(w)[1]) >= LONG_WORD:
                m = one
        out.append(m)
        at = m.end()
    return out


def words(text: str) -> list[str]:
    """The words of *text*, those cut at a line's end whole."""
    return [_CUT.sub("", m[0]) for m in _found(text)]


def _languages(text: str) -> tuple[int, int]:
    """How many of the commonest English words *text* has, and how many of other languages'."""
    ws = [w.lower() for w in words(text)]
    return sum(w in _ENGLISH for w in ws), sum(w in _FOREIGN for w in ws)


def in_english(text: str) -> bool:
    """False for a text with more of the commonest words of other languages than of English (a list may have neither)."""
    english, foreign = _languages(text)
    return english >= foreign


def shown_by(text: str) -> set:
    """The different words in *text* that show the long s (none cut at a line's end: "gas-" / "fed" isn't "gassed")."""
    return {w.lower() for w in (m[0] for m in _found(text))
            if len(w) >= MIN_LETTERS and w.isalpha() and no_word(w, COMMON) and not with_s(w)[2]}


def shows(kinds) -> bool:
    """Whether a page's different misread words (*kinds*) are enough to show the long s (a plural is no second
    word: "sifter", "sifters")."""
    kinds = {w for w in kinds if not (w.endswith("s") and w[:-1] in kinds)}
    return len(kinds) >= 3 or len(kinds) == 2 and any(len(w) >= LONG for w in kinds)


def _near(gap: str) -> bool:
    return gap.count("\n") < 2 and not _APART.search(gap)


def fix_text(text: str) -> str:
    """*text*, English and of a page with the long s, with the f's that are misread long s's as s."""
    found = _found(text)
    whole = [_CUT.sub("", m[0]) for m in found]
    fold = [w.lower().replace("f", "s") for w in whole]
    together = [_near(text[a.end():b.start()]) for a, b in zip(found, found[1:])] + [False]
    out, at = [], 0
    for i, (m, w) in enumerate(zip(found, whole)):
        new = no_word(w, LONG_WORD if len(w) >= MIN_LETTERS else SHORT_WORD)
        if new and w != m[0]:
            for part, now in zip(halves := _CUT.split(m[0]), (new[:len(halves[0])], new[len(halves[0]):])):
                if now != part and _zipf(part.lower()) >= COMMON:
                    new = ""                         # a compound: "gas-" / "fed"
                    break
        if not new and w in phrases():
            s, before, after, not_before, not_after = phrases()[w]
            b = fold[i - 1] if i and together[i - 1] else ""
            a = fold[i + 1] if together[i] else ""
            if (b in before or a in after) and b not in not_before and a not in not_after:
                new = s
        if new:
            letters = iter(new)                      # back in their places, a word cut at a line's end still cut
            out += [text[at:m.start()], "".join(next(letters) if c.isalnum() else c for c in m[0])]
            at = m.end()
    return "".join(out) + text[at:]


def on_page(texts) -> bool:
    """Whether a page's *texts* show the long s read as f.  The page must be in English too: a German one has names and
    headings that are in no language by themselves.  False without wordfreq."""
    from newspaper_ocr.word_geometry import has_wordfreq
    if not has_wordfreq():
        return False
    texts = [t for t in texts if t]
    english, foreign = _languages("\n\n".join(texts))
    return english > foreign and shows(shown_by("\n\n".join(filter(in_english, texts))))


def fix_page(texts: dict) -> dict:
    """{key: new text} for the regions of a page (*texts*: {key: text}) with a misread long s."""
    return fix_regions(texts) if on_page(texts.values()) else {}


def fix_regions(texts: dict) -> dict:
    """:func:`fix_page` for regions of a page known to have the long s."""
    return {k: new for k, t in texts.items() if t and in_english(t) and (new := fix_text(t)) != t}
