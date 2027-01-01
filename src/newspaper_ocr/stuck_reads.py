"""Tables the loop guard cut at their dot leaders ("Richmond . . . . . . 3 7 1" kept as "Richmond . ."): GLM-OCR can get
stuck writing the dots.  At twice the size it mostly doesn't, so the band is read once more that way, and that read is
taken whole in place of the cut one where :func:`better` says so, or not at all."""
from __future__ import annotations

import re
from difflib import SequenceMatcher

from newspaper_ocr import repetition as rep
from newspaper_ocr.markup import strip_html

#: The second read must have this many times the cut one's words...
MORE = 1.5
#: ...and at least this many more...
MORE_WORDS = 5
#: ...with this share of the cut one's among them, in order...
KEPT = 0.8
#: ...and this share of its figures, exactly as they were, in order and after the same word...
KEPT_FIGURES = 0.95
#: ...and the last words before each cut, this many of them.
AT_CUT = 3
#: How alike two readings of the word before a figure are, at least.
ALIKE = 0.6
#: A cut read of fewer words says too little to check the second one against.
MIN_WORDS = 3

_DOTS = set(".·•…‥_-–—")


def stuck(text: str) -> bool:
    """Whether a read ends in a loop of nothing but dots (or dashes)."""
    plain = strip_html(text).rstrip()
    loop = rep.tail_loop(plain)
    return loop is not None and all(c in _DOTS or c.isspace() for c in plain[loop[0]:loop[0] + loop[1]])


_LEADERS = re.compile(r"[.·•…‥_]{2,}|[·•…‥_]")
_AT_DOTS = re.compile(r"(?:[.·•…‥_]\s*){2,}$")
_FRACTION = re.compile(r"([¼-¾⅐-⅞])")


def _figure(w: str) -> bool:
    return any(c.isnumeric() for c in w)


def _words(text: str) -> tuple[list[str], set[int]]:
    """The words of a read, without its leaders, and which of them stand last before a cut (a line's end at dots, or the
    read's).  Figures keep their signs, points and stars ("-10", also printed "- 10"; ".50", "1/2", "*8:10"); a line
    written twice counts once."""
    out, last, seen, lines = [], set(), set(), strip_html(text).strip().splitlines()
    for n, line in enumerate(lines):
        words, sign, signs = [], "", 0
        for w in _FRACTION.sub(r" \1 ", _LEADERS.sub(" ", line)).split():
            if w in ("-", "–", "—", "−", "+", "*", "$", "£"):
                signs += 1
                sign = w if signs == 1 else ""             # more in a row are leaders
                continue
            if _figure(w):
                w = (sign + w).strip("()[]'\"\\,;:|").rstrip(".")
                words.append(re.sub("[–—−]", "-", w))
            elif any(c.isalnum() for c in w):
                words.append(w.lower().strip(".,:;'\"()[]!?*|-–—"))
            sign, signs = "", 0
        if len(words) > 1 and tuple(words) in seen:
            continue
        seen.add(tuple(words))
        out += words
        if n == len(lines) - 1 or _AT_DOTS.search(line):
            last |= set(range(len(out) - min(AT_CUT, len(words)), len(out)))
    return out, last


def better(cut: str, second: str) -> bool:
    """Whether *second* should stand in for *cut*: clearly more words, with the cut read's own still there in the same
    order, above all its figures, each after the word it followed, and the words it was cut at."""
    (a, last), (b, _) = _words(cut), _words(second)
    if len(a) < MIN_WORDS or len(b) < max(MORE * len(a), len(a) + MORE_WORDS):
        return False
    at = {m.a + i: m.b + i for m in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks() for i in range(m.size)}

    def follows(i: int) -> bool:
        """Whether the figure a[i] still comes after the word before it (or another reading of that word)."""
        if i == 0 or at.get(i - 1) == at[i] - 1:
            return True
        was, now = a[i - 1], b[at[i] - 1] if at[i] else ""
        return not _figure(was + now) and SequenceMatcher(None, was, now, autojunk=False).ratio() >= ALIKE
    figures = [i for i, w in enumerate(a) if _figure(w)]
    return (last <= set(at) and len(at) >= KEPT * len(a)
            and sum(i in at and follows(i) for i in figures) >= KEPT_FIGURES * len(figures))
