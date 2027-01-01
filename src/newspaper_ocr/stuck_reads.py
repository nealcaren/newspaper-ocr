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
#: ...and this share of its figures, exactly as they were and in order (so beside the same names).
KEPT_FIGURES = 0.95
#: A cut read of fewer words says too little to check the second one against.
MIN_WORDS = 3

_DOTS = set(".·•…‥_-–—")


def stuck(text: str) -> bool:
    """Whether a read ends in a loop of nothing but dots (or dashes)."""
    plain = strip_html(text).rstrip()
    loop = rep.tail_loop(plain)
    return loop is not None and all(c in _DOTS or c.isspace() for c in plain[loop[0]:loop[0] + loop[1]])


def _words(text: str) -> list[str]:
    """The words of a read, without its leaders.  Figures keep their signs and points ("-10", ".50", "$1.00", "1/2")."""
    out = []
    for w in re.sub(r"[.·•…‥_]{2,}|[·•…‥_]", " ", strip_html(text)).split():
        if any(c.isdigit() for c in w):
            out.append(w.strip("()[]'\"*,;:|").rstrip("."))
        elif w := w.lower().strip(".,:;'\"()[]!?*|-–—"):
            out.append(w)
    return [w for w in out if any(c.isalnum() for c in w)]


def better(cut: str, second: str) -> bool:
    """Whether *second* should stand in for *cut*: clearly more words, with the cut read's own still there in the same
    order, above all its figures, and the one it was cut at."""
    a, b = _words(cut), _words(second)
    if len(a) < MIN_WORDS or len(b) < max(MORE * len(a), len(a) + MORE_WORDS):
        return False
    kept = {m.a + i for m in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks() for i in range(m.size)}
    figures = {i for i, w in enumerate(a) if any(c.isdigit() for c in w)}
    return (len(a) - 1 in kept and len(kept) >= KEPT * len(a)
            and len(kept & figures) >= KEPT_FIGURES * len(figures))
