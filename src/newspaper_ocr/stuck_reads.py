"""Tables the loop guard cut at their dot leaders ("Richmond . . . . . . 3 7 1" kept as "Richmond . ."): GLM-OCR can get
stuck writing the dots.  At twice the size it mostly doesn't, so the band is read once more that way, and that read is
taken whole in place of the cut one where :func:`better` says so, or not at all."""
from __future__ import annotations

from collections import Counter

from newspaper_ocr import repetition as rep
from newspaper_ocr.markup import strip_html

#: The second read must have this many times the cut one's words...
MORE = 1.5
#: ...and at least this many more...
MORE_WORDS = 5
#: ...with this share of the cut one's among them.
KEPT = 0.8

_DOTS = set(".·•…‥_-–—")


def stuck(text: str) -> bool:
    """Whether a read ends in a loop of nothing but dots (or dashes)."""
    plain = strip_html(text).rstrip()
    loop = rep.tail_loop(plain)
    return loop is not None and all(c in _DOTS or c.isspace() for c in plain[loop[0]:loop[0] + loop[1]])


def _words(text: str) -> Counter:
    keys = (w.lower().strip(".,:;'\"()[]!?*·•…‥_-–—") for w in strip_html(text).split())
    return Counter(k for k in keys if any(c.isalnum() for c in k))


def better(cut: str, second: str) -> bool:
    """Whether *second* should stand in for *cut*: half as many words again, most of the cut read's words among them, and
    no fewer figures (at twice the size the amounts of a faint list can go missing).

    It doesn't ask for the cut read's own figures back, or its last name: where the model got stuck it had often misread
    those too.  On 544 pages that were not used to choose the rule, asking for them
    turned away 28 of 45 reads, as good as the rest."""
    a, b = _words(cut), _words(second)

    def figures(c):
        return sum(n for w, n in c.items() if any(x.isdigit() for x in w))
    n = sum(a.values())
    return (sum(b.values()) >= max(MORE * n, n + MORE_WORDS) and sum((a & b).values()) >= KEPT * n
            and figures(b) >= figures(a))
