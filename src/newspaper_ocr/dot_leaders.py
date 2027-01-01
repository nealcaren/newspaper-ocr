"""Rows a read lost to dot leaders ("Richmond . . . . . . 3 7 1"): GLM-OCR can get stuck writing the dots, and the loop
guard then cuts the table at its first row.

The band is read once more with its leaders painted out, and only what the first read lacks is taken from that read
(:func:`fill`): where the two differ, the first one stands, so a figure it has is never changed.  On the 43 regions of
374 Library of Congress pages (1880-1930) that the loop guard cut in English print, 30 were stuck on dots, and they held
94% of the words lost there.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

import numpy as np
from PIL import Image

from newspaper_ocr import repetition as rep
from newspaper_ocr.markup import strip_html

#: Dots in a row, at even steps, that make a leader.
MIN_DOTS = 6
#: A run of words only the second read has is taken from this many on: fewer are as likely a word read two ways.
MIN_RUN = 3
#: Of the first read's words, the second must have this share, in order: it is the same print.
MIN_SAME = 0.5
#: ...and it must add this many words in all.
MIN_ADDED = 5
#: Two words this alike (difflib's ratio) are one word read two ways.
ALIKE = 0.6

_DOT = ".·•…‥_-–—"
_WORD = re.compile(r"\S+")


def stuck(text: str) -> bool:
    """Whether a read ends in a loop of nothing but dots (or dashes)."""
    plain = strip_html(text).rstrip()
    loop = rep.tail_loop(plain)
    return loop is not None and all(c in _DOT or c.isspace() for c in plain[loop[0]:loop[0] + loop[1]])


def paint_out(img: Image.Image) -> tuple[Image.Image, int]:
    """*img* in grey without its leaders, and how many dots went: specks no bigger than a full stop, MIN_DOTS or more on
    one line with little between them."""
    import cv2
    g = np.asarray(img.convert("L"))
    _, ink = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, _, stats, middle = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    letters = [s[3] for s in stats[1:] if s[3] >= 6]
    dot = max(3, 0.45 * float(np.median(letters))) if letters else 5
    runs: list[list] = []
    for x, y, i in sorted((*middle[i], i) for i in range(1, n) if max(stats[i][2:4]) <= dot):
        on = next((r for r in reversed(runs) if 0 < x - r[-1][0] <= 4 * dot and abs(y - r[-1][1]) <= 0.5 * dot), None)
        if on is None:
            runs.append([(x, y, i)])
        else:
            on.append((x, y, i))
    out, paper, gone = g.copy(), int(np.percentile(g, 70)), 0
    for r in runs:
        if len(r) < MIN_DOTS:
            continue
        gone += len(r)
        for _, _, i in r:
            x, y, w, h = stats[i][:4]
            out[max(0, y - 1):y + h + 1, max(0, x - 1):x + w + 1] = paper
    return Image.fromarray(out), gone


def _words(text: str) -> list[tuple[str, int, int]]:
    """Each word of *text* that is not only dots: (as compared, where it starts, where it ends)."""
    out = []
    for m in _WORD.finditer(text):
        key = m.group().lower().strip(_DOT + ",:;'\"()")
        if any(c.isalnum() for c in key):
            out.append((key, m.start(), m.end()))
    return out


def fill(first: str, second: str) -> tuple[str, int]:
    """*first* with the runs of words only *second* has put in where they stand there, and how many words that is;
    *first* itself and 0 where the second read isn't of the same print or adds too little."""
    a, b = _words(first), _words(second)
    m = SequenceMatcher(None, [w[0] for w in a], [w[0] for w in b], autojunk=False)
    if not a or sum(x.size for x in m.get_matching_blocks()) < MIN_SAME * len(a):
        return first, 0
    parts, at, added = [], 0, 0
    for op, i0, i1, j0, j1 in m.get_opcodes():
        more = (j1 - j0) - (i1 - i0)
        # the same spot read two ways (replace) is the first read's, unless a row or more is missing from it
        if op not in ("insert", "replace") or more < MIN_RUN:
            continue
        # words of the first read here stay; the second's that are those, read another way, go.  A stray word at the cut
        # is not its next word: taken for it, "Heavy" got the price of "Light"
        i = i0
        while i < i1 and SequenceMatcher(None, a[i][0], b[j0][0], autojunk=False).ratio() >= ALIKE:
            i, j0 = i + 1, j0 + 1
        end = a[i1 - 1][2] if i1 else 0
        parts.append(first[at:end].rstrip())
        before = second[b[j0 - 1][2] if j0 else 0:b[j0][1]]
        parts.append(("\n" if "\n" in before else " ") if end else "")
        parts.append(second[b[j0][1]:b[j1 - 1][2]])
        added += j1 - j0
        at = end
        after = re.match(rf"(?:\s+|[{re.escape(_DOT)}]+(?=\s|\Z))*", first[at:]).end()       # the dots it was cut at
        at += after
        if at < len(first):
            parts.append("\n" if j1 >= len(b) or "\n" in second[b[j1 - 1][2]:b[j1][1]] else " ")
    if added < MIN_ADDED:
        return first, 0
    return "".join(parts) + first[at:], added
