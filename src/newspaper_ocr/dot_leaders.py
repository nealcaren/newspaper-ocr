"""Rows a read lost to dot leaders ("Richmond . . . . . . 3 7 1"): GLM-OCR can get stuck writing the dots, and the loop
guard then cuts the table there ("Richmond . .").

The band is read once more with its leaders painted out, and the rows that stood at the cut are taken from that read
(:func:`fill`).  They go in at the cut and nowhere else, whole lines at a time, and only where the lines around it are
found in the second read; the first read keeps every word it has.
"""
from __future__ import annotations

import re
from collections import Counter
from difflib import SequenceMatcher

import numpy as np
from PIL import Image

from newspaper_ocr import repetition as rep
from newspaper_ocr.markup import strip_html

#: Dots in a row, near each other with nothing between, that make a leader.
MIN_DOTS = 6
#: Of the first read's words, the second must have this share (and two of them, if it has two): it is the same print.
MIN_SAME = 0.5
#: ...and it must add this many words in all.
MIN_ADDED = 5
#: Two words of five letters or more that are this alike (difflib's ratio) are one word read two ways.
ALIKE = 0.8
#: Lines before a cut, and after it, that are looked for in the second read.
NEAR = 3

_DOT = ".·•…‥_-–—"
#: The dots a line was cut at: two or more at its end.
_CUT = re.compile(rf"\s*(?:[{re.escape(_DOT)}]\s*){{2,}}\Z|\s*[…‥]\s*\Z")
_TABLE = re.compile(r"<t[dr]\b|^\s*\|.*\|\s*$", re.I | re.M)


def stuck(text: str) -> bool:
    """Whether a read ends in a loop of nothing but dots (or dashes)."""
    plain = strip_html(text).rstrip()
    loop = rep.tail_loop(plain)
    return loop is not None and all(c in _DOT or c.isspace() for c in plain[loop[0]:loop[0] + loop[1]])


def paint_out(img: Image.Image) -> tuple[Image.Image, int]:
    """*img* in grey without its leaders, and how many dots went: specks no bigger than a full stop, MIN_DOTS or more on
    one line with no other ink between them (decimal points have figures between)."""
    import cv2
    g = np.asarray(img.convert("L"))
    _, ink = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, labels, stats, middle = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    letters = [s[3] for s in stats[1:] if s[3] >= 6]
    dot = max(3, 0.45 * float(np.median(letters))) if letters else 5
    runs: list[list] = []
    open_: list[list] = []                                 # the runs a speck further right can still go on
    for x, y, i in sorted((*middle[i], i) for i in range(1, n) if max(stats[i][2:4]) <= dot):
        open_ = [r for r in open_ if x - r[-1][0] <= 4 * dot]
        on = next((r for r in reversed(open_) if x > r[-1][0] and abs(y - r[-1][1]) <= 0.5 * dot), None)
        if on is not None:
            last = stats[on[-1][2]]
            between = labels[max(0, int(y - dot / 2)):int(y + dot / 2) + 1, last[0] + last[2]:stats[i][0]]
            if any(stats[j][3] > dot or abs(middle[j][1] - y) > 0.5 * dot for j in np.unique(between) if j):
                on = None                                  # (but dots of the line that run together are no other ink)
        if on is None:
            runs.append([])
            on = runs[-1]
            open_.append(on)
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


def _key(word: str) -> str:
    """A word as compared: in small letters without the punctuation around it; a figure keeps its point, sign and
    brackets (5, .5, -5 and (5) are four figures)."""
    word = word.lower()
    if any(c.isdigit() for c in word):
        return word.rstrip(",;:.")
    return word.strip(_DOT + ",:;'\"()[]!?*")


def _words(line: str) -> list[tuple[str, int]]:
    """The words of *line* (not its dots and lone signs), as compared, and where each ends."""
    found = ((_key(m.group()), m.end()) for m in re.finditer(r"\S+", line))
    return [(k, end) for k, end in found if any(c.isalnum() for c in k)]


def _keys(line: str) -> list[str]:
    return [k for k, _ in _words(line)]


def _same_word(a: str, b: str) -> bool:
    if a == b:
        return True
    return (min(len(a), len(b)) >= 5 and a.isalpha() and b.isalpha()
            and SequenceMatcher(None, a, b, autojunk=False).ratio() >= ALIKE)


def _nearest(a: list[str], rows: dict[int, list[str]], cut: bool = False) -> int | None:
    """The row of *rows* that is *a* read twice: the one most like it, where no other is as like it.  *cut*: *a* was
    itself cut, so its end is missing."""
    like = sorted(((2 * sum((Counter(a) & Counter(s)).values()) / (len(a) + len(s)), j)
                   for j, s in rows.items() if _same_row(a, s, cut)), reverse=True)
    return like[0][1] if like and (len(like) == 1 or like[0][0] > like[1][0]) else None


def _same_row(a: list[str], b: list[str], cut: bool = False) -> bool:
    """Whether two lines are one row of print, read twice: they start with the same word, and have most of the
    shorter one's words in common."""
    if not a or not b or not _same_word(a[0], b[0]):
        return False
    common = sum((Counter(a) & Counter(b)).values()) + (a[0] != b[0])
    return common >= 0.6 * min(len(a), len(b)) and (cut or common >= 0.4 * max(len(a), len(b)))


def _same_passage(a: list[str], b: list[str]) -> bool:
    """Whether the shorter of two long lines is, for the most part, in the other."""
    n = min(len(a), len(b))
    return n >= 8 and sum((Counter(a) & Counter(b)).values()) >= 0.8 * n


def _rows_at(lines: list[str], i: int, second: list[list[str]]) -> tuple[int, int, int] | None:
    """Where the rows lost at line *i* of *lines* stand in *second* (its lines' words): (the cut row itself or -1, the
    first line after it, the line that ends them), or None where that can't be told."""
    words = [_keys(ln) for ln in lines]
    words[i] = _keys(_CUT.sub("", lines[i]))
    before = [k for k in range(i - 1, -1, -1) if words[k]][:NEAR]
    after = [k for k in range(i + 1, len(lines)) if words[k]][:NEAR]
    if before and sum(s == words[before[0]] for s in second) > 1:
        return None                                        # the line right above stands there more than once
    # the nearest line above the cut that is a line of the second read
    low = -1
    for steps, k in enumerate(before, 1):
        at = _nearest(words[k], dict(enumerate(second)), bool(_CUT.search(lines[k])))
        if at is not None:
            low = at
            break
    else:
        steps = 0
    high = len(second)
    if after:
        found = None
        for skipped, k in enumerate(after):
            at = _nearest(words[k], {j: s for j, s in enumerate(second) if j > low}, bool(_CUT.search(lines[k])))
            if at is not None:
                found = at - skipped                       # the lines passed over are the first read's own
                break
        if found is None:
            return None
        high = found
    row = -1
    if words[i]:
        n = len(words[i])
        rows = [j for j in range(low + 1, high) if second[j] and _same_word(words[i][0], second[j][0])
                and (len(second[j]) <= n or second[j][:n] == words[i] or n == 1
                     or sum((Counter(second[j]) & Counter(words[i])).values()) >= 0.5 * n)]
        exact = [j for j in rows if second[j][:n] == words[i]]
        below = next((j for j in range(low + 1, high) if second[j]), None)
        if len(rows) == 1 or len(exact) == 1:
            row = (exact or rows)[0]
        elif below in exact and (steps == 1 or not before):
            row = below                                    # several could be it: the one right below the line above
    if row >= 0:
        return row, row + 1, high
    if low < 0 or steps > 1:                               # no line to go by, or not the one right above
        return None
    return -1, low + 1, high


def fill(first: str, second: str) -> tuple[str, int, int]:
    """*first* with the rows it was cut at put in from *second*: (the text, how many words that added, how many cuts are
    left).  *first* itself where the second read isn't of the same print or adds too little."""
    lines, others = first.split("\n"), second.split("\n")
    cuts = [i for i, ln in enumerate(lines) if _CUT.search(ln)]
    a, b = Counter(_keys(first)), Counter(_keys(second))
    same = sum((a & b).values())
    few = same < max(1, min(2, sum(a.values())), MIN_SAME * sum(a.values()))
    if not cuts or few or _TABLE.search(first) or _TABLE.search(second):
        return first, 0, len(cuts)
    rows = [_keys(ln) for ln in others]
    kept = [_keys(ln) for i, ln in enumerate(lines) if i not in cuts]
    have, there = Counter(map(tuple, kept)), Counter(map(tuple, rows))
    out, added, left, used = [], 0, 0, 0
    for i, ln in enumerate(lines):
        spot = _rows_at(lines, i, rows) if i in cuts else None
        if spot is None or max(spot[0], spot[1]) < used or spot[2] < spot[1]:
            left += i in cuts
            out.append(ln)
            continue
        row, start, end = spot
        new = [k for k in range(start, end) if rows[k] and not any(_same_passage(rows[k], x) for x in kept)]
        more = Counter(tuple(rows[k]) for k in new if len(rows[k]) >= 2)
        if any(have[t] and have[t] + m > there[t] for t, m in more.items()):       # rows the first read has elsewhere
            left += 1
            out.append(ln)
            continue
        own = _keys(_CUT.sub("", ln))
        rest = ""
        if row >= 0 and len(rows[row]) > len(own) and all(map(_same_word, own, rows[row])):
            rest = others[row][_words(others[row])[len(own) - 1][1]:]              # the rest of the row it was cut in
        if not rest and not new:
            left += 1
            out.append(ln)
            continue
        out.append(_CUT.sub("", ln) + rest)
        out += [others[k] for k in new]
        added += len(_keys(rest)) + sum(len(rows[k]) for k in new)
        used = end
    if added < MIN_ADDED:
        return first, 0, len(cuts)
    return "\n".join(out), added, left
