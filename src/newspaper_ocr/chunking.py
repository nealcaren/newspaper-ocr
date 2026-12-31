"""Vertical chunking for tall regions.

A region-level VLM can time out on a very tall column. Splitting the crop into
overlapping horizontal bands, OCRing each, and stitching the text back together
recovers those regions. The stitch removes the text duplicated by the pixel
overlap between adjacent bands.

Ported from the production dangerouspress-ocr pipeline (``chunked_ocr`` /
``_deduplicate_chunks``); the defaults match it (500px bands, 50px overlap).
"""
from __future__ import annotations

import os.path

#: Default band height and overlap, in pixels (production values).
CHUNK_HEIGHT = 500
CHUNK_OVERLAP = 50


def chunk_spans(
    height: int, chunk_height: int = CHUNK_HEIGHT, overlap: int = CHUNK_OVERLAP
) -> list[tuple[int, int]]:
    """Return ``(y0, y1)`` vertical bands covering *height* with *overlap*.

    A region no taller than *chunk_height* yields a single full-height span.
    """
    if height <= chunk_height:
        return [(0, height)]

    # Each step advances by (chunk_height - overlap); clamp overlap so that stays
    # positive, otherwise y never advances and the loop never terminates.
    overlap = max(0, min(overlap, chunk_height - 1))

    spans: list[tuple[int, int]] = []
    y = 0
    while y < height:
        y_end = min(y + chunk_height, height)
        spans.append((y, y_end))
        if y_end == height:
            break
        y = y_end - overlap
    return spans


#: Seam text read twice must agree to this similarity (difflib ratio), with at
#: most one edited character per ``SEAM_CHARS_PER_EDIT`` (minimum one: an OCR
#: misread, not a different word) and the same numbers.
SEAM_SIMILARITY = 0.9
SEAM_CHARS_PER_EDIT = 20
#: Most characters searched on each side of a seam (see merge_chunk_texts).
MAX_SEAM_CHARS = 600


def _digits(s: str) -> list[str]:
    import re
    return re.findall(r"\d+", s)


_DASHES = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"), "-")


def _fold(s: str) -> str:
    """*s* for comparing two reads, as long as it was: one read's small capitals ("RESPECTABLE") are the other's
    lower case, and a dash is a dash."""
    s = s.translate(_DASHES)
    low = s.lower()
    return low if len(low) == len(s) else "".join(c.lower() if len(c.lower()) == 1 else c for c in s)


#: So long a stretch in the overlap is the same print even if one digit of it was read two ways ("33, Carrick-street",
#: "35, Carrick-street").  In a shorter one the number is what tells two entries apart.
SEAM_DIGIT_CHARS = 120


def _one_digit_apart(a: str, b: str) -> bool:
    """Whether the numbers in *a* and *b* are the same but for one digit of one of them."""
    x, y = _digits(a), _digits(b)
    return [len(n) for n in x] == [len(n) for n in y] and sum(c != d for c, d in zip("".join(x), "".join(y))) == 1


def _digit_read_whole(upper: str, lower: str) -> str:
    """*lower*, which starts with the print *upper* is the first read of, with the digit they read two ways as the band
    that saw its line whole has it: the lower band on the line the upper one's edge cuts (its last), the upper band on
    the lower one's first, and with nothing to tell by, the upper band in the first half of the overlap."""
    n = len(upper)
    if not _one_digit_apart(upper, lower[:n]):
        return lower
    pairs = zip((i for i, c in enumerate(upper) if c.isdecimal()), (i for i, c in enumerate(lower[:n]) if c.isdecimal()))
    u, w = next((u, w) for u, w in pairs if upper[u] != lower[w])
    ends = "\n" in upper[u:] or "\n" in lower[w:n]          # its line ends in the overlap: whole in the upper
    starts = "\n" in upper[:u] or "\n" in lower[:w]         # and starts there: whole in the lower
    whole = u < n / 2 if ends == starts else ends
    return lower[:w] + upper[u] + lower[w + 1:] if whole else lower


def _cut_short(prev: str, cut: int, nxt: str) -> bool:
    """Whether ``prev[cut:]``, matched with the start of *nxt*, shows a band's edge: *nxt* starts inside a sentence of
    *prev*, or goes on with the one *prev* stops in. Without that it may be two entries, such as two lots of a sale
    that differ in their number only."""
    n = len(prev) - cut
    before = prev[:cut].rstrip(" \t")[-1:]
    goes_on = prev[-1:] not in tuple(".!?:;") and nxt[n:].strip() and "\n" not in nxt[max(0, n - 3):n + 3]
    return before.isalnum() or before == "," or bool(goes_on)


def _agree(a: str, b: str, digit: bool = False) -> bool:
    """*a* and *b* are one stretch of print read twice (see SEAM_SIMILARITY).  With *digit*, one digit may differ in a
    stretch of SEAM_DIGIT_CHARS."""
    import difflib
    if _digits(a) != _digits(b) and not (digit and len(a) >= SEAM_DIGIT_CHARS and _one_digit_apart(a, b)):
        return False
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    edits = sum(max(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal")
    return sm.ratio() >= SEAM_SIMILARITY and edits <= max(1, len(a) // SEAM_CHARS_PER_EDIT)


#: The first this-many characters of an aligned overlap must occur only once in
#: the previous chunk's searched text; repeated copy (ads, directory runs) can't
#: tell which occurrence the next chunk starts at.
SEAM_UNIQUE_CHARS = 20
#: Starting points this close are one: a letter only one of the reads has ("RE-spectable") puts what follows it, and so
#: the start, one off.
SEAM_SLACK = 3
#: A loose match (see _seam_cut) needs this many characters ("THE SENATE CAUCUS." is a heading, "The Senate caucus met"
#: its story), and this many first characters of the next chunk in place, so that the cut falls at them.
SEAM_LOOSE_CHARS = 30
SEAM_LOOSE_START = 3


def _seam_cut(prev: str, nxt: str, window: int, lo: int = 0, loose: bool = False) -> int | None:
    """Where *nxt* starts inside *prev* (an index into *prev*), or None.

    VLMs return a paragraph as one line, so the text printed in the pixel
    overlap sits mid-line at the end of *prev* and the start of *nxt*. Only
    ``prev[lo:]`` (the previous chunk's own text) is searched, at most its last
    *window* chars. The longest stretches it shares with the start of *nxt* are
    tried as anchors: each puts the start of *nxt* at some point of *prev*,
    which passes if what follows agrees with the start of *nxt* (exactly, from
    11 chars, or by :func:`_agree` from 12). Anything ambiguous keeps both
    texts (a duplicate is cheap, lost text is silent):

    - an alignment that uses up all of the previous chunk's text, unless exact
      (a short entry would vanish into a longer lookalike);
    - a cut inside a number, at either end ("112" / "12 Main Street",
      "Entry for 12" / "Entry for 123");
    - an overlap whose opening recurs in the searched text, or more than one
      passing alignment (repeated copy).

    With *loose*, capitals and kinds of dash don't count (from
    ``SEAM_LOOSE_CHARS``), and of starts within ``SEAM_SLACK`` of each other
    the one whose first characters match furthest is taken, at least
    ``SEAM_LOOSE_START`` of them. One digit may differ in a long overlap
    (``SEAM_DIGIT_CHARS``) that a band's edge cuts (:func:`_cut_short`).
    """
    import difflib
    first = max(lo, len(prev) - window)
    tail, head = prev[first:], nxt[:window]
    a, b = (_fold(tail), _fold(head)) if loose else (tail, head)
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    anchors = sorted((m for m in sm.get_matching_blocks() if m.size >= 6), key=lambda m: -m.size)[:3]
    passed = {}                                 # cut: how many first characters match there
    for m in anchors:
        start = m.a - m.b                       # where nxt[0] falls in tail
        if start < 0:
            continue
        span = len(tail) - start
        cut = first + start
        if span < 11:
            continue
        if span < len(nxt) and nxt[span - 1].isdigit() and nxt[span].isdigit():
            continue                            # "Entry for 12" isn't the start of "Entry for 123"
        if cut > 0 and prev[cut - 1].isdigit() and (prev[cut].isdigit() or nxt[:1].isdigit()):
            continue                            # nor is "12 Main Street" the end of "112 Main Street"
        if tail[start:] != head[:span]:
            if cut <= lo or span < 12:
                continue
            if not (_agree(tail[start:], head[:span])
                    or loose and span >= SEAM_LOOSE_CHARS and _agree(
                        a[start:], b[:span], digit=_cut_short(prev, cut, nxt))):
                continue
        same = len(os.path.commonprefix([a[start:], b]))
        if loose and same < SEAM_LOOSE_START:
            continue
        opening = a[start:start + SEAM_UNIQUE_CHARS]
        if a.count(opening) > 1 or _shifted_alignment(a, b, start, span, SEAM_SLACK if loose and same < 6 else 0, loose):
            return None
        passed[cut] = same
    if not passed or max(passed) - min(passed) > (SEAM_SLACK if loose else 0):
        return None
    return max(passed, key=passed.get)


def _shifted_alignment(tail: str, nxt: str, start: int, span: int, slack: int = 0,
                       digit: bool = False) -> bool:
    """Whether *nxt* would also line up with *tail* starting later than
    *start*, by more than *slack*: repeated copy, where it can't be told which
    occurrence the next chunk begins at."""
    for d in range(slack + 1, span - 10):
        s2 = start + d
        if tail[s2:s2 + 6] != nxt[:6]:
            continue
        rest = len(tail) - s2
        if tail[s2:] == nxt[:rest] or (rest >= 12 and _agree(tail[s2:], nxt[:rest], digit)):
            return True
    return False


def merge_chunk_texts(texts: list[str], overlap_chars: int = 80, *,
                      overlap_px: int | None = None,
                      heights: list[int] | None = None,
                      spans: list[tuple[int, int]] | None = None, strict_window: int | None = None) -> str:
    """Concatenate chunk *texts*, removing the text duplicated across the seam.

    Only text printed in the pixel overlap can repeat across a seam. *spans*
    (each chunk's (y0, y1) in one coordinate frame) gives each seam's real
    overlap, so chunks that don't overlap, such as the two either side of a
    band whose read failed, are joined as is; *overlap_px* and *heights* say the
    same for evenly overlapping chunks. With no pixel overlap the texts are
    joined with a newline. Otherwise the end of one chunk is aligned with the
    start of the next (:func:`_seam_cut`) within a window sized to the overlap:
    about overlap / height of each chunk's text, x2.5 plus 40 chars (at most
    ``MAX_SEAM_CHARS``), or ``2 * overlap_chars`` when the caller gives no
    geometry. A strict comparison goes first, within *strict_window* chars when
    given, then a loose one (capitals, dashes, a stray letter at the start)
    within the larger of the two. Only the text the previous chunk contributed
    is searched: a seam never reaches back into a chunk that doesn't touch this one. Where they
    agree the overlap is kept once; otherwise both are kept: a duplicated line
    is cheap, a deleted directory entry is silent loss.
    """
    if not texts:
        return ""
    if spans is not None:
        if len(spans) != len(texts):
            raise ValueError(f"merge_chunk_texts: {len(texts)} texts but {len(spans)} spans")
        heights = [y1 - y0 for y0, y1 in spans]
    result = texts[0]
    own = 0                                     # where the previous chunk's own text starts in result
    for i, text in enumerate(texts[1:], 1):
        ov = overlap_px
        if spans is not None:
            ov = max(0, spans[i - 1][1] - spans[i][0])
        if ov == 0:
            result, own = result + "\n" + text, len(result) + 1
            continue
        window = 2 * overlap_chars
        if ov is not None and heights is not None:
            exp = [ov / h * len(t) for t, h in ((texts[i - 1], heights[i - 1]), (text, heights[i])) if h]
            if exp:
                window = min(MAX_SEAM_CHARS, int(2.5 * max(exp)) + 40)
        base = result.rstrip()
        lo, strict = min(own, len(base)), strict_window or window
        cut = _seam_cut(base, text, strict, lo)
        if cut is None:
            cut = _seam_cut(base, text, max(strict, window), lo, loose=True)
        if cut is not None:
            result, own = base[:cut] + _digit_read_whole(base[cut:], text), cut
        else:
            result, own = result + "\n" + text, len(result) + 1
    return result
