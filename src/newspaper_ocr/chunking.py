"""Vertical chunking for tall regions.

A region-level VLM can time out on a very tall column. Splitting the crop into
overlapping horizontal bands, OCRing each, and stitching the text back together
recovers those regions. The stitch removes the text duplicated by the pixel
overlap between adjacent bands.

Ported from the production dangerouspress-ocr pipeline (``chunked_ocr`` /
``_deduplicate_chunks``); the defaults match it (500px bands, 50px overlap).
"""
from __future__ import annotations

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


#: Two lines read from the same printed line across a seam: this similarity
#: (difflib ratio), at most one edited character per ``LINE_CHARS_PER_EDIT``
#: (minimum one: an OCR misread, not a different word), and the same numbers. Only lines in the pixel overlap are
#: compared, so a near-match there is one line read twice; anywhere else it is
#: a different entry (a directory, a price list) and both are kept.
LINE_SIMILARITY = 0.9
LINE_CHARS_PER_EDIT = 20
#: Lines compared at each seam when the caller doesn't say how much overlaps.
DEFAULT_SEAM_LINES = 2


def _digits(s: str) -> list[str]:
    import re
    return re.findall(r"\d+", s)


def _same_line(a: str, b: str) -> bool:
    """Whether *a* and *b* are one printed line read twice: alike over the
    whole line, or the shorter one (a line cut at the crop edge, >= 12 chars)
    alike with the start of the longer; numbers identical either way."""
    import difflib
    a, b = a.strip(), b.strip()
    if not a or not b:
        return False
    short, long_ = sorted((a, b), key=len)
    if len(short) > 200:                    # bound the cost (quadratic in line length)
        short, long_ = short[:200], long_[:200]
    if len(long_) > 1.2 * len(short):
        if len(short) < 12:
            return False
        long_ = long_[:len(short)]
    if _digits(short) != _digits(long_):
        return False
    sm = difflib.SequenceMatcher(None, short, long_, autojunk=False)
    edits = sum(max(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal")
    return sm.ratio() >= LINE_SIMILARITY and edits <= max(1, len(short) // LINE_CHARS_PER_EDIT)


def _merge_pair(prev: str, nxt: str, k: int, overlap_chars: int) -> str:
    """Join two adjoining chunk reads (see :func:`merge_chunk_texts`)."""
    P = prev.rstrip().split("\n")
    N = nxt.lstrip("\n").split("\n")
    for j in range(min(k, len(P), len(N)), 0, -1):
        tail, head = P[len(P) - j:], N[:j]
        if all(_same_line(x, y) for x, y in zip(tail, head)):
            kept = [x if len(x.strip()) > len(y.strip()) else y for x, y in zip(tail, head)]
            return "\n".join(P[:len(P) - j] + kept + N[j:])
    # A seam through the middle of a line: the next chunk starts with the exact
    # end of the previous one's last line.
    last = P[-1]
    for length in range(min(overlap_chars, len(last), len(N[0])), 10, -1):
        if last.endswith(N[0][:length]):
            return "\n".join(P[:-1] + [last[:len(last) - length] + N[0]] + N[1:])
    return prev + "\n" + nxt


def merge_chunk_texts(texts: list[str], overlap_chars: int = 80, *,
                      overlap_px: int | None = None,
                      heights: list[int] | None = None) -> str:
    """Concatenate chunk *texts*, removing the text duplicated across the seam.

    Only text printed in the pixel overlap can repeat across a seam, and that
    is about ``overlap_px / line height`` lines. So each seam compares the last
    k lines of one chunk with the first k of the next, k = ceil(overlap_px /
    line height) + 1 (line height = the chunk's height in *heights* / its
    lines read; ``DEFAULT_SEAM_LINES`` when the caller doesn't know), and drops
    the next chunk's first j lines only if all j pair up with the previous
    chunk's last j (:func:`_same_line`). A seam through the middle of a line
    is spliced at an exact suffix/prefix match (11+ chars). Otherwise both are
    kept: a duplicated line is cheap, a deleted directory entry is silent loss.
    With ``overlap_px=0`` the chunks share no pixels and are joined as is.
    """
    import math
    if not texts:
        return ""
    if overlap_px == 0:
        return "\n".join(texts)
    result = texts[0]
    for i, text in enumerate(texts[1:], 1):
        k = DEFAULT_SEAM_LINES
        if overlap_px is not None and heights is not None:
            hs = []
            for t, h in ((texts[i - 1], heights[i - 1]), (text, heights[i])):
                n = sum(1 for ln in t.split("\n") if ln.strip())
                if n and h:
                    hs.append(h / n)
            if hs:
                k = min(6, math.ceil(overlap_px / min(hs)) + 1)
        result = _merge_pair(result, text, k, overlap_chars)
    return result
