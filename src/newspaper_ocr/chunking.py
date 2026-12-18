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


def _agree(a: str, b: str) -> bool:
    """*a* and *b* are one stretch of print read twice (see SEAM_SIMILARITY)."""
    import difflib
    if _digits(a) != _digits(b):
        return False
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    edits = sum(max(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal")
    return sm.ratio() >= SEAM_SIMILARITY and edits <= max(1, len(a) // SEAM_CHARS_PER_EDIT)


def _seam_cut(prev: str, nxt: str, window: int) -> int | None:
    """Where *nxt* starts inside *prev* (an index into *prev*), or None.

    VLMs return a paragraph as one line, so the text printed in the pixel
    overlap sits mid-line at the end of *prev* and the start of *nxt*. The
    longest stretches shared by the last *window* chars of *prev* and the first
    *window* of *nxt* are tried as anchors: each puts the start of *nxt* at some
    point of *prev*, and is kept if what follows that point agrees with the
    start of *nxt* (exactly, from 11 chars, or by :func:`_agree` from 12). An
    alignment that would use up both texts whole is refused: two short chunks
    that look alike (two directory entries) are different text."""
    import difflib
    tail, head = prev[-window:], nxt[:window]
    base = len(prev) - len(tail)
    sm = difflib.SequenceMatcher(None, tail, head, autojunk=False)
    anchors = sorted((m for m in sm.get_matching_blocks() if m.size >= 6), key=lambda m: -m.size)[:3]
    for m in anchors:
        start = m.a - m.b                       # where nxt[0] falls in tail
        if start < 0:
            continue
        span = len(tail) - start
        if span < 11 or (base + start == 0 and len(nxt) <= span + 2):
            continue
        if span < len(nxt) and nxt[span - 1].isdigit() and nxt[span].isdigit():
            continue                            # "Entry for 12" isn't the start of "Entry for 123"
        if tail[start:] == nxt[:span] or (span >= 12 and _agree(tail[start:], nxt[:span])):
            return base + start
    return None


def merge_chunk_texts(texts: list[str], overlap_chars: int = 80, *,
                      overlap_px: int | None = None,
                      heights: list[int] | None = None,
                      spans: list[tuple[int, int]] | None = None) -> str:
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
    geometry. Where they agree the overlap is kept once; otherwise both are
    kept: a duplicated line is cheap, a deleted directory entry is silent loss.
    """
    if not texts:
        return ""
    if spans is not None:
        heights = [y1 - y0 for y0, y1 in spans]
    result = texts[0]
    for i, text in enumerate(texts[1:], 1):
        ov = overlap_px
        if spans is not None:
            ov = max(0, spans[i - 1][1] - spans[i][0])
        if ov == 0:
            result = result + "\n" + text
            continue
        window = 2 * overlap_chars
        if ov is not None and heights is not None:
            exp = [ov / h * len(t) for t, h in ((texts[i - 1], heights[i - 1]), (text, heights[i])) if h]
            if exp:
                window = min(MAX_SEAM_CHARS, int(2.5 * max(exp)) + 40)
        base = result.rstrip()
        cut = _seam_cut(base, text, window)
        result = base[:cut] + text if cut is not None else result + "\n" + text
    return result
