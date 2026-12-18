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


#: An approximate seam match must cover at least this many characters, with
#: this similarity, and the same numbers on both sides: two directory entries
#: that differ only in a lot number are different text, not an overlap.
SEAM_MIN_FUZZY = 24
SEAM_SIMILARITY = 0.9


def _seam_cut(result: str, text: str, overlap_chars: int) -> tuple[int, int] | None:
    """Where to splice *text* onto *result*: (keep result[:i], then text[j:]),
    or None. Only a suffix of *result* aligned with a prefix of *text* counts:
    exact (down to 11 chars), or fuzzy (an OCR misread in the overlap) over at
    least SEAM_MIN_FUZZY chars with SEAM_SIMILARITY and identical numbers.
    """
    import difflib
    import re

    upper = min(overlap_chars * 2, len(result), len(text))
    for length in range(min(overlap_chars, upper), 10, -1):
        if result.endswith(text[:length]):
            return len(result) - length, 0
    for length in range(upper, SEAM_MIN_FUZZY - 1, -1):
        a = result[-length:]
        for d in (0, -1, 1, -2, 2):
            if not SEAM_MIN_FUZZY <= length + d <= len(text):
                continue
            b = text[:length + d]
            sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
            if sm.ratio() < SEAM_SIMILARITY:
                continue
            blocks = [m for m in sm.get_matching_blocks() if m.size]
            i, j = blocks[0].a, blocks[0].b
            end_b = blocks[-1].b + blocks[-1].size
            if j > 2 or blocks[-1].a + blocks[-1].size < len(a) - 2:
                continue        # must start at text's head and run to result's end
            if re.findall(r"\d+", a[i:]) != re.findall(r"\d+", b[j:end_b]):
                continue
            return len(result) - length + i, j
    return None


def merge_chunk_texts(texts: list[str], overlap_chars: int = 80) -> str:
    """Concatenate chunk *texts*, removing the text duplicated across the seam.

    For each adjoining pair, the end of the accumulated result is aligned with
    the start of the next chunk (:func:`_seam_cut`); where they agree, the
    overlap is kept once, otherwise the chunks are joined with a newline. The
    next chunk's opening is never searched for further back in the result: a
    heading or entry repeated above the seam is not the overlap.
    """
    if not texts:
        return ""

    result = texts[0]
    for text in texts[1:]:
        base = result.rstrip()
        cut = _seam_cut(base, text, overlap_chars)
        result = base[:cut[0]] + text[cut[1]:] if cut else result + "\n" + text
    return result
