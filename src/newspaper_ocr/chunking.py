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


#: An approximate seam match may end at most this many characters before the end
#: of the accumulated text (a stray period, hyphen or space read differently in
#: the overlap); a match further back would cut real text that follows it.
SEAM_SLACK = 12


def merge_chunk_texts(texts: list[str], overlap_chars: int = 80) -> str:
    """Concatenate chunk *texts*, removing the text duplicated across the seam.

    For each adjoining pair, find the longest prefix of the next chunk (down to
    11 chars) that ends the accumulated result, or reappears within
    ``SEAM_SLACK`` characters of its end, and splice there; if none is found,
    join with a newline.  The match has to sit at the seam: a prefix found
    earlier in the result (a heading repeated just above the seam) is not the
    overlap, and splicing there would drop the text after it.
    """
    if not texts:
        return ""

    result = texts[0]
    for text in texts[1:]:
        cut = -1
        upper = min(overlap_chars, len(result), len(text))
        for length in range(upper, 10, -1):
            head = text[:length]
            if result.endswith(head):
                cut = len(result) - length
                break
            idx = result.rfind(head, max(0, len(result) - length - SEAM_SLACK))
            if idx >= 0 and len(result) - (idx + length) <= SEAM_SLACK:
                cut = idx
                break
        result = result[:cut] + text if cut >= 0 else result + "\n" + text
    return result
