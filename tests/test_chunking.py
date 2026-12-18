"""Tests for vertical chunking helpers."""

from newspaper_ocr import chunking


class TestChunkSpans:
    def test_short_region_is_a_single_span(self):
        assert chunking.chunk_spans(400, chunk_height=500) == [(0, 400)]
        assert chunking.chunk_spans(500, chunk_height=500) == [(0, 500)]

    def test_tall_region_splits_with_overlap(self):
        spans = chunking.chunk_spans(1200, chunk_height=500, overlap=50)
        # bands: 0-500, 450-950, 900-1200
        assert spans == [(0, 500), (450, 950), (900, 1200)]

    def test_spans_cover_full_height_and_end_exactly(self):
        spans = chunking.chunk_spans(1337, chunk_height=500, overlap=50)
        assert spans[0][0] == 0
        assert spans[-1][1] == 1337
        # consecutive bands overlap by exactly `overlap`
        for (a0, a1), (b0, b1) in zip(spans, spans[1:]):
            assert a1 - b0 == 50

    def test_overlap_not_smaller_than_chunk_height_does_not_hang(self):
        # overlap >= chunk_height would make y never advance; it must be clamped.
        spans = chunking.chunk_spans(1000, chunk_height=100, overlap=100)
        assert spans[0] == (0, 100)
        assert spans[-1][1] == 1000
        starts = [s for s, _ in spans]
        assert starts == sorted(starts)
        assert len(set(starts)) == len(starts)  # strictly advancing, finite


class TestMergeChunkTexts:
    def test_empty(self):
        assert chunking.merge_chunk_texts([]) == ""

    def test_single(self):
        assert chunking.merge_chunk_texts(["hello world"]) == "hello world"

    def test_overlap_is_deduplicated(self):
        # end of chunk A repeats at the start of chunk B
        a = "the quick brown fox jumps over the lazy dog"
        b = "over the lazy dog and then went to sleep"
        merged = chunking.merge_chunk_texts([a, b])
        assert merged == "the quick brown fox jumps over the lazy dog and then went to sleep"
        assert merged.count("over the lazy dog") == 1

    def test_no_overlap_joins_with_newline(self):
        merged = chunking.merge_chunk_texts(["first paragraph here", "totally different second"])
        assert merged == "first paragraph here\ntotally different second"


def test_a_heading_repeated_above_the_seam_is_not_the_overlap():
    """Codex review of #65: the next band's opening found earlier in the result
    used to splice there and drop the unique paragraph after it."""
    out = chunking.merge_chunk_texts(["PUBLIC NOTICE\nUnique paragraph here", "PUBLIC NOTICE\nMore text"])
    assert "Unique paragraph here" in out and "More text" in out


def test_a_near_seam_match_still_splices():
    a = "the sheriff arrived at noon and the crowd dispersed quickly."
    b = "the crowd dispersed quickly. Later that evening"
    out = chunking.merge_chunk_texts([a + " ", b])
    assert out.count("the crowd dispersed quickly") == 1 and out.endswith("Later that evening")


def test_entries_that_differ_only_in_a_number_are_both_kept():
    """Codex round 2: a 13-char head matched 7 chars before the seam."""
    out = chunking.merge_chunk_texts(["PUBLIC NOTICE\nLot 12", "PUBLIC NOTICE\nLot 13"])
    assert "Lot 12" in out and "Lot 13" in out


def test_a_misread_in_the_overlap_still_splices():
    """Codex round 2: an OCR typo in the overlap ("statlon") stopped the exact
    match and printed the sentence twice."""
    out = chunking.merge_chunk_texts(["They arrived at the station before sunrise.",
                                      "They arrived at the statlon before sunrise. Next day"])
    assert out.count("before sunrise") == 1 and out.endswith("Next day")


def test_longer_entries_with_different_numbers_are_both_kept():
    a = "Notice of sale. Lot 12, Block 4, on Smith street"
    b = "Notice of sale. Lot 13, Block 4, on Smith street, to the highest bidder"
    out = chunking.merge_chunk_texts([a, b])
    assert "Lot 12" in out and "Lot 13" in out
