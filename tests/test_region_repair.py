"""Tests for the post-recognition RegionRepair stage."""

from __future__ import annotations

import pytest

from PIL import Image

from newspaper_ocr.models import BBox, PageLayout, Region
from newspaper_ocr.recognizers.base import RegionRecognizer
from newspaper_ocr.region_repair import RegionRepair


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _r(x0, y0, x1, y1, text="", status="ok", label="text") -> Region:
    return Region(bbox=BBox(x0, y0, x1, y1), image=Image.new("RGB", (1, 1)),
                  label=label, text=text, status=status)


def _layout(regions, w=1000, h=1000, ordered=False, lines_detected=False):
    return PageLayout(image=Image.new("RGB", (w, h), "white"), regions=regions,
                      width=w, height=h, ordered=ordered,
                      lines_detected=lines_detected)


class FakeRecognizer(RegionRecognizer):
    """Returns ``texts[bbox tuple]`` (or empty) and records each crop it read."""

    def __init__(self, texts=None):
        self.texts = texts or {}
        self.seen: list[tuple[int, int, int, int]] = []

    def recognize(self, region: Region) -> Region:
        box = region.bbox.to_tuple()
        self.seen.append(box)
        region.text = self.texts.get(box, "")
        region.status = "ok"
        return region


def _texts(layout):
    return [r.text for r in layout.regions]


# ---------------------------------------------------------------------------
# Pass 1: lossless dedup
# ---------------------------------------------------------------------------

def test_near_duplicate_keeps_the_clean_read():
    out = RegionRepair().repair(_layout([
        _r(0, 0, 100, 100, "hello world", status="error"),
        _r(2, 2, 100, 100, "hello world"),
    ]))
    assert len(out.regions) == 1 and out.regions[0].status == "ok"


def test_near_duplicate_folds_new_passages_not_variant_words():
    """A one-word variant is a misread of the same text; a passage of four or
    more words only the dropped read has is appended (#40)."""
    regions = [_r(0, 0, 100, 100, "alpha bravo charlie"),
               _r(2, 2, 100, 100, "alpha bravo delta")]
    out = RegionRepair().repair(_layout(regions))
    assert _texts(out) == ["alpha bravo charlie"]

    shared = "alpha bravo charlie echo foxtrot golf hotel"
    regions = [_r(0, 0, 100, 100, shared),
               _r(2, 2, 100, 100, shared + " india juliet kilo lima", status="error")]
    out = RegionRepair().repair(_layout(regions))
    assert _texts(out) == [shared + "\nindia juliet kilo lima"]

    out = RegionRepair(lossless=False).repair(_layout(
        [_r(0, 0, 100, 100, "alpha bravo charlie"), _r(2, 2, 100, 100, "alpha bravo delta")]))
    assert _texts(out) == ["alpha bravo charlie"]


def test_strict_substring_inner_region_dropped():
    out = RegionRepair().repair(_layout([
        _r(0, 0, 200, 400, "First para. Second para."),
        _r(0, 0, 200, 100, "first para"),
    ]))
    assert _texts(out) == ["First para. Second para."]


def test_fuzzy_overlap_is_not_dropped():
    out = RegionRepair().repair(_layout([
        _r(0, 0, 200, 400, "First para. Second para."),
        _r(0, 0, 200, 100, "first pora"),          # OCR variant, not a substring
    ]))
    assert len(out.regions) == 2


# ---------------------------------------------------------------------------
# Pass 2: container split
# ---------------------------------------------------------------------------

# A full-column read (A) whose two paragraph reads (B, C) cover 800 of its
# 1000px; the gap at y=400..500 holds text only the container saw.
CONTAINER = (0, 0, 200, 1000, "aaaa bbbb cccc")
INNER_B = (0, 0, 200, 400, "aaaa eeee")
INNER_C = (0, 500, 200, 900, "bbbb ffff")
GAP_STRIP = (0, 400, 200, 500)


def test_container_split_recovers_gap_and_drops_container():
    rec = FakeRecognizer({GAP_STRIP: "cccc"})
    out = RegionRepair(rec).repair(_layout([_r(*CONTAINER), _r(*INNER_B), _r(*INNER_C)]))
    assert _texts(out) == ["aaaa eeee", "bbbb ffff", "cccc"]
    assert out.regions[2].bbox.to_tuple() == GAP_STRIP
    # Both uncovered strips (the gap and the 900..1000 tail) were re-read.
    assert set(rec.seen) == {GAP_STRIP, (0, 900, 200, 1000)}


# iou_merge=1.01 turns off pass 3 so these isolate the split; see
# test_kept_container_is_then_merged_with_its_paragraphs for the interaction.
NO_MERGE = dict(iou_merge=1.01)


def test_container_with_unique_tokens_is_kept():
    rec = FakeRecognizer({GAP_STRIP: "cccc"})
    out = RegionRepair(rec, **NO_MERGE).repair(_layout([
        _r(*CONTAINER[:4], "aaaa bbbb cccc zzzz"), _r(*INNER_B), _r(*INNER_C)]))
    assert "aaaa bbbb cccc zzzz" in _texts(out)
    assert len(out.regions) == 3


def test_container_split_needs_a_recognizer():
    out = RegionRepair(**NO_MERGE).repair(_layout([_r(*CONTAINER), _r(*INNER_B), _r(*INNER_C)]))
    assert _texts(out) == ["aaaa bbbb cccc", "aaaa eeee", "bbbb ffff"]


def test_kept_container_is_then_merged_with_its_paragraphs():
    """Known behavior: a container that survives pass 2 overlaps its paragraph
    reads enough (IoU 0.4 >= iou_merge 0.3) for pass 3 to treat them as ad
    fragments, so the merged text repeats the paragraphs."""
    out = RegionRepair().repair(_layout([_r(*CONTAINER), _r(*INNER_B), _r(*INNER_C)]))
    assert _texts(out) == ["aaaa bbbb cccc\naaaa eeee\nbbbb ffff"]


# ---------------------------------------------------------------------------
# Pass 3: fragmented-ad merge
# ---------------------------------------------------------------------------

FRAG_1 = (0, 0, 300, 300, "sale today")
FRAG_2 = (50, 50, 350, 350, "great sale")
UNION = (0, 0, 350, 350)


def test_fragments_merged_and_reread_once():
    rec = FakeRecognizer({UNION: "great sale today"})
    out = RegionRepair(rec).repair(_layout([_r(*FRAG_1), _r(*FRAG_2)]))
    assert len(out.regions) == 1
    assert out.regions[0].bbox.to_tuple() == UNION
    assert out.regions[0].text == "great sale today"


def test_merge_appends_member_text_the_reread_missed():
    rec = FakeRecognizer({UNION: "sale"})
    out = RegionRepair(rec).repair(_layout([_r(*FRAG_1), _r(*FRAG_2)]))
    assert len(out.regions) == 1
    for word in ("today", "great"):
        assert word in out.regions[0].text


def test_merge_without_recognizer_concatenates_members():
    out = RegionRepair().repair(_layout([_r(*FRAG_1), _r(*FRAG_2)]))
    assert _texts(out) == ["sale today\ngreat sale"]


def test_merge_skipped_when_union_would_swallow_a_sibling():
    rec = FakeRecognizer({UNION: "great sale today"})
    sibling = _r(100, 100, 200, 200, "other text")
    out = RegionRepair(rec).repair(_layout([_r(*FRAG_1), _r(*FRAG_2), sibling]))
    assert len(out.regions) == 3 and UNION not in rec.seen


def test_merge_skipped_when_union_covers_most_of_the_page():
    rec = FakeRecognizer({UNION: "great sale today"})
    out = RegionRepair(rec).repair(_layout([_r(*FRAG_1), _r(*FRAG_2)], w=400, h=400))
    assert len(out.regions) == 2


# ---------------------------------------------------------------------------
# Contract: non-destructive, ids, layout flags, reading order
# ---------------------------------------------------------------------------

def test_input_layout_is_untouched():
    regions = [_r(0, 0, 100, 100, "alpha bravo charlie"),
               _r(2, 2, 100, 100, "alpha bravo delta")]
    for i, r in enumerate(regions):
        r.id = f"orig{i}"
    layout = _layout(regions)
    RegionRepair().repair(layout)
    assert layout.regions is regions and len(regions) == 2
    assert [r.text for r in regions] == ["alpha bravo charlie", "alpha bravo delta"]
    assert [r.id for r in regions] == ["orig0", "orig1"]


def test_ids_renumbered_and_flags_preserved():
    out = RegionRepair().repair(_layout(
        [_r(0, 0, 100, 100, "a"), _r(300, 0, 400, 100, "b")],
        ordered=True, lines_detected=True))
    assert [r.id for r in out.regions] == ["r0", "r1"]
    assert out.ordered and out.lines_detected


def test_recovered_strip_inserted_into_detector_order():
    column_2 = (300, 0, 500, 1000, "gggg")
    regions = lambda: [_r(*CONTAINER), _r(*INNER_B), _r(*INNER_C), _r(*column_2)]
    rec = FakeRecognizer({GAP_STRIP: "cccc"})

    ordered = RegionRepair(rec).repair(_layout(regions(), ordered=True))
    assert _texts(ordered) == ["aaaa eeee", "cccc", "bbbb ffff", "gggg"]

    unordered = RegionRepair(rec).repair(_layout(regions()))
    assert _texts(unordered) == ["aaaa eeee", "bbbb ffff", "gggg", "cccc"]


# ---------------------------------------------------------------------------
# drop_duplicate_regions (the pipeline's default dedup)
# ---------------------------------------------------------------------------

def test_drop_duplicate_regions_removes_a_contained_reread():
    from newspaper_ocr.region_repair import drop_duplicate_regions

    story = "The 1962-63 edition of the Yackety Yack will be distributed Friday."
    layout = _layout([_r(0, 0, 400, 600, story + " ID cards are needed."),
                      _r(10, 10, 390, 200, story)], ordered=True)
    out = drop_duplicate_regions(layout)
    assert _texts(out) == [story + " ID cards are needed."]
    assert out.ordered and len(layout.regions) == 2  # input untouched


@pytest.mark.parametrize("outer, inner", [
    ("Bonds amount to $500,000. More details below.", "Bonds amount to $50,000."),
    ("Subscription price $100 a year, in advance.", "Subscription price $1.00 a year"),
    ("The bill includes $150,000 for the new road.", "$50,000 for the new road."),
])
def test_drop_duplicate_regions_keeps_a_contained_read_with_a_different_amount(outer, inner):
    from newspaper_ocr.region_repair import drop_duplicate_regions

    layout = _layout([_r(0, 0, 400, 600, outer), _r(10, 10, 390, 200, inner)])
    assert _texts(drop_duplicate_regions(layout)) == [outer, inner]


def test_drop_duplicate_regions_keeps_distinct_overlapping_text():
    from newspaper_ocr.region_repair import drop_duplicate_regions

    layout = _layout([_r(0, 0, 400, 600, "A headline about the honor council."),
                      _r(10, 10, 390, 200, "Classified: room for rent, call 929-0000.")])
    assert len(drop_duplicate_regions(layout).regions) == 2


# ---------------------------------------------------------------------------
# drop_repeated_lines
# ---------------------------------------------------------------------------

COLUMN = ("The council met on Tuesday evening to debate the new road.\n"
          "Mr. Smith rose to speak against the bond issue at length.\n"
          "The vote was put off until the next regular meeting.")


def test_repeated_lines_dropped_from_partly_overlapping_box():
    """A paragraph box half inside a column box re-reads two of its lines,
    with an OCR variant; those lines go and its own line stays (#35)."""
    from newspaper_ocr.region_repair import drop_repeated_lines

    column = _r(0, 0, 400, 900, COLUMN)
    para = _r(0, 500, 400, 1100,
              "Mr. Smith rose to speak against the bond issne at length.\n"
              "The vote was put off until the next regular meeting.\n"
              "Church notices will be found on the fourth page today.")
    out = drop_repeated_lines([column, para])
    assert out[0].text == COLUMN
    assert out[1].text == "Church notices will be found on the fourth page today."
    assert out[1].text_primary.startswith("Mr. Smith")


def test_fully_repeated_box_is_removed():
    from newspaper_ocr.region_repair import drop_repeated_lines

    out = drop_repeated_lines([_r(0, 0, 400, 900, COLUMN),
                               _r(0, 0, 400, 300, COLUMN.split("\n")[0])])
    assert [r.text for r in out] == [COLUMN]


def test_numbers_keep_decimal_points_and_drop_commas():
    from newspaper_ocr.region_repair import _numbers

    assert _numbers("$50,000 and $1.00, 1888.") == {"50000", "1.00", "1888"}
    assert _numbers("$1.00") != _numbers("$100")
    assert _numbers("worth .50 a pound") == {".50"} != _numbers("worth 50 a pound")


@pytest.mark.parametrize("outer, inner, dup", [
    ("Wholesale prices this week.", "SALE", False),
    ("Tickets $100. Coat check $1.00.", "Tickets $1.00", False),
    ("Cole wins today.", "École", False),
    ("THE COUNCIL MEETS\nThe council meets tonight.", "The Council Meets", True),
    ("Price, $1.00 a year.", "price $1.00", True),
    ("The news-paper is out.", "newspaper", True),
    ("The news-\npaper is out.", "the newspaper", True),
    ("The news paper is out.", "newspaper is", True),
    ("Bonds of $50,000 voted.", "bonds of $50000", True),
    ("Bonds $50,000 voted.", "Bonds $50", False),
    ("Sold at $1.50 each.", "$50 each", False),
    ("Sold at $.50 each.", "$.50 each", True),
    ("Tickets $100 and $1.00 at the door.", "Tickets $1.00 and $100", False),
    ("WHOLE_SALE today.", "SALE", False),
])
def test_contained_means_whole_words_in_one_run(outer, inner, dup):
    from newspaper_ocr.region_repair import _contained

    assert _contained(inner, outer) is dup


def test_contained_only_drops_a_whole_repeat_and_nothing_else():
    from newspaper_ocr.region_repair import drop_duplicate_regions

    article = "THE COUNCIL MEETS\nThe council meets tonight at the hall."
    head = _r(10, 10, 390, 60, "THE COUNCIL MEETS")
    partial = _r(10, 300, 390, 400, "The council meets tonight at the hall until Monday.")   # repeat + continuation
    near = _r(0, 0, 400, 590, "THE COUNCIL MEETS\nThe council meets tonight at the hall. $1.00")  # IoU >= 0.6
    out = drop_duplicate_regions(_layout([_r(0, 0, 400, 600, article), head, partial, near]), contained_only=True)
    texts = _texts(out)
    assert "THE COUNCIL MEETS" not in texts                                   # whole repeat: gone
    assert "The council meets tonight at the hall until Monday." in texts     # continuation kept
    assert any("$1.00" in t for t in texts) and article in texts            # no near-duplicate fold


def test_repeated_line_with_a_new_number_is_kept():
    """Trigrams skip digits: a nested box's line matching the larger read in words but carrying an amount the
    larger read lacks is new text, not a repeat."""
    from newspaper_ocr.region_repair import drop_repeated_lines

    big = _r(0, 0, 400, 900, "The town council met last night.\nBonds amount to the sum voted.")
    small = _r(0, 500, 400, 600, "Bonds amount to $50,000 the sum voted.")
    out = drop_repeated_lines([big, small])
    assert [r.text for r in out] == [big.text, "Bonds amount to $50,000 the sum voted."]
    same = _r(0, 500, 400, 600, "Bonds amount to the sum voted.")
    assert [r.text for r in drop_repeated_lines([_r(0, 0, 400, 900, big.text), same])] == [big.text]


def test_short_lines_and_separate_boxes_are_kept():
    from newspaper_ocr.region_repair import drop_repeated_lines

    regions = [_r(0, 0, 400, 900, COLUMN),
               _r(0, 0, 400, 300, "THE COUNCIL"),            # under three words
               _r(500, 0, 900, 900, COLUMN.split("\n")[1])]  # no overlap: an ad printed twice
    out = drop_repeated_lines(regions)
    assert len(out) == 3


def test_text_less_regions_are_kept():
    from newspaper_ocr.region_repair import drop_repeated_lines

    out = drop_repeated_lines([_r(0, 0, 400, 900, COLUMN),
                               _r(0, 0, 400, 300, "", label="image")])
    assert len(out) == 2


def test_near_duplicate_reread_with_a_misread_word_is_not_printed_twice():
    """Two reads of one paragraph that differ by a misread word fold to one
    copy, not both concatenated (#40)."""
    a = ("The council met on Tuesday evening to debate the new road.\n"
         "Mr. Smith rose to speak against the bond issue at length.\n"
         "The vote was put off until the next regular meeting.")
    b = a.replace("bond issue", "bond issne")
    out = RegionRepair().repair(_layout([_r(0, 0, 400, 300, a),
                                         _r(2, 2, 400, 300, b)]))
    assert _texts(out) == [a]


def test_near_duplicate_keeps_a_line_only_the_dropped_read_has():
    a = "The council met on Tuesday evening to debate the new road."
    b = a + "\nChurch notices will be found on the fourth page today."
    out = RegionRepair().repair(_layout([_r(0, 0, 400, 300, b, status="error"),
                                         _r(2, 2, 400, 300, a)]))
    assert _texts(out) == [b]


def test_near_duplicate_single_line_read_keeps_its_new_sentence():
    """VLM reads often have no line breaks: a new sentence on the same line as
    a duplicated paragraph is still appended."""
    a = "The council met on Tuesday evening to debate the new road."
    b = a + " Church notices will be found on the fourth page today."
    out = RegionRepair().repair(_layout([_r(0, 0, 400, 300, a),
                                         _r(2, 2, 400, 300, b, status="error")]))
    assert _texts(out) == [a + "\nChurch notices will be found on the fourth page today."]


def test_near_duplicate_short_variant_is_not_printed_twice():
    out = RegionRepair().repair(_layout([_r(0, 0, 400, 300, "The council met today"),
                                         _r(2, 2, 400, 300, "The council met tomorrow")]))
    assert _texts(out) == ["The council met tomorrow"]   # one copy: the longer read


def test_fold_keeps_a_read_that_is_not_the_same_text():
    from newspaper_ocr.region_repair import fold_new_text
    kept = "Minutes of the board meeting were approved today."
    assert fold_new_text("", "Fire at noon") == "Fire at noon"
    assert fold_new_text(kept, "Painted iron gates of the old village square.") == (
        kept + "\nPainted iron gates of the old village square.")
