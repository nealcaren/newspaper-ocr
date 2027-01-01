"""Tests for LayoutProcessor."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from newspaper_ocr.layout_processor import LayoutProcessor
from newspaper_ocr.models import BBox, Line, PageLayout, Region


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _img(w: int = 10, h: int = 10) -> Image.Image:
    """Return a blank RGB image of the given size."""
    return Image.fromarray(np.zeros((h, w, 3), dtype=np.uint8))


def _region(
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    label: str = "text",
    confidence: float = 0.9,
    text: str = "",
) -> Region:
    return Region(
        bbox=BBox(x0, y0, x1, y1),
        image=_img(x1 - x0, y1 - y0),
        label=label,
        confidence=confidence,
        text=text,
    )


def _layout(
    regions: list[Region],
    w: int = 1000,
    h: int = 1500,
    lines_detected: bool = False,
) -> PageLayout:
    return PageLayout(
        image=_img(w, h),
        regions=regions,
        width=w,
        height=h,
        lines_detected=lines_detected,
    )


def _with_lines(region: Region) -> Region:
    """Attach one line to a region, as a line detector would."""
    b = region.bbox
    region.lines = [Line(bbox=BBox(b.x0, b.y0, b.x1, b.y1), image=region.image)]
    return region


# ---------------------------------------------------------------------------
# Enabled / disabled
# ---------------------------------------------------------------------------

def test_disabled_is_passthrough():
    """When enabled=False, process() returns the layout unchanged."""
    lp = LayoutProcessor(enabled=False)
    r = _region(0, 0, 100, 100, confidence=0.0)
    layout = _layout([r])
    result = lp.process(layout)
    assert result.regions == [r]


def test_enabled_by_default():
    lp = LayoutProcessor()
    assert lp.enabled is True


# ---------------------------------------------------------------------------
# Stage 1: _filter
# ---------------------------------------------------------------------------

def test_filter_removes_low_confidence():
    lp = LayoutProcessor(confidence_thresh=0.5)
    regions = [
        _region(0, 0, 200, 100, confidence=0.8),
        _region(0, 100, 200, 200, confidence=0.3),  # below threshold
        _region(0, 200, 200, 300, confidence=0.5),  # exactly at threshold -> kept
    ]
    kept = lp._filter(regions)
    assert len(kept) == 2
    assert all(r.confidence >= 0.5 for r in kept)


def test_filter_keeps_all_above_threshold():
    lp = LayoutProcessor(confidence_thresh=0.5)
    regions = [_region(0, i * 100, 200, (i + 1) * 100, confidence=0.9) for i in range(5)]
    kept = lp._filter(regions)
    assert len(kept) == 5


def test_filter_drops_all_below_threshold():
    lp = LayoutProcessor(confidence_thresh=0.9)
    regions = [_region(0, 0, 200, 100, confidence=0.1)]
    kept = lp._filter(regions)
    assert kept == []


# ---------------------------------------------------------------------------
# Stage 2: _rescue_low_confidence
# ---------------------------------------------------------------------------

def test_rescue_adds_non_overlapping_low_confidence():
    lp = LayoutProcessor(confidence_thresh=0.5)
    accepted = [_region(0, 0, 200, 100, confidence=0.9)]
    # This low-conf region is far away from accepted ones
    low_conf = [_region(300, 300, 500, 400, confidence=0.3)]
    rescued = lp._rescue_low_confidence(accepted, accepted + low_conf)
    assert len(rescued) == 2


def test_rescue_skips_heavily_overlapping():
    lp = LayoutProcessor(confidence_thresh=0.5)
    accepted = [_region(0, 0, 200, 200, confidence=0.9)]
    # Entirely inside the accepted region
    low_conf = _region(10, 10, 190, 190, confidence=0.3)
    result = lp._rescue_low_confidence(accepted, accepted + [low_conf])
    assert len(result) == 1  # low_conf not added


def test_ordered_rescue_sees_through_pictures():
    # A low-confidence hole inside MinerU's page-sized "image" (issue #30).
    page = _region(0, 0, 600, 400, confidence=1.0)
    page.label = "image"
    hole = _region(20, 20, 280, 380, confidence=0.3)
    layout = PageLayout(image=Image.new("RGB", (600, 400)), regions=[page, hole],
                        width=600, height=400, ordered=True)
    assert LayoutProcessor().process(layout).regions == [page, hole]


def test_rescue_ignores_too_small_candidates():
    lp = LayoutProcessor(confidence_thresh=0.5)
    accepted: list[Region] = []
    tiny = _region(0, 0, 10, 5, confidence=0.3)  # area=50, below 500 threshold
    result = lp._rescue_low_confidence(accepted, [tiny])
    assert result == []


# ---------------------------------------------------------------------------
# Stage 3: _deduplicate
# ---------------------------------------------------------------------------

def test_deduplicate_keeps_higher_confidence():
    lp = LayoutProcessor()
    # Two heavily overlapping same-label regions
    high = _region(0, 0, 200, 200, confidence=0.9)
    low = _region(5, 5, 195, 195, confidence=0.4)
    result = lp._deduplicate([high, low])
    assert len(result) == 1
    assert result[0].confidence == 0.9


def test_deduplicate_keeps_lower_confidence_if_higher():
    lp = LayoutProcessor()
    low = _region(0, 0, 200, 200, confidence=0.4)
    high = _region(5, 5, 195, 195, confidence=0.9)
    result = lp._deduplicate([low, high])
    assert len(result) == 1
    assert result[0].confidence == 0.9


def test_deduplicate_title_beats_text():
    lp = LayoutProcessor()
    title = _region(0, 0, 200, 80, label="paragraph_title", confidence=0.8)
    text = _region(5, 5, 195, 75, label="text", confidence=0.95)
    result = lp._deduplicate([title, text])
    assert len(result) == 1
    assert result[0].label == "paragraph_title"


def test_deduplicate_no_overlap_keeps_both():
    lp = LayoutProcessor()
    r1 = _region(0, 0, 100, 100)
    r2 = _region(200, 200, 300, 300)
    result = lp._deduplicate([r1, r2])
    assert len(result) == 2


def test_deduplicate_single_region():
    lp = LayoutProcessor()
    r = _region(0, 0, 100, 100)
    assert lp._deduplicate([r]) == [r]


# ---------------------------------------------------------------------------
# Stage 5: _reading_order (two-column layout)
# ---------------------------------------------------------------------------

def _two_column_layout(
    n_per_col: int = 4,
    col_w: int = 200,
    row_h: int = 100,
    gap: int = 50,
) -> tuple[PageLayout, list[Region]]:
    """Build a simple two-column layout with n_per_col rows each.

    Left column:  x = 0..col_w
    Right column: x = col_w+gap .. 2*col_w+gap
    Regions are created interleaved in list order to ensure reading order
    is not already correct.
    """
    left_regions = [
        _region(0, i * row_h, col_w, (i + 1) * row_h, text=f"L{i}")
        for i in range(n_per_col)
    ]
    right_regions = [
        _region(col_w + gap, i * row_h, 2 * col_w + gap, (i + 1) * row_h, text=f"R{i}")
        for i in range(n_per_col)
    ]
    # Interleave: R0, L0, R1, L1, ...  (wrong order intentionally)
    interleaved = []
    for l, r in zip(left_regions, right_regions):
        interleaved.extend([r, l])
    img_w = 2 * col_w + gap
    img_h = n_per_col * row_h
    layout = _layout(interleaved, w=img_w, h=img_h)
    return layout, left_regions + right_regions


def test_reading_order_left_column_first():
    """Left-column regions should all appear before right-column regions."""
    lp = LayoutProcessor()
    layout, _ = _two_column_layout(n_per_col=4)
    ordered = lp._reading_order(layout.regions)
    texts = [r.text for r in ordered]
    # All L* should come before any R*
    left_indices = [i for i, t in enumerate(texts) if t.startswith("L")]
    right_indices = [i for i, t in enumerate(texts) if t.startswith("R")]
    assert left_indices, "No left-column regions found"
    assert right_indices, "No right-column regions found"
    assert max(left_indices) < min(right_indices), (
        f"Left column not fully before right column: {texts}"
    )


def test_reading_order_top_to_bottom_within_column():
    """Within each column, regions should be sorted top-to-bottom."""
    lp = LayoutProcessor()
    layout, _ = _two_column_layout(n_per_col=4)
    ordered = lp._reading_order(layout.regions)
    left_ordered = [r for r in ordered if r.text.startswith("L")]
    right_ordered = [r for r in ordered if r.text.startswith("R")]
    for col_regions in (left_ordered, right_ordered):
        y_tops = [r.bbox.y0 for r in col_regions]
        assert y_tops == sorted(y_tops), f"Not top-to-bottom: {y_tops}"


def test_reading_order_single_column_fallback():
    """Single-column page should be sorted top-to-bottom."""
    lp = LayoutProcessor()
    # All same width -> single column detected
    regions = [_region(0, i * 100, 800, (i + 1) * 100, text=str(i)) for i in [3, 1, 0, 2]]
    layout = _layout(regions, w=800, h=400)
    ordered = lp._reading_order(layout.regions)
    y_tops = [r.bbox.y0 for r in ordered]
    assert y_tops == sorted(y_tops)


def test_reading_order_empty():
    lp = LayoutProcessor()
    assert lp._reading_order([]) == []


# ---------------------------------------------------------------------------
# Stage 6: _merge_adjacent
# ---------------------------------------------------------------------------

def test_merge_adjacent_combines_close_blocks():
    lp = LayoutProcessor()
    page = _img(200, 500)
    layout = _layout([], w=200, h=500)
    # Two vertically adjacent blocks with the same width -> should merge
    r1 = _region(0, 0, 200, 100, text="Hello")
    r2 = _region(0, 110, 200, 200, text="world")  # gap = 10 px
    merged = lp._merge_adjacent([r1, r2], page)
    assert len(merged) == 1
    assert "Hello" in merged[0].text
    assert "world" in merged[0].text


def test_merge_adjacent_does_not_merge_title():
    lp = LayoutProcessor()
    page = _img(200, 400)
    title = _region(0, 0, 200, 50, label="paragraph_title", text="Title")
    body = _region(0, 60, 200, 150, label="text", text="Body")
    merged = lp._merge_adjacent([title, body], page)
    # Title is a standalone block; body may start a new accumulator
    labels = [r.label for r in merged]
    assert "paragraph_title" in labels


def test_merge_adjacent_respects_y_gap():
    lp = LayoutProcessor()
    page = _img(200, 600)
    r1 = _region(0, 0, 200, 100, text="A")
    r2 = _region(0, 200, 200, 300, text="B")  # gap = 100 px > y_gap_max=30
    merged = lp._merge_adjacent([r1, r2], page)
    assert len(merged) == 2


def test_merge_adjacent_respects_max_height():
    lp = LayoutProcessor()
    page = _img(200, 1500)
    # Stack 10 blocks, each 80 px tall with 5 px gap; merged height would be ~850 px > 600
    regions = [_region(0, i * 85, 200, i * 85 + 80, text=f"block{i}") for i in range(10)]
    merged = lp._merge_adjacent(regions, page)
    for r in merged:
        assert r.bbox.height <= 600 + 80  # allow one block over due to boundary


def test_merge_adjacent_empty():
    lp = LayoutProcessor()
    page = _img(200, 200)
    assert lp._merge_adjacent([], page) == []


def test_merge_adjacent_single_region():
    lp = LayoutProcessor()
    page = _img(200, 200)
    r = _region(0, 0, 200, 100, text="only")
    result = lp._merge_adjacent([r], page)
    assert len(result) == 1


# ---------------------------------------------------------------------------
# End-to-end process()
# ---------------------------------------------------------------------------

def test_process_filters_low_confidence_regions():
    """Regions below low_thresh (0.15) are dropped entirely by filter and
    cannot be rescued (rescue only considers confidence >= 0.15 and < thresh).
    """
    lp = LayoutProcessor(confidence_thresh=0.5)
    regions = [
        _region(0, 0, 500, 200, confidence=0.9, text="kept"),
        # confidence below the rescue floor of 0.15 -> dropped permanently
        _region(0, 300, 500, 500, confidence=0.05, text="removed"),
    ]
    layout = _layout(regions)
    result = lp.process(layout)
    texts = [r.text for r in result.regions]
    assert "kept" in " ".join(texts)
    assert "removed" not in " ".join(texts)


def test_process_returns_pagelayout():
    lp = LayoutProcessor()
    layout = _layout([_region(0, 0, 200, 100)])
    result = lp.process(layout)
    assert isinstance(result, PageLayout)


def test_process_empty_layout():
    lp = LayoutProcessor()
    layout = _layout([])
    result = lp.process(layout)
    assert result.regions == []


# ---------------------------------------------------------------------------
# Stage 7 – dropping regions the line detector found nothing in
# ---------------------------------------------------------------------------

def test_drop_empty_overlaps_drops_lineless_text_when_lines_were_detected():
    """A text region with no lines is a layout false positive — if we looked."""
    lp = LayoutProcessor()
    regions = [_with_lines(_region(0, 0, 500, 200)), _region(0, 300, 500, 500)]
    result = lp._drop_empty_overlaps(regions, lines_detected=True)
    assert [r.bbox.y0 for r in result] == [0]


def test_drop_empty_overlaps_keeps_non_text_labels():
    """Ads, figures and tables legitimately have no lines — they get region OCR."""
    lp = LayoutProcessor()
    regions = [_region(0, 0, 500, 200, label="figure"), _region(0, 300, 500, 500, label="table")]
    result = lp._drop_empty_overlaps(regions, lines_detected=True)
    assert len(result) == 2


def test_drop_empty_overlaps_is_skipped_when_no_line_detection_ran():
    """No lines anywhere means nobody looked, not that the page is empty."""
    lp = LayoutProcessor()
    regions = [_region(0, 0, 500, 200), _region(0, 300, 500, 500, label="doc_title")]
    result = lp._drop_empty_overlaps(regions, lines_detected=False)
    assert len(result) == 2


def test_process_keeps_text_regions_from_a_region_only_detector():
    """PP-DocLayout / skip_lines=True: every region is line-less.

    Gating stage 7 on lines_detected is what stops this page being deleted
    outright before it ever reaches recognition.
    """
    lp = LayoutProcessor()
    regions = [
        _region(0, 0, 500, 200, text="headline", label="doc_title"),
        _region(0, 300, 500, 600, text="body copy"),
    ]
    result = lp.process(_layout(regions, lines_detected=False))
    assert len(result.regions) == 2


def test_process_drops_lineless_text_when_lines_were_detected():
    """The false-positive filter still does its job in the normal path."""
    lp = LayoutProcessor()
    regions = [
        _with_lines(_region(0, 0, 500, 200, text="real")),
        _region(0, 900, 500, 1100, text="false positive"),
    ]
    result = lp.process(_layout(regions, lines_detected=True))
    texts = " ".join(r.text for r in result.regions)
    assert "real" in texts
    assert "false positive" not in texts


# ---------------------------------------------------------------------------
# Stage 4: _fill_column_gaps
# ---------------------------------------------------------------------------

def test_fill_column_gaps_crops_page_image():
    """Gap-fill regions carry their crop of the page, not a placeholder (#37)."""
    w, h = 700, 1000
    page = np.zeros((h, w, 3), dtype=np.uint8)
    page[:, :, 0] = (np.arange(w) % 256).astype(np.uint8)[None, :]
    page[:, :, 1] = (np.arange(h) % 256).astype(np.uint8)[:, None]
    page_img = Image.fromarray(page)
    # Three columns; the middle one has a 300 px hole between y=300 and y=600.
    regions = [
        _region(0, 0, 200, 1000),
        _region(250, 0, 450, 300),
        _region(250, 600, 450, 1000),
        _region(500, 0, 700, 1000),
    ]
    lp = LayoutProcessor()
    # A gradient isn't text; this test is about the crop, so skip the ink check.
    out = lp._fill_column_gaps(regions, w, h, page_img, min_ink=0)
    added = [r for r in out if r not in regions]
    assert added, "expected a gap-fill region"
    for r in added:
        assert r.image.size == (r.bbox.x1 - r.bbox.x0, r.bbox.y1 - r.bbox.y0)
        assert list(r.image.getdata()) == list(page_img.crop(r.bbox.to_tuple()).getdata())


def test_fill_column_gaps_skips_gap_under_wide_figure():
    """A two-column figure is left out of the column scan; the space it
    covers is not a gap to re-read."""
    w, h = 700, 1000
    regions = [
        _region(0, 0, 200, 1000),
        _region(250, 0, 450, 300),
        _region(250, 600, 450, 1000),
        _region(500, 0, 700, 300),
        _region(500, 600, 700, 1000),
        _region(250, 300, 700, 600, label="figure"),
    ]
    out = LayoutProcessor()._fill_column_gaps(regions, w, h, _img(w, h))
    assert out == regions


def _page(w: int, h: int, inked: list[tuple[int, int, int, int]]) -> Image.Image:
    """White page with text-like stripes (lines of dark 'letters') in each
    (x0, y0, x1, y1) of *inked*."""
    page = np.full((h, w, 3), 245, dtype=np.uint8)
    ys, xs = np.mgrid[0:h, 0:w]
    letters = ((ys // 12) % 2 == 0) & ((xs // 8) % 3 != 0)
    for x0, y0, x1, y1 in inked:
        box = (xs >= x0) & (xs < x1) & (ys >= y0) & (ys < y1)
        page[box & letters] = 20
    return Image.fromarray(page)


def _gaps(regions, w, h, page):
    out = LayoutProcessor()._fill_column_gaps(regions, w, h, page)
    return [r.bbox.to_tuple() for r in out if r not in regions]


def test_fill_column_gaps_reads_inked_column_top():
    """A column whose first block was missed is scanned from where its
    neighbours start, not from its own first box."""
    w, h = 700, 1000
    regions = [
        _region(0, 0, 200, 1000),
        _region(250, 300, 450, 1000),
        _region(500, 0, 700, 1000),
    ]
    added = _gaps(regions, w, h, _page(w, h, [(260, 20, 440, 280)]))
    assert len(added) == 1
    x0, y0, x1, y1 = added[0]
    assert y0 <= 20 and y1 >= 280 and x0 <= 260 and x1 >= 440


def test_fill_column_gaps_skips_blank_column_end():
    """A column ending short of its neighbours above blank paper gets no
    gap region; with text there, it does."""
    w, h = 700, 1000
    regions = [
        _region(0, 0, 200, 1000),
        _region(250, 0, 450, 600),
        _region(500, 0, 700, 1000),
    ]
    assert _gaps(regions, w, h, _page(w, h, [])) == []
    added = _gaps(regions, w, h, _page(w, h, [(260, 650, 440, 950)]))
    assert len(added) == 1 and added[0][1] <= 650 and added[0][3] >= 950


def test_fill_column_gaps_reads_gap_in_mostly_covered_column():
    """A mid-column gap is read even when boxes cover over 85% of the column
    (the old early exit skipped the whole column)."""
    w, h = 700, 1000
    regions = [
        _region(0, 0, 200, 1000),
        _region(250, 0, 450, 450),
        _region(250, 550, 450, 1000),
        _region(500, 0, 700, 1000),
    ]
    added = _gaps(regions, w, h, _page(w, h, [(260, 460, 440, 540)]))
    assert added == [(250, 450, 450, 550)]


def test_fill_column_gaps_bounds_stop_at_wide_box():
    """A neighbour running on above a banner doesn't stretch the column under
    the banner up past it."""
    w, h = 700, 1000
    regions = [
        _region(0, 0, 200, 1000),
        _region(250, 0, 700, 200, label="title"),   # banner over columns 2-3
        _region(250, 400, 450, 1000),
        _region(500, 200, 700, 1000),
    ]
    # Ink above the banner (in column 1's span) must not pull column 2 up.
    added = _gaps(regions, w, h, _page(w, h, [(260, 20, 440, 180), (260, 220, 440, 380)]))
    assert len(added) == 1
    assert added[0][1] >= 200 and added[0][3] >= 380


# ---------------------------------------------------------------------------
# reading_order (#41)
# ---------------------------------------------------------------------------

def _order(named):
    """Reading order of {name: (x0, y0, x1, y1)} as a list of names."""
    from newspaper_ocr.layout_processor import reading_order
    names = list(named)
    return [names[i] for i in reading_order(np.asarray([named[k] for k in names], float))]


def test_mid_page_banner_closes_the_section_above_it():
    """Both upper columns come before a mid-page banner, then the lower ones."""
    assert _order({
        "lower-1": (0, 1200, 300, 2000), "upper-2": (350, 0, 650, 900),
        "banner": (0, 1000, 650, 1100), "upper-1": (0, 0, 300, 900),
        "lower-2": (350, 1200, 650, 2000),
    }) == ["upper-1", "upper-2", "banner", "lower-1", "lower-2"]


def test_bottom_full_width_ad_is_read_last():
    assert _order({
        "ad": (0, 1800, 1000, 2000), "c1": (0, 0, 300, 1700),
        "c2": (350, 0, 650, 1700), "c3": (700, 0, 1000, 1700),
    }) == ["c1", "c2", "c3", "ad"]


def test_two_column_headline_mid_page():
    """Columns 2-3 above a 2-column headline are read before it and the story
    under it; column 1 runs the full height and comes first."""
    assert _order({
        "story-3": (700, 1100, 1000, 2000), "c1": (0, 0, 300, 2000),
        "head": (350, 1000, 1000, 1080), "c2-top": (350, 0, 650, 950),
        "c3-top": (700, 0, 1000, 950), "story-2": (350, 1100, 650, 2000),
    }) == ["c1", "c2-top", "c3-top", "head", "story-2", "story-3"]


def test_sections_with_different_column_counts():
    """Three columns above a banner, four below it."""
    order = _order({
        "u1": (0, 0, 330, 900), "u2": (340, 0, 660, 900), "u3": (670, 0, 1000, 900),
        "banner": (0, 950, 1000, 1000),
        "l1": (0, 1050, 240, 2000), "l2": (250, 1050, 490, 2000),
        "l3": (500, 1050, 740, 2000), "l4": (750, 1050, 1000, 2000),
    })
    assert order == ["u1", "u2", "u3", "banner", "l1", "l2", "l3", "l4"]


def test_wide_box_in_the_last_column_stays_after_earlier_columns():
    """A box wider than its column (an ad slightly overhanging the gutter, as
    on NewsBench page mss3413201417-29) doesn't jump ahead of the column to
    its left."""
    assert _order({
        "ad": (4551, 1941, 5739, 2045), "c4-top": (3721, 115, 4518, 549),
        "c4-low": (3729, 552, 4522, 1074), "c5": (4551, 131, 5332, 201),
    }) == ["c4-top", "c4-low", "c5", "ad"]


def test_cycle_is_read_as_a_unit_before_the_next_column():
    """Codex repro: B-C-D-A form a cycle; E, the right column, must not jump
    ahead of it."""
    order = _order({"A": (0, 400, 100, 450), "B": (200, 100, 300, 150),
                    "C": (100, 200, 300, 250), "D": (0, 300, 200, 350),
                    "E": (400, 0, 500, 600)})
    assert order[-1] == "E"


def test_narrow_gutter_box_is_not_a_section_barrier():
    """Codex repro: a 60 px box straddling the gutter doesn't split two
    columns into sections."""
    order = _order({"Ltop": (0, 0, 300, 100), "Rtop": (320, 0, 620, 100),
                    "Llow": (0, 200, 300, 500), "Rlow": (320, 200, 620, 500),
                    "N": (280, 130, 340, 170)})
    assert order.index("Llow") < order.index("Rtop")


def test_side_by_side_fragments_read_left_to_right():
    """Codex repro: overlapping fragments in one row, the right one shorter."""
    assert _order({"R": (65, 0, 165, 40), "L": (0, 0, 100, 80)}) == ["L", "R"]


def test_bottom_picture_follows_the_column_it_starts_in():
    """A picture and caption spanning columns 1-2 at the foot of the page are
    read after column 1, before column 2 (NewsBench mss3413201283-24)."""
    from newspaper_ocr.layout_processor import reading_order
    named = {"c1": (366, 1020, 1014, 3043), "c2": (1035, 1022, 1698, 3052),
             "fig": (443, 3129, 1610, 4134), "cap": (608, 4182, 1426, 4233)}
    names = list(named)
    floats = [n in ("fig", "cap") for n in names]
    order = [names[i] for i in reading_order(np.asarray([named[k] for k in names], float),
                                             floats)]
    assert order == ["c1", "fig", "cap", "c2"]


def test_top_picture_precedes_the_column_below_it():
    from newspaper_ocr.layout_processor import reading_order
    named = {"c2": (1035, 1022, 1698, 3052), "fig": (1748, 996, 3000, 1963),
             "c3": (1711, 2159, 2357, 3500), "c4": (2384, 2158, 3020, 3500)}
    names = list(named)
    order = [names[i] for i in reading_order(np.asarray([named[k] for k in names], float),
                                             [n == "fig" for n in names])]
    assert order == ["c2", "fig", "c3", "c4"]


def test_picture_under_a_wide_headline_still_follows_its_own_column():
    """A headline overhanging a picture isn't the picture's column: the
    picture goes before the column below it, not right after the headline."""
    from newspaper_ocr.layout_processor import reading_order
    named = {"head": (390, 729, 3039, 955), "c1": (366, 1020, 1014, 3043),
             "c2": (1035, 1022, 1698, 3052), "fig": (1748, 996, 3000, 1963),
             "c3": (1711, 2159, 2357, 3500)}
    names = list(named)
    order = [names[i] for i in reading_order(np.asarray([named[k] for k in names], float),
                                             [n == "fig" for n in names])]
    assert order == ["head", "c1", "c2", "fig", "c3"]
@pytest.mark.parametrize("label", ["title", "headline", "masthead"])
def test_other_detectors_titles_are_titles(label):
    """DocLayout-YOLO/MinerU 'title' and AS-YOLO 'headline'/'masthead' win
    title-vs-text dedup and aren't merged into body text (#39)."""
    lp = LayoutProcessor()
    title = _region(0, 0, 200, 80, label=label, confidence=0.8)
    text = _region(5, 5, 195, 75, label="plain_text", confidence=0.95)
    assert [r.label for r in lp._deduplicate([title, text])] == [label]

    page = _img(200, 400)
    head = _region(0, 0, 200, 50, label=label, text="Title")
    body = _region(0, 60, 200, 150, label="plain_text", text="Body")
    assert [r.label for r in lp._merge_adjacent([head, body], page)] == [label, "plain_text"]


def _float_order(named, floats):
    from newspaper_ocr.layout_processor import reading_order
    names = list(named)
    return [names[i] for i in reading_order(np.asarray([named[k] for k in names], float),
                                            [n in floats for n in names])]


def test_top_picture_goes_before_the_first_box_of_its_column():
    """Codex repro: the box below that's slightly further left is lower down."""
    assert _float_order({"fig": (0, 0, 120, 100), "first": (10, 200, 110, 300),
                         "second": (0, 400, 100, 500)}, {"fig"}) == ["fig", "first", "second"]


def test_float_starting_column_counts_boxes_below_too():
    """Codex repro: an upper box in a later column doesn't decide the column."""
    assert _float_order({"left_below": (0, 210, 100, 300), "right_above": (120, 0, 220, 90),
                         "fig": (0, 100, 220, 200)}, {"fig"}) == ["fig", "left_below", "right_above"]


def test_narrow_caption_follows_its_picture():
    """Codex repro: a caption too narrow to hold a column stays with its picture."""
    from newspaper_ocr.layout_processor import reading_order
    named = {"c1": (0, 0, 100, 100), "c2": (120, 0, 220, 100),
             "fig": (0, 110, 220, 200), "cap": (80, 210, 140, 230)}
    names = list(named)
    order = reading_order(np.asarray([named[k] for k in names], float),
                          [n in ("fig", "cap") for n in names], [n == "cap" for n in names])
    assert [names[i] for i in order] == ["c1", "fig", "cap", "c2"]


def test_picture_below_another_picture_keeps_its_own_column():
    """Codex repro: only captions attach to the float above them."""
    order = _float_order({"LT": (0, 0, 100, 90), "LB": (0, 220, 100, 300),
                          "RT": (120, 0, 220, 90), "RB": (120, 220, 220, 300),
                          "left_picture": (0, 100, 180, 150),
                          "right_picture": (120, 160, 220, 200)},
                         {"left_picture", "right_picture"})
    assert order.index("right_picture") > order.index("RT")


def test_floats_at_the_same_point_keep_column_order():
    """Codex repro: after-a-box sorts before before-the-next-box."""
    assert _float_order({"LT": (0, 0, 100, 90), "left_picture": (0, 100, 100, 150),
                         "right_picture": (120, 0, 220, 90), "RB": (120, 100, 220, 150)},
                        {"left_picture", "right_picture"}) == [
        "LT", "left_picture", "right_picture", "RB"]


def test_same_row_box_does_not_block_the_share_fallback():
    """Codex repro: a narrow caption beside a same-row box stays in its column."""
    order = _float_order({"LT": (0, 0, 100, 90), "side_text": (20, 95, 60, 130),
                          "LB": (0, 140, 100, 220), "RT": (120, 0, 220, 90),
                          "RB": (120, 140, 220, 220), "narrow_caption": (0, 100, 40, 130)},
                         {"narrow_caption"})
    assert order.index("narrow_caption") < order.index("RT")


def test_title_inside_a_text_box_does_not_delete_the_text():
    """Codex repro: a heading inside a longer text box isn't kept over it."""
    lp = LayoutProcessor()
    body = _region(0, 0, 100, 500, label="plain_text")
    head = _region(0, 0, 100, 40, label="title")
    out = lp._deduplicate([body, head])
    assert body in out


def test_insert_in_order_without_a_base_reads_columns():
    """Codex repro: with no pass-1 regions, recovered blocks read column by
    column, not row by row."""
    from newspaper_ocr.layout_processor import insert_in_order
    blocks = {"LT": (40, 40, 240, 140), "LB": (40, 280, 240, 380),
              "RT": (340, 40, 540, 140), "RB": (340, 280, 540, 380)}
    regions = [_region(*b, text=k) for k, b in blocks.items()]
    assert [r.text for r in insert_in_order([], regions)] == ["LT", "LB", "RT", "RB"]


def test_empty_text_region_dropped_with_as_yolo_labels():
    """The empty-overlap filter applies to AS-YOLO's 'article' (it matched
    none of AS-YOLO's labels before, #39)."""
    lp = LayoutProcessor()
    full = _with_lines(_region(0, 0, 100, 100, label="article"))
    empty = _region(0, 200, 100, 300, label="article")
    photo = _region(0, 400, 100, 500, label="photograph")
    out = lp._drop_empty_overlaps([full, empty, photo], lines_detected=True)
    assert out == [full, photo]


def test_merge_adjacent_only_merges_like_with_like():
    """No figure into prose, no 2-column block into a 1-column one, no
    line-detected region with a lineless one (#39)."""
    lp = LayoutProcessor()
    page = _img(800, 800)
    text = _region(0, 0, 200, 100, label="plain_text", text="a")
    fig = _region(0, 110, 200, 300, label="figure", text="b")
    assert len(lp._merge_adjacent([text, fig], page)) == 2
    wide = _region(0, 110, 420, 300, label="plain_text", text="c")
    assert len(lp._merge_adjacent([text, wide], page)) == 2
    lined = _with_lines(_region(0, 110, 200, 300, label="plain_text", text="d"))
    assert len(lp._merge_adjacent([text, lined], page)) == 2
    body = _region(0, 110, 200, 300, label="text", text="e")
    assert len(lp._merge_adjacent([text, body], page)) == 1


def test_as_yolo_masthead_without_lines_is_kept():
    """Codex repro: AS-YOLO doesn't line-detect mastheads; they aren't empty."""
    lp = LayoutProcessor()
    mast = _region(0, 0, 400, 80, label="masthead")
    assert lp._drop_empty_overlaps([mast], lines_detected=True) == [mast]


def test_list_block_does_not_merge_with_prose():
    """Codex repro: MinerU skips list blocks, so prose merged into one is lost."""
    lp = LayoutProcessor()
    lst = _region(0, 0, 200, 100, label="list", text="a")
    prose = _region(0, 110, 200, 300, label="plain_text", text="b")
    assert len(lp._merge_adjacent([lst, prose], _img(800, 800))) == 2


def test_page_wide_ad_keeps_its_place_between_sections():
    """Codex repro: an ad spanning the page between two rows of columns is a
    section barrier, not a float."""
    from newspaper_ocr.layout_processor import LayoutProcessor as LP
    regions = [_region(0, 0, 300, 400, label="article", text="UL"),
               _region(350, 0, 650, 400, label="article", text="UR"),
               _region(0, 450, 650, 600, label="cartoon_or_advertisement", text="AD"),
               _region(0, 650, 300, 1000, label="article", text="LL"),
               _region(350, 650, 650, 1000, label="article", text="LR")]
    assert [r.text for r in LP()._reading_order(regions)] == ["UL", "UR", "AD", "LL", "LR"]


def test_gap_region_survives_line_detection():
    """Codex repro: gap regions have no lines but aren't empty."""
    lp = LayoutProcessor()
    gap = _region(0, 0, 100, 100, label="text")
    gap.source = "gap"
    assert lp._drop_empty_overlaps([gap], lines_detected=True) == [gap]


def test_gap_crop_hides_a_region_it_partly_covers():
    """Codex repro: a gap running across a title doesn't read the title again."""
    w, h = 700, 1000
    page = np.full((h, w, 3), 255, dtype=np.uint8)
    for y in range(260, 640, 20):                 # type in the gap
        for x in range(255, 445, 12):
            page[y:y + 12, x:x + 8] = 0
    page_img = Image.fromarray(page)
    regions = [_region(0, 0, 200, 1000), _region(250, 0, 450, 250),
               _region(250, 650, 450, 1000), _region(500, 0, 700, 1000),
               _region(250, 350, 700, 450, label="title")]
    out = LayoutProcessor()._fill_column_gaps(regions, w, h, page_img)
    added = [r for r in out if r not in regions]
    assert added and all(r.source == "gap" for r in added)
    for r in added:
        crop = np.asarray(r.image)
        ty0, ty1 = max(0, 350 - r.bbox.y0), max(0, 450 - r.bbox.y0)
        assert (crop[ty0:ty1] == 255).all()       # the title's rows are blank


# ---------------------------------------------------------------------------
# overlaps="keep" (American Stories YOLO)
# ---------------------------------------------------------------------------

def test_overlaps_must_be_merge_or_keep():
    with pytest.raises(ValueError):
        LayoutProcessor(overlaps="trim")


def test_keep_keeps_a_headline_inside_an_article_box():
    """Dedup drops a headline inside an article box; keep leaves both as detected."""
    head = _region(100, 100, 600, 160, label="headline")
    art = _region(100, 100, 600, 900, label="article")
    out = LayoutProcessor(overlaps="keep").process(_layout([art, head])).regions
    assert sorted((r.label, r.bbox.to_tuple()) for r in out) == [
        ("article", (100, 100, 600, 900)), ("headline", (100, 100, 600, 160))]
    merged = LayoutProcessor().process(_layout([_region(100, 100, 600, 900, label="article"),
                                                _region(100, 100, 600, 160, label="headline")])).regions
    assert [r.label for r in merged] == ["article"]           # the DocLayout default drops the headline


def test_keep_does_not_merge_stacked_articles():
    a = _region(100, 100, 500, 300, label="article")
    b = _region(100, 310, 500, 500, label="article")
    kept = LayoutProcessor(overlaps="keep").process(_layout([a, b])).regions
    assert sorted(r.bbox.to_tuple() for r in kept) == [(100, 100, 500, 300), (100, 310, 500, 500)]
    merged = LayoutProcessor().process(_layout([_region(100, 100, 500, 300, label="article"),
                                                _region(100, 310, 500, 500, label="article")])).regions
    assert len(merged) == 1                                   # the DocLayout default joins them


def test_keep_still_drops_empty_text_boxes():
    art = _with_lines(_region(100, 100, 500, 400, label="article"))
    empty = _region(600, 100, 900, 400, label="article")
    out = LayoutProcessor(overlaps="keep").process(_layout([art, empty], lines_detected=True)).regions
    assert [r.bbox.to_tuple() for r in out] == [(100, 100, 500, 400)]


def test_keep_does_not_modify_boxes():
    regs = [_region(0, 0, 420, 1000, label="article"), _region(400, 0, 800, 1000, label="article"),
            _region(0, 0, 420, 60, label="headline")]
    before = sorted(r.bbox.to_tuple() for r in regs)
    out = LayoutProcessor(overlaps="keep").process(_layout(regs)).regions
    assert sorted(r.bbox.to_tuple() for r in out) == before


def test_keep_drops_an_empty_box_before_filling_the_column_gap_it_covers():
    """An empty middle-column box over an inked stretch (the gap-fill layout above): merge's late drop leaves
    that stretch unread, keep drops the box first and fills the gap."""
    w, h = 700, 1000
    page = _page(w, h, [(260, 20, 440, 280)])
    make = lambda: [_with_lines(_region(0, 0, 200, 1000, label="article")),
                    _region(250, 0, 450, 290, label="article"),                     # empty: no lines
                    _with_lines(_region(250, 300, 450, 1000, label="article")),
                    _with_lines(_region(500, 0, 700, 1000, label="article"))]
    lay = lambda: PageLayout(image=page, regions=make(), width=w, height=h, lines_detected=True)
    kept = LayoutProcessor(overlaps="keep").process(lay()).regions
    gaps = [r.bbox.to_tuple() for r in kept if r.source == "gap"]
    assert len(gaps) == 1 and gaps[0][1] <= 20 and gaps[0][3] >= 280
    assert not any(r.source == "gap" for r in LayoutProcessor().process(lay()).regions)


def test_keep_fills_a_gap_when_dropping_empty_boxes_would_leave_too_few():
    """Two boxes with lines plus two empty ones: dropping the empties first would leave under three regions and
    skip gap filling; they count for finding columns, then are ignored, and still dropped."""
    w, h = 700, 1000
    page = _page(w, h, [(260, 20, 440, 280)])
    regs = [_with_lines(_region(0, 0, 200, 1000, label="article")),
            _region(250, 0, 450, 290, label="article"),                       # empty, over the inked stretch
            _with_lines(_region(250, 300, 450, 1000, label="article")),
            _region(500, 0, 700, 1000, label="article")]                      # empty, blank
    lay = PageLayout(image=page, regions=regs, width=w, height=h, lines_detected=True)
    out = LayoutProcessor(overlaps="keep").process(lay).regions
    gaps = [r.bbox.to_tuple() for r in out if r.source == "gap"]
    assert len(gaps) == 1 and gaps[0][1] <= 20 and gaps[0][3] >= 280
    assert all(r.lines or r.source == "gap" for r in out)                     # the empties still go


# ---------------------------------------------------------------------------
# span_headlines: centred headlines over stacked stories
# ---------------------------------------------------------------------------

#: Three columns, two stories: the second headline covers the middle column
#: and a fifth of each outer one.
STACKED = {
    "head1": ("headline", 200, 0, 800, 50),
    "a1": ("article", 0, 60, 320, 900), "a2": ("article", 340, 60, 660, 900), "a3": ("article", 680, 60, 1000, 900),
    "head2": ("headline", 256, 920, 744, 970), "by": ("author", 400, 965, 600, 985),
    "b1": ("article", 0, 990, 320, 1900), "b2": ("article", 340, 990, 660, 1900), "b3": ("article", 680, 990, 1000, 1900),
}
#: An ordinary page: stories run down full columns, and headlines sit inside
#: single columns, one overhanging its neighbour's edge.
FULL_COLUMNS = {
    "c1": ("article", 0, 0, 320, 1900),
    "h2": ("headline", 330, 0, 670, 50), "c2": ("article", 340, 60, 660, 1000),
    "h2b": ("headline", 290, 1010, 700, 1060), "c2b": ("article", 340, 1070, 660, 1900),
    "c3": ("article", 680, 0, 1000, 1040), "h3": ("headline", 690, 1300, 990, 1350), "c3b": ("article", 680, 1360, 1000, 1900),
}


def _spanned(named, **kw):
    regions = [_region(*box, label=label, text=name) for name, (label, *box) in named.items()]
    return [r.text for r in LayoutProcessor(overlaps="keep", **kw)._reading_order(regions[::-1])]


def test_centred_headline_closes_the_story_above_all_its_columns():
    order = _spanned(STACKED, span_headlines=True)
    assert order == ["head1", "a1", "a2", "a3", "head2", "by", "b1", "b2", "b3"]
    # off by default: the outer column runs through both stories
    default = _spanned(STACKED)
    assert default == _spanned(STACKED, span_headlines=False)
    assert default.index("b1") < default.index("a2")


def test_span_headlines_leaves_full_columns_alone():
    order = _spanned(FULL_COLUMNS, span_headlines=True)
    assert order == _spanned(FULL_COLUMNS)
    assert order == ["c1", "h2", "c2", "h2b", "c2b", "c3", "h3", "c3b"]


def test_headline_spans():
    from newspaper_ocr.layout_processor import headline_spans

    def spans(named):
        names = list(named)
        found = headline_spans([_region(*box, label=label) for label, *box in named.values()])
        return {names[h]: [names[i] for i in under] for h, under in found.items()}
    assert spans(STACKED) == {"head1": ["a1", "a2", "a3"], "head2": ["b1", "b2", "b3"],
                              "by": ["b1", "b2", "b3"]}
    assert spans(FULL_COLUMNS) == {}
    # a column running past the headline isn't spanned; the two that start under it are
    assert spans({**{k: v for k, v in STACKED.items() if k not in ("a1", "b1")},
                  "c1": ("article", 0, 60, 320, 1900)})["head2"] == ["b2", "b3"]
    # overlapping boxes under a headline aren't columns
    assert spans({"h": ("headline", 0, 0, 300, 50), "x": ("article", 0, 60, 300, 500),
                  "y": ("article", 10, 60, 290, 200)}) == {}
    # a line across the page whose first column opens with its own headline
    assert spans({"line": ("headline", 100, 0, 900, 40), "h1": ("headline", 0, 50, 320, 90),
                  "c1": ("article", 0, 100, 320, 900), "c2": ("article", 340, 50, 660, 900),
                  "c3": ("article", 680, 50, 1000, 900)}) == {}
    # neither a masthead nor ads
    assert spans({"m": ("masthead", 0, 0, 1000, 50), "x": ("article", 0, 60, 480, 500),
                  "y": ("article", 500, 60, 1000, 500)}) == {}
    assert spans({"h": ("headline", 0, 0, 1000, 50), "x": ("cartoon_or_advertisement", 0, 60, 480, 500),
                  "y": ("cartoon_or_advertisement", 500, 60, 1000, 500)}) == {}


def _span_names(named):
    from newspaper_ocr.layout_processor import headline_spans
    names = list(named)
    found = headline_spans([_region(*box, label=label) for label, *box in named.values()])
    return {names[h]: [names[i] for i in under] for h, under in found.items()}


_COLS = {"a": ("article", 0, 80, 320, 900), "b": ("article", 340, 80, 660, 900), "c": ("article", 680, 80, 1000, 900)}


def test_a_column_with_its_own_headline_beside_is_not_spanned():
    assert _span_names({"h1": ("headline", 0, 0, 280, 50), "h2": ("headline", 286, 0, 660, 50),
                        "x": ("article", 0, 60, 320, 900), "y": ("article", 340, 60, 660, 900)}) == {}
    # nor across an ad between two columns with headlines of their own
    assert _span_names({"l": ("headline", 0, 0, 250, 50), "m": ("headline", 256, 0, 744, 50),
                        "r": ("headline", 750, 0, 1000, 50), "x": ("article", 0, 60, 320, 900),
                        "ad": ("cartoon_or_advertisement", 340, 60, 660, 900),
                        "y": ("article", 680, 60, 1000, 900)}) == {}
    # a small byline beside the headline doesn't take the column the headline runs into (chicago-defender 1921-12-03)
    assert _span_names({"h": ("headline", 10, 0, 520, 50), "by": ("headline", 560, 0, 640, 50),
                        "x": ("article", 0, 60, 320, 900), "y": ("article", 340, 60, 660, 900)}) == {"h": ["x", "y"]}
    # boxes that touch by a few pixels are still side by side
    assert _span_names({"h1": ("headline", 0, 0, 287, 50), "h2": ("headline", 280, 0, 660, 50),
                        "x": ("article", 0, 60, 320, 900), "y": ("article", 340, 60, 660, 900)}) == {}
    # a column goes to the headline that covers more of it
    assert _span_names({"h1": ("headline", 0, 0, 620, 50), "h2": ("headline", 626, 0, 1000, 50),
                        **{k: (l, x0, 60, x1, y1) for k, (l, x0, _, x1, y1) in _COLS.items()}}) == {"h1": ["a", "b"]}


def test_a_banner_leaves_each_columns_own_headings_alone():
    # palmetto-leader 1925-08-01 p. 1: a banner over the page, a headline over each column, a byline under one of them
    found = _span_names({"banner": ("headline", 0, 0, 1000, 70),
                         "h1": ("headline", 10, 76, 310, 100), "h2": ("headline", 350, 76, 650, 100),
                         "h3": ("headline", 690, 76, 990, 95), "by": ("author", 760, 98, 900, 108),
                         "x": ("article", 0, 112, 320, 900), "y": ("article", 340, 112, 660, 900),
                         "z": ("article", 680, 112, 1000, 900)})
    assert found == {"banner": ["x", "y", "z"]}


def test_a_deck_or_byline_goes_with_its_headline():
    head = {"h": ("headline", 256, 0, 744, 50)}
    abc = ["a", "b", "c"]
    assert _span_names({**head, "deck": ("headline", 355, 55, 645, 74), **_COLS}) == {"h": abc, "deck": abc}
    # a byline a few pixels below the top of a column beside it
    assert _span_names({**head, "by": ("author", 355, 55, 645, 74), **_COLS,
                        "a": ("article", 0, 61, 320, 900)}) == {"h": abc, "by": abc}
    # a byline under the deck
    assert _span_names({"h": ("headline", 256, 0, 744, 40), "deck": ("headline", 355, 42, 645, 58),
                        "by": ("author", 420, 60, 580, 74), **_COLS}) == {"h": abc, "deck": abc, "by": abc}
    # one heading over one of two columns is that column's
    assert _span_names({"h": ("headline", 0, 0, 660, 50), "own": ("headline", 350, 55, 650, 74),
                        "a": _COLS["a"], "b": _COLS["b"]}) == {"h": ["a", "b"]}
    # so is a centred one level with the first lines of the others (cleveland-gazette 1928-12-08)
    assert _span_names({**head, "own": ("headline", 355, 72, 645, 91), **_COLS,
                        "b": ("article", 340, 94, 660, 900)}) == {"h": abc}
    # and one in a row of headings, though the others start a little lower (california-eagle 1917-04-07)
    assert _span_names({**head, "own": ("headline", 355, 55, 645, 75), "own2": ("headline", 700, 63, 980, 95), **_COLS,
                        "c": ("article", 680, 97, 1000, 900)}) == {"h": abc}
    # a deck that spans fewer of the columns by itself
    four = {**{k: (l, x0, 100, x1, y1) for k, (l, x0, _, x1, y1) in _COLS.items()}, "d": ("article", 1020, 100, 1340, 900)}
    assert _span_names({"h": ("headline", 240, 0, 1100, 60), "deck": ("headline", 410, 65, 930, 90), **four}) == {
        "h": [*abc, "d"], "deck": [*abc, "d"]}
    # whatever order the regions come in
    named = {**_COLS, "by": ("author", 420, 60, 580, 74), "deck": ("headline", 355, 42, 645, 58),
             "h": ("headline", 256, 0, 744, 40)}
    assert _span_names(named) == {"h": abc, "deck": abc, "by": abc}
    # headings whose boxes touch are still side by side, the columns' own
    low = {k: (l, x0, 112, x1, y1) for k, (l, x0, _, x1, y1) in _COLS.items()}
    assert _span_names({"h": ("headline", 0, 0, 1000, 70), "own": ("headline", 350, 76, 661, 100),
                        "own2": ("headline", 660, 76, 990, 100), **low}) == {"h": abc}
    # a byline goes with the headline it is under, not one its box touches, whatever the order
    cols = {k: (l, x0, 80, x1, y1) for k, (l, x0, _, x1, y1) in _COLS.items()}
    for y1 in (50, 51):
        named = {"h": ("headline", 0, 0, 656, 50), "h2": ("headline", 670, 0, 1000, y1),
                 "by": ("author", 355, 55, 671, 74), **cols}
        for n in (named, dict(reversed(named.items()))):
            assert _span_names(n) == {"h": ["a", "b"], "by": ["a", "b"]}


def test_a_byline_that_dips_into_a_column_is_still_read_before_it():
    named = {"h": ("headline", 256, 0, 744, 50), "by": ("author", 400, 54, 600, 86), "a": ("article", 0, 88, 320, 900),
             "b": ("article", 340, 68, 660, 900), "c": ("article", 690, 88, 1010, 900)}
    regions = [_region(*b, label=l) for l, *b in named.values()]
    out = LayoutProcessor(overlaps="keep", span_headlines=True)._reading_order(regions)
    assert [list(named)[next(i for i, r in enumerate(regions) if r is o)] for o in out] == ["h", "by", "a", "b", "c"]


# ---------------------------------------------------------------------------
# page_order: the page's heading first; a wide caption doesn't break columns
# ---------------------------------------------------------------------------

def _paged(boxes, on=True, **kw):
    regions = [_region(*b[:4], label=b[4]) for b in boxes]
    out = LayoutProcessor(page_order=on, **kw)._reading_order(regions)
    return [next(i for i, r in enumerate(regions) if r is o) for o in out]


COLUMNS = [(0, 100, 100, 900, "plain_text"), (110, 100, 210, 900, "plain_text"), (220, 100, 320, 900, "plain_text")]


def test_page_order_reads_a_running_head_first():
    boxes = COLUMNS + [(90, 50, 230, 70, "abandon"), (300, 50, 315, 65, "abandon")]
    assert _paged(boxes, on=False) != [3, 4, 0, 1, 2]
    assert _paged(boxes) == [3, 4, 0, 1, 2]


def test_page_order_is_off_by_default():
    boxes = COLUMNS + [(90, 50, 230, 70, "abandon")]
    regions = [_region(*b[:4], label=b[4]) for b in boxes]
    assert LayoutProcessor()._reading_order(regions) == LayoutProcessor(page_order=False)._reading_order(regions)


def test_page_order_reads_the_date_line_after_the_name():
    boxes = COLUMNS + [(40, 10, 280, 40, "abandon"), (0, 60, 60, 75, "title"), (70, 60, 250, 75, "title"),
                       (270, 60, 320, 75, "title")]
    assert _paged(boxes) == [3, 4, 5, 6, 0, 1, 2]


def test_page_order_leaves_column_heads_with_their_columns():
    heads = [(10, 60, 90, 80, "title"), (120, 60, 200, 80, "title"), (230, 60, 310, 80, "title")]
    boxes = COLUMNS + heads
    assert _paged(boxes) == _paged(boxes, on=False) == [3, 0, 4, 1, 5, 2]
    # a mark above them, or a page number beside them, doesn't take them along
    assert _paged(boxes + [(150, 5, 160, 15, "abandon")]) == [6, 3, 0, 4, 1, 5, 2]
    beside = boxes + [(325, 60, 335, 75, "abandon")]
    assert _paged(beside) == _paged(beside, on=False)


def test_page_order_wide_caption_under_a_picture_closes_nothing():
    # two columns of three stand under a picture with a wide caption labelled as text; the third runs down the page
    boxes = [(0, 0, 100, 400, "plain_text"), (110, 0, 320, 300, "figure"), (110, 305, 320, 325, "plain_text"),
             (110, 340, 210, 900, "plain_text"), (220, 340, 320, 900, "plain_text"), (0, 410, 100, 900, "plain_text")]
    order = _paged(boxes)
    text = [i for i in order if i not in (1, 2)]
    assert text == [0, 5, 3, 4]
    assert order.index(2) == order.index(1) + 1


def test_page_order_keeps_every_box():
    rng = np.random.default_rng(0)
    labels = ["plain_text", "title", "abandon", "figure", "figure_caption", "masthead", "article"]
    for n in (0, 1, 2, 5, 40):
        boxes = []
        for _ in range(n):
            x, y = rng.integers(0, 900, 2)
            w, h = rng.integers(5, 300, 2)
            boxes.append((int(x), int(y), int(x + w), int(y + h), str(rng.choice(labels))))
        for keep in ("keep", "merge"):
            assert sorted(_paged(boxes, overlaps=keep)) == list(range(n))


def test_the_gap_under_a_wide_ad_keeps_the_columns_full_width():
    """Three columns.  A two-column ad on top holds a one-column box, the only one that shows how wide the middle
    column is; under it only a narrow heading was found."""
    page = Image.new("RGB", (1500, 2000), "white")
    for c in range(3):
        for y in range(60, 1927, 24):
            for x in range(60 + c * 480, 457 + c * 480, 6):
                page.paste((30, 30, 30), (x, y, x + 3, y + 13))
    boxes = [("cartoon_or_advertisement", 50, 50, 1015, 400), ("article", 530, 60, 1015, 395),
             ("headline", 640, 420, 900, 460), ("article", 50, 415, 535, 1000), ("article", 50, 1005, 535, 1950),
             ("article", 1010, 50, 1500, 900), ("article", 1010, 905, 1500, 1950)]
    regions = [Region(bbox=BBox(*b), image=None, label=label, confidence=1.0) for label, *b in boxes]
    layout = PageLayout(image=page, regions=regions, width=1500, height=2000)
    got = [g.bbox.to_tuple() for g in LayoutProcessor(overlaps="keep").process(layout).regions if g.source == "gap"]
    assert got == [(530, 460, 1015, 1950)]


@pytest.mark.parametrize("extra", [(0, 5, 30, 900, "article"), (1210, 0, 1240, 1000, "article")])
def test_page_order_finds_the_heading_beside_a_margin_box(extra):
    boxes = [(40, 100, 420, 1900, "article"), (440, 100, 820, 1900, "article"), (840, 100, 1200, 1900, "article"),
             (500, 20, 760, 50, "newspaper_header")]
    assert _paged(boxes)[0] == 3 and _paged([*boxes, extra])[0] == 3


def test_page_order_reads_a_large_title_first():
    boxes = [(0, 320, 390, 1900, "article"), (400, 320, 790, 1900, "article"), (800, 320, 1190, 1900, "article"),
             (150, 130, 1100, 260, "masthead"), (0, 270, 1190, 300, "newspaper_header")]
    assert _paged(boxes)[:2] == [3, 4]
