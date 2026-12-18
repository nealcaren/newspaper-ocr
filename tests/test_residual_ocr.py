"""Tests for the residual second-pass OCR (ResidualOcr)."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from newspaper_ocr.models import BBox, PageLayout, Region
from newspaper_ocr.recognizers.base import RegionRecognizer
from newspaper_ocr.residual_ocr import ResidualOcr


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _page(w: int = 600, h: int = 400) -> np.ndarray:
    """White RGB page as an (H, W, 3) uint8 array."""
    return np.full((h, w, 3), 255, dtype=np.uint8)


def _ink(arr: np.ndarray, box: tuple[int, int, int, int]) -> None:
    """Paint text-like ink into the box, in place: rows of glyph-sized strokes
    (8 x 12 px, 4 px apart, a row every 20 px), which the residual pass's
    text-likeness gate accepts.  A solid block would be rejected as a rule or
    border."""
    x0, y0, x1, y1 = box
    for y in range(y0, y1 - 12 + 1, 20):
        for x in range(x0, x1 - 8 + 1, 12):
            arr[y:y + 12, x:x + 8] = 0


def _solid(arr: np.ndarray, box: tuple[int, int, int, int]) -> None:
    """Paint a solid black rectangle, in place."""
    x0, y0, x1, y1 = box
    arr[y0:y1, x0:x1] = 0


def _layout(arr: np.ndarray, regions: list[Region]) -> PageLayout:
    img = Image.fromarray(arr)
    return PageLayout(image=img, regions=regions, width=arr.shape[1],
                      height=arr.shape[0], lines_detected=False)


def _region(box: tuple[int, int, int, int], text: str = "seen") -> Region:
    x0, y0, x1, y1 = box
    return Region(bbox=BBox(x0, y0, x1, y1),
                  image=Image.new("RGB", (1, 1)), label="text", text=text)


class FakeRecognizer:
    """Region recognizer that returns a fixed text and records what it saw."""

    mode = "region"

    def __init__(self, text: str = "recovered", status: str = "ok"):
        self._text = text
        self._status = status
        self.seen: list[BBox] = []

    def recognize(self, region: Region) -> Region:
        self.seen.append(region.bbox)
        region.text = self._text
        region.status = self._status
        return region


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_requires_recognizer():
    with pytest.raises(ValueError):
        ResidualOcr(None)


def test_recovers_uncovered_ink_block():
    """A black block outside every box becomes one recovered region."""
    arr = _page()
    _ink(arr, (40, 40, 260, 140))      # covered by a pass-1 box
    _ink(arr, (320, 220, 560, 340))    # NOT covered -> should be recovered
    layout = _layout(arr, [_region((40, 40, 260, 140))])

    rec = FakeRecognizer(text="RESIDUAL")
    out = ResidualOcr(rec, min_gain_ink=1.0).recover(layout)

    recovered = [r for r in out.regions if r.engine == "residual"]
    assert len(recovered) == 1
    r = recovered[0]
    assert r.text == "RESIDUAL"
    # Recovered box overlaps the uncovered ink, not the covered block.
    assert r.bbox.x0 >= 300 and r.bbox.y0 >= 200


def test_do_no_harm_when_ink_all_covered():
    """When boxes already cover the ink, the pass is a no-op."""
    arr = _page()
    _ink(arr, (40, 40, 560, 340))
    layout = _layout(arr, [_region((30, 30, 570, 350))])

    rec = FakeRecognizer()
    out = ResidualOcr(rec).recover(layout)

    assert not [r for r in out.regions if r.engine == "residual"]
    assert rec.seen == []               # recognizer never invoked
    assert len(out.regions) == 1


def test_blank_page_is_noop():
    arr = _page()                       # no ink at all
    layout = _layout(arr, [])
    rec = FakeRecognizer()
    out = ResidualOcr(rec).recover(layout)
    assert out.regions == []
    assert rec.seen == []


def test_specks_are_ignored():
    """A tiny uncovered blob below the size floor is not recovered."""
    arr = _page()
    _ink(arr, (300, 200, 308, 206))     # ~8x6 speck
    layout = _layout(arr, [])
    rec = FakeRecognizer()
    out = ResidualOcr(rec, min_block_area=1500).recover(layout)
    assert not [r for r in out.regions if r.engine == "residual"]


def test_empty_reads_are_dropped():
    """Blocks the recognizer returns empty text for are not added."""
    arr = _page()
    _ink(arr, (320, 220, 560, 340))
    layout = _layout(arr, [])
    rec = FakeRecognizer(text="   ")    # whitespace only
    out = ResidualOcr(rec, min_gain_ink=1.0).recover(layout)
    assert not [r for r in out.regions if r.engine == "residual"]


def test_recovered_region_placed_in_reading_order():
    """Recovered top region should sort before a lower pass-1 region."""
    arr = _page()
    _ink(arr, (40, 40, 560, 120))       # top strip, uncovered -> recovered
    layout = _layout(arr, [_region((40, 250, 560, 340), text="bottom")])

    rec = FakeRecognizer(text="TOP")
    out = ResidualOcr(rec, min_gain_ink=1.0).recover(layout)

    texts = [r.text for r in out.regions]
    assert "TOP" in texts and "bottom" in texts
    assert texts.index("TOP") < texts.index("bottom")


class LineStyleRecognizer:
    """Line recognizer that OCRs a region crop via recognize_region (like Tesseract)."""

    mode = "region"

    def __init__(self, text="from_region"):
        self._text = text
        self.region_calls = 0

    def recognize_region(self, region: Region) -> Region:
        self.region_calls += 1
        region.text = self._text
        region.status = "ok"
        return region


def test_uses_recognize_region_when_available():
    """A line recognizer exposing recognize_region reads residual blocks too."""
    arr = _page()
    _ink(arr, (320, 220, 560, 340))
    layout = _layout(arr, [])
    rec = LineStyleRecognizer(text="LINE_ENGINE")
    out = ResidualOcr(rec, min_gain_ink=1.0).recover(layout)
    recovered = [r for r in out.regions if r.engine == "residual"]
    assert rec.region_calls >= 1
    assert recovered and recovered[0].text == "LINE_ENGINE"


class _RegionRec(RegionRecognizer):
    mode = "region"

    def recognize(self, region):
        region.text = "x"
        return region


def test_pipeline_auto_enables_residual_for_region_recognizer():
    from newspaper_ocr import Pipeline
    pipe = Pipeline(detector=_StubDetector(), recognizer=_RegionRec(), output="text")
    assert pipe.residual is not None


def test_pipeline_auto_skips_residual_for_line_recognizer():
    from newspaper_ocr import Pipeline
    from newspaper_ocr.recognizers.base import LineRecognizer

    class LineRec(LineRecognizer):
        def recognize(self, line):
            return line

    pipe = Pipeline(detector=_StubDetector(), recognizer=LineRec(), output="text")
    assert pipe.residual is None


def test_pipeline_residual_ocr_false_disables():
    from newspaper_ocr import Pipeline
    pipe = Pipeline(detector=_StubDetector(), recognizer=_RegionRec(),
                    output="text", residual_ocr=False)
    assert pipe.residual is None


class _StubDetector:
    def detect(self, image):
        return PageLayout(image=image, regions=[], width=image.width,
                          height=image.height)


def test_converges_within_max_passes():
    """A recognizer that never satisfies the gate must still terminate."""
    arr = _page()
    _ink(arr, (40, 40, 560, 340))       # lots of uncovered ink
    layout = _layout(arr, [])
    rec = FakeRecognizer(text="X")
    resid = ResidualOcr(rec, max_passes=3, min_gain_ink=0.0,
                        run_if_uncovered_ink=0.0)
    out = resid.recover(layout)         # must return, not loop forever
    passes = [a for a in resid.actions if a[0] == "pass"]
    assert len(passes) <= 3
    assert out is not None


def test_ordered_layout_keeps_native_order():
    """With detector-supplied order, pass-1 order survives (no re-sort) and the
    recovered block is inserted, not sorted in."""
    arr = _page()
    _ink(arr, (40, 20, 560, 100))       # top strip, uncovered -> recovered
    # Native order deliberately bottom-then-middle, which a sort would flip.
    regions = [_region((40, 300, 560, 380), text="bottom"),
               _region((40, 150, 560, 230), text="middle")]
    layout = _layout(arr, regions)
    layout.ordered = True

    rec = FakeRecognizer(text="TOP")
    out = ResidualOcr(rec, min_gain_ink=1.0).recover(layout)

    assert out.ordered
    texts = [r.text for r in out.regions]
    assert texts == ["TOP", "bottom", "middle"]


class InkRecognizer:
    """Region recognizer that reports how much ink its crop contains."""

    mode = "region"

    def __init__(self):
        self.ink: list[int] = []

    def recognize(self, region: Region) -> Region:
        dark = int((np.asarray(region.image.convert("L")) < 128).sum())
        self.ink.append(dark)
        region.text = f"ink={dark}"
        return region


def test_crop_hides_already_read_regions():
    """A page-tall residual block that spans a read region must not re-read it.

    The column's uncovered ink (a strip at top and bottom joined by a thin
    margin rule) XY-cuts into one block whose rectangle contains the covered
    paragraph; the recognizer must see only the uncovered ink.
    """
    arr = _page(340, 600)
    _ink(arr, (40, 40, 300, 120))       # uncovered strip (top)
    _ink(arr, (40, 200, 300, 400))      # covered paragraph
    _ink(arr, (40, 480, 300, 560))      # uncovered strip (bottom)
    _solid(arr, (30, 40, 34, 560))      # margin rule joins them: no row gap
    layout = _layout(arr, [_region((40, 200, 300, 400))])

    rec = InkRecognizer()
    out = ResidualOcr(rec, min_gain_ink=1.0, max_passes=1, run_if_uncovered_ink=0.0,
                      min_block_w=1, min_block_h=1, min_block_area=1).recover(layout)

    assert [r for r in out.regions if r.engine == "residual"]
    covered_ink = int((arr[200:400, 40:300] == 0).all(axis=2).sum())
    assert all(n < covered_ink for n in rec.ink)
    assert sum(rec.ink) <= 2 * 260 * 80 + 4 * 520 + 50


def test_rules_and_scan_border_are_not_residual_text():
    """A black scan surround and a long rule outside every box start no
    recognizer call; with a whole-page threshold the border counted as
    uncovered ink (#42)."""
    arr = _page(800, 600)
    arr[:, :25] = 0                      # black scan surround, left edge
    arr[:20, :] = 0                      # and top edge
    _ink(arr, (60, 60, 740, 500))        # the printed text, all boxed
    _solid(arr, (60, 540, 740, 544))     # a rule below it, outside the box
    layout = _layout(arr, [_region((60, 60, 740, 500))])
    rec = FakeRecognizer()
    ResidualOcr(rec).recover(layout)
    assert rec.seen == []


def test_missed_stanza_is_recovered_without_a_page_gate():
    """A small unboxed block of type (well under 10% of the page's ink) is
    still read: the gate is per block, not per page."""
    arr = _page(800, 900)
    _ink(arr, (60, 40, 740, 760))        # boxed text
    _ink(arr, (300, 790, 560, 850))      # a missed stanza, ~5% of the ink
    layout = _layout(arr, [_region((60, 40, 740, 760))])
    rec = FakeRecognizer(text="STANZA")
    out = ResidualOcr(rec, min_gain_ink=1.0).recover(layout)
    assert [r.text for r in out.regions if r.engine == "residual"] == ["STANZA"]


def test_blank_boxes_fall_back_to_the_page_threshold():
    """Codex repro: boxes with no ink give a useless box-only threshold; gray
    text outside them must still count as ink."""
    arr = _page(800, 600)
    arr[300:420, 60:740] = 255
    for y in range(300, 408, 20):
        for x in range(60, 732, 12):
            arr[y:y + 12, x:x + 8] = 110          # gray type, unboxed
    layout = _layout(arr, [_region((60, 40, 740, 200))])   # a blank box
    rec = FakeRecognizer(text="GRAY")
    out = ResidualOcr(rec, min_gain_ink=1.0).recover(layout)
    assert [r.text for r in out.regions if r.engine == "residual"] == ["GRAY"]


def test_missed_column_far_from_the_boxes_is_kept():
    """Codex repro: a whole missed column well beyond the detected boxes."""
    arr = _page(1200, 700)
    _ink(arr, (60, 40, 360, 660))
    _ink(arr, (420, 40, 720, 660))
    _ink(arr, (840, 40, 1140, 660))      # missed column, no box
    layout = _layout(arr, [_region((60, 40, 360, 660)), _region((420, 40, 720, 660)),
                           _region((60, 680, 720, 690))])
    rec = FakeRecognizer(text="COLUMN")
    out = ResidualOcr(rec, min_gain_ink=1.0).recover(layout)
    assert [r.text for r in out.regions if r.engine == "residual"] == ["COLUMN"]


def test_type_touching_the_frame_is_not_a_scan_border():
    """Codex repro: a tightly cropped scan where unboxed type touches the edge."""
    arr = _page(800, 600)
    _ink(arr, (60, 40, 740, 300))
    _ink(arr, (0, 340, 400, 460))        # flush against the left edge, unboxed
    layout = _layout(arr, [_region((60, 40, 740, 300))])
    rec = FakeRecognizer(text="EDGE")
    out = ResidualOcr(rec, min_gain_ink=1.0).recover(layout)
    assert [r.text for r in out.regions if r.engine == "residual"] == ["EDGE"]


def test_one_narrow_box_does_not_shrink_the_scale():
    """Codex repro: a single 30 px box mustn't make a 300 px block too wide."""
    arr = _page(1600, 600)
    _ink(arr, (60, 40, 90, 500))         # boxed narrow strip
    _ink(arr, (300, 60, 900, 300))       # missed block
    layout = _layout(arr, [_region((60, 40, 90, 500))])
    rec = FakeRecognizer(text="BLOCK")
    out = ResidualOcr(rec, min_gain_ink=1.0).recover(layout)
    assert "BLOCK" in [r.text for r in out.regions if r.engine == "residual"]


def test_type_next_to_a_thin_border_survives():
    """Codex repro: an 8 px border, a 1 px gap, then type at x=9."""
    arr = _page(800, 600)
    arr[:, :8] = 0
    _ink(arr, (9, 300, 400, 420))
    r = ResidualOcr(FakeRecognizer())
    r._resolve_scale([], 800)
    ink = r._ink_mask(Image.fromarray(arr), [_region((200, 40, 700, 200))])
    assert ink[300:312, 9:17].all()      # the first glyph is still ink
    assert not ink[:, :8].any()          # the border is gone


def test_double_line_border_starts_no_read():
    """Codex repro: the inner stroke of a split border survives the edge
    removal, but rule removal drops it before any block is read."""
    arr = _page(800, 600)
    arr[0:400, 0:3] = 0
    arr[4:400, 4:7] = 0
    _ink(arr, (60, 40, 740, 500))
    layout = _layout(arr, [_region((60, 40, 740, 500))])
    rec = FakeRecognizer()
    ResidualOcr(rec).recover(layout)
    assert rec.seen == []


def _type(arr: np.ndarray, box: tuple[int, int, int, int]) -> None:
    """Like _ink, but each row of glyphs starts at a different offset, as real
    lines of type do; _ink's glyphs line up in every row, so the gaps between
    them read as empty pixel columns in a vertical ink profile."""
    x0, y0, x1, y1 = box
    for i, y in enumerate(range(y0, y1 - 12 + 1, 20)):
        for x in range(x0 + (i * 5) % 12, x1 - 8 + 1, 12):
            arr[y:y + 12, x:x + 8] = 0


def _columns(arr: np.ndarray, n: int = 6, col_w: int = 160, gutter: int = 40,
             y0: int = 40, y1: int = 760) -> list[tuple[int, int, int, int]]:
    """Paint *n* columns of type; return their boxes."""
    boxes = []
    for i in range(n):
        x0 = 20 + i * (col_w + gutter)
        box = (x0, y0, x0 + col_w, y1)
        _type(arr, box)
        boxes.append(box)
    return boxes


def test_ink_column_width_measures_the_columns():
    arr = _page(1240, 800)
    _columns(arr)
    ink = ResidualOcr(FakeRecognizer())._ink_mask(Image.fromarray(arr))
    est = ResidualOcr._ink_column_width(ink)
    assert est is not None and 140 <= est <= 180


def test_merged_columns_dont_hide_an_unboxed_column():
    """One box over five columns makes the box-measured column width several
    times too wide, so the unboxed first column looked like a strip of line
    ends; the ink-measured width lets it through (a 1901 Potosi Journal page)."""
    arr = _page(1240, 800)
    cols = _columns(arr)
    merged = (cols[1][0], cols[1][1], cols[-1][2], cols[-1][3])
    layout = _layout(arr, [_region(merged)])
    res = ResidualOcr(FakeRecognizer(text="COLUMN ONE"), min_gain_ink=1.0)
    out = res.recover(layout)
    assert any(a[0] == "ink_scale" for a in res.actions)
    recovered = [r for r in out.regions if r.engine == "residual"]
    assert recovered and all(r.bbox.x1 <= cols[1][0] for r in recovered)
    assert recovered[0].text == "COLUMN ONE"


def test_ink_scale_leaves_a_well_boxed_page_alone():
    arr = _page(1240, 800)
    cols = _columns(arr)
    layout = _layout(arr, [_region(c) for c in cols[1:]])
    res = ResidualOcr(FakeRecognizer(), min_gain_ink=1.0)
    res.recover(layout)
    assert not any(a[0] == "ink_scale" for a in res.actions)


def _display(arr: np.ndarray, box: tuple[int, int, int, int]) -> None:
    """Large display type: rows of 26 x 38 px glyphs (too tall for the ink scale's glyph gate)."""
    x0, y0, x1, y1 = box
    for i, y in enumerate(range(y0, y1 - 38 + 1, 52)):
        for x in range(x0 + (i * 11) % 34, x1 - 26 + 1, 34):
            arr[y:y + 38, x:x + 26] = 0


class CropRecorder(FakeRecognizer):
    """FakeRecognizer that keeps each crop; ``texts`` scripts the replies."""

    def __init__(self, text="READ", texts=None):
        super().__init__(text=text)
        self.crops, self.texts = [], list(texts or [])

    def recognize(self, region):
        r = super().recognize(region)
        if self.texts:
            t = self.texts.pop(0)
            r.text, r.status = (t, "ok") if t != "TIMEOUT" else ("[OCR timeout]", "timeout")
        self.crops.append((region.bbox, np.asarray(region.image.convert("L")),
                           bool(r.text) and r.status == "ok"))
        return r


def _sent(rec: CropRecorder, shape, only_read=False) -> np.ndarray:
    """Page-space count of the dark pixels each crop showed the recognizer."""
    n = np.zeros(shape[:2], dtype=int)
    for b, a, ok in rec.crops:
        if only_read and not ok:
            continue
        n[b.y0:b.y0 + a.shape[0], b.x0:b.x0 + a.shape[1]] += a < 128
    return n


def _display_page(display_w, gap=40, ncols=6, text_end=500):
    """A wide unboxed column (type above display type) left of *ncols* boxed
    160-px columns that one detector box merges."""
    arr = _page(1400, 800)
    _type(arr, (20, 40, 20 + display_w, text_end))
    _display(arr, (20, text_end + gap, 20 + display_w, 770))
    cols = []
    for i in range(ncols):
        x0 = 340 + i * 175
        _type(arr, (x0, 40, x0 + 160, 760)); cols.append((x0, 40, x0 + 160, 760))
    return arr, (cols[0][0], 40, cols[-1][2], 760)


def test_two_unboxed_columns_are_each_read_once():
    """Codex review of #66: a box-scale block spanning both ink-scale columns was
    kept too, so both columns were read twice."""
    arr = _page(1240, 800)
    cols = _columns(arr, n=6, col_w=160, gutter=18)
    merged = (cols[2][0], cols[2][1], cols[-1][2], cols[-1][3])
    rec = CropRecorder(text="COL")
    res = ResidualOcr(rec, min_gain_ink=1.0)
    res.recover(_layout(arr, [_region(merged)]))
    assert any(a[0] == "ink_scale" for a in res.actions)
    n = _sent(rec, arr.shape)
    left = arr[:, :cols[2][0] - 10].min(axis=-1) < 128
    assert n.max() == 1 and (n[:, :cols[2][0] - 10][left] == 1).all()


@pytest.mark.parametrize("display_w,gap,ncols,text_end", [(280, 40, 6, 500), (240, 40, 6, 500),
                                                         (200, 14, 3, 552)])
def test_display_type_is_sent_once_with_the_type_above_it(display_w, gap, ncols, text_end):
    """Codex review of #66: the box scale must still find display type the ink
    scale rejects (240 px: the leftover alone failed the box-scale width gate),
    and every ink pixel of the column reaches the recognizer exactly once (the
    padded mask of the ink-scale crop hid a 6-px strip from both crops)."""
    arr, merged = _display_page(display_w, gap, ncols, text_end)
    rec = CropRecorder()
    res = ResidualOcr(rec, min_gain_ink=1.0)
    res.recover(_layout(arr, [_region(merged)]))
    assert any(a[0] == "ink_scale" for a in res.actions), res.actions
    n = _sent(rec, arr.shape)
    col = arr[:, :20 + display_w + 10].min(axis=-1) < 128
    assert (n[:, :20 + display_w + 10][col] == 1).all(), int((n[:, :20 + display_w + 10][col] == 0).sum())


def test_a_failed_read_is_retried_not_hidden():
    """Codex review of #66: an ink-scale crop that came back empty was still
    masked as covered, and the box crop's rectangle then hid it for good."""
    arr, merged = _display_page(280)
    rec = CropRecorder(texts=[""])                   # first read empty, the rest read
    res = ResidualOcr(rec)
    res.recover(_layout(arr, [_region(merged)]))
    got = _sent(rec, arr.shape, only_read=True)
    col = arr[:, :310].min(axis=-1) < 128
    assert (got[:, :310][col] >= 1).all()


def test_an_empty_read_is_retried_once_not_more():
    """A read that comes back empty is retried once, in the next pass, with the
    same block; never re-sent inside its own pass, never a third time."""
    arr = _page(1240, 800)
    cols = _columns(arr, n=6, col_w=160, gutter=18)
    merged = (cols[2][0], cols[2][1], cols[-1][2], cols[-1][3])
    rec = CropRecorder(texts=["", "READ", ""])        # col A empty, col B read, A's retry empty
    res = ResidualOcr(rec, min_gain_ink=1.0, max_passes=3)
    res.recover(_layout(arr, [_region(merged)]))
    boxes = [b.to_tuple() for b, _, _ in rec.crops]
    assert len(boxes) == 3 and boxes[2] == boxes[0]
    assert _sent(rec, arr.shape).max() == 2


def test_a_speck_left_after_masking_is_not_sent():
    """Codex round 3: one dark pixel in a gutter made the box-scale candidate
    send a 338 x 712 crop with nothing else in it."""
    arr = _page(1240, 800)
    cols = _columns(arr, n=6, col_w=160, gutter=18)
    arr[400, 189] = 0
    merged = (cols[2][0], cols[2][1], cols[-1][2], cols[-1][3])
    rec = CropRecorder()
    ResidualOcr(rec, min_gain_ink=1.0).recover(_layout(arr, [_region(merged)]))
    assert len(rec.crops) == 2


def test_a_timeout_placeholder_is_not_a_read():
    """Codex round 3: "[OCR timeout]" counted as text, so the column was marked read."""
    arr = _page(1240, 800)
    cols = _columns(arr, n=6, col_w=160, gutter=18)
    merged = (cols[2][0], cols[2][1], cols[-1][2], cols[-1][3])
    rec = CropRecorder(texts=["TIMEOUT"])
    ResidualOcr(rec).recover(_layout(arr, [_region(merged)]))
    got = _sent(rec, arr.shape, only_read=True)
    left = arr[:, :cols[2][0] - 10].min(axis=-1) < 128
    assert (got[:, :cols[2][0] - 10][left] >= 1).all()


@pytest.mark.parametrize("display_w,gap,ncols,text_end", [(240, 40, 6, 500), (200, 14, 3, 552)])
def test_an_empty_display_read_is_retried_with_its_own_block(display_w, gap, ncols, text_end):
    """Codex round 3: the type crop read, the display crop came back empty, and
    the leftover display type no longer passed the gates on the next pass."""
    arr, merged = _display_page(display_w, gap, ncols, text_end)
    rec = CropRecorder(texts=["READ", ""])
    ResidualOcr(rec).recover(_layout(arr, [_region(merged)]))
    got = _sent(rec, arr.shape, only_read=True)
    col = arr[:, :20 + display_w + 10].min(axis=-1) < 128
    assert (got[:, :20 + display_w + 10][col] >= 1).all()


def test_a_small_untouched_block_is_read():
    """Codex round 4: a two-line notice (256 x 41, 1,565 ink px) passed the
    gates but fell under the fresh-ink floor (0.25 x min_block_area = 1,990 at
    a 665-px scale), which is meant for what earlier crops left over."""
    arr = _page(1240, 800)
    _type(arr, (100, 300, 200, 341))                 # a short notice: little ink, all of it fresh
    rec = CropRecorder()
    res = ResidualOcr(rec)
    res._set_scale(665)
    ink = res._ink_mask(Image.fromarray(arr))
    assert 0 < ink[300:341, 100:200].sum() < res.FRESH_MIN_AREA * res.min_block_area
    covered = np.zeros_like(ink)
    out, got, failed = res._recognize_blocks(Image.fromarray(arr), [BBox(96, 296, 204, 345)], covered, ink)
    assert len(rec.crops) == 1 and len(out) == 1


def test_an_exhausted_retry_is_not_rediscovered():
    """Codex round 4: a block whose retry also failed was found again in later
    passes and sent each time (4 times over 4 passes)."""
    arr = _page(1240, 800)
    cols = _columns(arr, n=6, col_w=160, gutter=18)
    merged = (cols[2][0], cols[2][1], cols[-1][2], cols[-1][3])
    rec = CropRecorder(texts=["", "", "", "READ", "", ""])
    ResidualOcr(rec, max_passes=4).recover(_layout(arr, [_region(merged)]))
    first = rec.crops[0][0].to_tuple()
    assert sum(b.to_tuple() == first for b, _, _ in rec.crops) == 2
