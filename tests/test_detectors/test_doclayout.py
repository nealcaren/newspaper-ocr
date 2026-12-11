"""Tests for the DocLayout-YOLO detector.

The detect() logic is tested with a fake YOLOv10 result, so it needs neither the
``doclayout-yolo`` package nor a model download.
"""

import pytest
from PIL import Image

from newspaper_ocr.detectors.base import Detector
from newspaper_ocr.detectors.doclayout import DocLayoutYoloDetector
from newspaper_ocr.models import PageLayout


class _Vec:
    """Mimics a 1-row tensor: indexable and supports .tolist()."""

    def __init__(self, values):
        self._values = list(values)

    def tolist(self):
        return list(self._values)


class _FakeBox:
    def __init__(self, xyxy, cls, conf):
        self.xyxy = [_Vec(xyxy)]
        self.cls = [cls]
        self.conf = [conf]


class _FakeResult:
    names = {0: "title", 1: "plain text", 3: "figure"}

    def __init__(self, boxes):
        self.boxes = boxes


class _FakeModel:
    """Records the predict() call and returns a canned result."""

    def __init__(self, boxes):
        self._boxes = boxes
        self.calls = []

    def predict(self, source, **kwargs):
        self.calls.append(kwargs)
        return [_FakeResult(self._boxes)]


def _detector_with(model):
    det = DocLayoutYoloDetector.__new__(DocLayoutYoloDetector)
    det.model = model
    det.imgsz = 1024
    det.conf = 0.2
    det.device = "cpu"
    return det


class TestDocLayoutImport:
    def test_class_is_a_detector(self):
        assert issubclass(DocLayoutYoloDetector, Detector)

    def test_import_error_is_helpful(self):
        from unittest.mock import patch

        with patch.dict("sys.modules", {"doclayout_yolo": None}):
            with pytest.raises(ImportError, match="doclayout-yolo"):
                DocLayoutYoloDetector()

    def test_registered(self):
        from newspaper_ocr.detectors import DETECTORS

        assert "doclayout_yolo" in DETECTORS._entries

    def test_unknown_variant_raises(self):
        with pytest.raises(ValueError, match="Unknown variant"):
            DocLayoutYoloDetector(variant="does-not-exist")

    def test_default_variant_is_the_1280_model(self):
        from newspaper_ocr.detectors.doclayout import DEFAULT_VARIANT, VARIANTS

        repo, filename, imgsz = VARIANTS[DEFAULT_VARIANT]
        assert imgsz == 1280
        assert "imgsz1280" in filename


class TestDocLayoutDetect:
    def test_returns_page_layout_with_regions(self):
        model = _FakeModel(
            [
                _FakeBox([10.0, 20.0, 110.0, 60.0], 0, 0.9),  # title
                _FakeBox([5.0, 70.0, 190.0, 290.0], 1, 0.8),  # plain text
            ]
        )
        det = _detector_with(model)
        img = Image.new("RGB", (200, 300), "white")

        layout = det.detect(img)

        assert isinstance(layout, PageLayout)
        assert layout.width == 200 and layout.height == 300
        # Region-only detector: no lines detected.
        assert layout.lines_detected is False
        assert [r.label for r in layout.regions] == ["title", "plain_text"]
        assert layout.regions[0].bbox.to_tuple() == (10, 20, 110, 60)
        assert layout.regions[1].confidence == pytest.approx(0.8)
        # imgsz/conf/device were forwarded to predict().
        assert model.calls[0]["imgsz"] == 1024

    def test_labels_have_spaces_normalized(self):
        model = _FakeModel([_FakeBox([0.0, 0.0, 50.0, 50.0], 1, 0.5)])
        layout = _detector_with(model).detect(Image.new("RGB", (100, 100)))
        assert layout.regions[0].label == "plain_text"

    def test_out_of_bounds_and_degenerate_boxes_are_clamped_or_dropped(self):
        model = _FakeModel(
            [
                _FakeBox([-10.0, -10.0, 500.0, 500.0], 0, 0.9),  # clamped to page
                _FakeBox([50.0, 50.0, 50.0, 90.0], 1, 0.7),  # zero width -> dropped
            ]
        )
        layout = _detector_with(model).detect(Image.new("RGB", (100, 100)))
        assert len(layout.regions) == 1
        assert layout.regions[0].bbox.to_tuple() == (0, 0, 100, 100)


# --- tiled inference (issue #45) ----------------------------------------------

from newspaper_ocr.detectors.doclayout import (  # noqa: E402
    Box,
    reconcile,
    stitch,
    tile_rects,
)


class TestTileRects:
    def test_broadsheet_gets_two_by_two_with_overlap(self):
        tiles = tile_rects(5800, 4800, 1280, overlap=0.15)
        assert len(tiles) == 4
        (a, b, c, d) = tiles
        assert a[:2] == (0, 0) and d[2:] == (5800, 4800)
        # Neighbours overlap by ~15% of a tile.
        tile_w = a[2] - a[0]
        assert b[0] < a[2]
        assert (a[2] - b[0]) == pytest.approx(0.15 * tile_w, abs=2)

    def test_small_page_is_one_tile(self):
        assert tile_rects(2000, 3000, 1280) == [(0, 0, 2000, 3000)]

    def test_explicit_grid(self):
        assert len(tile_rects(6000, 6000, 1280, grid=(3, 2))) == 6


T_LEFT = (0, 0, 600, 1000)
T_RIGHT = (400, 0, 1000, 1000)
T_TOP = (0, 0, 1000, 600)
T_BOTTOM = (0, 400, 1000, 1000)


class TestStitch:
    def test_box_cut_at_vertical_seam_is_rejoined(self):
        # A wide headline cut at x=600 (left tile) and x=400 (right tile).
        a = Box(100, 50, 600, 120, "title", 0.9, T_LEFT)
        b = Box(400, 52, 900, 118, "title", 0.8, T_RIGHT)
        out = stitch([a, b], 1000, 1000)
        assert len(out) == 1
        assert (out[0].x0, out[0].y0, out[0].x1, out[0].y1) == (100, 50, 900, 120)
        assert out[0].conf == pytest.approx(0.9)

    def test_column_cut_at_horizontal_seam_is_rejoined(self):
        a = Box(100, 200, 300, 600, "plain_text", 0.8, T_TOP)
        b = Box(102, 400, 298, 900, "plain_text", 0.7, T_BOTTOM)
        out = stitch([a, b], 1000, 1000)
        assert len(out) == 1
        assert (out[0].y0, out[0].y1) == (200, 900)

    def test_duplicate_in_overlap_kept_once(self):
        a = Box(450, 300, 550, 350, "plain_text", 0.6, T_LEFT)
        b = Box(452, 301, 551, 352, "plain_text", 0.9, T_RIGHT)
        out = stitch([a, b], 1000, 1000)
        assert len(out) == 1 and out[0].conf == pytest.approx(0.9)

    def test_boxes_from_one_tile_are_not_merged(self):
        a = Box(100, 100, 300, 200, "plain_text", 0.9, T_LEFT)
        b = Box(100, 150, 300, 250, "plain_text", 0.9, T_LEFT)
        assert len(stitch([a, b], 1000, 1000)) == 2

    def test_neighbouring_columns_across_seam_stay_apart(self):
        # Left column ends before the seam; right column starts in the overlap.
        a = Box(300, 100, 480, 500, "plain_text", 0.9, T_LEFT)
        b = Box(470, 100, 700, 500, "plain_text", 0.9, T_RIGHT)
        assert len(stitch([a, b], 1000, 1000)) == 2

    def test_four_way_cut_rejoins(self):
        tiles = [(0, 0, 600, 600), (400, 0, 1000, 600),
                 (0, 400, 600, 1000), (400, 400, 1000, 1000)]
        pieces = [Box(300, 300, 600, 600, "figure", 0.9, tiles[0]),
                  Box(400, 300, 700, 600, "figure", 0.9, tiles[1]),
                  Box(300, 400, 600, 700, "figure", 0.9, tiles[2]),
                  Box(400, 400, 700, 700, "figure", 0.9, tiles[3])]
        out = stitch(pieces, 1000, 1000)
        assert len(out) == 1
        assert (out[0].x0, out[0].y0, out[0].x1, out[0].y1) == (300, 300, 700, 700)


class TestReconcile:
    def test_keeps_full_page_boxes_and_adds_missed_tile_box(self):
        banner = Box(0, 0, 1000, 100, "title", 0.9)
        col = Box(0, 120, 480, 900, "plain_text", 0.9)
        dup = Box(5, 125, 478, 880, "plain_text", 0.8)      # same as col
        stanza = Box(520, 300, 900, 400, "plain_text", 0.7)  # full page missed it
        out = reconcile([banner, col], [dup, stanza])
        assert banner in out and col in out
        assert dup not in out
        assert stanza in out and stanza.source == "tile"

    def test_dropped_low_confidence_box_does_not_block_tile_box(self):
        # A coarse low-confidence box overlapping an accepted one isn't rescued
        # by the layout processor, so the stanza under it must come from tiles.
        coarse = Box(500, 200, 1000, 900, "plain_text", 0.35)
        lower = Box(500, 450, 1000, 900, "plain_text", 0.9)
        stanza = Box(520, 300, 900, 400, "plain_text", 0.7)
        out = reconcile([coarse, lower], [stanza])
        assert coarse in out and stanza in out

    def test_rescued_low_confidence_box_blocks_tile_boxes(self):
        # Nothing overlaps this low-confidence box, so it is rescued and read
        # whole; tile boxes over it would block the rescue and drop the lines
        # between them.
        poem = Box(500, 200, 1000, 900, "plain_text", 0.35)
        stanzas = [Box(520, 210, 990, 400, "plain_text", 0.8),
                   Box(520, 450, 990, 880, "plain_text", 0.8)]
        assert reconcile([poem], stanzas) == [poem]

    def test_tile_boxes_covering_rescued_box_take_over(self):
        # Confident tile boxes covering the low-confidence box go in; the box
        # stays in the list, and the layout processor no longer rescues it.
        cut = Box(500, 200, 1000, 900, "plain_text", 0.35)
        tiles = [Box(500, 190, 1000, 560, "plain_text", 0.8),
                 Box(500, 560, 1000, 900, "plain_text", 0.8)]
        out = reconcile([cut], tiles)
        assert cut in out and all(t in out and t.source == "tile" for t in tiles)

    def test_sliver_at_page_edge_not_added(self):
        strip = Box(100, 300, 160, 2400, "plain_text", 0.8)
        assert reconcile([], [strip], page_w=4000) == []
        assert reconcile([], [strip]) == [strip]

    def test_one_block_with_two_labels_added_once(self):
        a = Box(500, 300, 800, 340, "plain_text", 0.8)
        b = Box(500, 300, 800, 340, "abandon", 0.6)
        out = reconcile([], [a, b])
        assert out == [a]

    def test_split_replaces_coarse_box_with_tile_boxes(self):
        coarse = Box(0, 0, 500, 1000, "plain_text", 0.8)
        top = Box(0, 0, 500, 480, "plain_text", 0.9)
        bottom = Box(0, 500, 500, 1000, "plain_text", 0.9)
        assert reconcile([coarse], [top, bottom]) == [coarse]
        out = reconcile([coarse], [top, bottom], split=True)
        assert coarse not in out and top in out and bottom in out

    def test_split_leaves_titles_and_figures_alone(self):
        fig = Box(0, 0, 500, 1000, "figure", 0.8)
        parts = [Box(0, 0, 500, 480, "plain_text", 0.9),
                 Box(0, 500, 500, 1000, "plain_text", 0.9)]
        assert reconcile([fig], parts, split=True) == [fig]


class TestTiledDetect:
    def test_tiled_detect_adds_box_only_tiles_see(self):
        calls = []

        class Model:
            def predict(self, source, **kwargs):
                calls.append(source.size)
                if source.size == (4000, 4000):     # full page: one column
                    return [_FakeResult([_FakeBox([0, 0, 900, 3900], 1, 0.9)])]
                # every tile sees a small block at its own (1000, 1000)
                return [_FakeResult([_FakeBox([1000, 1000, 1400, 1100], 1, 0.8)])]

        det = _detector_with(Model())
        det.imgsz = 1280
        det.tiled, det.tile_overlap, det.tile_grid, det.tile_split = True, 0.15, None, False
        layout = det.detect(Image.new("RGB", (4000, 4000), "white"))
        assert len(calls) == 5          # full page + 2x2 tiles
        assert layout.regions[0].bbox.to_tuple() == (0, 0, 900, 3900)
        tiles = [r for r in layout.regions if r.source == "tile"]
        assert len(tiles) == 4
        assert all(r.image.size == (400, 100) for r in tiles)

    def test_auto_skips_small_pages(self):
        calls = []

        class Model:
            def predict(self, source, **kwargs):
                calls.append(source.size)
                return [_FakeResult([])]

        det = _detector_with(Model())
        det.imgsz = 1280
        det.tiled, det.tile_overlap, det.tile_grid, det.tile_split = "auto", 0.15, None, False
        det.detect(Image.new("RGB", (2400, 3000), "white"))
        assert len(calls) == 1


def test_stitch_keeps_text_apart_from_noise():
    """Codex repro: a text piece and an overlapping abandon piece from the next
    tile don't merge (the merged box would be dropped as noise)."""
    from newspaper_ocr.detectors.doclayout import Box, stitch
    out = stitch([Box(300, 50, 600, 120, "plain_text", 0.6, 0),
                  Box(400, 52, 700, 118, "abandon", 0.9, 1)], 4000, 4000)
    assert sorted(b.label for b in out) == ["abandon", "plain_text"]


def test_stitch_never_merges_two_boxes_of_one_tile():
    """Codex repro: a broad box in the next tile doesn't chain two separate
    boxes of one tile into one."""
    from newspaper_ocr.detectors.doclayout import Box, stitch
    out = stitch([Box(100, 100, 600, 130, "plain_text", 0.9, 0),
                  Box(100, 150, 600, 180, "plain_text", 0.9, 0),
                  Box(100, 90, 600, 190, "plain_text", 0.8, 1)], 4000, 4000)
    assert len(out) >= 2


def test_narrow_block_mid_page_is_not_a_sliver():
    from newspaper_ocr.detectors.doclayout import Box, _sliver
    assert not _sliver(Box(1950, 100, 2050, 900, "plain_text", 0.9, 0), 4000)
    assert _sliver(Box(10, 100, 110, 900, "plain_text", 0.9, 0), 4000)
