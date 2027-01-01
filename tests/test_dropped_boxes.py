"""Layout boxes that lost to a surer one they overlap, kept where no other box is (AsYoloDetector(keep_dropped=True))."""
import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("torchvision")
from newspaper_ocr.detectors import as_yolo as Y  # noqa: E402

PAGE = (4000, 3000)


def test_a_column_lost_to_a_small_ad_comes_back_without_the_ad():
    ad = ("cartoon_or_advertisement", (100, 100, 500, 600))
    got = Y.DroppedBoxes.pick([ad], [("article", (100, 400, 500, 2400), 0.4)], PAGE)
    assert got == [("article", (100, 600, 500, 2400))]


def test_both_sides_of_a_box_across_a_column_come_back():
    mid = ("headline", (100, 1000, 500, 1200))
    got = Y.DroppedBoxes.pick([mid], [("article", (100, 400, 500, 2000), 0.4)], PAGE)
    assert got == [("article", (100, 400, 500, 1000)), ("article", (100, 1200, 500, 2000))]


def test_a_second_box_on_read_print_stays_out():
    kept = ("article", (100, 100, 500, 2000))
    dropped = [("article", (90, 90, 520, 2050), 0.6), ("article", (100, 1500, 500, 2050), 0.5)]
    assert Y.DroppedBoxes.pick([kept], dropped, PAGE) == []


def test_two_dropped_boxes_on_one_spot_give_one():
    d = [("article", (100, 100, 500, 1000), 0.3), ("article", (110, 100, 510, 1010), 0.5)]
    assert Y.DroppedBoxes.pick([], d, PAGE) == [("article", (110, 100, 510, 1010))]


class _Session:
    """A model that draws two boxes on its square of 1280: a sure small one and a long one over its end."""

    def run(self, _, feed):
        out = np.zeros((1, 14, 2), np.float32)             # middle, width and height, then a score per label
        out[0, :4, 0], out[0, 4 + 2, 0] = (300, 200, 200, 200), 0.9             # an ad, y 100-300
        out[0, :4, 1], out[0, 4, 1] = (300, 400, 200, 600), 0.4                 # an article, y 100-700
        return [out]


def test_the_overlap_rule_hands_over_what_it_drops():
    dropped, img = [], np.full((1280, 1280, 3), 255, np.uint8)
    found = Y._scored_boxes(_Session(), "x", img, 1280, dropped=dropped)
    assert [f[0] for f in found] == ["cartoon_or_advertisement"] and [d[0] for d in dropped] == ["article"]
    assert Y._scored_boxes(_Session(), "x", img, 1280) == found                 # the same without asking
    boxes = [(label, b) for label, b, _ in found]
    assert Y.DroppedBoxes.pick(boxes, dropped, (1280, 1280)) == [("article", (200, 300, 400, 700))]


def test_not_with_weak_boxes():
    with pytest.raises(ValueError):
        Y.AsYoloDetector(keep_dropped=True, weak_boxes=True)
