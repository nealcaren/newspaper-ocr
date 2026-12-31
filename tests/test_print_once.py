"""Boxes on the same print put together: join_boxes."""
from PIL import Image

from newspaper_ocr import crops as A
from newspaper_ocr import print_once as O
from newspaper_ocr.models import BBox, PageLayout, Region


def _r(label, x0, y0, x1, y1, conf=1.0):
    return Region(bbox=BBox(x0, y0, x1, y1), image=None, label=label, confidence=conf)


def _boxes(regions):
    return [(g.label, *g.bbox.to_tuple()) for g in regions]


def _join(*regions, size=(1500, 2000)):
    return _boxes(O.join_boxes(list(regions), *size))


def test_join_boxes_puts_the_smaller_into_the_larger():
    big = _r("article", 100, 100, 500, 900)
    assert _join(big, _r("article", 110, 300, 490, 500)) == [("article", 100, 100, 500, 900)]
    # it grows to take in what stuck out, whichever comes first
    want = [("article", 100, 100, 500, 1000)]
    assert _join(big, _r("article", 110, 700, 490, 1000)) == [("article", 100, 100, 500, 900),
                                                               ("article", 110, 700, 490, 1000)]   # 67% inside
    assert _join(big, _r("article", 110, 660, 490, 1000)) == want
    assert _join(_r("article", 110, 660, 490, 1000), big) == want
    # not over the next column...
    side = _r("article", 310, 300, 600, 360)                          # 72% inside
    assert len(_join(_r("article", 100, 100, 520, 900), side)) == 2
    # ...nor over a third box
    assert len(_join(big, _r("article", 110, 660, 490, 1000), _r("table", 300, 950, 700, 1000))) == 3
    # a heading, or a picture's box, isn't a body
    assert len(_join(big, _r("headline", 110, 300, 490, 340), _r("photograph", 110, 400, 490, 600))) == 3


def test_join_boxes_headings_and_page_edge():
    deck = _r("headline", 100, 100, 500, 200)
    assert _join(deck, _r("author", 110, 110, 400, 190)) == [("headline", 100, 100, 500, 200)]
    assert len(_join(deck, _r("headline", 110, 150, 400, 260))) == 2
    assert _join(_r("article", -5, 10, 1600, 2100)) == [("article", 0, 10, 1500, 2000)]
    whole = _r("article", 0, 0, 10, 10)
    assert O.join_boxes([whole], 1500, 2000)[0] is whole             # left alone: the same region


def test_joined_region_has_its_own_crop_and_the_surer_confidence():
    im = Image.new("RGB", (600, 1100), "white")
    got = O.join_boxes([_r("article", 100, 100, 500, 900, 0.6), _r("article", 110, 660, 490, 1000, 0.9)], *im.size, im)
    assert [g.confidence for g in got] == [0.9] and got[0].image.size == (400, 900)


def test_the_layout_joins_boxes_only_when_asked():
    class Det:
        def detect(self, image):
            regions = [_r("article", 100, 100, 500, 900), _r("article", 110, 660, 490, 1000)]
            return PageLayout(image=image, regions=regions, width=image.width, height=image.height)
    page = Image.new("RGB", (600, 1100), "white")
    assert len(A.layout(page, Det())) == 2
    assert _boxes(A.layout(page, Det(), join_boxes=True)) == [("article", 100, 100, 500, 1000)]
