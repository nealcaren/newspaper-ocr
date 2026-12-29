"""American Stories articles and their crops (newspaper_ocr.scheme.articles)."""
import io

from PIL import Image

from newspaper_ocr.models import BBox, Region
from newspaper_ocr.scheme import articles as A


def _r(label, x0, y0, x1, y1):
    return Region(bbox=BBox(x0, y0, x1, y1), image=None, label=label)


def test_group_as():
    deck1 = _r("headline", 10, 10, 300, 40)
    deck2 = _r("headline", 10, 45, 300, 70)            # a stacked deck: joins what the lowest joins
    by = _r("author", 10, 72, 300, 85)
    body = _r("article", 10, 90, 300, 600)
    nested = _r("headline", 320, 100, 600, 130)        # inside the top of its box
    body2 = _r("article", 320, 95, 600, 700)
    far = _r("headline", 620, 10, 900, 40)             # nothing below within reach: stands alone
    body3 = _r("article", 620, 400, 900, 800)
    ad = _r("cartoon_or_advertisement", 10, 700, 300, 900)
    mast = _r("masthead", 0, 0, 900, 8)
    table = _r("table", 320, 720, 600, 900)
    regions = [mast, deck1, deck2, by, body, nested, body2, far, body3, ad, table]
    arts = A.group_as(regions)
    assert arts == [[deck1, deck2, by, body], [nested, body2], [far], [body3], [ad], [table]]
    assert [len(a) for a in A.group_as(regions, ads=False)] == [4, 2, 1, 1, 1]   # no ad
    assert [A.kind(g.label) for g in arts[0]] == ["headline", "headline", "article", "article"]


def test_crops_mask_own_headlines_only():
    page = Image.new("RGB", (700, 700), "black")
    head = _r("headline", 100, 100, 400, 140)
    body = _r("article", 100, 100, 400, 600)           # the headline lies in the top of its box
    other = _r("headline", 300, 300, 500, 340)         # another article's headline overlapping: not masked
    arts = [[head, body], [other]]
    cs = A.crops(page, arts)
    assert [(c.article, c.box, c.kind) for c in cs] == [(0, 0, "headline"), (0, 1, "article"), (1, 0, "headline")]
    im = Image.open(io.BytesIO(cs[1].jpeg))
    assert im.size == (324, 524)
    assert im.getpixel((100, 30)) > 200                # its own headline whited out (12 px padding)
    assert im.getpixel((250, 220)) < 50                # the other article's headline left as printed
    assert Image.open(io.BytesIO(cs[0].jpeg)).getpixel((100, 20)) < 50     # the headline's own crop is unmasked
    assert Image.open(io.BytesIO(A.crops(page, arts, mask=False)[1].jpeg)).getpixel((100, 30)) < 50


def test_article_texts():
    arts = [[_r("headline", 0, 0, 1, 1), _r("headline", 0, 0, 1, 1), _r("author", 0, 0, 1, 1), _r("article", 0, 0, 1, 1)]]
    out = A.article_texts(arts, {(0, 0): "BIG NEWS", (0, 1): "Small deck", (0, 2): "By A. Writer", (0, 3): "Body."})
    assert out == [dict(headline="BIG NEWS\nSmall deck", text="By A. Writer\n\nBody.")]


def test_layout_uses_the_given_detector_and_keep():
    from newspaper_ocr.layout_processor import LayoutProcessor
    from newspaper_ocr.models import PageLayout
    page = PageLayout(image=None, regions=[_r("article", 10, 10, 200, 300)], width=400, height=400)

    class Det:
        def detect(self, image):
            return page

    class Proc:
        def process(self, lay):
            assert lay is page
            return PageLayout(image=None, regions=lay.regions[::-1], width=400, height=400)
    assert A.layout(None, Det(), Proc()) == page.regions
    import inspect
    assert 'overlaps="keep"' in inspect.getsource(A.layout)         # the default processor keeps the boxes
    assert LayoutProcessor(overlaps="keep")


def test_proportional_vertical_pad():
    page = Image.new("RGB", (700, 400), "white")
    head = _r("headline", 100, 100, 400, 116)                       # a 16-px one-line heading
    flat = Image.open(io.BytesIO(A.crops(page, [[head]])[0].jpeg))
    prop = Image.open(io.BytesIO(A.crops(page, [[head]], pad_frac=0.5)[0].jpeg))
    assert flat.size == (324, 40) and prop.size == (324, 32)         # 12 px above and below -> 8; sides stay 12
    big = _r("article", 100, 100, 400, 300)
    assert Image.open(io.BytesIO(A.crops(page, [[big]], pad_frac=0.5)[0].jpeg)).size == (324, 224)   # tall: 12 px


def test_mask_neighbours_only_in_the_pad():
    page = Image.new("RGB", (700, 400), "black")
    head = _r("headline", 100, 100, 400, 116)                        # a thin heading
    body = _r("article", 100, 120, 400, 300)                          # starts 4 px below it: inside the 12-px pad
    plain = A.crops(page, [[head], [body]])
    masked = A.crops(page, [[head], [body]], mask_neighbours=True)
    a, b = (Image.open(io.BytesIO(c[0].jpeg)) for c in (plain, masked))
    assert a.size == b.size == (324, 40)                             # the pad stays 12 px
    assert a.getpixel((150, 35)) < 50 and b.getpixel((150, 35)) > 200   # the body below, whited out in the pad
    assert b.getpixel((150, 20)) < 50                                 # the heading itself untouched
    overlap = _r("article", 100, 110, 400, 300)                       # overlapping the heading's own box
    c = Image.open(io.BytesIO(A.crops(page, [[head], [overlap]], mask_neighbours=True)[0].jpeg))
    assert c.getpixel((150, 20)) < 50                                 # never masked inside the region's own box


def test_span_headlines_joins_the_first_column():
    head = _r("headline", 256, 0, 744, 50)
    b1, b2, b3 = (_r("article", x, 60, x + 320, 900) for x in (0, 340, 680))
    regions = [head, b1, b2, b3]
    assert A.group_as(regions) == [[b1], [head, b2], [b3]]                       # the one it covers most
    assert A.group_as(regions, span_headlines=True) == [[head, b1], [b2], [b3]]
    by = _r("author", 400, 45, 600, 58)                                          # a byline goes with its headline
    assert A.group_as([head, by, b1, b2, b3], span_headlines=True) == [[head, by, b1], [b2], [b3]]
    # over one column, no change
    one = [_r("headline", 0, 0, 320, 50), b1, b2]
    assert A.group_as(one, span_headlines=True) == A.group_as(one) == [[one[0], b1], [b2]]


def test_a_headline_moved_to_the_first_column_stays_out_of_the_others_crops():
    import io

    page = Image.new("RGB", (1000, 900), "white")
    page.paste((0, 0, 0), (256, 0, 744, 100))                                    # the headline's ink
    head = _r("headline", 256, 0, 744, 100)
    b1, b2, b3 = _r("article", 0, 110, 320, 900), _r("article", 340, 75, 660, 900), _r("article", 680, 110, 1000, 900)
    arts = A.group_as([head, b1, b2, b3], span_headlines=True)
    assert arts == [[head, b1], [b2], [b3]]

    def dark(**kw):
        c = A.crops(page, arts, **kw)[2]
        assert c.region is b2
        return Image.open(io.BytesIO(c.jpeg)).getpixel((160, 24)) < 50           # in the headline's bottom 25 px
    assert dark() and dark(mask=False, span_headlines=True)
    assert not dark(span_headlines=True)
    # so is a deck narrower than the column it moved from
    page.paste((0, 0, 0), (355, 65, 645, 100))
    h, deck = _r("headline", 256, 0, 744, 60), _r("headline", 355, 65, 645, 100)
    c1, c2, c3 = (_r("article", x, 87, x + 320, 900) for x in (0, 340, 680))
    arts = A.group_as([h, deck, c1, c2, c3], span_headlines=True)
    assert arts == [[h, deck, c1], [c2], [c3]]
    c = A.crops(page, arts, span_headlines=True)[3]
    assert c.region is c2 and Image.open(io.BytesIO(c.jpeg)).getpixel((160, 20)) > 200
    # a heading that only laps a box it never belonged to blanks nothing there
    page = Image.new("RGB", (1000, 900), "black")
    x, lap = _r("article", 340, 50, 660, 900), _r("headline", 0, 0, 356, 70)
    arts = [[lap, _r("article", 0, 80, 320, 900)], [x]]
    for kw in ({}, {"span_headlines": True}):
        assert Image.open(io.BytesIO(A.crops(page, arts, **kw)[2].jpeg)).getpixel((18, 20)) < 50


def test_a_moved_headline_is_masked_in_the_box_it_had_though_the_order_changed():
    import io

    from newspaper_ocr.layout_processor import LayoutProcessor
    page = Image.new("RGB", (1700, 900), "black")
    regions = [_r("headline", 240, 0, 1600, 100), _r("author", 800, 80, 1000, 110),
               *(_r("article", x, 90 if x == 680 else 94, x + 320, 900) for x in (0, 340, 680, 1020, 1360))]
    masked = {}
    for on in (False, True):
        order = LayoutProcessor(overlaps="keep", span_headlines=on)._reading_order(regions)
        arts = A.group_as(order, span_headlines=on)
        for c in A.crops(page, arts, span_headlines=on):
            if c.kind == "article":
                b = c.region.bbox
                im = Image.open(io.BytesIO(c.jpeg))
                masked[on, b.x0] = im.getpixel((60 + A.PAD, 97 - b.y0 + A.PAD)) > 200
    assert [x for x in (340, 680, 1020, 1360) if masked[False, x]] == [680]
    assert [x for x in (340, 680, 1020, 1360) if masked[True, x]] == [680]
