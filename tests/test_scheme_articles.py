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


def _print(page, x0, y0, x1, y1):
    """Letter-like strokes, 3 px of every 10."""
    for x in range(x0, x1, 10):
        page.paste((0, 0, 0), (x, y0, x + 3, y1))


def test_mask_nested_reads_a_heading_inside_another_box_once():
    import io

    page = Image.new("RGB", (1000, 900), "white")
    _print(page, 110, 305, 390, 325)                                  # a heading's ink, in its box
    page.paste((0, 0, 0), (110, 340, 390, 350))                                  # the line below it
    body, head = _r("article", 100, 100, 400, 800), _r("headline", 105, 300, 395, 330)
    arts = [[body], [head, _r("article", 500, 100, 800, 800)]]                   # the heading belongs to another article

    def crop(arts, **kw):
        return Image.open(io.BytesIO(A.crops(page, arts, **kw)[0].jpeg))
    at = lambda im, x, y: im.getpixel((x - 100 + A.PAD, y - 100 + A.PAD))        # page px in the crop
    assert at(crop(arts), 250, 315) < 50                                         # off by default: read twice
    c = crop(arts, mask_nested=True)
    assert at(c, 250, 315) > 200 and at(c, 250, 345) < 50                        # the heading goes, the line stays
    ad = [[_r("cartoon_or_advertisement", 100, 100, 400, 800)], *arts[1:]]
    assert at(crop(ad, mask_nested=True), 250, 315) > 200                        # in an ad too
    # its own crop still shows it
    own = [x for x in A.crops(page, arts, mask_nested=True) if x.region is head][0]
    assert Image.open(io.BytesIO(own.jpeg)).getpixel((158, A.PAD + 15)) < 50


def test_mask_nested_leaves_what_it_could_harm():
    page = Image.new("RGB", (1000, 900), "white")
    _print(page, 110, 305, 390, 325)
    body = _r("article", 100, 100, 400, 800)
    assert A.nested_headings(page, body, [_r("headline", 105, 300, 395, 330)]) == [(105, 300, 395, 330)]
    assert A.nested_headings(page, body, [_r("headline", 105, 300, 395, 315)]) == []     # its edge cuts the line
    assert A.nested_headings(page, body, [_r("headline", 105, 60, 395, 130)]) == []      # half outside
    assert A.nested_headings(page, body, [_r("article", 105, 300, 395, 330)]) == []      # not a heading
    assert A.nested_headings(page, _r("table", 100, 100, 400, 800), [_r("headline", 105, 300, 395, 330)]) == []
    same = _r("article", 105, 298, 395, 332)                                             # a box no larger
    assert A.nested_headings(page, same, [_r("headline", 105, 300, 395, 330)]) == []
    dark = Image.new("RGB", (1000, 900), "black")                                        # white print on black
    assert A.nested_headings(dark, body, [_r("headline", 105, 300, 395, 330)]) == []
    # a short line under the edge, though it is little ink for the box's width
    page = Image.new("RGB", (1000, 900), "white")
    page.paste((0, 0, 0), (110, 305, 390, 320))
    page.paste((0, 0, 0), (240, 325, 250, 340))
    assert A.nested_headings(page, body, [_r("headline", 105, 300, 395, 332)]) == []
    # a side through a word, or between two of its letters
    page = Image.new("RGB", (1000, 900), "white")
    for x in range(110, 390, 10):
        page.paste((0, 0, 0), (x, 305, x + 7, 325))
    assert A.nested_headings(page, body, [_r("headline", 105, 300, 395, 330)]) == [(105, 300, 395, 330)]
    for x1 in (304, 308):
        assert A.nested_headings(page, body, [_r("headline", 105, 300, x1, 330)]) == []
        assert A.nested_headings(page, body, [_r("headline", x1, 300, 395, 330)]) == []


def test_mask_nested_leaves_boxes_that_cut_real_print():
    from pathlib import Path
    page = Image.open(Path(__file__).parent / "fixtures" / "sample_page_2800.jpg")
    ad = _r("cartoon_or_advertisement", 744, 580, 1677, 1580)
    assert A.nested_headings(page, ad, [_r("headline", 1081, 1135, 1328, 1168)]) == []   # through "$3.00 up."
    assert A.nested_headings(page, ad, [_r("headline", 920, 809, 1565, 856)]) == []      # between the G and I of GIFTS
    ad = _r("cartoon_or_advertisement", 59, 1911, 909, 2735)
    assert A.nested_headings(page, ad, [_r("headline", 92, 1911, 840, 1951)]) == []      # through FAMOUS
    # white print on faded black, or on grey
    for ground in (95, 179):
        page = Image.new("L", (1000, 900), 230)
        page.paste(ground, (100, 100, 700, 400))
        page.paste(255, (150, 160, 500, 190))
        page.paste(255, (150, 215, 500, 240))
        assert A.nested_headings(page, _r("article", 100, 100, 700, 400), [_r("headline", 140, 148, 540, 225)]) == []
    # a faded scan, with the boxes the detector finds on it: the headline cuts through "CTS."
    page = Image.open(Path(__file__).parent / "fixtures" / "sample_page_2800.jpg").convert("L").resize((972, 1400))
    faded = page.point([round(220 - (220 - v) * 0.27) for v in range(256)])
    ad, h = _r("cartoon_or_advertisement", 378, 293, 834, 789), _r("headline", 413, 404, 578, 430)
    assert A.nested_headings(faded, ad, [h]) == []
