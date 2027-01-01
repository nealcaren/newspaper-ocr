"""American Stories articles and their crops (newspaper_ocr.crops)."""
import io

from PIL import Image

from newspaper_ocr.models import BBox, Region
from newspaper_ocr import crops as A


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


def test_a_page_number_inside_a_masthead_is_read_once():
    import io

    page = Image.new("RGB", (1000, 900), "white")
    _print(page, 110, 305, 390, 325)                                  # the page number's ink, in its box
    page.paste((0, 0, 0), (110, 340, 390, 350))                                  # the line below it
    top, number = _r("masthead", 100, 100, 400, 800), _r("page_number", 105, 300, 395, 330)
    crops = A.crops(page, [[top], [number]])
    c = Image.open(io.BytesIO(crops[0].jpeg))
    at = lambda x, y: c.getpixel((x - 100 + A.PAD, y - 100 + A.PAD))             # page px in the crop
    assert at(250, 315) > 200 and at(250, 345) < 50                              # the number goes, the line stays
    assert Image.open(io.BytesIO(crops[1].jpeg)).getpixel((158, A.PAD + 15)) < 50        # its own crop still shows it
    # a heading of another article inside a box stays in that box's crop: the repeat goes once both are read
    c = Image.open(io.BytesIO(A.crops(page, [[_r("article", 100, 100, 400, 800)],
                                             [_r("headline", 105, 300, 395, 330)]])[0].jpeg))
    assert at(250, 315) < 50


def test_nested_furniture_leaves_what_it_could_harm():
    page = Image.new("RGB", (1000, 900), "white")
    _print(page, 110, 305, 390, 325)
    body = _r("masthead", 100, 100, 400, 800)
    assert A.nested_furniture(page, body, [_r("page_number", 105, 300, 395, 330)]) == [(105, 300, 395, 330)]
    assert A.nested_furniture(page, body, [_r("page_number", 105, 300, 395, 315)]) == []     # its edge cuts the line
    assert A.nested_furniture(page, body, [_r("page_number", 105, 60, 395, 130)]) == []      # half outside
    assert A.nested_furniture(page, body, [_r("article", 105, 300, 395, 330)]) == []      # not furniture
    for outer in ("article", "table", "cartoon_or_advertisement", "headline"):            # nor inside furniture
        assert A.nested_furniture(page, _r(outer, 100, 100, 400, 800), [_r("page_number", 105, 300, 395, 330)]) == []
    same = _r("masthead", 105, 298, 395, 332)                                             # a box no larger
    assert A.nested_furniture(page, same, [_r("page_number", 105, 300, 395, 330)]) == []
    dark = Image.new("RGB", (1000, 900), "black")                                        # white print on black
    assert A.nested_furniture(dark, body, [_r("page_number", 105, 300, 395, 330)]) == []
    # a short line under the edge, though it is little ink for the box's width
    page = Image.new("RGB", (1000, 900), "white")
    page.paste((0, 0, 0), (110, 305, 390, 320))
    page.paste((0, 0, 0), (240, 325, 250, 340))
    assert A.nested_furniture(page, body, [_r("page_number", 105, 300, 395, 332)]) == []
    # a side through a word, or between two of its letters
    page = Image.new("RGB", (1000, 900), "white")
    for x in range(110, 390, 10):
        page.paste((0, 0, 0), (x, 305, x + 7, 325))
    assert A.nested_furniture(page, body, [_r("page_number", 105, 300, 395, 330)]) == [(105, 300, 395, 330)]
    for x1 in (304, 308):
        assert A.nested_furniture(page, body, [_r("page_number", 105, 300, x1, 330)]) == []
        assert A.nested_furniture(page, body, [_r("page_number", x1, 300, 395, 330)]) == []


def test_nested_furniture_leaves_boxes_that_cut_real_print():
    from pathlib import Path
    page = Image.open(Path(__file__).parent / "fixtures" / "sample_page_2800.jpg")
    ad = _r("masthead", 744, 580, 1677, 1580)
    assert A.nested_furniture(page, ad, [_r("page_number", 1081, 1135, 1328, 1168)]) == []   # through "$3.00 up."
    assert A.nested_furniture(page, ad, [_r("page_number", 920, 809, 1565, 856)]) == []      # between the G and I of GIFTS
    ad = _r("masthead", 59, 1911, 909, 2735)
    assert A.nested_furniture(page, ad, [_r("page_number", 92, 1911, 840, 1951)]) == []      # through FAMOUS
    # white print on faded black, or on grey
    for ground in (95, 179):
        page = Image.new("L", (1000, 900), 230)
        page.paste(ground, (100, 100, 700, 400))
        page.paste(255, (150, 160, 500, 190))
        page.paste(255, (150, 215, 500, 240))
        assert A.nested_furniture(page, _r("masthead", 100, 100, 700, 400), [_r("page_number", 140, 148, 540, 225)]) == []
    # a faded scan, with the boxes the detector finds on it: the box cuts through "CTS."
    page = Image.open(Path(__file__).parent / "fixtures" / "sample_page_2800.jpg").convert("L").resize((972, 1400))
    faded = page.point([round(220 - (220 - v) * 0.27) for v in range(256)])
    ad, h = _r("masthead", 378, 293, 834, 789), _r("page_number", 413, 404, 578, 430)
    assert A.nested_furniture(faded, ad, [h]) == []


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
    assert dark(mask=False) and not dark()
    # so is a deck narrower than the column it moved from
    page.paste((0, 0, 0), (355, 65, 645, 100))
    h, deck = _r("headline", 256, 0, 744, 60), _r("headline", 355, 65, 645, 100)
    c1, c2, c3 = (_r("article", x, 87, x + 320, 900) for x in (0, 340, 680))
    arts = A.group_as([h, deck, c1, c2, c3], span_headlines=True)
    assert arts == [[h, deck, c1], [c2], [c3]]
    c = A.crops(page, arts)[3]
    assert c.region is c2 and Image.open(io.BytesIO(c.jpeg)).getpixel((160, 20)) > 200
    # a heading that only laps a box it never belonged to blanks nothing there
    page = Image.new("RGB", (1000, 900), "black")
    x, lap = _r("article", 340, 50, 660, 900), _r("headline", 0, 0, 356, 70)
    arts = [[lap, _r("article", 0, 80, 320, 900)], [x]]
    assert Image.open(io.BytesIO(A.crops(page, arts)[2].jpeg)).getpixel((18, 20)) < 50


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
        for c in A.crops(page, arts):
            if c.kind == "article":
                b = c.region.bbox
                im = Image.open(io.BytesIO(c.jpeg))
                masked[on, b.x0] = im.getpixel((60 + A.PAD, 97 - b.y0 + A.PAD)) > 200
    assert [x for x in (340, 680, 1020, 1360) if masked[False, x]] == [680]
    assert [x for x in (340, 680, 1020, 1360) if masked[True, x]] == [680]


def test_the_profile_keeps_a_dateline_printed_past_its_box():
    """A tighter pad (pad_frac, since removed) cut Chicago Defender datelines mid-line and GLM finished them with
    invented years ("March 21, 2014"): the profile's crop must hold all of a line whose box was drawn 10 px short."""
    from newspaper_ocr import profiles as P
    page = Image.new("RGB", (600, 200), "white")
    page.paste("black", (40, 80, 400, 106))                    # the printed line; its box ends 10 px above its foot
    line = [[Region(bbox=BBox(30, 80, 420, 96), image=None, label="author")]]

    crop = Image.open(io.BytesIO(A.crops(page, line, pad=P.get("newsprint-2026").pad)[0].jpeg)).convert("L")
    assert sum(crop.getpixel((100, y)) < 128 for y in range(crop.height)) == 26


def test_a_mastheads_crop_leaves_out_the_page_number_in_it():
    import io
    page = Image.new("L", (400, 300), 255)
    page.paste(0, (20, 30, 40, 45))                                         # the page number, inside the masthead's box
    page.paste(0, (100, 20, 300, 60))
    regs = [Region(bbox=BBox(10, 10, 390, 70), image=None, label="masthead"),
            Region(bbox=BBox(15, 25, 45, 50), image=None, label="page_number")]
    arts = A.group_as(regs, furniture=True)
    assert [a[0].label for a in arts] == ["masthead", "page_number"] and A.group_as(regs) == []
    got = {c.region.label: Image.open(io.BytesIO(c.jpeg)) for c in A.crops(page, arts)}
    assert got["masthead"].getpixel((30, 37)) > 200 and got["masthead"].getpixel((200, 40)) < 60
    assert got["page_number"].getpixel((30 - 3, 37 - 13)) < 60


def test_a_headline_joins_the_first_of_the_columns_level_under_it():
    """A few px between the tops of the boxes don't decide which column a headline over two of them is read with."""
    h, c1, c2 = _r("headline", 100, 100, 700, 160), _r("article", 0, 174, 390, 900), _r("article", 410, 170, 800, 900)
    assert A.group_as([c1, h, c2]) == [[c1], [h, c2]]
    assert A.group_as([c1, h, c2], page_order=True) == [[h, c1], [c2]]
    sub, under = _r("headline", 20, 172, 380, 190), _r("article", 0, 195, 390, 900)   # the first has a heading of its own
    assert A.group_as([sub, under, h, c2], page_order=True) == [[h, sub, under], [c2]]
    column, box = _r("article", 0, 174, 390, 900), _r("article", 30, 170, 360, 300)   # a box drawn inside a column
    assert A.group_as([column, _r("headline", 0, 100, 390, 160), box], page_order=True)[0][-1] is column
    assert A.group_as([box, column, _r("headline", 0, 100, 390, 160)], page_order=True)[0][-1] is box   # the one read first
    thin, side = _r("article", 5, 172, 388, 200), _r("article", 420, 162, 700, 300)   # a low box on top of the first
    assert A.group_as([thin, _r("article", 0, 202, 390, 900), h, c2], page_order=True)[0] == [h, thin]
    assert A.group_as([c1, h, c2, side], page_order=True)[0] == [h, c1]       # one inside the second doesn't count
    assert len(A.group_as([c1, _r("headline", 100, 170, 700, 160), c2], page_order=True)) == 2        # an inverted box
    low = _r("article", 0, 190, 390, 900)                                    # starts half the headline's height lower
    assert A.group_as([low, h, c2], page_order=True) == [[low], [h, c2]]


def test_the_pages_heading_is_no_columns_headline():
    from newspaper_ocr.layout_processor import LayoutProcessor
    name, place = _r("masthead", 300, 10, 900, 40), _r("headline", 0, 60, 250, 75)
    date, number = _r("headline", 300, 60, 900, 75), _r("headline", 950, 60, 1200, 75)
    cols = [_r("article", x, 100, x + 390, 1900) for x in (0, 400, 800)]
    order = LayoutProcessor(overlaps="keep", page_order=True)._reading_order([*cols, number, date, place, name])
    assert A.group_as(order, mastheads=True, page_order=True) == [[g] for g in (name, place, date, number, *cols)]
