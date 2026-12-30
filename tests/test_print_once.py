"""Print read by one crop only: join_boxes, gaps_first, mask_owned and read_mastheads."""
import io
import json

import pytest
from PIL import Image

from newspaper_ocr import crops as A
from newspaper_ocr import print_once as O
from newspaper_ocr import profiles as P
from newspaper_ocr import runner
from newspaper_ocr.models import BBox, PageLayout, Region

AD = "cartoon_or_advertisement"
ON = dict(join_boxes=True, gaps_first=True, mask_owned=True, read_mastheads=True)


def _r(label, x0, y0, x1, y1, conf=1.0):
    return Region(bbox=BBox(x0, y0, x1, y1), image=None, label=label, confidence=conf)


def _boxes(regions):
    return [(g.label, *g.bbox.to_tuple()) for g in regions]


def _join(*regions, size=(1500, 2000)):
    return _boxes(O.join_boxes(list(regions), *size))


class Det:
    def __init__(self, regions):
        self.regions = regions

    def detect(self, image):
        return PageLayout(image=image, regions=list(self.regions), width=image.width, height=image.height)


def _lines(page, x0, y0, x1, y1, step=24):
    """Lines of print: 13 px of ink, 11 px of paper."""
    for y in range(y0, y1 - 13, step):
        for x in range(x0, x1 - 3, 6):
            page.paste((30, 30, 30), (x, y, x + 3, y + 13))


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


def _three_columns():
    """A page that lost print to the filler: three columns.  A two-column ad on top holds a one-column box, the only one
    that shows how wide the middle column is; under it only a narrow heading was found.  Joining takes the nested box out."""
    page = Image.new("RGB", (1500, 2000), "white")
    for c in range(3):
        _lines(page, 60 + c * 480, 60, 460 + c * 480, 1940)
    return page, [_r(AD, 50, 50, 1015, 400), _r("article", 530, 60, 1015, 395), _r("headline", 640, 420, 900, 460),
                  _r("article", 50, 415, 535, 1000), _r("article", 50, 1005, 535, 1950),
                  _r("article", 1010, 50, 1500, 900), _r("article", 1010, 905, 1500, 1950)]


def test_gaps_first_keeps_the_filled_column_whole():
    page, regions = _three_columns()

    def gaps(**kw):
        return [g.bbox.to_tuple() for g in A.layout(page, Det(regions), **kw) if g.source == "gap"]

    def covers(got):                                                  # the middle column, 540-940, to its foot
        return any(x0 <= 540 and x1 >= 940 and y0 <= 480 and y1 >= 1930 for x0, y0, x1, y1 in got)
    asis = gaps()
    assert covers(asis)
    assert not covers(gaps(join_boxes=True))                          # the fault
    assert gaps(join_boxes=True, gaps_first=True) == asis
    assert gaps(gaps_first=True) == asis                              # alone it does nothing
    # the detected regions are not changed, and the nested box is gone
    assert len(regions) == 7
    assert ("article", 530, 60, 1015, 395) not in _boxes(A.layout(page, Det(regions), join_boxes=True, gaps_first=True))


def _shown(page, arts, **kw):
    return {_boxes([c.region])[0]: Image.open(io.BytesIO(c.jpeg)) for c in A.crops(page, arts, **kw)}


def test_owned_print_goes_to_the_smaller_region():
    page = Image.new("RGB", (1000, 1000), "white")
    _lines(page, 110, 110, 490, 890)
    big, small = _r("article", 100, 100, 500, 900), _r("table", 100, 463, 500, 607)   # both edges between lines
    arts, owned = O.owned_print(page, [[big], [small]])
    assert arts == [[big], [small]] and list(owned) == [id(big)]
    (x0, y0, x1, y1), = owned[id(big)]
    assert (x0, x1) == (100, 500) and 463 <= y0 <= 470 and 600 <= y1 <= 607
    got = _shown(page, arts, owned=owned)
    b, s = got["article", 100, 100, 500, 900], got["table", 100, 463, 500, 607]
    assert b.crop((12, 380, 412, 500)).getextrema()[0] > 200 and b.crop((12, 12, 412, 360)).getextrema()[0] < 60
    assert s.getextrema()[0] < 60                                      # the smaller one shows it
    again, masks = O.owned_print(page, arts)                         # as when the crops are cut from stored regions
    assert again == arts and masks == owned


def test_owned_print_leaves_print_it_would_cut():
    page = Image.new("RGB", (1000, 1000), "white")
    _lines(page, 110, 110, 490, 890)
    regions = [[_r("article", 100, 100, 500, 900)], [_r("table", 100, 463, 500, 607)]]
    assert O.owned_print(page, regions)[1]
    page.paste((30, 30, 30), (240, 100, 250, 900))                   # ink across every line: no blank strip to cut in
    arts, owned = O.owned_print(page, regions)
    assert arts == regions and not owned


def test_owned_print_order_and_emptied_regions():
    page = Image.new("RGB", (1000, 1000), "white")
    _lines(page, 110, 110, 490, 890)
    body, gap = _r("article", 100, 100, 500, 900), _r("text", 95, 150, 505, 850)
    head = _r("headline", 100, 103, 500, 151)
    arts, owned = O.owned_print(page, [[body], [gap]])                # a filled gap gives way, though smaller
    assert arts == [[body]] and not owned
    arts, owned = O.owned_print(page, [[head, body]])                 # its own headline: left to `mask`
    assert arts == [[head, body]] and not owned
    arts, owned = O.owned_print(page, [[body], [head]])               # another article's heading
    assert arts == [[body], [head]] and list(owned) == [id(body)]


def test_read_mastheads_leaves_page_numbers():
    regs = [_r("masthead", 0, 0, 600, 60), _r("page_number", 10, 70, 40, 90), _r("newspaper_header", 50, 70, 600, 90),
            _r("photograph", 0, 100, 600, 300)]
    assert [a[0].label for a in A.group_as(regs, mastheads=True)] == ["masthead", "newspaper_header"]
    assert [a[0].label for a in A.group_as(regs, furniture=True)] == ["masthead", "page_number", "newspaper_header"]
    assert A.group_as(regs) == []


@pytest.mark.parametrize("name", ON)
def test_settings_are_off_and_recorded_only_when_on(tmp_path, name):
    pytest.importorskip("pyarrow")
    off, on = P.get("newsprint-2026"), P.get("newsprint-2026", **{name: True})
    assert getattr(off, name) is False and name not in off.settings() and name not in off.pipeline()["settings"]
    assert on.settings()[name] is True and on.settings()["changed"] == {name: True}
    assert f"changed: {name}=True" in on.alto_settings()
    page, regions = _three_columns()
    page.save(tmp_path / "p.png")
    shard = tmp_path / "c.parquet"
    runner.write_crops([tmp_path / "p.png"], shard, off, workers=0, detector=Det(regions))
    assert len(list(runner._shard_pages([shard], off))) == 1
    with pytest.raises(ValueError, match=name):
        list(runner._shard_pages([shard], on))


def test_crops_cut_from_stored_regions_are_the_same(tmp_path):
    pytest.importorskip("pyarrow")
    page, regions = _three_columns()
    regions += [_r("masthead", 50, 10, 1450, 55), _r("table", 60, 1200, 520, 1320)]
    page.save(tmp_path / "p.png")
    prof, got = P.get("newsprint-2026", **ON), []
    for images in (True, False):
        shard = tmp_path / f"{images}.parquet"
        runner.write_crops([tmp_path / "p.png"], shard, prof, workers=0, detector=Det(regions), crop_images=images)
        p, = runner._shard_pages([shard], prof)
        p = runner._cut_if_needed(p, prof)
        assert not p.error
        got.append(([_boxes(a) for a in p.articles], [(c.article, c.box, c.jpeg) for c in p.crops]))
    assert got[0] == got[1] and ("masthead", 50, 10, 1450, 55) in [b for a in got[0][0] for b in a]


def test_an_output_records_the_settings(tmp_path):
    page, regions = _three_columns()
    page.save(tmp_path / "p.png")
    p = runner.prepare(tmp_path / "p.png", P.get("newsprint-2026", **ON), Det(regions))
    assert not p.error and len(p.crops) == sum(map(len, p.articles))
    assert json.loads(json.dumps(P.get("newsprint-2026", **ON).pipeline()))["settings"]["changed"] == ON


def test_the_command_takes_them(monkeypatch, tmp_path):
    from click.testing import CliRunner
    from newspaper_ocr import cli
    seen = {}
    monkeypatch.setattr(runner, "write_crops", lambda pages, dest, prof, **kw: seen.update(p=prof) or {})
    (tmp_path / "p.png").write_bytes(b"")
    res = CliRunner().invoke(cli.run_profile, [str(tmp_path / "p.png"), "--layout-only", "--crops-out", "x.parquet",
                                               "--join-boxes", "--gaps-first", "--mask-owned", "--read-mastheads"])
    assert res.exit_code == 0, res.output
    assert seen["p"].settings()["changed"] == ON
