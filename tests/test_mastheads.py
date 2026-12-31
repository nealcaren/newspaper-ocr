"""Mastheads and running headers read, but not page numbers (read_mastheads); it and join_boxes as settings."""
import json

import pytest
from PIL import Image

from newspaper_ocr import crops as A
from newspaper_ocr import profiles as P
from newspaper_ocr import runner
from newspaper_ocr.models import BBox, PageLayout, Region

ON = dict(join_boxes=True, read_mastheads=True)


def _r(label, x0, y0, x1, y1, conf=1.0):
    return Region(bbox=BBox(x0, y0, x1, y1), image=None, label=label, confidence=conf)


def _boxes(regions):
    return [(g.label, *g.bbox.to_tuple()) for g in regions]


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


def _page():
    """Three columns of print under a masthead that holds a page number, and a table."""
    page = Image.new("RGB", (1500, 2000), "white")
    for c in range(3):
        _lines(page, 60 + c * 480, 60, 460 + c * 480, 1940)
    return page, [_r("masthead", 50, 10, 1450, 55), _r("page_number", 1400, 15, 1440, 50),
                  _r("article", 50, 60, 535, 1190), _r("table", 60, 1200, 520, 1320), _r("article", 50, 1330, 535, 1950),
                  _r("headline", 530, 60, 1015, 90), _r("article", 530, 95, 1015, 1950), _r("article", 1010, 60, 1500, 1950)]


def test_read_mastheads_leaves_page_numbers():
    regs = [_r("masthead", 0, 0, 600, 60), _r("page_number", 10, 70, 40, 90), _r("newspaper_header", 50, 70, 600, 90),
            _r("photograph", 0, 100, 600, 300)]
    assert [a[0].label for a in A.group_as(regs, mastheads=True)] == ["masthead", "newspaper_header"]
    assert [a[0].label for a in A.group_as(regs, furniture=True)] == ["masthead", "page_number", "newspaper_header"]
    assert A.group_as(regs) == []


@pytest.mark.parametrize("name", ON)
def test_settings_are_recorded_where_on_or_changed(tmp_path, name):
    pytest.importorskip("pyarrow")
    off, on = P.get("newsprint-2026", **{name: False}), P.get("newsprint-2026", **{name: True})
    usual = getattr(P.get("newsprint-2026"), name)
    assert usual is (name == "read_mastheads")
    assert (name in off.settings()) is usual                       # off where it is usually on: said so
    assert on.settings()[name] is True and on.settings()["changed"] == ({} if usual else {name: True})
    other = off if usual else on
    assert f"changed: {name}={not usual}" in other.alto_settings()
    page, regions = _page()
    page.save(tmp_path / "p.png")
    shard = tmp_path / "c.parquet"
    runner.write_crops([tmp_path / "p.png"], shard, off, workers=0, detector=Det(regions))
    assert len(list(runner._shard_pages([shard], off))) == 1
    with pytest.raises(ValueError, match=name):
        list(runner._shard_pages([shard], on))


def test_crops_cut_from_stored_regions_are_the_same(tmp_path):
    pytest.importorskip("pyarrow")
    page, regions = _page()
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
    page, regions = _page()
    page.save(tmp_path / "p.png")
    p = runner.prepare(tmp_path / "p.png", P.get("newsprint-2026", **ON), Det(regions))
    assert not p.error and len(p.crops) == sum(map(len, p.articles))
    assert json.loads(json.dumps(P.get("newsprint-2026", **ON).pipeline()))["settings"]["changed"] == dict(join_boxes=True)


def test_the_command_takes_them(monkeypatch, tmp_path):
    from click.testing import CliRunner
    from newspaper_ocr import cli
    seen = {}
    monkeypatch.setattr(runner, "write_crops", lambda pages, dest, prof, **kw: seen.update(p=prof) or {})
    (tmp_path / "p.png").write_bytes(b"")
    res = CliRunner().invoke(cli.run_profile, [str(tmp_path / "p.png"), "--layout-only", "--crops-out", "x.parquet",
                                               "--join-boxes", "--no-read-mastheads"])
    assert res.exit_code == 0, res.output
    assert seen["p"].settings()["changed"] == dict(join_boxes=True, read_mastheads=False)


def test_newsprint_reads_a_split_heading_before_the_columns(tmp_path):
    page = Image.new("RGB", (1500, 2000), "white")
    page.save(tmp_path / "p.png")
    regions = [_r("newspaper_header", 550, 20, 950, 45), _r("page_number", 20, 20, 60, 45),
               _r("newspaper_header", 1100, 20, 1480, 45),
               *(_r("article", x, 100, x + 460, 1950) for x in (20, 520, 1020))]
    p = runner.prepare(tmp_path / "p.png", P.get("newsprint-2026"), Det(regions))
    assert not p.error
    assert [(g.label, g.bbox.x0) for a in p.articles for g in a] == [
        ("newspaper_header", 550), ("newspaper_header", 1100), ("article", 20), ("article", 520), ("article", 1020)]
    off = runner.prepare(tmp_path / "p.png", P.get("newsprint-2026", read_mastheads=False), Det(regions))
    assert [g.label for a in off.articles for g in a] == ["article"] * 3
