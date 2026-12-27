"""Re-OCR of an NDNP batch (ndnp.py and the newspaper-ocr-ndnp command)."""
import hashlib
import json
import re
from pathlib import Path

import pytest
from click.testing import CliRunner
from PIL import Image

from newspaper_ocr import ndnp
from newspaper_ocr.models import BBox, Line, PageLayout, Region, Word

XSD = Path(__file__).parent / "fixtures" / "alto-v2.0.xsd"
ISSUE = Path("data/sn84026526/00295879440/1857012301")
PAGE_PX = (600, 800)          # 2 x 2.667 in at 300 dpi -> 2400 x 3200 inch1200


def _old_alto(nr=8, width=2400, height=3200, unit="inch1200", words=(("Winston", 240, 400), ("tobacco", 1800, 2800)),
              language="eng", file_name="/mnt/vendor/ocr/0008.tif"):
    strings = "".join(
        f'<TextLine ID="L{i}" HPOS="{x}" VPOS="{y}" WIDTH="400" HEIGHT="80">'
        f'<String ID="S{i}" CONTENT="{t}" HPOS="{x}" VPOS="{y}" WIDTH="400" HEIGHT="80" WC="0.9"/></TextLine>'
        for i, (t, x, y) in enumerate(words))
    return (f'<?xml version="1.0" encoding="UTF-8"?><alto xmlns="http://www.loc.gov/standards/alto/ns-v2#">'
            f'<Description><MeasurementUnit>{unit}</MeasurementUnit><sourceImageInformation>'
            f'<fileName>{file_name}</fileName></sourceImageInformation></Description>'
            f'<Layout><Page ID="PAGE.0" HEIGHT="{height}" WIDTH="{width}" PHYSICAL_IMG_NR="{nr}">'
            f'<PrintSpace ID="PS.0" HEIGHT="{height}" WIDTH="{width}" HPOS="0" VPOS="0">'
            f'<TextBlock ID="TB.1" HPOS="0" VPOS="0" WIDTH="{width}" HEIGHT="{height}" language="{language}">'
            f'{strings}</TextBlock></PrintSpace></Page></Layout></alto>\n')


METS = ('<?xml version="1.0" encoding="UTF-8"?><mets xmlns="http://www.loc.gov/METS/" '
        'xmlns:xlink="http://www.w3.org/1999/xlink"><fileSec><fileGrp ID="pageFileGrp1">'
        '<file ID="ocrFile1" USE="ocr"><FLocat LOCTYPE="OTHER" xlink:href="0008.xml"/></file>'
        '</fileGrp></fileSec></mets>\n')


def _md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def _make_bag(root: Path, pages=("0008", "0009"), mismatch=()):
    """A two-page NDNP issue in a BagIt bag, with valid manifests."""
    issue = root / ISSUE
    issue.mkdir(parents=True)
    for i, stem in enumerate(pages):
        size = (PAGE_PX[0], PAGE_PX[1] // 2) if stem in mismatch else PAGE_PX
        Image.new("L", size, 255).save(issue / f"{stem}.jp2")
        (issue / f"{stem}.xml").write_text(_old_alto(nr=8 + i, file_name=f"/mnt/vendor/ocr/{stem}.tif"))
        (issue / f"{stem}.pdf").write_bytes(b"%PDF-1.4 stand-in\n")
    (issue / "1857012301.xml").write_text(METS)
    (root / "data" / "batch.xml").write_text('<batch xmlns="http://www.loc.gov/ndnp"/>\n')
    (root / "bagit.txt").write_text("BagIt-Version: 0.97\nTag-File-Character-Encoding: UTF-8\n")
    payload = sorted(p for p in (root / "data").rglob("*") if p.is_file())
    (root / "manifest-md5.txt").write_text(
        "".join(f"{_md5(p)}  {p.relative_to(root).as_posix()}\n" for p in payload))
    octets = sum(p.stat().st_size for p in payload)
    (root / "bag-info.txt").write_text(f"Bagging-Date: 2016-01-13\nPayload-Oxum: {octets}.{len(payload)}\n")
    (root / "tagmanifest-md5.txt").write_text(
        "".join(f"{_md5(root / n)}  {n}\n" for n in ("bagit.txt", "bag-info.txt", "manifest-md5.txt")))
    assert ndnp.verify_bag(root) == []
    return root


class FakePipe:
    """Reads 'New OCR text' near the top-left of every page."""

    def __init__(self):
        self.seen = []

    def analyze(self, image):
        self.seen.append(image.size)
        w = lambda x0, x1, t: Word(BBox(x0, 100, x1, 120), t, 1.0, "anchor")
        line = Line(BBox(60, 100, 300, 120), None, "", words=[w(60, 120, "New"), w(130, 180, "OCR"), w(190, 240, "text")])
        region = Region(bbox=BBox(50, 90, 310, 130), image=None, label="plain_text", text="New OCR text", lines=[line])
        return PageLayout(image=image, regions=[region], width=image.size[0], height=image.size[1])


def _valid(xml: str):
    etree = pytest.importorskip("lxml.etree")
    schema = etree.XMLSchema(etree.parse(str(XSD)))
    assert schema.validate(etree.fromstring(xml.encode())), schema.error_log


# --- reading the old file and working out the scale ---------------------------------------------

def test_read_alto():
    old = ndnp.read_alto(_old_alto(nr=11, language="ger"))
    assert (old.unit, old.width, old.height, old.physical_img_nr) == ("inch1200", 2400, 3200, 11)
    assert old.file_name == "/mnt/vendor/ocr/0008.tif" and old.language == "ger" and old.words == 2


def test_read_alto_rejects_other_xml():
    with pytest.raises(ValueError):
        ndnp.read_alto(METS)


@pytest.mark.parametrize("unit, width, height, size, expected", [
    ("inch1200", 2400, 3200, PAGE_PX, ("inch1200", 300)),
    ("inch1200", 30512, 36472, (7628, 9118), ("inch1200", 300)),   # a real NDNP page (ncu_adam 0008)
    ("mm10", 508, 677.3, PAGE_PX, ("inch1200", 300)),
    ("pixel", 600, 800, PAGE_PX, ("pixel", None)),
])
def test_page_scale(unit, width, height, size, expected):
    units, dpi = ndnp.page_scale(size, ndnp.read_alto(_old_alto(width=width, height=height, unit=unit)))
    assert units == expected[0]
    assert dpi == (None if expected[1] is None else pytest.approx(expected[1], abs=0.1))


def test_page_scale_refuses_an_image_of_another_shape():
    old = ndnp.read_alto(_old_alto())
    with pytest.raises(ndnp.PageMismatch):
        ndnp.page_scale((600, 400), old)
    with pytest.raises(ndnp.PageMismatch):
        ndnp.page_scale((300, 400), ndnp.read_alto(_old_alto(unit="pixel", width=600, height=800)))


def test_page_scale_needs_the_old_page_size():
    with pytest.raises(ValueError, match="no Page WIDTH"):
        ndnp.page_scale(PAGE_PX, ndnp.read_alto(_old_alto(width="", height="")))


def test_find_pages(tmp_path):
    bag = _make_bag(tmp_path / "bag")
    Image.new("L", (10, 10)).save(bag / ISSUE / "0010.jp2")          # no ALTO beside it
    pages, without = ndnp.find_pages(bag)
    assert [p.rel.as_posix() for p in pages] == [f"{ISSUE.as_posix()}/0008.xml", f"{ISSUE.as_posix()}/0009.xml"]
    assert [p.name for p in without] == ["0010.jp2"]


# --- re-OCR ------------------------------------------------------------------------------------

def test_reocr_writes_a_drop_in_replacement(tmp_path):
    bag = _make_bag(tmp_path / "bag")
    out = tmp_path / "out"
    pipe = FakePipe()
    records = []
    summary = ndnp.run_reocr(pipe, bag, out, log_path=tmp_path / "log.jsonl", on_page=records.append)
    assert summary.counts == {"ok": 2}
    xml = (out / ISSUE / "0009.xml").read_text()
    _valid(xml)
    assert 'PHYSICAL_IMG_NR="9"' in xml                            # the old file's, not the image name's
    assert "<fileName>/mnt/vendor/ocr/0009.tif</fileName>" in xml
    assert 'HEIGHT="3200" WIDTH="2400"' in xml                      # the old page size
    new = re.search(r'<String [^>]*CONTENT="New"[^>]*/>', xml).group(0)
    assert 'HPOS="240"' in new and 'VPOS="400"' in new           # 60, 100 px at 300 dpi
    # The old file's 'Winston' is under our words; 'tobacco' (far from them) is kept.
    contents = re.findall(r'CONTENT="([^"]*)"', xml)
    assert "tobacco" in contents and "Winston" not in contents
    assert records[0]["merged"] == 1 and records[0]["old_words"] == 2 and records[0]["dpi"] == 300.0
    assert [json.loads(ln)["status"] for ln in (tmp_path / "log.jsonl").read_text().splitlines()] == ["ok", "ok"]
    assert pipe.seen == [PAGE_PX, PAGE_PX]


def test_reocr_keeps_a_page_size_that_is_not_a_multiple_of_the_image(tmp_path):
    # ABBYY's page sizes are not always pixels x 4 (ncu_adam 0009: 29588 x 36464 for 7397 x 9116 px)
    bag = _make_bag(tmp_path / "bag")
    (bag / ISSUE / "0008.xml").write_text(_old_alto(width=2398, height=3203))
    records = []
    ndnp.run_reocr(FakePipe(), bag, tmp_path / "out", merge=False, on_page=records.append)
    xml = (tmp_path / "out" / ISSUE / "0008.xml").read_text()
    assert '<Page ID="PAGE.0" HEIGHT="3203" WIDTH="2398"' in xml
    new = re.search(r'<String [^>]*CONTENT="New"[^>]*/>', xml).group(0)
    assert 'HPOS="240"' in new and 'VPOS="400"' in new            # 60 x 2398/600 = 239.8, 100 x 3203/800 = 400.4


def test_reocr_without_merge(tmp_path):
    bag = _make_bag(tmp_path / "bag")
    ndnp.run_reocr(FakePipe(), bag, tmp_path / "out", merge=False)
    contents = re.findall(r'CONTENT="([^"]*)"', (tmp_path / "out" / ISSUE / "0008.xml").read_text())
    assert contents == ["New", "OCR", "text"]


def test_a_mismatched_page_fails_alone(tmp_path):
    bag = _make_bag(tmp_path / "bag", mismatch=("0008",))
    records = []
    summary = ndnp.run_reocr(FakePipe(), bag, tmp_path / "out", on_page=records.append)
    assert summary.counts == {"error": 1, "ok": 1}
    assert "PageMismatch" in records[0]["error"]
    assert not (tmp_path / "out" / ISSUE / "0008.xml").exists()


def test_skip_existing_and_shards(tmp_path):
    bag = _make_bag(tmp_path / "bag")
    out = tmp_path / "out"
    assert ndnp.run_reocr(FakePipe(), bag, out, shard=(1, 2)).counts == {"ok": 1}
    assert (out / ISSUE / "0009.xml").exists() and not (out / ISSUE / "0008.xml").exists()
    assert ndnp.run_reocr(FakePipe(), bag, out, skip_existing=True).counts == {"ok": 1, "skipped": 1}


def test_outdir_must_be_outside_the_batch(tmp_path):
    bag = _make_bag(tmp_path / "bag")
    with pytest.raises(ValueError, match="outside"):
        ndnp.run_reocr(FakePipe(), bag, bag / "new")
    with pytest.raises(ValueError, match="outside"):
        ndnp.finish_batch(bag, bag)


# --- finishing the batch -----------------------------------------------------------------------

def test_finish_makes_a_valid_bag_and_leaves_the_batch_alone(tmp_path):
    bag = _make_bag(tmp_path / "bag", mismatch=("0008",))
    before = {p: _md5(p) for p in bag.rglob("*") if p.is_file()}
    out = tmp_path / "out"
    ndnp.run_reocr(FakePipe(), bag, out)
    done = ndnp.finish_batch(bag, out)
    assert done.replaced == 1 and [p.name for p in done.kept_old_ocr] == ["0008.xml"]
    assert done.copied == len(before) - 1                         # everything but the new 0009.xml
    assert set(done.manifests) == {"manifest-md5.txt", "bag-info.txt", "tagmanifest-md5.txt"}
    assert ndnp.verify_bag(out) == []
    assert {p: _md5(p) for p in bag.rglob("*") if p.is_file()} == before   # the batch is untouched
    assert ndnp.verify_bag(bag) == []
    # Untouched files are hard links; the old OCR kept for the failed page is the old file.
    assert (out / ISSUE / "0009.jp2").stat().st_ino == (bag / ISSUE / "0009.jp2").stat().st_ino
    assert _md5(out / ISSUE / "0008.xml") == _md5(bag / ISSUE / "0008.xml")
    assert _md5(out / ISSUE / "0009.xml") != _md5(bag / ISSUE / "0009.xml")
    assert (out / ISSUE / "1857012301.xml").read_text() == METS


def test_finish_without_hardlinks_and_twice(tmp_path):
    bag = _make_bag(tmp_path / "bag")
    out = tmp_path / "out"
    ndnp.run_reocr(FakePipe(), bag, out)
    ndnp.finish_batch(bag, out, hardlinks=False)
    assert (out / ISSUE / "0009.jp2").stat().st_ino != (bag / ISSUE / "0009.jp2").stat().st_ino
    again = ndnp.finish_batch(bag, out)
    assert again.copied == 0 and again.manifests == [] and ndnp.verify_bag(out) == []


def test_finish_clears_a_killed_write(tmp_path):
    bag = _make_bag(tmp_path / "bag")
    out = tmp_path / "out"
    ndnp.run_reocr(FakePipe(), bag, out)
    (out / ISSUE / "0008.xml.tmp4242").write_text("half")
    ndnp.finish_batch(bag, out)
    assert not (out / ISSUE / "0008.xml.tmp4242").exists()


def test_finish_on_a_batch_that_is_not_a_bag(tmp_path):
    bag = _make_bag(tmp_path / "bag")
    data = bag / "data"
    ndnp.run_reocr(FakePipe(), data, tmp_path / "out")
    done = ndnp.finish_batch(data, tmp_path / "out")
    assert done.manifests == [] and (tmp_path / "out" / "batch.xml").exists()


def test_verify_bag_finds_a_changed_file(tmp_path):
    bag = _make_bag(tmp_path / "bag")
    (bag / ISSUE / "0008.xml").write_text(_old_alto(words=()))
    problems = ndnp.verify_bag(bag)
    assert any("0008.xml does not match" in p for p in problems)
    assert any("Payload-Oxum" in p for p in problems)


# --- the command -------------------------------------------------------------------------------

@pytest.fixture
def cli(monkeypatch):
    from newspaper_ocr import cli as cli_mod

    built = {}

    def build(output, **opts):
        built.update(opts, output=output)
        return FakePipe()

    monkeypatch.setattr(cli_mod, "_build_pipeline", build)
    return cli_mod, built


def test_command_finish(tmp_path, cli):
    cli_mod, built = cli
    bag = _make_bag(tmp_path / "bag")
    out = tmp_path / "out"
    result = CliRunner().invoke(cli_mod.ndnp, [str(bag), "--outdir", str(out), "--finish",
                                               "--log", str(tmp_path / "log.jsonl")])
    assert result.exit_code == 0, result.output
    assert built["word_geometry"] == "doctr" and built["output"] == "alto"
    assert "2 ok" in result.output and "2 page ALTO files replaced" in result.output
    assert ndnp.verify_bag(out) == []


def test_command_shards_then_finish_only(tmp_path, cli):
    cli_mod, _ = cli
    bag = _make_bag(tmp_path / "bag")
    out = tmp_path / "out"
    for i in range(2):
        r = CliRunner().invoke(cli_mod.ndnp, [str(bag), "--outdir", str(out), "--shard", f"{i}/2"])
        assert r.exit_code == 0, r.output
    r = CliRunner().invoke(cli_mod.ndnp, [str(bag), "--outdir", str(out), "--finish-only"])
    assert r.exit_code == 0 and "2 page ALTO files replaced, 0 kept their old OCR" in r.output
    assert ndnp.verify_bag(out) == []


def test_command_exit_status_and_usage_errors(tmp_path, cli):
    cli_mod, _ = cli
    bag = _make_bag(tmp_path / "bag", mismatch=("0008",))
    r = CliRunner().invoke(cli_mod.ndnp, [str(bag), "--outdir", str(tmp_path / "out")])
    assert r.exit_code == 1 and "PageMismatch" in r.output
    r = CliRunner().invoke(cli_mod.ndnp, [str(bag), "--outdir", str(tmp_path / "o"), "--finish", "--shard", "0/2"])
    assert r.exit_code == 2 and "--finish-only" in r.output
    r = CliRunner().invoke(cli_mod.ndnp, [str(bag), "--outdir", str(bag / "new")])
    assert r.exit_code == 2 and "outside" in r.output
