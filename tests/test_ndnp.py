"""NDNP batch re-OCR (newspaper_ocr.ndnp): a synthetic bag in the shape of a Chronicling America batch."""
import hashlib
import json
import re
from pathlib import Path

import pytest
from PIL import Image

from newspaper_ocr import ndnp
from newspaper_ocr.models import BBox, Line, PageLayout, Region, Word

XSD = Path(__file__).parent / "fixtures" / "alto-v2.0.xsd"
ISSUE = Path("data/sn99999999/00000000001/1866062101")


def _old_alto(width, height, unit="inch1200", nr=7, name="/sn99999999/00000000001/1866062101/0001.jp2",
              word="Tobacco"):
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<alto xmlns="http://schema.ccs-gmbh.com/ALTO">
<Description><MeasurementUnit>{unit}</MeasurementUnit>
<sourceImageInformation><fileName>{name}</fileName></sourceImageInformation></Description>
<Layout><Page ID="P1" PHYSICAL_IMG_NR="{nr}" WIDTH="{width}" HEIGHT="{height}"><PrintSpace>
<TextBlock ID="TB1" language="eng"><TextLine><String CONTENT="{word}" HPOS="1200" VPOS="1200" WIDTH="900" HEIGHT="240"/>
</TextLine></TextBlock></PrintSpace></Page></Layout></alto>
"""


def _mets(sha1, size):
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<mets:mets xmlns:mets="http://www.loc.gov/METS/" xmlns:premis="info:lc/xmlns/premis-v2" xmlns:xlink="http://www.w3.org/1999/xlink">
<mets:amdSec><mets:techMD ID="premisocrFile1"><mets:mdWrap><mets:xmlData><premis:object>
<premis:objectCharacteristics><premis:fixity><premis:messageDigestAlgorithm>SHA-1</premis:messageDigestAlgorithm>
<premis:messageDigest>{sha1}</premis:messageDigest></premis:fixity><premis:size>{size}</premis:size>
<premis:creatingApplication><premis:creatingApplicationName>ABBYY ABBYY FineReader</premis:creatingApplicationName>
</premis:creatingApplication></premis:objectCharacteristics></premis:object></mets:xmlData></mets:mdWrap></mets:techMD>
<mets:techMD ID="premisserviceFile1"><mets:mdWrap><mets:xmlData><premis:messageDigest>abc123</premis:messageDigest>
</mets:xmlData></mets:mdWrap></mets:techMD></mets:amdSec>
<mets:fileSec><mets:fileGrp>
<mets:file ADMID="premisserviceFile1" ID="serviceFile1" USE="service"><mets:FLocat LOCTYPE="URL" xlink:href="./0001.jp2"/></mets:file>
<mets:file ADMID="premisocrFile1" ID="ocrFile1" USE="ocr"><mets:FLocat LOCTYPE="URL" xlink:href="./0001.xml"/></mets:file>
</mets:fileGrp></mets:fileSec></mets:mets>
"""


def _md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


def _bag(root: Path):
    """A one-issue bag: page 1 (300 dpi, with ALTO), page 2 (no ALTO), a PDF, the awardee and LC METS."""
    issue = root / ISSUE
    issue.mkdir(parents=True)
    Image.new("RGB", (600, 900), "white").save(issue / "0001.jp2", "JPEG2000")
    Image.new("RGB", (600, 900), "white").save(issue / "0002.jp2", "JPEG2000")
    (issue / "0001.xml").write_text(_old_alto(2400, 3600))
    (issue / "0001.pdf").write_bytes(b"%PDF-1.4 old text layer")
    alto = issue / "0001.xml"
    (issue / "1866062101.xml").write_text(_mets("x", 0).replace("techMD", "notMD"))     # the awardee's: no PREMIS
    (issue / "1866062101_1.xml").write_text(_mets(hashlib.sha1(alto.read_bytes()).hexdigest(), alto.stat().st_size))
    (root / "data" / "batch_1.xml").write_text("<batch/>")
    (root / "bagit.txt").write_text("BagIt-Version: 0.97\nTag-File-Character-Encoding: UTF-8\n")
    payload = sorted(p for p in (root / "data").rglob("*") if p.is_file())
    (root / "manifest-md5.txt").write_text(
        "".join(f"{_md5(p)}  {p.relative_to(root).as_posix()}\n" for p in payload))
    (root / "bag-info.txt").write_text(f"Bagging-Date: 2020-01-01\nPayload-Oxum: {sum(p.stat().st_size for p in payload)}"
                                       f".{len(payload)}\n")
    (root / "tagmanifest-md5.txt").write_text(
        "".join(f"{_md5(root / n)}  {n}\n" for n in ("bagit.txt", "bag-info.txt", "manifest-md5.txt")))
    return issue


class _Pipe:
    """A stand-in pipeline: one region of two words at known pixel boxes."""

    def __init__(self):
        self.seen = []

    def analyze(self, path):
        self.seen.append(Path(path).name)
        w = lambda x0, x1, t: Word(BBox(x0, 100, x1, 130), t, 1.0, "anchor")
        line = Line(BBox(60, 100, 300, 130), None, "", words=[w(60, 150, "North"), w(160, 300, "Carolina")])
        r = Region(bbox=BBox(50, 90, 310, 140), image=None, label="plain_text", text="North Carolina", lines=[line])
        return PageLayout(image=Image.new("RGB", (600, 900), "white"), regions=[r], width=600, height=900)


def test_old_alto_and_its_resolution():
    old = ndnp.OldAlto("a.jp2", 3, "inch1200", 2400, 3600)
    assert ndnp.page_dpi((600, 900), old) == (300, 300)
    assert ndnp.page_dpi((603, 900), old)[0] == pytest.approx(301.5)          # within 1%: kept, both axes exact
    with pytest.raises(ndnp.SizeMismatch):
        ndnp.page_dpi((600, 1000), old)                                        # not the page the ALTO describes
    assert ndnp.page_dpi((600, 900), ndnp.OldAlto("a", 1, "pixel", 600, 900)) is None
    with pytest.raises(ndnp.SizeMismatch):
        ndnp.page_dpi((300, 450), ndnp.OldAlto("a", 1, "pixel", 600, 900))
    with pytest.raises(ndnp.UnsupportedUnits):
        ndnp.page_dpi((600, 900), ndnp.OldAlto("a", 1, "mm10", 600, 900))


def test_read_old_alto(tmp_path):
    p = tmp_path / "x.xml"
    p.write_text(_old_alto(17703, 23049, nr=12))
    old = ndnp.read_old_alto(p)
    assert (old.file_name, old.physical_img_nr, old.unit, old.width, old.height, old.language) == \
        ("/sn99999999/00000000001/1866062101/0001.jp2", 12, "inch1200", 17703, 23049, "eng")
    for bad in ("<alto><Layout/></alto>", "<mets/>", "<alto", _old_alto("x", 3600),
                _old_alto(2400, 3600, nr="x")):
        p.write_text(bad)
        with pytest.raises(ndnp.BadAlto):
            ndnp.read_old_alto(p)


def test_reocr_batch_writes_drop_in_alto(tmp_path):
    src, out = tmp_path / "batch", tmp_path / "new"
    _bag(src)
    pipe = _Pipe()
    log = tmp_path / "log.jsonl"
    s = ndnp.reocr_batch(pipe, src, out, merge=False, log_path=log)
    assert s.counts == {"ok": 1, "no_alto": 1} and s.words == 2
    xml = (out / ISSUE / "0001.xml").read_text()
    # what Open ONI and the NDNP profile need: the old name, number, units and exact page size
    assert "<fileName>/sn99999999/00000000001/1866062101/0001.jp2</fileName>" in xml
    assert re.search(r'<Page [^>]*HEIGHT="3600" WIDTH="2400" PHYSICAL_IMG_NR="7"', xml)
    assert "<MeasurementUnit>inch1200</MeasurementUnit>" in xml and 'language="eng"' in xml
    assert 'HPOS="240" VPOS="400"' in xml                                     # 60, 100 px at 300 dpi
    assert xml.count("<Page ") == 1 and "<alto:" not in xml
    etree = pytest.importorskip("lxml.etree")
    schema = etree.XMLSchema(etree.parse(str(XSD)))
    assert schema.validate(etree.fromstring(xml.encode())), schema.error_log
    recs = [json.loads(x) for x in log.read_text().splitlines()]
    assert [r["status"] for r in recs] == ["ok", "no_alto"] and recs[0]["dpi"] == [300.0, 300.0]
    assert not (out / ISSUE / "0001.pdf").exists() and not (out / "manifest-md5.txt").exists()   # ALTO only
    assert any("--copy-rest" in n for n in s.notes) and any("PDF" in n for n in s.notes)
    # a rerun with skip_existing reads nothing again
    s2 = ndnp.reocr_batch(pipe, src, out, merge=False, skip_existing=True)
    assert s2.counts == {"skipped": 1, "no_alto": 1} and pipe.seen == ["0001.jp2"]
    with pytest.raises(ValueError):
        ndnp.reocr_batch(pipe, src, src)


def test_copy_rest_makes_a_valid_bag(tmp_path):
    src, out = tmp_path / "batch", tmp_path / "new"
    issue = _bag(src)
    old_awardee = (issue / "1866062101.xml").read_bytes()
    ndnp.reocr_batch(_Pipe(), src, out, merge=False, copy_rest=True)
    new_alto, lc_mets = out / ISSUE / "0001.xml", out / ISSUE / "1866062101_1.xml"
    # every file is there; the old PDF and the awardee METS untouched
    assert (out / ISSUE / "0001.pdf").read_bytes() == b"%PDF-1.4 old text layer"
    assert (out / ISSUE / "1866062101.xml").read_bytes() == old_awardee
    assert (out / ISSUE / "0002.jp2").exists() and (out / "data" / "batch_1.xml").exists()
    # PREMIS in the LC METS describes the new ALTO; the service file's entry and the rest are as they were
    mets = lc_mets.read_text()
    assert f"<premis:messageDigest>{hashlib.sha1(new_alto.read_bytes()).hexdigest()}</premis:messageDigest>" in mets
    assert f"<premis:size>{new_alto.stat().st_size}</premis:size>" in mets
    assert "<premis:creatingApplicationName>newspaper-ocr</premis:creatingApplicationName>\n" in mets
    assert mets.count("newspaper-ocr") == 1 and mets.count("<premis:size>") == 1
    assert "<premis:messageDigest>abc123</premis:messageDigest>" in mets
    # the bag validates: every payload file's md5, Payload-Oxum and the tag manifest
    for ln in (out / "manifest-md5.txt").read_text().splitlines():
        digest, path = ln.split("  ", 1)
        assert digest == _md5(out / path), path
    payload = [p for p in (out / "data").rglob("*") if p.is_file()]
    assert f"Payload-Oxum: {sum(p.stat().st_size for p in payload)}.{len(payload)}" in (out / "bag-info.txt").read_text()
    for ln in (out / "tagmanifest-md5.txt").read_text().splitlines():
        digest, path = ln.split("  ", 1)
        assert digest == _md5(out / path), path
    assert (src / ISSUE / "0001.xml").read_text() == _old_alto(2400, 3600)     # the old batch untouched


def test_pages_that_cant_be_replaced_are_logged(tmp_path):
    src, out = tmp_path / "batch", tmp_path / "new"
    issue = _bag(src)
    (issue / "0001.xml").write_text(_old_alto(2400, 4800))                     # the image is 600 x 900
    s = ndnp.reocr_batch(_Pipe(), src, out, merge=False)
    assert s.counts == {"size_mismatch": 1, "no_alto": 1} and not (out / ISSUE / "0001.xml").exists()
    (issue / "0001.xml").write_text(_old_alto(2400, 3600).replace('PHYSICAL_IMG_NR="7"', 'PHYSICAL_IMG_NR="x"'))
    assert ndnp.reocr_batch(_Pipe(), src, out, merge=False).counts["bad_alto"] == 1

    class Broken(_Pipe):
        def analyze(self, path):
            raise RuntimeError("GPU fell over")
    (issue / "0001.xml").write_text(_old_alto(2400, 3600))
    s = ndnp.reocr_batch(Broken(), src, out, merge=False)
    assert s.errors == 1                                                       # logged, the run goes on


@pytest.mark.skipif(not __import__("newspaper_ocr.word_geometry", fromlist=["x"]).has_wordfreq(),
                    reason="needs wordfreq")
def test_merge_keeps_old_words(tmp_path):
    src, out = tmp_path / "batch", tmp_path / "new"
    _bag(src)
    s = ndnp.reocr_batch(_Pipe(), src, out)                                   # merge on: the old "Tobacco"
    assert s.merged == 1 and 'CONTENT="Tobacco"' in (out / ISSUE / "0001.xml").read_text()


def test_cli_ndnp(tmp_path, monkeypatch):
    from click.testing import CliRunner
    from newspaper_ocr import cli
    src, out = tmp_path / "batch", tmp_path / "new"
    _bag(src)
    monkeypatch.setattr(cli, "_build_pipeline", lambda **kw: _Pipe())
    res = CliRunner().invoke(cli.ndnp, [str(src), "--outdir", str(out), "--no-merge", "--copy-rest"])
    assert res.exit_code == 0, res.output
    assert (out / ISSUE / "0001.xml").exists() and (out / ISSUE / "0001.pdf").exists()
    assert "1 ok" in res.output and "1 no_alto" in res.output
    monkeypatch.setattr("sys.argv", ["newspaper-ocr", "ndnp", str(src), "--outdir", str(tmp_path / "n2"), "--no-merge"])
    with pytest.raises(SystemExit) as e:
        cli.entry()
    assert e.value.code == 0 and (tmp_path / "n2" / ISSUE / "0001.xml").exists()


def test_failed_page_is_retried_and_not_claimed(tmp_path):
    """A page that failed has the old ALTO copied in by copy_rest; a rerun reads it again, and PREMIS and the
    manifest keep describing the old file until it is ours."""
    src, out = tmp_path / "batch", tmp_path / "new"
    _bag(src)

    class Broken(_Pipe):
        def analyze(self, path):
            raise RuntimeError("GPU fell over")
    s = ndnp.reocr_batch(Broken(), src, out, merge=False, copy_rest=True)
    assert s.errors == 1 and s.replaced == []
    assert (out / ISSUE / "0001.xml").read_text() == _old_alto(2400, 3600)      # the old file, copied in
    assert "ABBYY" in (out / ISSUE / "1866062101_1.xml").read_text()
    pipe = _Pipe()
    s = ndnp.reocr_batch(pipe, src, out, merge=False, copy_rest=True, skip_existing=True)
    assert s.counts["ok"] == 1 and pipe.seen == ["0001.jp2"]                     # not taken for done
    assert "newspaper-ocr" in (out / ISSUE / "1866062101_1.xml").read_text()
    # a later run where the page fails keeps the new file, its PREMIS and its manifest line
    s = ndnp.reocr_batch(Broken(), src, out, merge=False, copy_rest=True)
    assert s.errors == 1 and ndnp.is_ours(out / ISSUE / "0001.xml")
    new = out / ISSUE / "0001.xml"
    assert hashlib.sha1(new.read_bytes()).hexdigest() in (out / ISSUE / "1866062101_1.xml").read_text()
    assert f"{_md5(new)}  {(ISSUE / '0001.xml').as_posix()}" in (out / "manifest-md5.txt").read_text()


def test_output_inside_the_batch_is_refused(tmp_path):
    src = tmp_path / "batch"
    _bag(src)
    for bad in (src / "out", src, tmp_path):
        with pytest.raises(ValueError):
            ndnp.reocr_batch(_Pipe(), src, bad)


def test_premis_by_parsed_links(tmp_path):
    """Which techMD belongs to the replaced file comes from the parsed METS: a self-closing file entry, a
    file in another folder with the same name, Windows hrefs, single quotes and two fixities all behave."""
    d = tmp_path / ISSUE
    d.mkdir(parents=True)
    (d / "0001.xml").write_text("new alto")
    mets = d / "1866062101_1.xml"
    mets.write_text("""<mets:mets xmlns:mets="http://www.loc.gov/METS/" xmlns:xlink="http://www.w3.org/1999/xlink" xmlns:premis="p">
<mets:techMD ID='tA'><premis:fixity><premis:messageDigestAlgorithm>SHA-1</premis:messageDigestAlgorithm><premis:messageDigest>aaaa</premis:messageDigest></premis:fixity>
<premis:fixity><premis:messageDigestAlgorithm>MD5</premis:messageDigestAlgorithm><premis:messageDigest>bbbb</premis:messageDigest></premis:fixity><premis:size>1</premis:size></mets:techMD>
<mets:techMD ID="tB"><premis:messageDigest>cccc</premis:messageDigest><premis:size>2</premis:size></mets:techMD>
<mets:techMD ID="tC"><premis:messageDigest>dddd</premis:messageDigest><premis:size>3</premis:size></mets:techMD>
<mets:file ADMID="tB" ID="empty"/>
<mets:file ADMID="tC" ID="other"><mets:FLocat xlink:href="../other/0001.xml"/></mets:file>
<mets:file ADMID='tA' ID='ocr'><mets:FLocat xlink:href='.\\0001.xml'/></mets:file>
</mets:mets>""")
    assert ndnp.update_premis(tmp_path, [ISSUE / "0001.xml"]) == [ISSUE / "1866062101_1.xml"]
    t = mets.read_text()
    data = b"new alto"
    assert hashlib.sha1(data).hexdigest() in t and hashlib.md5(data).hexdigest() in t
    assert "<premis:size>8</premis:size>" in t
    for kept in ("cccc", "dddd", "<premis:size>2</premis:size>", "<premis:size>3</premis:size>"):
        assert kept in t


def test_bag_manifest_variants(tmp_path):
    (tmp_path / "data").mkdir()
    f = tmp_path / "data" / "a.xml"
    f.write_text("new")
    (tmp_path / "bagit.txt").write_text("BagIt-Version: 0.97\n")
    (tmp_path / "manifest-md5.txt").write_text("old\t./data/a.xml\r\nold *data\\b.xml\r\n")
    (tmp_path / "manifest-sha3.txt").write_text("old  data/a.xml\n")
    probs = ndnp.update_bag(tmp_path, [Path("data/a.xml")])
    lines = (tmp_path / "manifest-md5.txt").read_bytes().decode().split("\r\n")
    assert lines[0] == f"{_md5(f)}\t./data/a.xml" and lines[1] == "old *data\\b.xml"
    assert probs and "sha3" in probs[0]
    assert ndnp.update_bag(tmp_path / "data", []) is None


def test_old_alto_without_size_and_pixel_pages(tmp_path):
    p = tmp_path / "x.xml"
    p.write_text(_old_alto(2400, 3600).replace(' WIDTH="2400" HEIGHT="3600"', ""))
    old = ndnp.read_old_alto(p)
    assert old.width is None
    with pytest.raises(ndnp.BadAlto):
        ndnp.page_dpi((600, 900), old)
    assert ndnp.page_dpi((600, 900), old, fallback=400) == (400.0, 400.0)
    with pytest.raises(ndnp.SizeMismatch):                       # a pixel page must be the same size exactly
        ndnp.page_dpi((603, 900), ndnp.OldAlto("a", 1, "pixel", 600, 900))


def test_review_round_two(tmp_path):
    # upper-case ALTO name: found as it is on disk, and copy_rest doesn't copy the old one over the new
    src, out = tmp_path / "batch", tmp_path / "new"
    issue = _bag(src)
    (issue / "0001.xml").rename(issue / "0001.XML")
    s = ndnp.reocr_batch(_Pipe(), src, out, merge=False, copy_rest=True)
    assert s.counts["ok"] == 1 and s.replaced == [ISSUE / "0001.XML"]
    assert ndnp.is_ours(out / ISSUE / "0001.XML")
    # a long fileName doesn't hide the marker; a copy of an old file we wrote isn't taken as new
    p = tmp_path / "long.xml"
    p.write_text((out / ISSUE / "0001.XML").read_text().replace("<fileName>", "<fileName>" + "x" * 20000))
    assert ndnp.is_ours(p) and not ndnp.is_ours(p, p)
    # PREMIS with no fixity wrapper, two digests, and spaces around ID =
    d = tmp_path / "m"
    d.mkdir()
    (d / "0001.xml").write_text("new")
    (d / "i_1.xml").write_text("""<mets xmlns:xlink="http://www.w3.org/1999/xlink"><techMD ID = "t1">
<messageDigestAlgorithm>MD5</messageDigestAlgorithm><messageDigest>aa</messageDigest>
<messageDigestAlgorithm>SHA-1</messageDigestAlgorithm><messageDigest>bb</messageDigest></techMD>
<file ADMID="t1"><FLocat xlink:href="0001.xml"/></file></mets>""")
    ndnp.update_premis(tmp_path, [Path("m/0001.xml")])
    t = (d / "i_1.xml").read_text()
    assert hashlib.md5(b"new").hexdigest() in t and hashlib.sha1(b"new").hexdigest() in t
    # a METS above the pages' folder
    (d / "pages").mkdir()
    (d / "pages" / "0002.xml").write_text("newer")
    (d / "i_1.xml").write_text("""<mets xmlns:xlink="http://www.w3.org/1999/xlink"><techMD ID="t2">
<messageDigestAlgorithm>MD5</messageDigestAlgorithm><messageDigest>cc</messageDigest></techMD>
<file ADMID="t2"><FLocat xlink:href="./pages/0002.xml"/></file></mets>""")
    assert ndnp.update_premis(tmp_path, [Path("m/pages/0002.xml")]) == [Path("m/i_1.xml")]
    assert hashlib.md5(b"newer").hexdigest() in (d / "i_1.xml").read_text()


def test_merge_only_for_english(tmp_path):
    src, out = tmp_path / "batch", tmp_path / "new"
    issue = _bag(src)
    (issue / "0001.xml").write_text(_old_alto(2400, 3600).replace('language="eng"', 'language="ger"'))
    log = tmp_path / "log.jsonl"
    ndnp.reocr_batch(_Pipe(), src, out, log_path=log)
    rec = json.loads(log.read_text().splitlines()[0])
    assert rec["merged"] == 0 and "ger" in rec["merge"] and 'language="ger"' in (out / ISSUE / "0001.xml").read_text()


def test_review_round_three(tmp_path):
    # the manifest spells the name in lower case; the file on disk is 0001.XML
    src, out = tmp_path / "batch", tmp_path / "new"
    issue = _bag(src)
    (issue / "0001.xml").rename(issue / "0001.XML")
    ndnp.reocr_batch(_Pipe(), src, out, merge=False, copy_rest=True)
    assert f"{_md5(out / ISSUE / '0001.XML')}  {(ISSUE / '0001.xml').as_posix()}" in (out / "manifest-md5.txt").read_text()
    # an upper-case METS name; a self-closing techMD before the right one
    d = tmp_path / "m"
    d.mkdir()
    (d / "0001.xml").write_text("new")
    (d / "I_1.XML").write_text("""<mets xmlns:xlink="http://www.w3.org/1999/xlink"><techMD ID="t1"/>
<techMD ID="t2"><messageDigestAlgorithm>MD5</messageDigestAlgorithm><messageDigest>keep</messageDigest></techMD>
<techMD ID="t3"><messageDigestAlgorithm>MD5</messageDigestAlgorithm><messageDigest>aa</messageDigest></techMD>
<file ADMID="t1 t3"><FLocat xlink:href="0001.xml"/></file></mets>""")
    assert ndnp.update_premis(tmp_path, [Path("m/0001.xml")]) == [Path("m/I_1.XML")]
    t = (d / "I_1.XML").read_text()
    assert "<messageDigest>keep</messageDigest>" in t and hashlib.md5(b"new").hexdigest() in t
    # an encoding Python doesn't know: that file is passed over, the run goes on
    (d / "odd.xml").write_bytes(b'<?xml version="1.0" encoding="x-unknown"?><mets/>')
    ndnp.update_premis(tmp_path, [Path("m/0001.xml")])
    (issue / "0001.XML").write_bytes(b'<?xml version="1.0" encoding="x-unknown"?><alto/>')
    assert ndnp.reocr_batch(_Pipe(), src, tmp_path / "n2", merge=False).counts["no_alto"] == 2


def test_review_round_four(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    (d / "0001.XML").write_text("new")
    (d / "i_1.xml").write_text("""<mets xmlns:xlink="http://www.w3.org/1999/xlink"><techMD ID="t1">
<messageDigestAlgorithm>MD5</messageDigestAlgorithm><messageDigest>aa</messageDigest></techMD>
<file ADMID="t1"><FLocat xlink:href="./0001.xml"/></file></mets>""")
    (d / "sjis.xml").write_bytes(b'<?xml version="1.0" encoding="Shift_JIS"?><mets/>')
    assert ndnp.update_premis(tmp_path, [Path("m/0001.XML")]) == [Path("m/i_1.xml")]
    assert hashlib.md5(b"new").hexdigest() in (d / "i_1.xml").read_text()
    assert not ndnp.is_alto(d / "sjis.xml")


def test_with_the_ndnp_profile(tmp_path, monkeypatch):
    """The masthead and page number are read too, and the boxes are the full-size image's though it is read at half size."""
    from click.testing import CliRunner
    from newspaper_ocr import cli, crops, profiles
    from newspaper_ocr.profile_pipeline import ProfilePipeline
    from newspaper_ocr.recognizers.server import Read
    from newspaper_ocr.word_geometry import DetWord
    src, out = tmp_path / "batch", tmp_path / "new"
    _bag(src)
    boxes = {"masthead": (20, 10, 280, 40), "article": (20, 100, 280, 130), "page_number": (5, 60, 30, 80)}   # of 300x450
    texts = {"masthead": "THE EVENING NEWS", "article": "North Carolina", "page_number": "4"}

    class Reader:
        concurrency, max_error_share = 1, 0.05

        def read_all(self, jpegs, ex, scales, max_error_share):
            return [Read(texts[k]) for k in self.order]

    def layout(image, detector=None, **kw):
        assert image.size == (300, 450)
        return [Region(bbox=BBox(*b), image=None, label=k) for k, b in boxes.items()]

    def words(image, regions=None, outside=False):
        got = []
        for k, (x0, y0, x1, y1) in boxes.items():
            for i, t in enumerate(texts[k].split()):
                got.append(DetWord(x0 + 5 + 60 * i, y0 + 5, x0 + 15 + 60 * i, y0 + 15, 0.9, t))
        return got

    def build(name, server=None, output="text", **over):
        pipe = ProfilePipeline(name, server=server, output=output, **over)
        pipe.detector, pipe.words, pipe.reader = object(), words, Reader()
        pipe.reader.order = [k for k in boxes if pipe.profile.furniture or k == "article"]
        return pipe
    monkeypatch.setattr(crops, "layout", layout)
    monkeypatch.setattr("newspaper_ocr.Pipeline.from_profile", build)
    base = [str(src), "--server", "http://h:1/v1", "--no-merge", "--profile"]
    res = CliRunner().invoke(cli.ndnp, [*base, "ndnp-2026", "--outdir", str(out), "--copy-rest"])
    assert res.exit_code == 0, res.output
    xml = (out / ISSUE / "0001.xml").read_text()
    assert re.findall(r'CONTENT="([^"]*)"', xml) == ["THE", "EVENING", "NEWS", "North", "Carolina", "4"]
    assert re.search(r'<Page [^>]*HEIGHT="3600" WIDTH="2400"', xml) and "Profile ndnp-2026" in xml
    x, y = (int(re.search(rf'<String [^>]*{k}="(\d+)"[^>]*CONTENT="North"|<String [^>]*CONTENT="North"[^>]*{k}="(\d+)"',
                          xml).group(1) or 0) for k in ("HPOS", "VPOS"))
    assert abs(x - 25 * 8) <= 8 and abs(y - 105 * 8) <= 8                    # half-size px, at 300 dpi in 1/1200 inch
    etree = pytest.importorskip("lxml.etree")
    schema = etree.XMLSchema(etree.parse(str(XSD)))
    assert schema.validate(etree.fromstring(xml.encode())), schema.error_log
    res = CliRunner().invoke(cli.ndnp, [*base, "newsprint-2026", "--outdir", str(tmp_path / "n2")])
    assert res.exit_code == 0 and "EVENING" not in (tmp_path / "n2" / ISSUE / "0001.xml").read_text()
    for args, says in ((["--backend", "glm-ocr"], "--backend can't be used"), (["--word-geometry", "doctr"], "--word-geom")):
        res = CliRunner().invoke(cli.ndnp, [*base, "ndnp-2026", "--outdir", str(out), *args])
        assert res.exit_code == 2 and says in res.output
    # recorded where it is on, and nowhere else: other outputs stay as they were
    assert profiles.get("ndnp-2026").settings()["furniture"] is True
    assert "furniture" not in profiles.get("newsprint-2026").settings()
    assert profiles.get("newsprint-2026", furniture=True).settings()["changed"] == {"furniture": True}
    assert profiles.get("ndnp-2026", furniture=False).settings()["changed"] == {"furniture": False}


def test_an_old_page_without_a_size_has_no_census():
    from newspaper_ocr.duplicates import alto_census
    old = _old_alto(2400, 3600)
    assert [w.text for w in alto_census(old.encode(), 600, 900)] == ["Tobacco"]
    assert alto_census(old.replace(' WIDTH="2400" HEIGHT="3600"', "").encode(), 600, 900) == []


def test_a_dead_server_stops_the_batch(tmp_path):
    from newspaper_ocr.recognizers.server import ServerFailing
    src, log = tmp_path / "batch", tmp_path / "log.jsonl"
    issue = _bag(src)
    (issue / "0002.xml").write_text(_old_alto(2400, 3600))

    class Down:
        def analyze(self, path):
            raise ServerFailing("20 of the last 20 regions could not be read")
    with pytest.raises(ServerFailing):
        ndnp.reocr_batch(Down(), src, tmp_path / "new", log_path=log, copy_rest=True)
    assert [json.loads(x)["status"] for x in log.read_text().splitlines()] == ["error"]      # logged, and no other tried
    assert not (tmp_path / "new").exists()


def test_unread_regions_are_logged(tmp_path):
    class Pipe(_Pipe):
        def analyze(self, path):
            page = super().analyze(path)
            page.regions.append(Region(bbox=BBox(0, 200, 50, 250), image=None, label="article", status="error"))
            return page
    src, log = tmp_path / "batch", tmp_path / "log.jsonl"
    _bag(src)
    ndnp.reocr_batch(Pipe(), src, tmp_path / "new", merge=False, log_path=log)
    assert json.loads(log.read_text().splitlines()[0])["unread"] == 1


def test_the_batch_under_another_name_is_refused(tmp_path, monkeypatch):
    from click.testing import CliRunner
    from newspaper_ocr import cli
    src = tmp_path / "batch"
    _bag(src)
    (tmp_path / "alias").symlink_to(src)
    assert ndnp._inside(tmp_path / "alias" / "new", src) and not ndnp._inside(tmp_path / "other", src)
    monkeypatch.setattr(ndnp.os.path, "samefile", lambda a, b: str(a).lower() == str(b).lower())
    (tmp_path / "Batch").mkdir(exist_ok=True)               # the same folder on a Mac, as samefile says here
    assert ndnp._inside(tmp_path / "Batch", src)
    monkeypatch.setattr(cli, "_build_pipeline", lambda **kw: _Pipe())
    got = CliRunner().invoke(cli.ndnp, [str(src), "--outdir", str(src / "new")])
    assert got.exit_code == 2 and "outside the old one" in got.output
