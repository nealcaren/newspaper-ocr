"""Checking written trees (newspaper_ocr.verify, ``newspaper-ocr verify``)."""
import io
import json

import pytest
from click.testing import CliRunner
from PIL import Image

from newspaper_ocr.cli import verify_tree
from newspaper_ocr.models import BBox, Region
from newspaper_ocr.outputs import page_outputs
from newspaper_ocr.recognizers.server import Read
from newspaper_ocr.verify import check_page, compare, verify, verify_jobs
from newspaper_ocr.word_geometry import DetWord

PAGE = "afro/1914/1914-03-21/page_01"
TEXT = "Springfield March 21, 1914 the council met and voted"


def _write(site, page=PAGE, text=TEXT):
    words = [DetWord(20 + 45 * i, 20, 60 + 45 * i, 38, 0.9, t) for i, t in enumerate(text.split())]
    arts = [[Region(bbox=BBox(10, 10, 590, 60), image=None, label="article")],
            [Region(bbox=BBox(10, 100, 590, 160), image=None, label="article")]]
    out = page_outputs(Image.new("RGB", (600, 400), "white"), arts, {(0, 0): Read(text), (1, 0): Read("")},
                       lambda im, regions=None, outside=False: words, page_path=page + ".jpg")
    stem = site / page
    stem.parent.mkdir(parents=True, exist_ok=True)
    for ext, data in ((".json", json.dumps(out["json"])), (".words.json", json.dumps(out["words"])),
                      (".xml", out["alto"])):
        stem.with_name(stem.name + ext).write_text(data, encoding="utf-8")
    return stem


def _edit(stem, ext, old, new):
    p = stem.with_name(stem.name + ext)
    s = p.read_text(encoding="utf-8")
    assert old in s
    p.write_text(s.replace(old, new, 1), encoding="utf-8")


def test_a_sound_page(tmp_path):
    _write(tmp_path)
    assert verify(tmp_path, [PAGE + ".jpg"]) == dict(of=1, pages=1, ok=1, unreadable=0, problems=0, regions=2, words=9,
                                                     empty=1, withheld=0, flags=0, late_dates=0)
    assert verify(tmp_path)["ok"] == 1                                  # or the pages found


@pytest.mark.parametrize("ext, old, new, problem", [
    (".json", PAGE, "afro/1914/1914-03-21/page_02", "page_path is"),
    (".json", '"width": 600', '"width": 601', "words.json is 600x400, the page 601x400"),
    (".json", "{", "", ".json doesn't parse"),
    (".words.json", "[20, 20, 60,", "[20, 20, 601,", "1 words outside the page in words.json"),
    (".words.json", '"i": 0', '"i": 1', "words for 1 regions without text"),
    (".xml", 'WIDTH="600"', 'WIDTH="300"', "the ALTO Page is 300x400"),
    (".xml", "</alto>", "", "ALTO doesn't parse"),
    (".xml", 'WIDTH="40"', 'WIDTH="-5"', "1 words outside the page in the ALTO"),
    (".json", "council met", "council sat", "words.json has other words than the page for 1 regions (region 0)"),
    (".json", "council met", "council sat", "the ALTO has other words than the page for 1 regions (region 0)"),
    (".json", '"text": ""', '"text": "Lodge notices"', "the ALTO has 1 blocks with words, the page 2"),
    (".words.json", '"council"', '"counsel"', "words.json has other words"),
    (".xml", 'CONTENT="council"', 'CONTENT="counsel"', "the ALTO has other words"),
    (".words.json", '"lines"', '"rows"', ".words.json doesn't parse: KeyError: 'lines'"),
    (".words.json", "[20, 20, 60,", "[20, null, 60,", ".words.json doesn't parse"),
    (".words.json", '"i": 0', '"i": null', ".words.json doesn't parse"),
    (".words.json", '"i": 0', '"i": "0"', ".words.json doesn't parse"),
    (".words.json", '"width": 600', '"width": "600"', ".words.json doesn't parse"),
    (".json", '"height": 400', '"height": "400"', ".json doesn't parse"),
    (".json", '"text": ""', '"text": "", "flags": null', ".json doesn't parse"),
    (".xml", ' CONTENT="council"', "", "the ALTO has a word that can't be read: KeyError"),
    (".xml", 'HPOS="65"', 'HPOS="65.5"', "the ALTO has a word that can't be read: ValueError"),
    (".xml", 'WC="1.00"', 'WC="high"', "the ALTO has a word that can't be read: ValueError"),
    (".xml", "newspaper-ocr</softwareName>", "ABBYY</softwareName>", "no newspaper-ocr ALTO"),
])
def test_problems(tmp_path, ext, old, new, problem):
    _edit(_write(tmp_path), ext, old, new)
    got = check_page(tmp_path, PAGE, PAGE + ".jpg")["problems"]
    assert any(problem in p for p in got), got
    assert verify(tmp_path, [PAGE + ".jpg"])["problems"] == 1


def test_a_word_hyphenated_across_lines_is_one_word(tmp_path):
    words = [DetWord(20, 20, 60, 38, 0.9, "The", 0), DetWord(65, 20, 160, 38, 0.9, "coun-", 0),
             DetWord(20, 42, 60, 58, 0.9, "cil", 1), DetWord(65, 42, 105, 58, 0.9, "met", 1)]
    arts = [[Region(bbox=BBox(10, 10, 170, 60), image=None, label="article")]]
    out = page_outputs(Image.new("RGB", (600, 400), "white"), arts, {(0, 0): Read("The council met")},
                       lambda im, regions=None, outside=False: words, page_path="p.jpg")
    assert "HypPart1" in out["alto"] and any(len(w) > 6 for ln in out["words"]["regions"][0]["lines"] for w in ln)
    for ext, data in ((".json", json.dumps(out["json"])), (".words.json", json.dumps(out["words"])),
                      (".xml", out["alto"])):
        (tmp_path / f"p{ext}").write_text(data, encoding="utf-8")
    assert check_page(tmp_path, "p")["problems"] == []
    for ext, old, new, problem in ((".words.json", '"cil"', '"sel"', "words.json has other words"),
                                   (".xml", 'CONTENT="cil"', 'CONTENT="sel"', "the ALTO has other words")):
        _edit(tmp_path / "p", ext, old, new)                            # a half that isn't the word's
        got = check_page(tmp_path, "p")["problems"]
        assert len(got) == 1 and problem in got[0], got
        _edit(tmp_path / "p", ext, new, old)
    import re
    for ext, one_half in ((".words.json", r', \[\[[^\]]*"cil"[^\]]*\]'), (".xml", r'<String [^>]*"HypPart2"[^>]*/>')):
        f = tmp_path / f"p{ext}"
        kept = f.read_text(encoding="utf-8")
        cut = re.sub(one_half, ", [" if ext == ".words.json" else "", kept, count=1).replace("[, [", "[[")
        assert cut != kept
        f.write_text(cut.replace("[[, ", "[[").replace("[, ", "["), encoding="utf-8")
        got = check_page(tmp_path, "p")["problems"]                     # a half on its own
        assert len(got) == 1 and "other words" in got[0], got
        f.write_text(kept, encoding="utf-8")
    # the page may have it as printed, in halves
    _edit(tmp_path / "p", ".json", "The council met", "The coun- cil met")
    got = check_page(tmp_path, "p")["problems"]
    assert got == []
    _edit(tmp_path / "p", ".json", "coun- cil", "coun- sel")            # but not other halves
    assert any("words.json has other words" in x for x in check_page(tmp_path, "p")["problems"])


def test_missing_and_unreadable_pages(tmp_path):
    site, images = tmp_path / "site", tmp_path / "images"
    _write(site)
    d = images / "afro/1914/1914-03-21"
    d.mkdir(parents=True)
    (d / "page_02.jpg").write_bytes(b"not an image")
    Image.new("RGB", (60, 40)).save(d / "page_03.jpg")
    rels = [f"afro/1914/1914-03-21/page_0{n}.jpg" for n in (1, 2, 3)]
    t = verify(site, rels, images=images)
    assert (t["pages"], t["ok"], t["unreadable"], t["problems"]) == (3, 1, 1, 1)      # page 3 was never written
    assert verify(site, rels)["problems"] == 2 and verify(site, rels, unreadable=rels[1:])["problems"] == 0
    (site / (PAGE + ".words.json")).unlink()                            # part of a page is always a problem
    assert verify(site, rels[:1], unreadable=rels[:1])["problems"] == 1
    with pytest.raises(ValueError):
        verify(site, rels + rels[:1])


def test_late_dates_are_counted_and_compared(tmp_path):
    _write(tmp_path / "old")
    _write(tmp_path / "new", text=TEXT.replace("1914", "2014"))
    t = verify(tmp_path / "new")
    assert t["late_dates"] == 1 and t["problems"] == 0                  # a count, never a problem
    with open(tmp_path / "r.jsonl", "w") as f:
        c = compare(tmp_path / "new", tmp_path / "old", report=f)
    assert c["pages"] == 1 and c["late_dates"] == [1, 0] and c["words"] == [9, 9]
    assert json.loads((tmp_path / "r.jsonl").read_text())["late"] == [["March 21, 2014"], []]


def test_cli(tmp_path):
    site = tmp_path / "site"
    _write(site)
    want, rep = tmp_path / "pages.txt", tmp_path / "r.jsonl"
    want.write_text(PAGE + ".jpg\n")
    run = lambda *a: CliRunner().invoke(verify_tree, [str(site), *map(str, a)])
    r = run("--expected", want, "--report", rep)
    assert r.exit_code == 0 and json.loads(r.stdout)["ok"] == 1 and json.loads(rep.read_text())["page"] == PAGE
    want.write_text(f"{PAGE}.jpg\nafro/1914/1914-03-21/page_09.jpg\n")
    r = run("--expected", want)
    assert r.exit_code == 1 and json.loads(r.stdout)["problems"] == 1
    assert run("--expected", want, "--shard", "0/2").exit_code == 0
    assert json.loads(run("--against", site).stdout)["pages"] == 1
    assert run("--images", site).exit_code == 2
    want.write_text(PAGE + ".jpg\n")                                    # more shards than pages: nothing wrong
    assert run("--expected", want, "--shard", "1/2").exit_code == 0 and run("--shard", "1/2").exit_code == 0
    other = tmp_path / "other"                                          # comparing: the same, whatever else is there
    _write(other)
    _write(other, page=PAGE[:-1] + "2")
    assert run("--against", other, "--shard", "1/2").exit_code == 0
    want.write_text("afro/none.jpg\n")
    assert run("--against", other, "--shard", "0/2", "--expected", want).exit_code == 1
    want.write_text("")                                                 # but no pages at all is
    assert run("--expected", want, "--shard", "1/2").exit_code == 1
    assert run("--report", tmp_path / "new/dir/r.jsonl").exit_code == 0


def test_words_json_emptied_of_its_words(tmp_path):
    stem = _write(tmp_path)
    p = stem.with_name(stem.name + ".words.json")
    d = json.loads(p.read_text())
    for r in d["regions"]:
        r["lines"] = []
    p.write_text(json.dumps(d))
    assert "words.json has other words" in check_page(tmp_path, PAGE)["problems"][0]     # the ALTO shows docTR's


def test_jobs_give_the_same_totals(tmp_path):
    pages = [f"afro/1914/1914-03-21/page_{i:02d}" for i in range(52)]
    for p in pages[:-1]:
        _write(tmp_path, p)
    rels, a, b = [p + ".jpg" for p in pages], io.StringIO(), io.StringIO()
    one = verify(tmp_path, rels, report=a)
    assert one["problems"] == 1 and verify_jobs(tmp_path, rels, report=b, jobs=2) == one
    assert sorted(a.getvalue().splitlines()) == sorted(b.getvalue().splitlines())
