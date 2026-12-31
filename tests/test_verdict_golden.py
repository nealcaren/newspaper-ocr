"""Which text survives: a whole page read, ruled on and written, compared byte for byte with saved files.

The refactor of issue #140 moves the rules that trim or blank a read without meaning to change what they do.  These
tests hold the finished files of one made-up page still while it happens.  The page has a region for each rule, and
its layout, replies and detected words are fixed, so nothing is downloaded and no server is needed:

- ``default``: the newsprint profile as it is
- ``all_rules``: with the rule that is off by default (picture descriptions) on too
- ``fixed``: read with the rules off, then ``fix_tree`` with every rule on

The saved files are in ``fixtures/verdict_golden``.  After a deliberate change of output, rewrite them and read the
diff::

    UPDATE_GOLDEN=1 pytest tests/test_verdict_golden.py
"""
import base64
import io
import json
import os
import re
from pathlib import Path

import pytest
from PIL import Image

from newspaper_ocr.models import BBox, PageLayout, Region
from newspaper_ocr import fixes
from newspaper_ocr import runner
from newspaper_ocr import profiles as P
from newspaper_ocr.recognizers.server import ServerReader
from newspaper_ocr.verify import check_page
from newspaper_ocr.word_geometry import DetWord, has_wordfreq

GOLDEN = Path(__file__).parent / "fixtures" / "verdict_golden"
UPDATE = bool(os.environ.get("UPDATE_GOLDEN"))
SIZE = (1000, 1500)

HEAD = "BOXING INSTRUCTOR AT THE CLUB Joe Gans is going to be"          # runs on into the line below
BODY = "Joe Gans is going to be the instructor this winter and **all members** are invited to come"
COUNCIL = "The council met last night and voted bonds for the new bridge over the river"
DESCRIBED = "A farm scene with a barn, a house, and a fence."
FOREIGN = "什么是区块链 区块链是什么"
STRAY = "The steamer船 Dallas left the wharf at noon with forty passengers"
CHATTER = "This image contains no text."
INVENTED = "An invented paragraph of fluent text on a speck of dirt."
DOUBLED = "MARKET REPORT TODAY"
#: Three rules change this one, so the saved ``fixes`` hold their order: markup, foreign script, duplicates.
TABLE = DOUBLED + "\n**Wheat** closed higher船 and corn was steady at the close"

#: name: (label, box, reply; None: the request fails).  Every width differs: the server knows a crop by it.
REGIONS = {
    "head": ("headline", (20, 40, 460, 70), HEAD),
    "body": ("article", (20, 80, 462, 300), BODY),
    "council": ("article", (20, 340, 464, 480), COUNCIL),
    "picture": ("cartoon_or_advertisement", (20, 520, 466, 760), DESCRIBED),
    "foreign": ("article", (20, 800, 468, 900), FOREIGN),
    "stray": ("article", (20, 940, 470, 1040), STRAY),
    "market": ("headline", (520, 40, 972, 70), DOUBLED),
    "table": ("table", (520, 35, 974, 300), TABLE),
    "speck": ("article", (520, 700, 534, 712), INVENTED),
    "chatter": ("article", (520, 1000, 978, 1100), CHATTER),
    "failed": ("article", (520, 800, 976, 900), None),
}


def _line(text, x0, y0, wpx=36, gap=6, per_line=10):
    out = []
    for i, t in enumerate(text.split()):
        x, y = x0 + (i % per_line) * (wpx + gap), y0 + (i // per_line) * 24
        out.append(DetWord(x, y, x + wpx, y + 18, 0.9, t))
    return out


#: What docTR finds: the printed words, so nothing on the picture, the speck or the foreign read.
DETECTED = (_line("BOXING INSTRUCTOR AT THE CLUB", 25, 45) + _line(BODY.replace("*", ""), 25, 85)
            + _line(COUNCIL, 25, 345) + _line(STRAY.replace("船", ""), 25, 945)
            + _line(DOUBLED, 525, 45) + _line(TABLE.split("\n")[1].replace("*", "").replace("船", ""), 525, 90))


class Layout:
    def detect(self, image):
        regions = [Region(bbox=BBox(*box), image=image.crop(box), label=label, text="x", confidence=0.9)
                   for label, box, _ in REGIONS.values()]
        return PageLayout(image=image, regions=regions, width=image.width, height=image.height)


class Processor:
    """The layout as given: these tests are about what happens after reading."""

    def process(self, layout):
        return layout


class Words:
    def __call__(self, image, regions=None, outside=False):
        return [d for d in DETECTED if any(r[0] <= (d.x0 + d.x1) / 2 <= r[2] and r[1] <= (d.y0 + d.y1) / 2 <= r[3]
                                           for r in regions or [])]


class Server(ServerReader):
    """Answers with each region's saved reply, told by the width of its crop (12 px of page each side)."""
    REPLIES = {box[2] - box[0] + 24: text for _, box, text in REGIONS.values()}

    def _post(self, body):
        url = body["messages"][0]["content"][0]["image_url"]["url"]
        text = self.REPLIES[Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).width]
        if text is None:
            raise OSError("no answer")
        return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}


def write_source(src: Path) -> None:
    """The page image, with the LoC ALTO of its market headline beside it."""
    Image.new("RGB", SIZE, "white").save(src / "page_01.png")
    strings = "".join(f'<String CONTENT="{d.text}" HPOS="{d.x0}" VPOS="{d.y0}" WIDTH="{d.x1 - d.x0}" '
                      f'HEIGHT="{d.y1 - d.y0}"/>' for d in DETECTED if d.text in DOUBLED.split())
    (src / "page_01.xml").write_text(f'<alto><Layout><Page WIDTH="{SIZE[0]}" HEIGHT="{SIZE[1]}"><PrintSpace><TextBlock>'
                                     f"<TextLine>{strings}</TextLine></TextBlock></PrintSpace></Page></Layout></alto>")


def _read(tmp_path, monkeypatch, **settings) -> Path:
    """The page read by the runner with *settings* changed; the folder its files are in."""
    from newspaper_ocr import crops as articles
    src = tmp_path / "src"
    src.mkdir()
    write_source(src)
    layout = articles.layout
    monkeypatch.setattr(articles, "layout", lambda image, detector=None, processor=None, **kw:
                        layout(image, detector, Processor(), **kw))
    out = tmp_path / "out"
    s = runner.run([src / "page_01.png"], out, P.get("newsprint-2026", **settings), workers=0, detector=Layout(),
                   reader=Server(concurrency=2), words=Words())
    assert s.counts == {"ok": 1}
    return out


def _files(out: Path) -> dict:
    """The page's three files as they are compared: the time, the versions and the settings left out."""
    doc = json.loads((out / "page_01.json").read_text(encoding="utf-8"))
    doc.update(processed_at="-", pipeline="-")
    alto = (out / "page_01.alto.xml").read_text(encoding="utf-8")
    for tag in ("softwareVersion", "processingStepSettings", "processingDateTime"):
        alto = re.sub(rf"<{tag}>[^<]*</{tag}>", f"<{tag}>-</{tag}>", alto)
    return {"json": json.dumps(doc, ensure_ascii=False, indent=1) + "\n",
            "words.json": (out / "page_01.words.json").read_text(encoding="utf-8") + "\n",
            "alto.xml": alto}


def _compare(name: str, out: Path) -> dict:
    files = _files(out)
    for kind, text in files.items():
        saved = GOLDEN / f"{name}.{kind}"
        if UPDATE:
            GOLDEN.mkdir(exist_ok=True)
            saved.write_text(text, encoding="utf-8")
        assert text == saved.read_text(encoding="utf-8"), f"{saved.name} changed (see the top of this file)"
    assert not UPDATE, "saved files rewritten: read the diff, then run again without UPDATE_GOLDEN"
    return {r["label"] + str(i): r for i, r in enumerate(json.loads(files["json"])["regions"])}


def _tokens(out: Path):
    """Each region's words in the three files: they must be the same words."""
    doc = json.loads((out / "page_01.json").read_text(encoding="utf-8"))
    words = {r["i"]: [w[4] for ln in r["lines"] for w in ln]
             for r in json.loads((out / "page_01.words.json").read_text(encoding="utf-8"))["regions"]}
    blocks = fixes._alto_blocks((out / "page_01.alto.xml").read_text(encoding="utf-8"))
    texts = [r["text"].split() for r in doc["regions"]]
    return ([t for t in texts if t], [words[i] for i, t in enumerate(texts) if t],
            [[c for _, c, *_ in b] for b in blocks.values()], sorted(words) == [i for i, t in enumerate(texts) if t])


def _consistent(out: Path) -> None:
    texts, words, alto, same_regions = _tokens(out)
    assert same_regions and texts == words == alto
    assert check_page(out, "page_01", "page_01.png")["problems"] == []


def _by_raw(out: Path) -> dict:
    doc = json.loads((out / "page_01.json").read_text(encoding="utf-8"))
    return {r.get("raw_text") or r["text"]: r for r in doc["regions"]}


OFF = dict(markup="keep", foreign_scripts="none", duplicates="off", trim_spill=False, messages=False,
           repeats=False)
needs_wordfreq = pytest.mark.skipif(not has_wordfreq(), reason="needs wordfreq")


@needs_wordfreq
def test_default_profile(tmp_path, monkeypatch):
    out = _read(tmp_path, monkeypatch)
    _consistent(out)
    r = _by_raw(out)
    assert (r[FOREIGN]["status"], r[FOREIGN]["text"]) == ("foreign_script", "")
    assert (r[INVENTED]["status"], r[INVENTED]["text"]) == ("implausible", "")
    assert r[STRAY]["fixes"] == ["foreign_strip"] and "船" not in r[STRAY]["text"]
    assert r[TABLE]["fixes"] == ["plain", "foreign_strip", "repeat"] and r[BODY]["fixes"] == ["plain"]
    assert r[HEAD]["text"] == "BOXING INSTRUCTOR AT THE CLUB" and r[HEAD]["fixes"] == ["spill_trim:k=6"]
    assert (r[CHATTER]["status"], r[CHATTER]["text"]) == ("message", "")
    assert r[DESCRIBED]["text"] == DESCRIBED                                         # this rule is off
    assert [x["status"] for x in r.values()].count("error") == 1
    _compare("default", out)


@needs_wordfreq
def test_every_rule_on(tmp_path, monkeypatch):
    out = _read(tmp_path, monkeypatch, blank_descriptions=True)
    _consistent(out)
    r = _by_raw(out)
    assert (r[DESCRIBED]["status"], r[DESCRIBED]["text"]) == ("described", "")
    _compare("all_rules", out)


@needs_wordfreq
def test_only_one_rule_takes_a_double(tmp_path, monkeypatch):
    """LoC's words are used only where `repeats` is off: each rule could take the copy the other left."""
    for name, change, fix in (("a", dict(), "repeat"), ("b", dict(duplicates="off"), "repeat"),
                              ("c", dict(repeats=False), "duplicates:n=3")):
        (tmp_path / name).mkdir()
        with monkeypatch.context() as m:
            out = _read(tmp_path / name, m, **change)
        _consistent(out)
        r = _by_raw(out)
        assert r[DOUBLED]["text"] == DOUBLED and "fixes" not in r[DOUBLED]           # the heading keeps its words
        assert r[TABLE]["fixes"] == ["plain", "foreign_strip", fix] and DOUBLED not in r[TABLE]["text"]


@needs_wordfreq
def test_every_rule_in_the_fixer(tmp_path, monkeypatch):
    out = _read(tmp_path, monkeypatch, **OFF)
    counts = fixes.fix_tree(out, trim=True, describe=True, foreign=True, markup=True, messages=True)
    assert (counts["spill"], counts["described"], counts["foreign_script"], counts["plain"]) == (1, 1, 1, 2)
    assert counts["foreign_strip"] == 0 and counts["foreign_strip_skipped"] == 2     # reported, never rewritten
    _consistent(out)
    r = _by_raw(out)
    assert r[CHATTER]["text"] == ""
    assert r[FOREIGN]["blanked_after"] and r[DESCRIBED]["blanked_after"] and r[STRAY]["text"] == STRAY
    before = _files(out)
    fixes.fix_tree(out, trim=True, describe=True, foreign=True, markup=True, messages=True)
    assert _files(out) == before                                                     # a second run changes nothing
    _compare("fixed", out)


@needs_wordfreq
@pytest.mark.parametrize("rule, regions", [("trim", 1), ("describe", 1), ("foreign", 1), ("markup", 2), ("messages", 1)])
def test_each_fixer_rule_alone_keeps_the_files_consistent(tmp_path, monkeypatch, rule, regions):
    out = _read(tmp_path, monkeypatch, **OFF)
    counts = fixes.fix_tree(out, **{"trim": False, rule: True})
    assert counts["pages_changed"] == 1
    _consistent(out)
    changed = [r for r in _by_raw(out).values() if r.get("fixes") not in (None, ["implausible"])]
    assert len(changed) == regions and all(r["raw_text"] for r in changed)            # the first reads are kept
