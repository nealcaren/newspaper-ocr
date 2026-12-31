"""Fixes after reading (newspaper_ocr.fixes): heading spill and picture descriptions."""
import json
import re
from pathlib import Path

import pytest
from PIL import Image

from newspaper_ocr.models import BBox, Region
from newspaper_ocr import fixes as F
from newspaper_ocr.outputs import page_outputs
from newspaper_ocr.recognizers.server import Read
from newspaper_ocr.word_geometry import DetWord

HEAD = "Boxing Instructor at Jones' A. C. New Orleans Joe Gans is going to be"   # run on, as GLM writes it
BODY = "New Orleans Joe Gans is going to be the boxing instructor at the club this winter"


def test_spill_length_and_trim():
    assert F.spill_length(HEAD, BODY) == 8
    assert F.spill_length("A short head", "Different body text here") == 0
    assert F.spill_length("Joe Gans is", "Joe Gans is coming") == 0      # would leave nothing: not trimmed
    assert F.spill_length("Head line. two words", "two words follow") == 0   # under 3 tokens
    assert F.spill_length("THE NEWS\nNew Orleans, Joe", "new orleans joe gans") == 3
    assert F.spill_length("WHO IS GARVEY?\nGarvey is coming", "Garvey is coming to town") == 3
    assert F.spill_length("WHAT ABOUT\nMARCUS GARVEY?", "MARCUS GARVEY? is the man") == 2 * 0   # under 3 tokens
    assert F.spill_length("WHO IS\nMARCUS GARVEY? the man", "MARCUS GARVEY? the man is") == 4  # the whole last line
    assert F.spill_length("WHO IS\nMARCUS GARVEY?", "IS MARCUS GARVEY? the man") == 0   # reaching back across a break
    assert F.spill_length("WHO IS MARCUS\nGARVEY? He is here today", "He is here today again") == 4   # within last line
    assert F.spill_length("WHAT IS\nTHE NEWS the news today", "the news today is") == 3   # case and punctuation aside
    assert F.trim_tail(HEAD, 8) == "Boxing Instructor at Jones' A. C."


def test_find_spills_geometry():
    regs = [dict(label="headline", bbox=(100, 100, 500, 130), text=HEAD),
            dict(label="article", bbox=(100, 140, 500, 800), text=BODY)]
    assert F.find_spills(regs) == {0: 8}
    far = [regs[0], dict(regs[1], bbox=(100, 200, 500, 800))]          # 70 px below: not the line it spilled from
    side = [regs[0], dict(regs[1], bbox=(450, 140, 900, 800))]          # overlaps 12% across: not below it
    body_head = [dict(regs[0], label="article"), regs[1]]               # only headings and bylines are trimmed
    assert F.find_spills(far) == F.find_spills(side) == F.find_spills(body_head) == {}


def test_is_description():
    ad = "cartoon_or_advertisement"
    assert F.is_description("A farm scene with a barn, a house, and a fence.", ad)
    assert F.is_description("An image of a woman holding a bottle.", "photograph")
    assert F.is_description("The illustration shows a man on horseback. He wears a hat.", ad, 0.0)
    assert not F.is_description("A farm scene with a barn.", "article")               # not a picture region
    assert not F.is_description("A GREAT SALE of shoes at $1.50 a pair.", ad)          # prices: an ad's own text
    assert not F.is_description("A farm scene with a barn.", ad, detected_share=0.6)      # docTR read the same words
    assert not F.is_description("Buy now. Best prices. All sizes. Come early.", ad)     # not a description
    assert not F.is_description("A picture " + "of things " * 30 + ".", ad)            # too long


class Det:
    def __init__(self, words):
        self.words = words

    def __call__(self, image, regions=None, outside=False):
        return self.words


def _words(text, x0, y0, wpx=40, gap=6):
    out, x = [], x0
    for t in text.split():
        out.append(DetWord(x, y0, x + wpx, y0 + 18, 0.9, t))
        x += wpx + gap
    return out


def _written_page(tmp_path, head=HEAD):
    """A page written by page_outputs: a headline whose read took in the article's first line."""
    arts = [[Region(bbox=BBox(100, 100, 800, 130), image=None, label="headline")],
            [Region(bbox=BBox(100, 140, 800, 400), image=None, label="article")]]
    det = Det(_words(HEAD, 105, 105) + _words(BODY, 105, 150))
    out = page_outputs(Image.new("RGB", (900, 500), "white"), arts, {(0, 0): Read(head), (1, 0): Read(BODY)}, det,
                       page_path="p/page_01.jpg")
    d = tmp_path / "site" / "p"
    d.mkdir(parents=True, exist_ok=True)
    (d / "page_01.json").write_text(json.dumps(out["json"]))
    (d / "page_01.words.json").write_text(json.dumps(out["words"]))
    (d / "page_01.xml").write_text(out["alto"])
    return d


def test_fix_page_keeps_the_three_files_consistent(tmp_path):
    d = _written_page(tmp_path)
    alto_before = (d / "page_01.xml").read_text()
    counts = F.fix_tree(tmp_path / "site", report=tmp_path / "r.jsonl")
    assert counts["spill"] == 1 and counts["spill_words"] == 8 and counts["pages_changed"] == 1
    doc = json.loads((d / "page_01.json").read_text())
    assert doc["regions"][0]["text"] == "Boxing Instructor at Jones' A. C." and doc["regions"][1]["text"] == BODY
    assert doc["regions"][0]["raw_text"] == HEAD and doc["regions"][0]["fixes"] == ["spill_trim:k=8"]
    assert "raw_text" not in doc["regions"][1]                         # untouched regions carry nothing new
    words = json.loads((d / "page_01.words.json").read_text())
    head_words = [w[4] for ln in words["regions"][0]["lines"] for w in ln]
    assert head_words == "Boxing Instructor at Jones' A. C.".split()
    alto = (d / "page_01.xml").read_text()
    assert alto.count("<String ") == alto_before.count("<String ") - 8
    assert 'CONTENT="Gans"' in alto                                     # the article's own copy stays
    etree = pytest.importorskip("lxml.etree")
    xsd = Path(__file__).parent / "fixtures" / "alto-v2.0.xsd"
    schema = etree.XMLSchema(etree.parse(str(xsd)))
    assert schema.validate(etree.fromstring(alto.encode())), schema.error_log
    rec = json.loads((tmp_path / "r.jsonl").read_text().splitlines()[0])
    assert rec["removed"] == "New Orleans Joe Gans is going to be"
    assert F.fix_tree(tmp_path / "site")["spill"] == 0                  # run again: nothing left to trim


def test_fix_page_skips_when_words_disagree(tmp_path):
    d = _written_page(tmp_path)
    words = json.loads((d / "page_01.words.json").read_text())
    words["regions"][0]["lines"][-1][-1][4] = "something-else"         # words.json no longer ends with the tail
    (d / "page_01.words.json").write_text(json.dumps(words))
    before = (d / "page_01.json").read_text()
    counts = F.fix_tree(tmp_path / "site")
    assert counts["spill"] == 0 and counts["spill_skipped"] == 1 and (d / "page_01.json").read_text() == before


def test_dry_run_and_descriptions(tmp_path):
    d = _written_page(tmp_path)
    before = {p.name: p.read_text() for p in d.iterdir()}
    assert F.fix_tree(tmp_path / "site", dry_run=True)["spill"] == 1
    assert {p.name: p.read_text() for p in d.iterdir()} == before
    # a described picture, blanked in all three files: a page whose ad region GLM described (docTR saw other words)
    desc = "A farm scene with a barn, a house, and a fence."
    arts = [[Region(bbox=BBox(100, 100, 800, 130), image=None, label="headline")],
            [Region(bbox=BBox(100, 140, 800, 400), image=None, label="cartoon_or_advertisement")]]
    det = Det(_words("BIG SALE", 105, 105))                             # no word boxes over the picture
    out = page_outputs(Image.new("RGB", (900, 500), "white"), arts, {(0, 0): Read("BIG SALE"), (1, 0): Read(desc)}, det)
    (d / "page_01.json").write_text(json.dumps(out["json"]))
    (d / "page_01.words.json").write_text(json.dumps(out["words"]))
    (d / "page_01.xml").write_text(out["alto"])
    counts = F.fix_tree(tmp_path / "site", trim=False, describe=True)
    assert counts["described"] == 1
    doc = json.loads((d / "page_01.json").read_text())
    assert doc["regions"][1]["status"] == "described" and doc["regions"][1]["text"] == ""
    assert doc["regions"][1]["raw_text"] == desc and doc["regions"][1]["fixes"] == ["described"]
    assert [r["i"] for r in json.loads((d / "page_01.words.json").read_text())["regions"]] == [0]
    assert (d / "page_01.xml").read_text().count("<TextBlock ") == 1
    # its ALTO block gone already (a run interrupted before the JSON was written): finished
    (d / "page_01.json").write_text(json.dumps(out["json"]))
    (d / "page_01.words.json").write_text(json.dumps(out["words"]))
    (d / "page_01.xml").write_text(F._drop_block(out["alto"], "TB.2"))
    assert F.fix_tree(tmp_path / "site", trim=False, describe=True)["described"] == 1
    assert [r["i"] for r in json.loads((d / "page_01.words.json").read_text())["regions"]] == [0]
    # words that aren't the region's text: left alone
    words = json.loads(json.dumps(out["words"]))
    words["regions"][1]["lines"][0][0][4] = "zzz"
    (d / "page_01.json").write_text(json.dumps(out["json"]))
    (d / "page_01.words.json").write_text(json.dumps(words))
    (d / "page_01.xml").write_text(out["alto"])
    assert F.fix_tree(tmp_path / "site", trim=False, describe=True)["described"] == 0


def test_scheme_steps(tmp_path):
    from newspaper_ocr import profiles as P
    arts = [[Region(bbox=BBox(100, 100, 800, 130), image=None, label="headline")],
            [Region(bbox=BBox(100, 140, 800, 400), image=None, label="cartoon_or_advertisement")]]
    out = page_outputs(Image.new("RGB", (900, 500), "white"), arts,
                       {(0, 0): Read("BIG SALE"), (1, 0): Read("A farm scene with a barn and a fence.")}, None,
                       describe=True)
    assert out["json"]["regions"][1]["status"] == "described" and out["alto"].count("<TextBlock ") == 1
    assert out["json"]["regions"][1]["raw_text"] == "A farm scene with a barn and a fence."
    prof = P.get("newsprint-2026")
    assert prof.trim_spill is True and prof.messages is True and prof.blank_descriptions is False


def test_fixer_safeguards(tmp_path):
    # not newspaper-ocr's pixel ALTO (LoC's beside the page): nothing is touched
    d = _written_page(tmp_path)
    (d / "page_01.xml").write_text((d / "page_01.xml").read_text().replace("newspaper-ocr</softwareName>", "ABBYY</softwareName>"))
    before = (d / "page_01.json").read_text()
    assert F.fix_tree(tmp_path / "site")["spill"] == 0 and (d / "page_01.json").read_text() == before


def test_fixer_finishes_an_interrupted_run_and_is_idempotent(tmp_path):
    d = _written_page(tmp_path)
    doc, words, alto, _ = F.fix_page(json.loads((d / "page_01.json").read_text()),
                                     json.loads((d / "page_01.words.json").read_text()),
                                     (d / "page_01.xml").read_text())
    (d / "page_01.words.json").write_text(json.dumps(words))          # words and ALTO written, then interrupted
    (d / "page_01.xml").write_text(alto)
    assert F.fix_tree(tmp_path / "site")["spill"] == 1                 # the page JSON is brought into line
    doc = json.loads((d / "page_01.json").read_text())
    assert doc["regions"][0]["text"] == "Boxing Instructor at Jones' A. C." and doc["regions"][0]["raw_text"] == HEAD
    assert F.fix_tree(tmp_path / "site")["spill"] == 0                 # flagged: never trimmed twice


def test_repeated_tail_trimmed_once(tmp_path):
    rep = "Head one two three\none two three"
    regs = [dict(label="headline", bbox=(100, 100, 500, 130), text="Head one two three\none two three", fixes=["spill_trim:k=3"]),
            dict(label="article", bbox=(100, 140, 500, 800), text="one two three end")]
    doc, _, _, changes = F.fix_page(dict(regions=regs), dict(regions=[]), "<alto><softwareName>newspaper-ocr"
                                    "</softwareName><MeasurementUnit>pixel</MeasurementUnit></alto>")
    assert doc["regions"][0]["text"] == rep and not changes


def test_description_rule_spares_ad_headings():
    ad = "cartoon_or_advertisement"
    for heading in ("A View of New York", "The Great Sale of Picture Frames.", "A Picture Show Tonight.",
                    "The Finest Portrait Studio in Town."):
        assert not F.is_description(heading, ad, 0.0), heading


def test_round_two_cases(tmp_path):
    ad = "cartoon_or_advertisement"
    assert F.is_description("This image shows two birds on a branch.", ad)
    assert F.is_description("Image of a little girl with a doll.", ad)
    assert not F.is_description("A Grand Sale Today. Come with your friends.", ad)       # continuation not in sentence 1
    # single-quoted IDs are removed too
    alto = "<alto><Layout><TextBlock ID='TB.1'><TextLine><String ID='s1' CONTENT='x'/></TextLine></TextBlock></Layout></alto>"
    assert "String" not in F._drop_strings(alto, ["s1"]) and "TextBlock" not in F._drop_block(alto, "TB.1")
    # an ALTO that doesn't parse leaves the page alone
    d = _written_page(tmp_path)
    (d / "page_01.xml").write_text((d / "page_01.xml").read_text()[:-40])
    counts = F.fix_tree(tmp_path / "site")
    assert counts["spill"] == 0 and counts["pages_skipped"] == 1


def test_description_rule_spares_printed_copy():
    ad = "cartoon_or_advertisement"
    copy = ("THE ABOVE ILLUSTRATION REPRESENTS A NEW DESIGN OF THE\nSeamless-Lined Ice-Pitcher,\nMANUFACTURED BY\n"
            "REED & BARTON.")
    assert not F.is_description(copy, ad, 0.0)
    assert not F.is_description("THE PICTURE SHOWS A MAN WITH A HAT.", ad, 0.0)          # capitals: printed
    assert not F.is_description("A farm scene with a barn,\na house and a fence.", ad, 0.0)  # two lines
    assert F.is_description("A farm scene with a barn, a house, and a fence.", ad, 0.0)


def test_foreign_fixes_policy():
    body = "The council met last night and voted on the new bridge bonds for the city."
    texts = {"a": body, "b": "1. 什么是区块链? 2. 区块链是什么? 3. 什么是区块链?", "c": "Steam船 are on the way",
             "d": "El señor García llegó ayer à Paris für München."}
    fx = F.foreign_fixes(texts)
    assert fx["b"] == ("", "foreign_script") and fx["c"] == ("Steam are on the way", "foreign_strip")
    assert "a" not in fx and "d" not in fx                              # Latin-script languages are never foreign
    assert F.foreign_fixes(texts, "none") == {}
    assert F.foreign_fixes({"x": "中国人民共和国北京市朝阳区", "y": "abc"}) == {}   # a page mostly foreign: left


def test_fixer_blanks_foreign_regions(tmp_path):
    arts = [[Region(bbox=BBox(100, 100, 800, 130), image=None, label="headline")],
            [Region(bbox=BBox(100, 140, 800, 400), image=None, label="article")]]
    cjk = "什么是区块链 区块链是什么"
    det = Det(_words(BODY, 105, 105) + _words(cjk, 105, 150))
    out = page_outputs(Image.new("RGB", (900, 500), "white"), arts, {(0, 0): Read(BODY), (1, 0): Read(cjk)}, det)
    d = tmp_path / "site" / "p"
    d.mkdir(parents=True)
    (d / "page_01.json").write_text(json.dumps(out["json"]))
    (d / "page_01.words.json").write_text(json.dumps(out["words"]))
    (d / "page_01.xml").write_text(out["alto"])
    assert F.fix_tree(tmp_path / "site", trim=False)["spill"] == 0        # off unless asked
    counts = F.fix_tree(tmp_path / "site", trim=False, foreign=True)
    assert counts["foreign_script"] == 1
    doc = json.loads((d / "page_01.json").read_text())
    r = doc["regions"][1]
    assert r["status"] == "foreign_script" and r["text"] == "" and r["raw_text"] == cjk and r["fixes"] == ["foreign_script"]
    assert (d / "page_01.xml").read_text().count("<TextBlock ") == 1
    assert F.fix_tree(tmp_path / "site", trim=False, foreign=True)["foreign_script"] == 0
    assert r["blanked_after"] is True
    # a later spill trim still finds the headline's block (TB.1) and the blanked region's numbering holds
    alto = (d / "page_01.xml").read_text()
    assert 'ID="TB.1"' in alto


def test_printed_captions_are_not_descriptions():
    ad = "cartoon_or_advertisement"
    cap = "This photograph shows one of the boats of a transport loaded with American troops landing in a French port."
    assert F.is_description(cap, ad, 0.0)                                # over a picture: invented
    assert not F.is_description(cap, ad, 0.6)                            # on docTR's word boxes: printed
    assert not F.is_description(cap, "image_caption", 0.0)               # captions are never blanked


MARKED = "# BIG NEWS\n**Bold** heading and $\\frac{1}{2}$ cent\n| a | b |\n|---|---|\n| 1 | 2 |"


def test_align_plain():
    from newspaper_ocr.markup import to_plain
    toks, plain = MARKED.split(), to_plain(MARKED).split()
    m = F.align_plain(toks, plain)
    assert [x for _, p in m for x in p] == plain
    grouped = {k for g, _ in m for k in g}
    assert 0 not in grouped and 13 not in grouped                   # '#' and '|---|---|' go
    assert ([3], ["Bold"]) in m and ([6], ["½"]) in m
    assert F.align_plain(["a", "b"], ["a", "b", "c"]) is None       # plain text not written: no
    assert F.align_plain(["10\\frac{1}{16}"], ["10", "1/16"]) == [([0], ["10", "1/16"])]   # one token, two words
    # neighbours that make one word: "811 $ \frac{1}{2} $" -> "811½"
    assert F.align_plain(["Apply", "811", "$", "\\frac{1}{2}", "$", "West"], ["Apply", "811½", "West"]) == \
        [([0], ["Apply"]), ([1, 2, 3], ["811½"]), ([5], ["West"])]
    assert F.align_plain(["her.**Frank", "came"], ["her.", "Frank", "came"]) == [([0], ["her.", "Frank"]), ([1], ["came"])]
    assert F.align_plain(["ab"], ["a", "c"]) is None

def test_fixer_converts_markup(tmp_path):
    arts = [[Region(bbox=BBox(100, 100, 800, 400), image=None, label="article")]]
    det = Det(_words(MARKED.replace("\n", " "), 105, 105, wpx=20, gap=4))
    out = page_outputs(Image.new("RGB", (900, 500), "white"), arts, {(0, 0): Read(MARKED)}, det)
    d = tmp_path / "site" / "p"
    d.mkdir(parents=True)
    (d / "page_01.json").write_text(json.dumps(out["json"]))
    (d / "page_01.words.json").write_text(json.dumps(out["words"]))
    (d / "page_01.xml").write_text(out["alto"])
    assert F.fix_tree(tmp_path / "site", trim=False)["pages_changed"] == 0      # off unless asked
    counts = F.fix_tree(tmp_path / "site", trim=False, markup=True)
    assert counts["plain"] == 1 and counts["plain_skipped"] == 0
    assert counts["plain_bold"] == counts["plain_heading"] == counts["plain_latex"] == counts["plain_table"] == 1
    r = json.loads((d / "page_01.json").read_text())["regions"][0]
    assert r["text"] == "BIG NEWS\nBold heading and ½ cent\na\tb\n1\t2" and r["raw_text"] == MARKED
    assert r["fixes"] == ["plain"]
    words = [w[4] for ln in json.loads((d / "page_01.words.json").read_text())["regions"][0]["lines"] for w in ln]
    assert words == r["text"].split()
    alto = (d / "page_01.xml").read_text()
    assert re.findall(r'CONTENT="([^"]*)"', alto) == r["text"].split()
    etree = pytest.importorskip("lxml.etree")
    schema = etree.XMLSchema(etree.parse(str(Path(__file__).parent / "fixtures" / "alto-v2.0.xsd")))
    assert schema.validate(etree.fromstring(alto.encode())), schema.error_log
    assert F.fix_tree(tmp_path / "site", trim=False, markup=True)["plain"] == 0      # plain already


def test_align_plain_italics_and_bold_runs():
    from newspaper_ocr.markup import to_plain
    for text in ("an *italic phrase* here", "***Both*** and __under__ words", "# **HEAD** line"):
        plain = to_plain(text).split()
        m = F.align_plain(text.split(), plain)
        assert m is not None and [x for _, p in m for x in p] == plain, text

def test_plain_review_cases(tmp_path):
    # unlike tokens side by side aren't paired ("<br>" must not take the "10")
    assert F.align_plain(["Wheat", "<br>", "10\\frac{1}{16}", "bu"], ["Wheat", "10", "1/16", "bu"]) == \
        [([0], ["Wheat"]), ([2], ["10", "1/16"]), ([3], ["bu"])]          # "<br>" goes; the fraction's box is cut
    # a region that was only markup: blanked with its block number kept, so later rules still find their blocks
    arts = [[Region(bbox=BBox(100, 100, 800, 130), image=None, label="headline")],
            [Region(bbox=BBox(100, 140, 800, 300), image=None, label="article")],
            [Region(bbox=BBox(100, 310, 800, 400), image=None, label="article")]]
    cjk = "什么是区块链 区块链是什么"
    det = Det(_words("##", 105, 105) + _words(BODY, 105, 150) + _words(cjk, 105, 320))
    out = page_outputs(Image.new("RGB", (900, 500), "white"), arts,
                       {(0, 0): Read("##"), (1, 0): Read(BODY), (2, 0): Read(cjk)}, det)
    out["json"]["regions"][0]["text"] = "<br>"                        # GLM wrote bare markup
    out["words"]["regions"][0]["lines"][0][0][4] = "<br>"
    out["alto"] = out["alto"].replace('CONTENT="##"', 'CONTENT="&lt;br&gt;"')
    d = tmp_path / "site" / "p"
    d.mkdir(parents=True)
    (d / "page_01.json").write_text(json.dumps(out["json"]))
    (d / "page_01.words.json").write_text(json.dumps(out["words"]))
    (d / "page_01.xml").write_text(out["alto"])
    assert F.fix_tree(tmp_path / "site", trim=False, markup=True)["plain"] == 1
    r0 = json.loads((d / "page_01.json").read_text())["regions"][0]
    assert r0["text"] == "" and r0["blanked_after"] and r0["raw_text"] == "<br>"
    assert F.fix_tree(tmp_path / "site", trim=False, foreign=True)["foreign_script"] == 1     # TB.3 still found


MSG = "The image provided is too blurry to accurately recognize any text."


def _page_with(tmp_path, texts, det_words):
    arts = [[Region(bbox=BBox(100, 100 + 120 * k, 800, 200 + 120 * k), image=None, label="article")]
            for k in range(len(texts))]
    out = page_outputs(Image.new("RGB", (900, 120 * len(texts) + 200), "white"), arts,
                       {(k, 0): Read(t) for k, t in enumerate(texts)}, Det(det_words))
    d = tmp_path / "site" / "p"
    d.mkdir(parents=True, exist_ok=True)
    (d / "page_01.json").write_text(json.dumps(out["json"]))
    (d / "page_01.words.json").write_text(json.dumps(out["words"]))
    (d / "page_01.xml").write_text(out["alto"])
    return d, out


def test_fixer_removes_messages_as_check_alto_does(tmp_path):
    from newspaper_ocr.page_checks import remove_messages
    assert F.drop_tokens("HEAD LINE\nA b c d.\nkept", {2, 3, 4, 5}) == "HEAD LINE\nkept"
    assert F.drop_tokens("Name\t\tAge\nBob\t\t5\nThe image is blurry.", {4, 5, 6, 7}) == "Name\t\tAge\nBob\t\t5"
    assert F.drop_tokens("Para one.\n\nPara two here.\nThe image is blurry.", {5, 6, 7, 8}) == \
        "Para one.\n\nPara two here."
    assert F.drop_tokens("\tcell\tx\nThe image.", {2, 3}) == "\tcell\tx"
    assert F.drop_tokens("A b The image. c d", {2, 3}) == "A b c d"
    texts = [BODY, MSG, "THE WEEKLY NEWS " + MSG]
    # docTR saw the article's words, not the message's (other shapes where the message is)
    d, out = _page_with(tmp_path, texts, _words(BODY, 105, 105) + _words("x " * 11, 105, 225)
                        + _words("THE WEEKLY NEWS", 105, 345) + _words("y " * 11, 300, 345))
    _, log = remove_messages(out["alto"])
    assert len(log) == 2                                                 # check-alto's own finding, as the base
    counts = F.fix_tree(tmp_path / "site", trim=False, messages=True, report=tmp_path / "r.jsonl")
    assert counts["message"] == 2 and counts["message_skipped"] == 0
    regs = json.loads((d / "page_01.json").read_text())["regions"]
    assert regs[0]["text"] == BODY and "fixes" not in regs[0]
    assert regs[1]["status"] == "message" and regs[1]["text"] == "" and regs[1]["raw_text"] == MSG
    assert regs[2]["text"] == "THE WEEKLY NEWS" and regs[2]["fixes"] == ["message"] and regs[2]["status"] == "ok"
    alto = (d / "page_01.xml").read_text()
    assert remove_messages(alto)[1] == [] and "blurry" not in alto            # the two now agree
    blk = re.search(r'<TextBlock ID="TB.3".*?</TextBlock>', alto, re.S).group()
    strings = [F._box_of(t) for t in re.findall(r"<String\b[^>]*>", blk)]
    assert F._box_of(re.match(r"<TextBlock\b[^>]*>", blk).group())[2] == max(b[2] for b in strings)   # redrawn
    words = json.loads((d / "page_01.words.json").read_text())
    assert [r["i"] for r in words["regions"]] == [0, 2]
    assert [w[4] for ln in words["regions"][1]["lines"] for w in ln] == ["THE", "WEEKLY", "NEWS"]
    etree = pytest.importorskip("lxml.etree")
    schema = etree.XMLSchema(etree.parse(str(Path(__file__).parent / "fixtures" / "alto-v2.0.xsd")))
    assert schema.validate(etree.fromstring(alto.encode())), schema.error_log
    assert F.fix_tree(tmp_path / "site", trim=False, messages=True)["message"] == 0     # idempotent


def test_fixer_keeps_messages_docTR_read(tmp_path):
    # the same words, found on the page by the word detector: printed, not a message (check-alto's veto)
    d, _ = _page_with(tmp_path, [MSG], _words(MSG, 105, 105, wpx=50))
    assert F.fix_tree(tmp_path / "site", trim=False, messages=True)["message"] == 0


def test_messages_removed_while_reading():
    arts = [[Region(bbox=BBox(100, 100 + 120 * k, 800, 200 + 120 * k), image=None, label="article")] for k in range(3)]
    texts = [BODY, MSG, "THE WEEKLY NEWS " + MSG]
    det = Det(_words(BODY, 105, 105) + _words("x " * 11, 105, 225) + _words("THE WEEKLY NEWS", 105, 345)
              + _words("y " * 11, 300, 345))
    kw = dict(page_path="p/page_01.jpg")
    reads = {(k, 0): Read(t) for k, t in enumerate(texts)}
    plain = page_outputs(Image.new("RGB", (900, 560), "white"), arts, reads, det, **kw)
    out = page_outputs(Image.new("RGB", (900, 560), "white"), arts, reads, det, messages=True, **kw)
    regs = out["json"]["regions"]
    assert regs[1]["status"] == "message" and regs[1]["raw_text"] == MSG and regs[1]["fixes"] == ["message"]
    assert regs[2]["text"] == "THE WEEKLY NEWS" and "blurry" not in out["alto"]
    assert [r["i"] for r in out["words"]["regions"]] == [0, 2]
    layout = out["layout"].regions                                       # the same page as a PageLayout
    assert [(r.text, r.status) for r in layout] == [(r["text"], r["status"]) for r in regs] and layout[1].lines == []
    assert [w.text for ln in layout[2].lines for w in ln.words] == ["THE", "WEEKLY", "NEWS"]
    line = layout[2].lines[0]                                            # its line ends with the last word left
    assert line.bbox.x1 == line.words[-1].bbox.x1 and line.text == "THE WEEKLY NEWS"
    assert plain["json"]["regions"][1]["text"] == MSG                    # off: as before
    # no word positions, no veto: nothing is removed
    bare = page_outputs(Image.new("RGB", (900, 560), "white"), arts, reads, None, messages=True, **kw)
    assert bare["json"]["regions"][1]["text"] == MSG
    # alto=False still finds them, and writes no ALTO
    no_alto = page_outputs(Image.new("RGB", (900, 560), "white"), arts, reads, det, messages=True, alto=False, **kw)
    assert no_alto["json"]["regions"][1]["status"] == "message" and "alto" not in no_alto


def _hyphen_page():
    """A region as on a page of 1875 (sn83016368, 1875-01-09): print with words hyphenated across lines, then what the
    model wrote about the image, then print again.  docTR saw the print, and other shapes where the message is."""
    text = ("lace may be made by imitating the webs of\nancient and modern lace-makers of the town.\n"
            "The image provided is too blurry to accurately recognize any text. It appears to be a blank or heavily "
            "pixelated document. Therefore, no text can be extracted from this image.\n"
            "Mrs. Stanton would command attention anywhere.")
    det = (_words("lace may be made by im-", 105, 105) + _words("itating the webs of ancient and modern lace-", 105, 130)
           + _words("makers of the town.", 105, 155) + _words("x " * 14, 105, 180) + _words("x " * 14, 105, 205)
           + _words("Mrs. Stanton would command attention anywhere.", 105, 230))
    return text, det


def _hyphen_out(text, det, **kw):
    arts = [[Region(bbox=BBox(100, 100, 800, 255), image=None, label="article")]]
    return page_outputs(Image.new("RGB", (900, 400), "white"), arts, {(0, 0): Read(text)}, Det(det),
                        page_path="p/page_01.jpg", **kw)


def _printed(out):
    """A page's words as words.json and as the ALTO have them, with their boxes."""
    strings = re.findall(r"<String\b[^>]*>", out["alto"])
    return ([tuple(w[:5]) for r in out["words"]["regions"] for ln in r["lines"] for w in ln],
            [(*F._box_of(t), re.search(r'CONTENT="([^"]*)"', t[t.index(" CONTENT"):])[1]) for t in strings])


def test_message_removed_beside_hyphenated_words():
    from newspaper_ocr.page_checks import remove_messages
    text, det = _hyphen_page()
    before, out = _hyphen_out(text, det), _hyphen_out(text, det, messages=True)
    assert before["alto"].count("HypPart1") == 2                         # the page is what it is meant to be
    r = out["json"]["regions"][0]
    assert r["text"] == ("lace may be made by imitating the webs of\nancient and modern lace-makers of the town.\n"
                         "Mrs. Stanton would command attention anywhere.")
    assert r["raw_text"] == text and r["fixes"] == ["message"] and r["status"] == "ok"
    words, strings = _printed(out)
    was, _ = _printed(before)
    assert [w[4] for w in words] == [s[4] for s in strings] and \
        [w[:2] for w in words] == [s[:2] for s in strings]               # the two files agree, place for place
    # (a first half's box is a little narrower in the ALTO: its hyphen has its own)
    assert words == [w for w in was if w in words] and len(words) == len(was) - 30       # what is left hasn't moved
    halves = [w[4:] for ln in out["words"]["regions"][0]["lines"] for w in ln if len(w) > 6]
    assert [h[2] for h in halves] == ["imitating"] * 2 + ["lace-makers"] * 2              # still whole, in both files
    assert out["alto"].count("HypPart1") == out["alto"].count("HypPart2") == out["alto"].count("<HYP") == 2
    assert remove_messages(out["alto"])[1] == []
    line = " ".join(ln.text for ln in out["layout"].regions[0].lines)
    assert "blurry" not in line and line.endswith("attention anywhere.")
    # and the same from the finished files, once
    doc, wd, alto, changes = F.fix_page(before["json"], before["words"], before["alto"], trim=False, messages=True)
    assert (doc["regions"], wd, alto) == (out["json"]["regions"], out["words"], out["alto"])
    assert [c["kind"] for c in changes] == ["message"] and "skipped" not in changes[0]
    assert changes[0]["text"][0] == "The image provided is too blurry to accurately recognize any text."
    assert F.fix_page(doc, wd, alto, trim=False, messages=True)[3] == []


def test_message_itself_hyphenated():
    # the message's own word is placed across two lines: both halves go
    det = _words("lace may be made by im-", 105, 105) + _words("itating the webs of it.", 105, 130) \
        + _words("x " * 7 + "accu-", 105, 155) + _words("rately x x x", 105, 180)
    out = _hyphen_out("lace may be made by imitating the webs of it.\n" + MSG, det, messages=True)
    before = _hyphen_out("lace may be made by imitating the webs of it.\n" + MSG, det)
    if "SUBS_CONTENT=\"accurately\"" not in before["alto"]:
        pytest.fail("the message has no hyphenated word: the test needs another page")
    assert out["json"]["regions"][0]["text"] == "lace may be made by imitating the webs of it."
    assert "accu" not in out["alto"] and "rately" not in json.dumps(out["words"])
    whole = _hyphen_out(MSG, _words("x " * 7 + "accu-", 105, 155) + _words("rately x x x", 105, 180), messages=True)
    assert whole["json"]["regions"][0]["status"] == "message" and whole["words"]["regions"] == []


def test_hyphenated_words_and_no_message_stay():
    text, det = _hyphen_page()
    text = "\n".join(text.split("\n")[:2])
    a, b = (_hyphen_out(text, det[:19], messages=m) for m in (False, True))
    assert "HypPart1" in a["alto"] and (a["json"]["regions"], a["words"], a["alto"]) == \
        (b["json"]["regions"], b["words"], b["alto"])
    # files whose words aren't the text's are still left alone, and said so
    text, det = _hyphen_page()
    out = _hyphen_out(text, det)
    out["words"]["regions"][0]["lines"][0][0][4] = "face"
    doc, *_, changes = F.fix_page(out["json"], out["words"], out["alto"], trim=False, messages=True)
    assert "blurry" in doc["regions"][0]["text"] and changes[0]["skipped"] == "words or ALTO don't match"


def test_messages_go_last_as_while_reading():
    head = "COUNCIL MEETS TODAY The image provided is"                  # a spill of the message below it
    arts = [[Region(bbox=BBox(100, 100, 800, 130), image=None, label="headline"),
             Region(bbox=BBox(100, 135, 800, 240), image=None, label="article")]]
    det = Det(_words("COUNCIL MEETS TODAY " + "x " * 4, 105, 105) + _words("y " * 11, 105, 140))
    out = page_outputs(Image.new("RGB", (900, 560), "white"), arts, {(0, 0): Read(head), (0, 1): Read(MSG)}, det,
                       page_path="p/page_01.jpg")
    doc, words, alto, _ = F.fix_page(out["json"], out["words"], out["alto"], messages=True)
    assert [(r["text"], r["status"]) for r in doc["regions"]] == [("COUNCIL MEETS TODAY", "ok"), ("", "message")]
    assert [r["i"] for r in words["regions"]] == [0] and "image" not in alto.split("<Layout")[1]


def test_shards_fix_every_page_once(tmp_path, monkeypatch):
    from click.testing import CliRunner
    from newspaper_ocr.cli import fix_site
    d = _written_page(tmp_path)
    for n in (2, 3):                                                    # three pages of the same text
        for end in (".json", ".words.json", ".xml"):
            (d / f"page_0{n}{end}").write_text((d / f"page_01{end}").read_text())
    inside = CliRunner().invoke(fix_site, [str(tmp_path / "site"), "--summary-json", str(tmp_path / "site/s.json")])
    assert inside.exit_code == 2 and "inside SITE" in inside.output     # it would pass for a page
    got = []
    for i in range(2):
        out = tmp_path / f"sums/s{i}.json"
        r = CliRunner().invoke(fix_site, [str(tmp_path / "site"), "--shard", f"{i}/2", "--summary-json", str(out)])
        assert r.exit_code == 0, r.output
        got.append(json.loads(out.read_text()))
    assert [(s["pages"], s["pages_changed"], s["shard"], s["dry_run"]) for s in got] == [
        (2, 2, "0/2", False), (1, 1, "1/2", False)]
    assert F.fix_tree(tmp_path / "site")["pages_changed"] == 0          # nothing left for a whole run

    def broken(*a, **kw):
        raise OSError("disk full")
    monkeypatch.setattr(F, "fix_page", broken)                          # a run that fails leaves no old summary
    assert CliRunner().invoke(fix_site, [str(tmp_path / "site"), "--summary-json", str(out)]).exit_code
    assert not out.exists()
    assert CliRunner().invoke(fix_site, [str(tmp_path / "site"), "--shard", "2/2"]).exit_code


def test_fixer_splits_and_merges_boxes(tmp_path):
    from newspaper_ocr.page_checks import parse_alto
    texts = ["Apply to 811 $ \\frac{1}{2} $ West Broad", "is better.**Frank Jones came"]
    d, out = _page_with(tmp_path, texts, _words(texts[0], 105, 105) + _words(texts[1], 105, 225))
    assert F.fix_tree(tmp_path / "site", trim=False, markup=True)["plain"] == 2
    regs = json.loads((d / "page_01.json").read_text())["regions"]
    assert regs[0]["text"] == "Apply to 811½ West Broad" and regs[1]["text"] == "is better. Frank Jones came"
    words = json.loads((d / "page_01.words.json").read_text())["regions"]
    w0 = {w[4]: w for ln in words[0]["lines"] for w in ln}
    before = {w[4]: w for ln in out["words"]["regions"][0]["lines"] for w in ln}
    assert w0["811½"][0] == before["811"][0] and w0["811½"][2] == before["\\frac{1}{2}"][2]   # boxes joined
    w1 = [w for ln in words[1]["lines"] for w in ln]
    assert [w[4] for w in w1] == "is better. Frank Jones came".split() and w1[1][2] < w1[2][0]   # box cut across
    alto = (d / "page_01.xml").read_text()
    assert [t.words[0].text for b in parse_alto(alto) for t in b.tokens] == "Apply to 811½ West Broad is better. Frank Jones came".split()
    etree = pytest.importorskip("lxml.etree")
    schema = etree.XMLSchema(etree.parse(str(Path(__file__).parent / "fixtures" / "alto-v2.0.xsd")))
    assert schema.validate(etree.fromstring(alto.encode())), schema.error_log
    assert F.fix_tree(tmp_path / "site", trim=False, markup=True)["plain"] == 0


def test_plain_keeps_two_words_apart_in_all_three_files():
    raw = "Services on **Sunday**Rev. Smith will preach at three"
    arts = [[Region(bbox=BBox(100, 100, 800, 200), image=None, label="article")]]
    det = Det(_words("Services on Sunday Rev. Smith will preach at three", 105, 105))
    out = page_outputs(Image.new("RGB", (900, 500), "white"), arts, {(0, 0): Read(raw)}, det, page_path="p/page_01.jpg")
    doc, words, alto, changes = F.fix_page(out["json"], out["words"], out["alto"], markup=True)
    want = "Services on Sunday Rev. Smith will preach at three"
    assert doc["regions"][0]["text"] == want and not any(c.get("skipped") for c in changes)
    assert " ".join(w[4] for ln in words["regions"][0]["lines"] for w in ln) == want
    assert " ".join(re.findall(r'CONTENT="([^"]*)"', alto)) == want


def test_messages_found_in_one_run(tmp_path):
    # 2. a message that only starts a line once the one before it is cut (pittsburgh-courier 1923-11-03 p4 r27)
    two = "THE NEWS " + MSG + " " + MSG
    d, _ = _page_with(tmp_path, [BODY, two], _words(BODY, 105, 105) + _words("THE NEWS", 105, 225)
                      + _words("y " * 22, 300, 225))
    F.fix_tree(tmp_path / "site", trim=False, messages=True)
    assert "blurry" not in (d / "page_01.xml").read_text()
    assert json.loads((d / "page_01.json").read_text())["regions"][1]["text"] == "THE NEWS"
    assert F.fix_tree(tmp_path / "site", trim=False, messages=True)["message"] == 0


def test_a_message_written_twice_goes_in_one_run(tmp_path):
    """pittsburgh-courier 1923-11-03 p4 r27: one run took the first of the two, and only a second run the other."""
    twice = "[Image of a man's face] [Image of a man's face]"
    d, _ = _page_with(tmp_path, [BODY, twice], _words(BODY, 105, 105))
    assert F.fix_tree(tmp_path / "site", trim=False, messages=True)["message"] >= 1
    r = json.loads((d / "page_01.json").read_text())["regions"][1]
    assert r["text"] == "" and r["status"] == "message" and r["fixes"] == ["message"]
    assert F.fix_tree(tmp_path / "site", trim=False, messages=True)["message"] == 0


def test_messages_beside_hyphenated_words_go_in_one_run():
    text, det = _hyphen_page()
    lines = text.split("\n")
    text = "\n".join(lines[:2] + ["[Image of a man's face] [Image of a man's face]"] + lines[3:])
    out = _hyphen_out(text, det)
    assert out["alto"].count("HypPart1") == 2
    doc, words, alto, _ = F.fix_page(out["json"], out["words"], out["alto"], trim=False, messages=True)
    assert doc["regions"][0]["text"] == "\n".join(lines[:2] + lines[3:]) and doc["regions"][0]["fixes"] == ["message"]
    assert "man's" not in alto and "man's" not in json.dumps(words) and alto.count("HypPart1") == 2
    assert F.fix_page(doc, words, alto, trim=False, messages=True)[3] == []


def test_prose_between_picture_notes_stays(tmp_path):
    note = "[Image of a man]"
    d, _ = _page_with(tmp_path, [BODY, f"{note} There are no jobs. {note} {note} {note}"], _words(BODY, 105, 105))
    F.fix_tree(tmp_path / "site", trim=False, messages=True)
    assert json.loads((d / "page_01.json").read_text())["regions"][1]["text"] == "There are no jobs."


def test_a_printed_notice_after_a_picture_note_stays(tmp_path):
    text = "NEWS [Image of a man] [picture of the late Bishop appears on page 4]"
    d, _ = _page_with(tmp_path, [BODY, text], _words(BODY, 105, 105) + _words("Bishop", 400, 225))
    F.fix_tree(tmp_path / "site", trim=False, messages=True)
    assert json.loads((d / "page_01.json").read_text())["regions"][1]["text"] == \
        "NEWS [picture of the late Bishop appears on page 4]"


def _split_marks():
    """Sentences with a printed "**" between them, the two words around it cut over a line's end as if they were one
    hyphenated word: in the first word (Philadelphia Tribune, "Cha-/pel.**The"), between them (St. Louis Argus
    1922-11-17 p8 r40) and in the second ("White.**Be-/ware").  And two words that are hyphenated, one of them before a
    full stop, which words.json leaves out of the whole word."""
    raw = ("Services were held on Sunday at the Bethel Chapel.**The Junior League met here on Sunday night.**Mrs. Hill "
           "was with us and so was Mr. White.**Beware of the dog and be glad to imitate him at the Holy Communion. All "
           "are welcome")
    det = (_words("Services were held on Sunday at the Bethel Cha-", 105, 105)
           + _words("pel.The Junior League met here on Sunday night", 105, 130)
           + _words("Mrs. Hill was with us and so was Mr. White.Be-", 105, 155)
           + _words("ware of the dog and be glad to imi-", 105, 180)
           + _words("tate him at the Holy Com-", 105, 205) + _words("munion. All are welcome", 105, 230))
    return raw, _hyphen_out(raw, det)


def test_plain_with_marks_split_over_two_lines():
    from newspaper_ocr.page_checks import parse_alto
    raw, out = _split_marks()
    was = json.loads(json.dumps(out["words"]))["regions"][0]["lines"]
    assert [ln[-1][4] for ln in was] == ["Cha", "night", "White.**Be", "imi", "Com", "welcome"]
    assert out["alto"].count("HypPart1") == 5
    before = json.dumps(out["json"]), json.dumps(out["words"]), out["alto"]
    doc, words, alto, changes = F.fix_page(out["json"], out["words"], out["alto"], trim=False, markup=True)
    want = raw.replace("**", " ")
    assert doc["regions"][0]["text"] == want and not any("skipped" in c for c in changes)
    lines = words["regions"][0]["lines"]
    assert [[w[4] for w in ln[-2:]] for ln in lines[:3]] == [["Bethel", "Cha"], ["Sunday", "night."], ["White.", "Be"]]
    assert [[w[4] for w in ln[:2]] for ln in lines[1:4]] == [["pel.", "The"], ["Mrs.", "Hill"], ["ware", "of"]]
    assert [w[6] for ln in lines for w in ln if len(w) > 6] == \
        [x for x in ("Chapel", "Beware", "imitate", "Communion") for _ in range(2)]
    # the boxes: as they were, or cut across where one now holds two words
    assert lines[1][0][0] == was[1][0][0] and lines[1][1][2] == was[1][0][2] and lines[1][0][2] < lines[1][1][0]
    assert lines[1][2:-1] == was[1][1:-1] and lines[1][-1][:4] == was[1][-1][:4]
    assert re.findall(r'<String\b[^>]*? CONTENT="([^"]*)"', alto) == [w[4] for ln in lines for w in ln]
    assert alto.count("HypPart1") == alto.count("HypPart2") == alto.count("<HYP") == 4 and "**" not in alto
    assert re.findall(r'SUBS_CONTENT="([^"]*)"', alto)[::2] == ["Chapel.", "Beware", "imitate", "Communion."]
    [block] = parse_alto(alto)
    assert [t.words[0].full or t.words[0].text for t in block.tokens] == want.split()
    # again: nothing; and a run stopped between files is finished
    assert F.fix_page(doc, words, alto, trim=False, markup=True)[3] == []
    for a in (before[2], alto):
        again = F.fix_page(json.loads(before[0]), json.loads(json.dumps(words)), a, trim=False, markup=True)
        assert (again[0]["regions"][0]["text"], again[1], again[2]) == (want, words, alto)


def test_plain_with_marks_that_do_not_fit_is_left_alone():
    _, out = _split_marks()
    out["words"]["regions"][0]["lines"][1][1][4] = "Senior"
    before = json.dumps([out["json"], out["words"], out["alto"]])
    *files, changes = F.fix_page(out["json"], out["words"], out["alto"], trim=False, markup=True)
    assert json.dumps(files) == before and changes[0]["skipped"] == "tokens don't align"


def test_plain_keeps_the_halves_of_a_word_the_text_has_in_two():
    # "dis-" and "grace" in the text, one hyphenated word in words.json (Baltimore Afro-American 1921-06-17 p9 r57)
    assert F._two_words([([0, 1], "disgrace"), ([2], "**Hon.**")], ["dis", "grace", "**Hon.**"],
                        ["dis-", "grace", "Hon."]) == {}


def test_a_described_photograph_goes_while_reading():
    """What GLM wrote over the Lexington Hotel's photo (Washington Bee, 1912), docTR having seen other shapes there."""
    told = ("The image shows a street view of a row of buildings with a street lamp in the foreground. The buildings appear "
            "to be residential or commercial, with large windows and a flat roof. The street is empty.")
    arts = [[Region(bbox=BBox(100, 100 + 150 * k, 800, 230 + 150 * k), image=None, label="cartoon_or_advertisement")]
            for k in range(4)] + [[Region(bbox=BBox(100, 700, 800, 830), image=None, label="article")]]
    texts = [BODY, told, "SCHWARTZ'S JEWELRY STORE\n" + told + "\nThe Best Biscuits", told, told]
    det = Det(_words(BODY, 105, 105) + _words("x " * 11, 105, 255) + _words("SCHWARTZ'S JEWELRY STORE", 105, 405)
              + _words(told[:70], 105, 555) + _words(told[70:140], 105, 580) + _words(told[140:], 105, 605)
              + _words("y " * 11, 105, 705))
    out = page_outputs(Image.new("RGB", (900, 850), "white"), arts, {(k, 0): Read(t) for k, t in enumerate(texts)}, det,
                       messages=True, page_path="p/page_01.jpg")
    regs = out["json"]["regions"]
    assert regs[1]["status"] == "message" and regs[1]["text"] == "" and regs[1]["raw_text"] == told
    assert regs[2]["text"] == "SCHWARTZ'S JEWELRY STORE\nThe Best Biscuits"   # docTR missed the caption: it stays
    assert regs[0]["text"] == BODY and regs[3]["text"] == told           # docTR read it: printed
    assert regs[4]["text"] == told                                       # not a picture


@pytest.mark.parametrize("prose", ["The council met on Tuesday.", ""])            # a page can hold nothing but the list
@pytest.mark.parametrize("version, changed, stays", [
    ("2026-12-31b", "", True), ("2026-12-31c", "; changed: scale=2", True), ("2027-01-04", "", True),
    ("2026-12-31", "", False), ("2026-12-30s", "", False), ("2026-12-31c", "; changed: messages=False", False)])
def test_a_list_a_run_kept_is_not_judged_again(version, changed, stays, prose):
    """docTR read 96 of a printed list's 99 numbers, which the files don't say: only the run could tell."""
    from newspaper_ocr.page_checks import remove_messages
    numbers = [str(n) for n in range(1, 100)]
    det = [DetWord(105 + 34 * (k % 20), 105 + 25 * (k // 20), 135 + 34 * (k % 20), 123 + 25 * (k // 20), 0.9, t)
           for k, t in enumerate(numbers) if t not in ("7", "38", "71")] + _words(prose, 105, 305)
    arts = [[Region(bbox=BBox(100, 100, 800, 240), image=None, label="article")],
            [Region(bbox=BBox(100, 300, 800, 330), image=None, label="article")]]
    out = page_outputs(Image.new("RGB", (900, 400), "white"), arts,
                       {(0, 0): Read(" ".join(numbers)), (1, 0): Read(prose)}, Det(det),
                       page_path="p/page_01.jpg", messages=True,
                       alto_settings=f"Profile newsprint-2026 ({version}): crops scaled 1x, 1000-px bands{changed}")
    assert out["json"]["regions"][0]["text"] == " ".join(numbers)              # kept while reading
    doc, _, alto, changes = F.fix_page(json.loads(json.dumps(out["json"])), json.loads(json.dumps(out["words"])),
                                       out["alto"], trim=False, messages=True)
    clean, log = remove_messages(out["alto"])
    if stays:
        assert changes == log == [] and alto == clean == out["alto"]
    else:                                                                      # an older page: only the length tells
        assert doc["regions"][0]["text"] == "" and log[0]["words"] == 99


def test_the_profiles_settings_line_says_that_numbers_were_judged():
    from newspaper_ocr import messages, profiles
    from newspaper_ocr.page_checks import parse_alto
    _, det = _hyphen_page()
    for name in profiles.PROFILES:
        for on in (True, False):
            alto = _hyphen_out(_hyphen_page()[0], det, alto_settings=profiles.get(name, messages=on).alto_settings())["alto"]
            assert messages.counting_judged(alto, parse_alto(alto)) is on


def test_without_a_detector_numbers_were_never_judged():
    from newspaper_ocr import messages, profiles
    from newspaper_ocr.page_checks import parse_alto
    arts = [[Region(bbox=BBox(100, 100, 800, 240), image=None, label="article")]]
    alto = page_outputs(Image.new("RGB", (900, 400), "white"), arts, {(0, 0): Read(" ".join(map(str, range(1, 100))))}, None,
                        page_path="p/page_01.jpg", alto_settings=profiles.get("newsprint-2026").alto_settings())["alto"]
    assert not messages.counting_judged(alto, parse_alto(alto))
    merged = alto.replace('WC="0.20"', 'WC="0.30"', 5)                          # words kept from the page's earlier OCR
    assert merged != alto and not messages.counting_judged(merged, parse_alto(merged))
