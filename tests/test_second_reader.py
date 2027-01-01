import json

import pytest
from PIL import Image

from newspaper_ocr import second_reader as S
from newspaper_ocr.models import BBox, Region
from newspaper_ocr.outputs import page_outputs
from newspaper_ocr.recognizers.server import Read, ServerReader, least_sure
from newspaper_ocr.word_geometry import DetWord

GLM = "The council met on Tues-day evening , and the mayor flew home to Paris with the queen"
OTHER = "The councll met on Tues-\nday evening, and ink nothing blot home"


def tok(text, p=0.0):
    return dict(token=text, bytes=list(text.encode()), logprob=p)


def test_least_sure():
    assert least_sure([tok("The"), tok(" cat", -2), tok("s", -1), tok("\n", -9), tok("sat", -3), tok("<|user|>", -9)]) == 2
    assert least_sure([]) is None and least_sure(None) is None
    sure, unsure = [tok(" ok") for _ in range(50)], [tok(" eh", -1) for _ in range(10)]
    assert least_sure(sure + unsure + sure) == 1                           # its worst stretch, not its average
    half = "é".encode()                                                    # a letter cut across two tokens is one word
    assert least_sure([dict(token="?", bytes=[half[0]], logprob=-1), dict(token="?", bytes=[half[1]], logprob=-1)]) == 2


def test_unread():
    w = GLM.split()
    gone = [w[k] for k in sorted(S.unread(w, S.usable(OTHER)))]
    assert gone == "the mayor flew to Paris with the queen".split()
    assert S.unread(w, []) == set(range(len(w))) and S.unread(w, w) == set() and S.unread([], w) == set()
    # the same word elsewhere in the box is no support
    assert S.unread("a b sold c d".split(), "sold a b c d".split()) == {2}


def test_usable():
    assert S.usable("![image](image_1.png)\n**SALE** on Mon-\nday") == ["SALE", "on", "Mon-", "day"]


def test_of_a_picture_described_only_the_print_it_quotes_counts():
    text = ('SALE\n<figure>\n### Figure – Text\n*Type: other*\n\nThe image shows the text. The visible text reads: '
            '"The Court: You are" and \u201cread this\u201d.\n</figure>\nTODAY')
    assert S.usable(text) == "SALE The Court: You are read this TODAY".split()
    assert S.usable("<figure>\n### Figure\n\nThe image is black. There are no words.\n</figure>") == []
    assert S.usable("<figure>\nThe image is black, cut off") == []


@pytest.mark.parametrize("text", [                          # both read the same: all of it stays
    "North Caro-\nlina news", "North Caro- lina news", "two- and three-year-old", "JUNE\n1 2 3 4 5 6 7\n8 9 10 11 12 13 14",
    "The picture shows the new bridge."])
def test_the_same_reading_confirms_all(text):
    assert S.unread(text.split(), S.usable(text)) == set()


@pytest.mark.parametrize("a, b", [
    ("North Caro- lina news", "North Carolina news"), ("North Caro- lina news", "North Caro lina news"),
    ("The New-York Times", "The New York Times"), ("The New-York Times", "The NewYork Times"),
    ("a public-spirited man", "a publicspirited man"), ("the suc cessful man", "the successfnl man"),
    ("the Commander-in-Chief said", "the Commanderinchief said"), ("a one- or two-story house", "a one or twostory house"),
    ("Mr. J. P. Morgan came", "Mr. JP Morgan came"), ("At 8 a. m. today", "At 8 am today"), ("U.S.A.", "USA"),
    ("the I. O. O. F. lodge", "the IOOF lodge"), ("Price $1 00 each", "Price $100 each")])
def test_where_words_are_divided_doesnt_count(a, b):
    assert S.unread(a.split(), b.split()) == S.unread(b.split(), a.split()) == set()


def test_parts_of_a_word_only_one_has_go():
    assert S.unread("North Caro- lina news".split(), ["North", "news"]) == {1, 2}
    assert S.unread("at a meeting".split(), ["at", "meeting"]) == {1}      # a short word added is no part of the next
    assert S.unread("in business".split(), ["business"]) == {0}
    assert S.unread("sold 12 34 lots".split(), "sold 1235 lots".split()) == {1, 2}


def page(tmp_path, doubt=1.2, read=""):
    """A page of two articles, the first doubtful, written as run does; of the first the detector has the words *read*."""
    arts = [[Region(bbox=BBox(0, y, 880, y + 60), image=None, label="article")] for y in (0, 100)]
    det = [DetWord(x * 50, y + 5, x * 50 + 45, y + 25, 0.9, t) for y, s in ((0, GLM), (100, "Quiet news from the farm"))
           for x, t in enumerate(s.split()) if y or t in read.split()]
    out = page_outputs(Image.new("RGB", (900, 200), "white"), arts,
                       {(0, 0): Read(GLM, ["unsure"] if doubt > .75 else [], doubt), (1, 0): Read("Quiet news from the farm", [], .1)},
                       lambda im, regions=None, outside=False: det, page_path="p.png",
                       pipeline=dict(profile="newsprint-2026", settings=dict(unsure=.75, scale=1)))
    site = tmp_path / "site"
    site.mkdir()
    (site / "p.json").write_text(json.dumps(out["json"]))
    (site / "p.words.json").write_text(json.dumps(out["words"]))
    (site / "p.alto.xml").write_text(out["alto"])
    Image.new("RGB", (900, 200), "white").save(tmp_path / "p.png")
    return site


class Fake:
    concurrency, max_error_share = 2, 1.0

    def __init__(self, text, fail=False):
        self.text, self.fail, self.seen = text, fail, 0

    def read_all(self, jpegs, ex, scales, max_error_share=None):
        self.seen += len(jpegs)
        return [Read(self.text, ["error:0"] if self.fail else []) for _ in jpegs]


def files(site):
    from newspaper_ocr.fixes import _alto_blocks
    doc, words = json.loads((site / "p.json").read_text()), json.loads((site / "p.words.json").read_text())
    blocks = _alto_blocks((site / "p.alto.xml").read_text())
    return doc["regions"], [[w[4] for ln in r["lines"] for w in ln] for r in words["regions"]], [[s[1] for s in b] for b in blocks.values()]


def test_reread_tree(tmp_path):
    site = page(tmp_path)
    fake = Fake(OTHER)
    n = S.reread_tree(site, tmp_path, fake, "second")
    assert (n["reread"], n["pages_reread"], n["errors"], n["skipped"], n["regions"]) == (1, 1, 0, 0, 2)
    regs, words, alto = files(site)
    assert regs[0]["text"] == "The council met on Tues-day evening , and home"
    assert words[0] == alto[0] == regs[0]["text"].split()                    # the three files agree
    assert regs[0]["raw_text"] == GLM and "unconfirmed" in regs[0]["fixes"]
    assert regs[0]["second_read"] == dict(model="second", kept=9, of=17, text=OTHER)
    assert regs[1]["text"] == "Quiet news from the farm" and "second_read" not in regs[1]
    assert S.reread_tree(site, tmp_path, fake, "second")["reread"] == 0 and fake.seen == 1       # once only


def test_nothing_confirmed_blanks_the_region(tmp_path):
    site = page(tmp_path)
    S.reread_tree(site, tmp_path, Fake(""), "second")
    regs, words, alto = files(site)
    assert (regs[0]["text"], regs[0]["status"], regs[0]["raw_text"]) == ("", "unconfirmed", GLM)
    assert len(words) == len(alto) == 1 and regs[0]["second_read"]["kept"] == 0


def test_a_word_the_detector_read_stays(tmp_path):
    site = page(tmp_path, read="mayor Paris queen")
    S.reread_tree(site, tmp_path, Fake(""), "second")
    regs, words, alto = files(site)
    assert regs[0]["text"] == "mayor Paris queen" and words[0] == alto[0] == regs[0]["text"].split()


def test_a_failed_read_changes_nothing(tmp_path):
    site = page(tmp_path)
    before = (site / "p.json").read_text()
    n = S.reread_tree(site, tmp_path, Fake("", fail=True), "second")
    assert n["failed"] == 1 and n["reread"] == 0 and (site / "p.json").read_text() == before


@pytest.mark.parametrize("limit, n", [(None, 0), (.4, 1), (.05, 2)])
def test_the_limit_can_be_set_afterwards(tmp_path, limit, n):
    assert S.reread_tree(page(tmp_path, doubt=.5), tmp_path, Fake(OTHER), unsure=limit, dry_run=True)["reread"] == n


def test_the_server_is_asked_only_when_wanted(monkeypatch):
    import io
    buf = io.BytesIO()
    Image.new("L", (100, 50), 255).save(buf, "JPEG")
    sent = []

    def post(self, body):
        sent.append(body)
        return dict(choices=[dict(message=dict(content="a b"), finish_reason="stop",
                                  logprobs=dict(content=[tok("a", -1), tok(" b", -1)]))])
    monkeypatch.setattr(ServerReader, "_post", post)
    r = ServerReader().read_all([buf.getvalue()])[0]
    assert "logprobs" not in sent[0] and r == Read("a b")
    r = ServerReader(unsure=.75).read_all([buf.getvalue()])[0]
    assert sent[1]["logprobs"] and r == Read("a b", ["unsure"], 1.0)
    assert ServerReader(unsure=1.5).read_all([buf.getvalue()])[0] == Read("a b", [], 1.0)


def test_an_answer_that_is_none_or_cut_off_is_no_reading(monkeypatch, tmp_path):
    import io
    buf = io.BytesIO()
    Image.new("L", (100, 50), 255).save(buf, "JPEG")
    monkeypatch.setattr(ServerReader, "_post", lambda self, body: dict(
        choices=[dict(message=dict(content=None), finish_reason="stop")]))
    assert S.SecondReader().read_all([buf.getvalue()], max_error_share=1.0)[0].failed
    site, fake = page(tmp_path), Fake("The council")
    fake.read_all = lambda *a, **k: [Read("The council", ["truncated:0"])]
    before = (site / "p.json").read_text()
    assert S.reread_tree(site, tmp_path, fake)["failed"] == 1 and (site / "p.json").read_text() == before


@pytest.mark.parametrize("stop", [1, 2, 3])
def test_a_stop_between_the_files_is_made_good(monkeypatch, tmp_path, stop):
    import os
    site, real, n = page(tmp_path), os.replace, []

    def replace(a, b):
        n.append(b)
        if len(n) == stop + 1:                             # the first is the pending file
            raise KeyboardInterrupt
        real(a, b)
    monkeypatch.setattr("newspaper_ocr.fixes.os.replace", replace)
    with pytest.raises(KeyboardInterrupt):
        S.reread_tree(site, tmp_path, Fake(OTHER), workers=1)
    monkeypatch.setattr("newspaper_ocr.fixes.os.replace", real)
    S.reread_tree(site, tmp_path, Fake(GLM), workers=1)                    # another reading: the first one counts
    regs, words, alto = files(site)
    assert regs[0]["text"] == "The council met on Tues-day evening , and home"
    assert words[0] == alto[0] == regs[0]["text"].split() and not list(site.glob("*.reread-pending"))


def test_a_page_changed_after_a_stop_is_left_alone(tmp_path):
    site = page(tmp_path)
    (site / "p.reread-pending").write_text(json.dumps([["p.json", "0", "{}"]]))
    before = (site / "p.json").read_text()
    assert S.reread_tree(site, tmp_path, Fake(OTHER))["errors"] == 1 and (site / "p.json").read_text() == before


def test_words_that_dont_match_leave_the_region(tmp_path):
    site = page(tmp_path)
    w = json.loads((site / "p.words.json").read_text())
    w["regions"][0]["lines"][0].pop(1)
    (site / "p.words.json").write_text(json.dumps(w))
    n = S.reread_tree(site, tmp_path, Fake(GLM))
    assert (n["errors"], n["reread"]) == (1, 0) and "second_read" not in files(site)[0][0]


def test_an_alto_with_other_words_leaves_the_region(tmp_path):
    site = page(tmp_path)
    alto = (site / "p.alto.xml").read_text()
    (site / "p.alto.xml").write_text(alto.replace('CONTENT="mayor"', 'CONTENT="major"'))
    n = S.reread_tree(site, tmp_path, Fake(GLM))                           # nothing to cut
    assert (n["errors"], n["reread"]) == (1, 0) and "second_read" not in files(site)[0][0]


def test_words_after_a_split_one_are_counted_in_the_text():
    from newspaper_ocr.fixes import _alto_blocks, fix_page
    lines = ["the news from North Caro-", "lina came today by wire", "and phantom words stood here"]
    text = " ".join(lines).replace("Caro- lina", "Carolina")
    det = [DetWord(x * 80, y * 40 + 5, x * 80 + 70, y * 40 + 25, .9, t) for y, s in enumerate(lines)
           for x, t in enumerate(s.split())]
    out = page_outputs(Image.new("RGB", (900, 200), "white"), [[Region(bbox=BBox(0, 0, 880, 160), image=None, label="article")]],
                       {(0, 0): Read(text)}, lambda im, regions=None, outside=False: det)
    doc = out["json"]
    assert "HypPart1" in out["alto"]
    doc["regions"][0]["text"] = "\n".join(lines)            # its two halves in the text, one word in the ALTO
    doc, words, alto, _ = fix_page(doc, out["words"], out["alto"], trim=False, unconfirmed={0: {11}})
    left = "\n".join(lines).replace("phantom ", "")
    assert doc["regions"][0]["text"] == left
    assert "phantom" not in alto and "words" in alto and len(_alto_blocks(alto)["TB.1"]) == len(left.split())


@pytest.mark.parametrize("text, failed", [
    ("\n".join(f"For sale at public auction: Lot {n}." for n in range(1, 6)) + "\nTerms cash. Apply to James", True),
    ("<table>" + "<tr><td>For sale at public auction: Lot 1.</td></tr>" * 9 + "<tr><td>Terms cash.</td></tr>"
     + "<tr><td>and so on</td></tr>" * 14 + "</table>", True),
    ("The council met. " + "and so on " * 40, False)])
def test_a_reading_cut_off_counts_only_if_it_loops(monkeypatch, text, failed):
    import io
    buf = io.BytesIO()
    Image.new("L", (100, 50), 255).save(buf, "JPEG")
    monkeypatch.setattr(ServerReader, "_post", lambda self, body: dict(
        choices=[dict(message=dict(content=text), finish_reason="length")]))
    r = S.SecondReader().read_all([buf.getvalue()], max_error_share=1.0)[0]
    assert (r.flags == ["truncated:0"]) is failed and not r.failed           # the server did answer
    assert failed or r.text.startswith("The council met.")


def test_the_command_says_what_is_wrong(tmp_path):
    from click.testing import CliRunner
    from newspaper_ocr.cli import reread, run_profile
    site = page(tmp_path)
    for n in range(24):
        for ext in ("json", "words.json", "alto.xml"):
            (site / f"q{n}.{ext}").write_text((site / f"p.{ext}").read_text())
    r = CliRunner().invoke(reread, [str(site), "--images", str(tmp_path), "--server", "http://127.0.0.1:9/v1"])
    assert r.exit_code == 1 and "stopped" in r.output and "raw_text" not in files(site)[0][0]
    r = CliRunner().invoke(run_profile, [str(tmp_path / "p.png"), "--outdir", str(tmp_path / "o"), "--reader", "local",
                                         "--unsure", "1"])
    assert r.exit_code == 2 and "unsure" in r.output


def test_an_answer_cut_off_is_no_failed_run_but_a_silent_server_is(monkeypatch, tmp_path):
    from click.testing import CliRunner
    from newspaper_ocr.cli import reread
    site = page(tmp_path)
    run = lambda *a: CliRunner().invoke(reread, [str(site), "--images", str(tmp_path), *a])
    r = run("--server", "http://127.0.0.1:9/v1")
    assert r.exit_code == 1 and "1 failed" in r.output and "didn't answer" in r.output
    monkeypatch.setattr(ServerReader, "_post", lambda self, body: dict(
        choices=[dict(message=dict(content="The council met on"), finish_reason="length")]))
    r = run()
    assert r.exit_code == 0 and "1 failed" in r.output
    (site / "p.words.json").unlink()                       # a page left alone
    assert run().exit_code == 1


def test_answers_cut_off_dont_stop_the_run(tmp_path):
    site = page(tmp_path)
    for n in range(30):
        for ext in ("json", "words.json", "alto.xml"):
            (site / f"q{n}.{ext}").write_text((site / f"p.{ext}").read_text())
    fake = Fake("")
    fake.max_error_share = .05
    fake.read_all = lambda jpegs, *a, **k: [Read("", ["truncated:0"]) for _ in jpegs]
    n = S.reread_tree(site, tmp_path, fake)
    assert (n["pages"], n["failed"], n["unanswered"], n["reread"]) == (31, 31, 0, 0)


@pytest.mark.parametrize("name", ["mask_owned", "mask_nested"])
def test_pages_cut_with_a_setting_since_removed_are_refused(name):
    doc = {"pipeline": {"profile": "newsprint-2026", "settings": {name: False}}, "regions": []}
    assert S._page_profile(doc).name == "newsprint-2026"
    doc["pipeline"]["settings"][name] = True
    with pytest.raises(ValueError, match=name):
        S._page_profile(doc)


def test_pages_without_word_positions_are_an_error_and_not_read(tmp_path):
    site = page(tmp_path)
    out = page_outputs(Image.new("RGB", (900, 200), "white"),
                       [[Region(bbox=BBox(0, 0, 880, 60), image=None, label="article")]],
                       {(0, 0): Read(GLM, ["unsure"], 1.2)}, None, page_path="p.png",
                       pipeline=dict(profile="newsprint-2026", settings=dict(unsure=.75, scale=1)))
    for name, text in (("p.json", json.dumps(out["json"])), ("p.words.json", json.dumps(out["words"])), ("p.alto.xml", out["alto"])):
        (site / name).write_text(text)
    fake = Fake(OTHER)
    n = S.reread_tree(site, tmp_path, fake, "second")
    assert (n["errors"], n["reread"], n["skipped"], fake.seen) == (1, 0, 0, 0)


@pytest.mark.parametrize("limit", [float("nan"), float("inf"), -1])
def test_a_limit_that_is_no_number_is_refused(limit):
    from newspaper_ocr import profiles
    with pytest.raises(ValueError, match="unsure"):
        profiles.get("newsprint-2026", unsure=limit)


def test_a_long_s_put_back_is_confirmed_by_an_f(tmp_path):
    site = page(tmp_path)
    doc = json.loads((site / "p.json").read_text())
    words, alto = json.loads((site / "p.words.json").read_text()), (site / "p.alto.xml").read_text()
    first = doc["regions"][0]["text"].split()[0]
    text = doc["regions"][0]["text"].replace(first, "so", 1)
    doc["regions"][0]["text"] = text
    next(w for ln in words["regions"][0]["lines"] for w in ln)[4] = "so"
    alto = alto.replace(f'CONTENT="{first}"', 'CONTENT="so"', 1)
    for fixes, left in ((["long_s"], True), ([], False)):
        doc["regions"][0]["fixes"] = list(fixes)
        new, *_ = S.reread_page(json.loads(json.dumps(doc)), json.loads(json.dumps(words)), alto,
                                {0: text.replace("so", "fo", 1)}, "second")
        assert (new["regions"][0]["text"].split()[0] == "so") is left


def test_with_a_long_s_put_back_no_word_both_readings_have_goes(tmp_path):
    """As one letter f and s can line a word up with another: what the plain comparison finds stays too."""
    def one(text, second, fixes):
        det = [DetWord(0, 105, 45, 125, 0.9, "x")]
        out = page_outputs(Image.new("RGB", (900, 200), "white"), [[Region(bbox=BBox(0, 0, 880, 60), image=None, label="article")]],
                           {(0, 0): Read(text, ["unsure"], 1.2)}, lambda im, regions=None, outside=False: det, page_path="p.png")
        out["json"]["regions"][0]["fixes"] = fixes
        return S.reread_page(out["json"], out["words"], out["alto"], {0: second}, "second")[0]["regions"][0]["text"].split()
    for fixes in ([], ["long_s"]):
        left = one("The fee. See notice.", "The fee. Notice.", fixes)
        assert "fee." in left and "notice." in left


def test_a_loop_its_server_reports_is_a_read_like_any_other():
    import io

    from PIL import Image
    from newspaper_ocr.second_reader import SecondReader
    buf = io.BytesIO()
    Image.new("L", (300, 200), 255).save(buf, "JPEG")

    class Fake(SecondReader):
        def _post(self, body):
            return {"choices": [{"message": {"content": "Row . . . . . ."}, "finish_reason": "repetition"}]}

    assert Fake().read_all([buf.getvalue()])[0].text == "Row . . . . . ."
