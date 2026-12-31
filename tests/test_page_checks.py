"""Checks on finished ALTO files (newspaper_ocr.page_checks)."""
import json
import re
from pathlib import Path

import pytest
from click.testing import CliRunner

from newspaper_ocr.formatters.alto import AltoFormatter
from newspaper_ocr.models import BBox, Line, PageLayout, Region, Word
from newspaper_ocr.page_checks import check_files, remove_messages, remove_repeats, suspect_lines

COLUMN = ["the council met on monday evening", "and heard reports from every ward",
          "the mayor said that new lamps", "would be placed along main street",
          "before the first snow of winter", "and that the cost was modest"]


def _region(rows, x, y, width=300, wc=1.0, height=20):
    """A region with one printed line per row, its words spread over *width*."""
    lines = []
    for k, row in enumerate(rows):
        toks = row.split()
        step = width / len(toks)
        ws = [Word(BBox(int(x + i * step), y + k * 30, int(x + (i + 1) * step) - 4, y + k * 30 + height), t,
                   wc if not callable(wc) else wc(k, i), "anchor") for i, t in enumerate(toks)]
        lines.append(Line(bbox=BBox(x, y + k * 30, x + width, y + k * 30 + height), image=None, text=row, words=ws))
    return Region(bbox=BBox(x, y, x + width, y + 30 * len(rows)), image=None, label="text", text="\n".join(rows),
                  lines=lines)


def _alto(*regions):
    return AltoFormatter(units="pixel", file_name="page_01.jpg").format(
        PageLayout(image=None, regions=list(regions), width=1200, height=1600))


def _blocks(xml):
    return {m[1]: " ".join(re.findall(r'CONTENT="([^"]*)"', re.sub(r"<HYP[^>]*>", "", m[2])))
            for m in re.finditer(r'<TextBlock ID="([^"]*)"[^>]*>(.*?)</TextBlock>', xml, re.S)}


def test_paragraph_box_inside_its_column_goes():
    xml = _alto(_region(COLUMN, 100, 100), _region(COLUMN[2:4], 100, 160))
    clean, log = remove_repeats(xml)
    assert _blocks(clean) == {"TB.1": " ".join(COLUMN)}
    assert [(r["block"], r["kept_in"], r["words"], r["whole"]) for r in log] == [("TB.2", "TB.1", 12, True)]
    assert remove_repeats(clean) == (clean, [])


def test_misread_repeat_goes_too():
    xml = _alto(_region(COLUMN, 100, 100), _region(["the mayor sald that now lamps", COLUMN[3]], 100, 160))
    assert list(_blocks(remove_repeats(xml)[0])) == ["TB.1"]


def test_unique_lines_of_the_smaller_box_stay():
    xml = _alto(_region(COLUMN, 100, 100), _region([COLUMN[-1], "tickets are for sale at the door"], 100, 250))
    clean, _ = remove_repeats(xml)
    assert _blocks(clean)["TB.2"] == "tickets are for sale at the door"
    tag = re.search(r'<TextBlock ID="TB.2"[^>]*>', clean).group()
    assert 'VPOS="280"' in tag and 'HEIGHT="20"' in tag         # the box is that of what is left


def test_box_across_columns_gives_way_to_the_columns():
    left = [f"left column row {w} goes here" for w in "one two three four five six".split()]
    right = [f"right side entry {w} stands there" for w in "alpha beta gamma delta epsilon zeta".split()]
    wide = _region([f"{a} {b}" for a, b in zip(left, right)], 100, 100, width=640)
    clean, log = remove_repeats(_alto(wide, _region(left, 100, 100, width=316), _region(right, 420, 100, width=316)))
    assert _blocks(clean) == {"TB.2": " ".join(left), "TB.3": " ".join(right)}
    assert {r["block"] for r in log} == {"TB.1"}


def test_same_words_printed_twice_stay():
    # apart on the page, and a short phrase within overlapping boxes but at another place
    xml = _alto(_region(COLUMN, 100, 100), _region(COLUMN, 600, 100))
    assert remove_repeats(xml) == (xml, [])
    xml = _alto(_region(COLUMN + ["see our new hats"], 100, 100),
                _region(["see our new", "goods sold by the yard only"], 100, 325, height=8))
    assert "see our new" in _blocks(remove_repeats(xml)[0])["TB.2"]


def test_untouched_blocks_and_strings_are_written_as_they_were():
    xml = _alto(_region(COLUMN, 100, 100), _region(COLUMN[1:3], 100, 130), _region(["R&D “quoted” words here"], 600, 100))
    clean, _ = remove_repeats(xml)
    a, b = xml.split("<TextBlock"), clean.split("<TextBlock")
    assert (a[0], a[1], a[3]) == (b[0], b[1], b[2])


def test_hyphenated_pair_goes_or_stays_whole():
    def reg(x, y):
        r = _region(["they gave an oppor", "tunity to us all"], x, y)
        a, b = r.lines[0].words[-1], r.lines[1].words[0]
        a.hyphen, b.hyphen, a.full, b.full = 1, 2, "opportunity", "opportunity"
        r.text = "they gave an opportunity to us all"
        return r
    xml = _alto(_region(["they gave an opportunity", "to us all and then some more"], 100, 100), reg(100, 100))
    assert xml.count("HypPart") == 2
    clean, _ = remove_repeats(xml)
    assert clean.count("HypPart1") == clean.count("HypPart2") == clean.count("<HYP")


def test_runs_without_a_detector_match_are_flagged():
    def wc(line, i):
        return 0.8 if line >= 2 else 1.0
    xml = _alto(_region(COLUMN[:4], 100, 100, wc=wc))
    (rec,) = suspect_lines(xml)
    assert rec["reason"] == "no_detector_match" and rec["words"] == 12
    assert rec["lines"] == ["TB.1_2", "TB.1_3"] and rec["text"].startswith("the mayor said")
    assert suspect_lines(xml, min_run=13) == []
    assert suspect_lines(_alto(_region(["* * * * * * * * * * * * *"], 100, 100, wc=0.5))) == []


@pytest.mark.parametrize("text, wc, flagged", [
    ("was finally adjudicated on January 21, 2013.", 0.8, "January 21, 2013."),
    ("on Sunday, Dec. 19th, 2014, Hours", 1.0, "Dec. 19th, 2014,"),
    ("will open in June 1919", 1.0, None),               # next year, and the detector read it
    ("will open in June 1919", 0.8, "June 1919"),
    ("held on May 4, 1917, at noon", 0.8, None),
    ("call at 2013 State street", 0.8, None),
    ("you may pay $2000 down", 0.8, None),
    ("they may 2013 times", 0.8, None),
])
def test_dates_later_than_the_issue(text, wc, flagged):
    got = suspect_lines(_alto(_region([text], 100, 100, wc=wc)), "1918-06-22")
    assert [r["text"] for r in got] == ([flagged] if flagged else [])
    assert all(r["reason"] == "later_date" for r in got)


def test_command_writes_clean_copies_and_a_log(tmp_path):
    from newspaper_ocr.cli import check_alto
    src, out, log = tmp_path / "site", tmp_path / "clean", tmp_path / "log.jsonl"
    issue = src / "a-paper/1918/1918-06-22"
    issue.mkdir(parents=True)
    xml = _alto(_region(COLUMN, 100, 100), _region(COLUMN[2:4], 100, 160), _region(["Jan. 21, 2013"], 600, 100))
    (issue / "page_01.xml").write_text(xml, encoding="utf-8")
    (issue / "page_02.xml").write_text(xml[:400], encoding="utf-8")
    (issue / "thumb.xml").write_text(xml, encoding="utf-8")
    r = CliRunner().invoke(check_alto, [str(src), "--outdir", str(out), "--log", str(log)])
    assert r.exit_code == 1 and "1 pages written, 0 skipped, 1 errors" in r.output
    assert (issue / "page_01.xml").read_text(encoding="utf-8") == xml
    assert [p.name for p in out.rglob("*") if p.is_file()] == ["page_01.xml"]
    good, bad = map(json.loads, log.read_text().splitlines())
    assert good["file"] == "a-paper/1918/1918-06-22/page_01.xml"
    assert good["repeats"][0]["words"] == 12 and good["suspects"][0]["reason"] == "later_date"
    assert "error" in bad
    r = CliRunner().invoke(check_alto, [str(src), "--outdir", str(out), "--log", str(log), "--skip-existing"])
    assert "0 pages written, 1 skipped" in r.output
    with pytest.raises(ValueError):
        check_files([], src, src / "clean")


@pytest.mark.skipif(not (Path(__file__).parent / "fixtures/alto-v2.0.xsd").exists(), reason="no schema")
def test_cleaned_file_is_valid_alto():
    etree = pytest.importorskip("lxml.etree")
    schema = etree.XMLSchema(etree.parse(str(Path(__file__).parent / "fixtures/alto-v2.0.xsd")))
    clean, _ = remove_repeats(_alto(_region(COLUMN, 100, 100), _region(COLUMN[4:] + ["and more to come"], 100, 220)))
    schema.assertValid(etree.fromstring(clean.encode()))


# --- the model's messages ---------------------------------------------------------

BLURRY = "The image provided is too blurry to accurately recognize any text."
PIXELS = "It appears to be a blank or heavily pixelated document."


def test_block_that_is_only_a_message_goes():
    xml = _alto(_region(COLUMN, 100, 100), _region([f"{BLURRY} {PIXELS} ---"], 500, 100, wc=0.2))
    clean, log = remove_messages(xml)
    assert _blocks(clean) == {"TB.1": " ".join(COLUMN)}
    assert log == [dict(block="TB.2", lines=["TB.2_0"], words=22, whole=True, text=[f"{BLURRY} {PIXELS} ---"])]
    assert remove_messages(clean) == (clean, [])


def test_message_wrapped_over_lines_goes_and_the_print_around_it_stays():
    w = BLURRY.split()
    rows = ["THE WEEKLY NEWS " + " ".join(w[:4]), " ".join(w[4:]), "Flour is two dollars."]
    xml = _alto(_region(rows, 100, 100, wc=lambda k, i: 0.2 if k < 2 else 1.0))
    clean, log = remove_messages(xml)
    assert _blocks(clean) == {"TB.1": "THE WEEKLY NEWS Flour is two dollars."}
    assert log[0]["text"] == [BLURRY] and log[0]["lines"] == ["TB.1_0", "TB.1_1"] and not log[0]["whole"]


def test_what_follows_a_message_goes_only_if_nothing_of_it_was_detected():
    more = "It appears to be a page from a book or a report."
    gone = _alto(_region([BLURRY, more], 100, 100, wc=0.2))
    assert _blocks(remove_messages(gone)[0]) == {}
    kept = _alto(_region([BLURRY, more], 100, 100, wc=lambda k, i: 1.0 if (k, i) == (1, 5) else 0.2))
    assert _blocks(remove_messages(kept)[0]) == {"TB.1": more}
    alone = _alto(_region([more], 100, 100, wc=0.2))                  # without a message it is not touched
    assert remove_messages(alone) == (alone, [])


def test_sentence_the_detector_found_on_the_page_stays():
    xml = _alto(_region([BLURRY], 100, 100, wc=1.0))
    assert remove_messages(xml) == (xml, [])


@pytest.mark.parametrize("text", [
    "The image of God is in every man.",
    "\"I'm sorry, but I can't read aloud tonight,\" said Arline.",
    "It appears to be a bunch of nothing, elegantly trimmed.",
    "The document is an excellent one and reflects credit upon its authors.",
    "The image shows a building surrounded by trees.",
    "he said that The image provided is too blurry for us",
])
def test_newspaper_prose_is_not_a_message(text):
    xml = _alto(_region([text], 100, 100, wc=0.2))
    assert remove_messages(xml) == (xml, [])


def test_sentence_that_goes_on_past_a_listed_one_is_not_cut_in_half():
    xml = _alto(_region(["The image provided is too blurry to accurately recognize any text",
                         "in the lower half, but the rest is plain."], 100, 100, wc=0.2))
    assert remove_messages(xml) == (xml, [])


@pytest.mark.parametrize("items", [[""], [" John Doe", " Mary Smith"]])
def test_list_the_model_ran_on_with_goes(items):
    loop = " ".join(f"{n + 1}.{items[n % len(items)]}" for n in range(40))
    xml = _alto(_region(["THE NEW YORKER", BLURRY, loop], 100, 100, wc=0.2))
    clean, log = remove_messages(xml)
    assert _blocks(clean) == {"TB.1": "THE NEW YORKER"} and log[0]["text"] == [BLURRY, loop]
    alone = _alto(_region([loop], 100, 100, wc=0.2))                  # without a message it is not touched
    assert remove_messages(alone) == (alone, [])


def test_undisclosed_identity_goes_unless_the_page_shows_it():
    says = "I will not disclose the identity of the person or the location of the person."
    assert _blocks(remove_messages(_alto(_region([says], 100, 100, wc=0.5)))[0]) == {}
    printed = _alto(_region([says], 100, 100, wc=1.0))
    assert remove_messages(printed) == (printed, [])
    quoted = _alto(_region(["The sheriff said: I will not disclose the identity of the person who told me."], 100, 100, wc=0.5))
    assert remove_messages(quoted) == (quoted, [])


def test_real_numbered_list_beside_a_message_stays():
    words = "apples pears plums figs dates limes lemons grapes quinces melons cherries peaches".split()
    names = " ".join(f"{n + 1}. {w}" for n, w in enumerate(words))
    detected = " ".join(f"{n + 1}." for n in range(12))
    for text, wc in ((names, 0.2), (detected, 1.0)):
        xml = _alto(_region([BLURRY, text], 100, 100, wc=lambda k, i: wc if k else 0.2))
        assert _blocks(remove_messages(xml)[0]) == {"TB.1": text}


PICTURE = "[Image of a man with a mustache and a suit]"


@pytest.mark.parametrize("rows, left", [
    ([PICTURE], {}),
    (["[Illustration of a woman in a long dress]"], {}),
    (["[Portrait of a man with wavy hair]]"], {}),
    (["[Image of a man with a", "mustache and a suit]."], {}),                    # over two printed lines
    (["MRS. J. W. BROWN " + PICTURE, "President"], {"TB.1": "MRS. J. W. BROWN President"}),
])
def test_picture_description_goes(rows, left):
    seen = {"MRS.", "J.", "W.", "BROWN", "President"}
    xml = _alto(_region(rows, 100, 100, wc=lambda k, i: 1.0 if rows[k].split()[i] in seen else 0.2))
    assert _blocks(remove_messages(xml)[0]) == left


@pytest.mark.parametrize("text, wc", [
    (PICTURE, 1.0),                                                               # printed: the detector read it
    ("See the [Image of the late Bishop Turner] on page 4.", 0.2),
    ("The [image of God] is in every man.", 0.2),
    ("See the [Image of the late Bishop Turner].", 0.2),
    ("See the [Image of the late Bishop Turner] (1890).", 0.2),
    ("[Image: Hopkins House, Where Washington Stayed.]", 0.2),                    # a printed caption
    ("[Illustration]", 0.2),
    ("[Picture of coffin, skull, and cross-bones.]", 1.0),
])
def test_other_brackets_stay(text, wc):
    xml = _alto(_region([text], 100, 100, wc=wc))
    assert remove_messages(xml) == (xml, [])


EXERCISE = "1. What is the purpose of the image? 2. What is the main theme of the image? 3. How does it"


def test_invented_exercise_goes_unless_the_detector_read_it():
    xml = _alto(_region(["Lodge No. 4 meets.", EXERCISE], 100, 100, wc=lambda k, i: 0.2 if k else 1.0))
    clean, log = remove_messages(xml)
    assert _blocks(clean) == {"TB.1": "Lodge No. 4 meets."} and log[0]["text"] == [EXERCISE]
    printed = _alto(_region([EXERCISE], 100, 100, wc=1.0))
    assert remove_messages(printed) == (printed, [])


def test_exercise_whose_heading_mark_went_with_the_line_above():
    rows = [BLURRY[:-1] + " #", "1. What is the purpose of this image?", "Flour is two dollars."]
    xml = _alto(_region(rows, 100, 100, wc=lambda k, i: 1.0 if k == 2 else 0.2))
    clean, log = remove_messages(xml)
    assert _blocks(clean) == {"TB.1": "Flour is two dollars."}
    assert log[0]["words"] == len(" ".join(rows[:2]).split())        # no word counted twice


def test_exercise_whose_answer_is_a_listed_sentence_goes_whole():
    rows = ["Lodge No. 4 meets.", "# 1. What is the purpose of this image?",
            "The purpose of this image is to provide a clean and simple layout for a list of items, likely related to a "
            "product or service.", "It serves as a visual guide for users to easily access and reference the listed items."]
    xml = _alto(_region(rows, 100, 100, wc=lambda k, i: 0.2 if k else 1.0))
    clean, log = remove_messages(xml)
    assert _blocks(clean) == {"TB.1": "Lodge No. 4 meets."}
    assert log[0]["words"] == len(" ".join(rows[1:]).split()) and sum(len(t.split()) for t in log[0]["text"]) == log[0]["words"]


@pytest.mark.parametrize("rows, left", [
    # the print after an exercise stays: a statement, a question not asked like the model's, words the detector read
    (["1. What is the purpose of the image?", "2. Flour is $5 a barrel. Who buys flour?"],
     "2. Flour is $5 a barrel. Who buys flour?"),
    (["1. What is the purpose of the image?", "2. Is this a photo", "Lodge meets Friday."],
     "2. Is this a photo Lodge meets Friday."),
    (["1. What is the purpose of the image?", "2. How does the image", "LODGE NOTICES"], "2. How does the image LODGE NOTICES"),
])
def test_print_after_an_exercise_stays(rows, left):
    seen = {"LODGE", "NOTICES"}
    xml = _alto(_region(rows, 100, 100, wc=lambda k, i: 1.0 if rows[k].split()[i] in seen else 0.2))
    assert _blocks(remove_messages(xml)[0]) == {"TB.1": left}


def test_spans_are_in_order_and_never_overlap():
    from newspaper_ocr.messages import find
    from newspaper_ocr.page_checks import parse_alto
    rows = ["THE NEWS", BLURRY + " #", "1. What is the purpose of this image?", "The purpose of this image is to provide a "
            "clean and simple layout for a list of items, likely related to a product or service.",
            "2. What is the main theme of the image?", PICTURE, PIXELS, "Flour is two dollars."]
    spans = find(parse_alto(_alto(_region(rows, 100, 100, wc=0.2)))[0].tokens)
    assert len(spans) >= 3 and all(a < b for a, b in spans) and all(x[1] <= y[0] for x, y in zip(spans, spans[1:]))
    toks = " ".join(rows).split()
    assert " ".join(t for k, t in enumerate(toks) if not any(a <= k < b for a, b in spans)) == \
        "THE NEWS Flour is two dollars."


def test_exercise_with_answers_goes_whole():
    rows = ["1. What is the purpose of this image?", "The purpose of this image is to show a list of goods.",
            "It serves as a visual aid.", "--- 1. 1.1."]
    assert _blocks(remove_messages(_alto(_region(rows, 100, 100, wc=0.2)))[0]) == {}


def test_check_files_logs_messages_with_their_page(tmp_path):
    page = tmp_path / "site/paper/1920/1920-05-01/page_02.xml"
    page.parent.mkdir(parents=True)
    page.write_text(_alto(_region(COLUMN, 100, 100), _region([BLURRY], 500, 100, wc=0.2)), encoding="utf-8")
    with open(tmp_path / "log", "w+") as log:
        tot = check_files([page], tmp_path / "site", tmp_path / "out", log=log)
        log.seek(0)
        rec = json.loads(log.read())
    assert tot["messages"] == 11 and rec["file"] == "paper/1920/1920-05-01/page_02.xml"
    assert [(m["block"], m["text"]) for m in rec["messages"]] == [("TB.2", [BLURRY])]
    assert BLURRY.split()[2] not in (tmp_path / "out/paper/1920/1920-05-01/page_02.xml").read_text()


def test_print_in_another_order_is_not_a_repeat():
    """Phrases of a notice that stand elsewhere in the larger box, one here and one there, are print of its own."""
    lots = ["one lot of land known as", "part of the Stewart farm and", "bounded by lands of John Hill",
            "sold on the first Monday next"]
    mine = ["one lot of land sold on", "the first part of the Stewart"]
    xml = _alto(_region(lots * 2, 100, 100), _region(mine, 100, 285, height=8))
    assert _blocks(remove_repeats(xml)[0])["TB.2"] == " ".join(mine)
    # the same words in the larger box's order, though at another height, are a repeat
    xml = _alto(_region(lots * 2, 100, 100), _region(lots[1:3], 100, 285, height=8))
    assert "TB.2" not in _blocks(remove_repeats(xml)[0])


def test_a_number_the_detector_read_does_not_go_for_another():
    rows = ["a good house and lot on", "Main street for $360 cash down", "apply to the owner at once"]
    right = [rows[0], rows[1].replace("$360", "$300"), rows[2]]
    clean = _blocks(remove_repeats(_alto(_region(rows, 100, 100), _region(right[:2], 100, 100)))[0])
    assert clean == {"TB.1": " ".join(rows), "TB.2": right[1]}
    # read by the model alone it is a misreading, and goes
    other = _region(right[:2], 100, 100, wc=0.8)
    assert list(_blocks(remove_repeats(_alto(_region(rows, 100, 100), other))[0])) == ["TB.1"]
