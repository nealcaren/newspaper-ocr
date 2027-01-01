"""A read page's files (newspaper_ocr.outputs)."""
import json
import re

import pytest
from PIL import Image

from newspaper_ocr.models import BBox, Region
from newspaper_ocr.outputs import page_outputs
from newspaper_ocr.recognizers.server import Read
from newspaper_ocr.word_geometry import DetWord


def _r(label, x0, y0, x1, y1):
    return Region(bbox=BBox(x0, y0, x1, y1), image=None, label=label)


TEXT = "The council met last night and voted bonds for the new bridge"


def _words(text, x0, y0, wpx=50, gap=10):
    out, x = [], x0
    for t in text.split():
        out.append(DetWord(x, y0, x + wpx, y0 + 20, 0.9, t))
        x += wpx + gap
    return out


class Det:
    """A word detector that 'detects' given words inside the asked regions."""

    def __init__(self, words):
        self.words, self.asked = words, None

    def __call__(self, image, regions=None, outside=False):
        self.asked = (regions, outside)
        return self.words


def _page():
    head = _r("headline", 10, 10, 800, 40)
    body = _r("article", 10, 50, 800, 100)
    speck = _r("article", 10, 300, 15, 305)
    other = _r("article", 10, 400, 800, 450)
    return [[head, body], [speck], [other]]


def test_files_and_flags():
    arts = _page()
    reads = {(0, 0): Read("BRIDGE BONDS"), (0, 1): Read(TEXT, ["reread:0"]),
             (1, 0): Read("An invented paragraph of fluent text."),           # 37 chars on a 5 px speck
             (2, 0): Read("", ["error:0"])}
    det = Det(_words("BRIDGE BONDS", 20, 15) + _words(TEXT, 20, 60))
    out = page_outputs(Image.new("RGB", (900, 600), "white"), arts, reads, det, article_ids=["x/a0", "x/a1", "x/a2"],
                       page_path="paper/1900/1900-01-01/page_01.jpg", pipeline={"profile": "newsprint-2026"})
    regs = out["json"]["regions"]
    assert [(r["label"], r["status"], r["article"]) for r in regs] == [
        ("headline", "ok", "x/a0"), ("article", "ok", "x/a0"), ("article", "implausible", "x/a1"),
        ("article", "error", "x/a2")]
    assert regs[1]["text"] == TEXT and regs[1]["flags"] == ["reread"]
    assert regs[2]["text"] == "" and regs[2]["flags"] == ["implausible"]
    assert regs[2]["raw_text"] == "An invented paragraph of fluent text." and regs[2]["fixes"] == ["implausible"]
    assert "raw_text" not in regs[1] and "fixes" not in regs[0]
    assert "flags" not in regs[0] and "flags" not in regs[3]
    assert out["json"]["pipeline"] == {"profile": "newsprint-2026"} and out["json"]["width"] == 900
    assert det.asked == ([(10, 10, 800, 40), (10, 50, 800, 100)], False)     # only regions with text
    w = out["words"]
    assert [x["i"] for x in w["regions"]] == [0, 1]
    first = w["regions"][1]["lines"][0][0]
    assert first[:4] == [20, 60, 70, 80] and first[4] == "The" and first[5] == 100   # anchored
    assert out["sources"]["anchor"] == 14                                     # 2 headline + 12 body words
    json.dumps(out["json"]), json.dumps(out["words"])                           # serialisable
    alto = out["alto"]
    assert "<MeasurementUnit>pixel</MeasurementUnit>" in alto and "<fileName>page_01.jpg</fileName>" in alto
    assert re.search(r'<Page [^>]*HEIGHT="600" WIDTH="900"', alto) and alto.count("<TextBlock ") == 2


def test_disagrees_and_short():
    arts = [[_r("article", 10, 50, 800, 100)]]
    garbled = " ".join("zq" + str(i) for i in range(12))                        # docTR reads nothing GLM wrote
    out = page_outputs(Image.new("RGB", (900, 600), "white"), arts, {(0, 0): Read(TEXT)}, Det(_words(garbled, 20, 60)))
    assert "disagrees" in out["json"]["regions"][0]["flags"]
    many = " ".join(["word"] * 40)
    det = Det([DetWord(20 + (i % 13) * 60, 55 + (i // 13) * 12, 60 + (i % 13) * 60, 65 + (i // 13) * 12, 0.9, "word")
               for i in range(40)])
    out = page_outputs(Image.new("RGB", (900, 600), "white"), arts, {(0, 0): Read("word word word")}, det)
    assert "short" in out["json"]["regions"][0]["flags"]
    # without a word detector: no word boxes, no docTR-based flags
    out = page_outputs(Image.new("RGB", (900, 600), "white"), arts, {(0, 0): Read(TEXT)}, None, alto=False)
    assert out["words"]["regions"][0]["lines"] == [] and "flags" not in out["json"]["regions"][0] and "alto" not in out


def test_only_text_that_could_be_a_message_is_searched():
    from newspaper_ocr.messages import possible
    for t in ("The council met on Monday and voted to pave the road", "A picture of the town, 10 by 12", ""):
        assert not possible(t.split())
    for t in ("NEWS The image provided is too blurry to read.", "Ads [Image of a man in a suit]",
              "3. What is the purpose of this image? It serves as a visual guide."):
        assert possible(t.split())


def test_counting_goes_from_all_three_files_and_print_stays():
    arts = [[_r("article", 10, 50, 800, 550)]]
    run = " ".join(f"{n}." for n in range(1, 101))
    out = page_outputs(Image.new("RGB", (900, 600), "white"), arts, {(0, 0): Read(TEXT + "\n" + run)},
                       Det(_words(TEXT, 20, 60)), messages=True)
    reg = out["json"]["regions"][0]
    assert reg["text"].split() == TEXT.split() and reg["raw_text"].endswith("100.") and reg["fixes"] == ["message"]
    assert "counted" in reg["flags"]
    assert [w[4] for ln in out["words"]["regions"][0]["lines"] for w in ln] == TEXT.split()
    assert 'CONTENT="57."' not in out["alto"] and 'CONTENT="bridge"' in out["alto"]


def test_overfull_goes_by_the_size_of_the_print():
    from newspaper_ocr.verdict import implausible, overfull
    text, box = "x" * 500, (0, 0, 276, 76)                          # 300 x 100 px with the pad: 0.0167 a px
    assert not implausible(text, box) and not overfull(text, box, 15) and not overfull(text, box, 12)
    assert overfull(text, box, 24) and not overfull(text, box, None) and not overfull("x" * 10, box, 99)


def test_a_page_with_many_overfull_regions_was_measured_wrong():
    from newspaper_ocr.verdict import overfull_regions
    regs = {k: ("x" * 500, (0, 0, 276, 76)) for k in range(6)}
    assert overfull_regions(regs, 24) == set() and overfull_regions({k: regs[k] for k in range(5)}, 24) == set(range(5))


def test_overfull_is_a_flag_only():
    arts = [[_r("article", 10, 50, 800, 200)], [_r("article", 10, 300, 210, 340)]]
    body = " ".join([TEXT] * 3)
    seen = [DetWord(20 + (i % 12) * 60, 55 + (i // 12) * 45, 70 + (i % 12) * 60, 95 + (i // 12) * 45, 0.9, w)
            for i, w in enumerate(body.split())]                    # words 40 px tall
    made_up = "An invented paragraph of fluent text which could never fit in here. " * 3 + "No."
    out = page_outputs(Image.new("RGB", (900, 600), "white"), arts, {(0, 0): Read(body), (1, 0): Read(made_up)},
                       Det(seen))
    regs = out["json"]["regions"]
    assert "overfull" in regs[1]["flags"] and regs[1]["text"] == made_up and regs[1]["status"] == "ok"


def test_overfull_goes_by_the_text_that_is_left():
    arts = [[_r("article", 10, 50, 800, 200)], [_r("article", 10, 300, 210, 340)]]
    body = " ".join([TEXT] * 3)
    seen = [DetWord(20 + (i % 12) * 60, 55 + (i // 12) * 45, 70 + (i % 12) * 60, 95 + (i // 12) * 45, 0.9, w)
            for i, w in enumerate(body.split())]
    run = "NEWS " + " ".join(map(str, range(1, 91)))
    out = page_outputs(Image.new("RGB", (900, 600), "white"), arts, {(0, 0): Read(body), (1, 0): Read(run)}, Det(seen),
                       messages=True)
    reg = out["json"]["regions"][1]
    assert reg["text"] == "NEWS" and "counted" in reg["flags"] and "overfull" not in reg["flags"]


@pytest.mark.parametrize("text, printed, left", [
    ("Lots " + " ".join(map(str, range(1, 101))), "Lots " + " ".join(map(str, range(1, 13))), None),
    ("Lots " + " | ".join(map(str, range(1, 91))), "Lots 1 2 3 4 5 6", "Lots 1 | 2 | 3 | 4 | 5 | 6"),
    ("PAGE " + " ".join(map(str, range(1, 81))), "PAGE 1", None),
    ("Lots " + " ".join(map(str, range(1, 81))), "Lots 40 41", "Lots"),                      # by chance
])
def test_short_numbers_docTR_read_stay(text, printed, left):
    arts = [[_r("article", 10, 50, 800, 550)]]
    det = _words(printed, 20, 60)
    out = page_outputs(Image.new("RGB", (900, 600), "white"), arts, {(0, 0): Read(text)}, Det(det), messages=True)
    assert out["json"]["regions"][0]["text"].rstrip(" |") == (left or printed)
    if not left:
        assert [w[:2] for ln in out["words"]["regions"][0]["lines"] for w in ln] == [[d.x0, d.y0] for d in det]


COLUMN = ["the council met on monday evening", "and heard reports from every ward",
          "the mayor said that new lamps", "would be placed along main street"]


def _column_page(inner_label, inner, extra=(), **kw):
    """A column of an ad, and a box inside it on its rows *inner*, with rows *extra* of its own below."""
    det = [w for k, row in enumerate(COLUMN) for w in _words(row, 20, 60 + 30 * k)]
    det += [w for k, row in enumerate(extra) for w in _words(row, 20, 60 + 30 * (len(COLUMN) + k))]
    last = len(COLUMN) + len(extra) if extra else inner[-1] + 1
    arts = [[_r("cartoon_or_advertisement", 10, 50, 500, 50 + 30 * len(COLUMN))],
            [_r(inner_label, 10, 52 + 30 * inner[0], 500, 50 + 30 * last)]]
    reads = {(0, 0): Read("\n".join(COLUMN)), (1, 0): Read("\n".join([COLUMN[k] for k in inner] + list(extra)))}
    return page_outputs(Image.new("RGB", (900, 600), "white"), arts, reads, Det(det), page_path="p.jpg", **kw)


def _texts(out):
    """Each region's words in the JSON, words.json, the ALTO and the layout."""
    import html
    blocks = [" ".join(html.unescape(a or b) for a, b in re.findall(r"""\bCONTENT=(?:"([^"]*)"|'([^']*)')""",
                                                                    re.sub("<HYP[^>]*>", "", b)))
              for b in re.findall(r"<TextBlock.*?</TextBlock>", out["alto"], re.S)]
    return ([" ".join(r["text"].split()) for r in out["json"]["regions"]],
            [" ".join(w[4] for ln in r["lines"] for w in ln) for r in out["words"]["regions"]], blocks,
            [" ".join(w.text for ln in r.lines for w in ln.words) for r in out["layout"].regions])


def test_print_two_regions_read_is_left_in_one():
    whole = " ".join(COLUMN)
    assert _texts(_column_page("article", [1, 2]))[0] == [whole, " ".join(COLUMN[1:3])]     # off: read twice
    out = _column_page("article", [1, 2], repeats=True)
    assert _texts(out) == ([whole, ""], [whole], [whole], [whole, ""]) and out["repeated"] == 12
    gone = out["json"]["regions"][1]
    assert (gone["status"], gone["fixes"], gone["raw_text"]) == ("repeat", ["repeat"], "\n".join(COLUMN[1:3]))


def test_words_only_one_region_has_stay():
    own = "tickets are for sale at the door"
    out = _column_page("article", [3], [own], repeats=True)
    whole = " ".join(COLUMN)
    assert _texts(out) == ([whole, own],) + ([whole, own],) * 3 and out["json"]["regions"][1]["status"] == "ok"


def test_a_heading_keeps_its_words():
    out = _column_page("headline", [0], repeats=True)
    rest = " ".join(COLUMN[1:])
    assert _texts(out) == ([rest, COLUMN[0]],) + ([rest, COLUMN[0]],) * 3


def test_a_heading_in_the_middle_of_a_line_does_not_break_it():
    """Where the heading's words open a line of the other region, that region keeps its sentence whole."""
    det = [w for k, row in enumerate(COLUMN) for w in _words(row, 20, 60 + 30 * k)]
    arts = [[_r("article", 10, 50, 500, 170)], [_r("headline", 10, 80, 205, 108)]]
    out = page_outputs(Image.new("RGB", (900, 600), "white"), arts,
                       {(0, 0): Read("\n".join(COLUMN)), (1, 0): Read("and heard reports")}, Det(det),
                       page_path="p.jpg", repeats=True)
    assert _texts(out)[0] == [" ".join(COLUMN), ""]


def test_an_article_is_not_compared_with_its_own_heading():
    """Its crop has the heading whited out, so the words it has there are printed twice."""
    det = [w for k, row in enumerate(COLUMN) for w in _words(row, 20, 60 + 30 * k)]
    reads = {(0, 0): Read(COLUMN[0]), (0, 1): Read("\n".join(COLUMN))}
    arts = [[_r("headline", 10, 50, 500, 82), _r("article", 10, 50, 500, 170)]]
    out = page_outputs(Image.new("RGB", (900, 600), "white"), arts, reads, Det(det), page_path="p.jpg", repeats=True)
    assert _texts(out)[0] == [COLUMN[0], " ".join(COLUMN)] and out["repeated"] == 0


def test_the_counts_and_the_layout_follow_the_files():
    before, out = _column_page("article", [1, 2]), _column_page("article", [1, 2], repeats=True)
    assert sum(before["sources"].values()) - sum(out["sources"].values()) == out["repeated"] == 12


def _page_files(rows_by_region, statuses=None):
    """The JSON, words.json and ALTO of regions over each other at the top left of a page: rows of (text, y)."""
    from newspaper_ocr.formatters.alto import AltoFormatter
    from newspaper_ocr.models import Line, PageLayout, Word
    regs, js, wd = [], [], []
    for i, rows in enumerate(rows_by_region):
        lines, wl = [], []
        for row, y in rows:
            ws = [Word(BBox(20 + 60 * k, y, 74 + 60 * k, y + 20), t.rstrip("="), 1.0, "anchor")
                  for k, t in enumerate(row.split())]
            lines.append(Line(bbox=BBox(20, y, 500, y + 20), image=None, text=row, words=ws))
        ends = [(a.words[-1], b.words[0]) for (row, _), a, b in zip(rows, lines, lines[1:]) if row.endswith("=")]
        for a, b in ends:                            # "=": the word goes on in the next line
            a.hyphen, b.hyphen, a.full, b.full = 1, 2, a.text + b.text, a.text + b.text
        wl = [[[int(w.bbox.x0), int(w.bbox.y0), int(w.bbox.x1), int(w.bbox.y1), w.text, 100]
               + ([w.full] if w.hyphen in (1, 2) else []) for w in ln.words] for ln in lines]
        box = [10, rows[0][1] - 5, 510, rows[-1][1] + 25]
        text = "\n".join(row for row, _ in rows)
        regs.append(Region(bbox=BBox(*box), image=None, label="article", text=text.replace("=\n", ""), lines=lines))
        js.append(dict(bbox=box, label="article", text=text.replace("=", "-"), status=(statuses or {}).get(i, "ok"), article=f"a{i}"))
        wd.append(dict(i=i, lines=wl))
    alto = AltoFormatter(units="pixel", file_name="p.jpg").format(
        PageLayout(image=None, regions=regs, width=900, height=600))
    return dict(regions=js), dict(regions=wd), alto


def test_a_word_split_in_the_text_is_cut_whole():
    """The text can have a word hyphenated across lines as its two halves, where the files have one word."""
    from newspaper_ocr.fixes import fix_page
    big = [(row, 60 + 30 * k) for k, row in enumerate(["the mayor of the city spoke Sec=", "ond of the ward men there"])]
    small = big + [("tickets are for sale at the door", 120)]
    doc, words, alto = _page_files([big + [("and " + COLUMN[3], 150), (COLUMN[2], 180)], small])
    doc, words, alto, changes = fix_page(doc, words, alto, trim=False, repeats=True)
    assert [c.get("skipped") for c in changes] == [None]
    assert doc["regions"][1]["text"] == small[-1][0] and "Sec-\nond" in doc["regions"][0]["text"]
    assert alto.count("HypPart") == 2 and len(words["regions"][1]["lines"]) == 1


def test_a_failed_read_is_no_copy():
    from newspaper_ocr.fixes import fix_page
    big = [(row, 60 + 30 * k) for k, row in enumerate(COLUMN)]
    doc, words, alto = _page_files([big, big[1:3]], {0: "looped"})
    assert fix_page(doc, words, alto, trim=False, repeats=True)[3] == []


def _read_page(rows, regions):
    """The files of a page printed as *rows* (y: text, or (x, text)) and read as *regions* (label, article, box, text);
    then checks that the files agree and that a second run changes nothing."""
    import copy

    from newspaper_ocr.fixes import fix_page
    det = [DetWord(x + 60 * k, y, x + 54 + 60 * k, y + 20, 0.9, t) for y, row in rows.items()
           for x, text in [row if isinstance(row, tuple) else (20, row)] for k, t in enumerate(text.split())]
    arts, reads = {}, {}
    for label, art, box, text in regions:
        arts.setdefault(art, []).append(_r(label, *box))
        reads[art, len(arts[art]) - 1] = Read(text)
    out = page_outputs(Image.new("RGB", (900, 600), "white"), [arts[k] for k in sorted(arts)], reads, Det(det),
                       page_path="p.jpg", repeats=True)
    js, words, alto, layout = _texts(out)
    flat = lambda ts: [re.sub(r"\W", "", t).lower() for t in ts if t]
    assert flat(js) == flat(words) == flat(alto) == flat(layout)
    again = fix_page(copy.deepcopy(out["json"]), copy.deepcopy(out["words"]), out["alto"], trim=True, repeats=True)
    assert again == (out["json"], out["words"], out["alto"], [])
    return js


SALE, COURT = "FOR SALE TODAY", "IN THE COURT OF COMMON PLEAS OF CLEARFIELD"
CASES = {
    "a word split over two boxes": (
        {30: "WINTER STOCK CLEARANCE NOW", 60: "SAVE ONE thou-", 90: "sand dollars today"},
        [("article", 0, (10, 25, 270, 85), "WINTER STOCK CLEARANCE NOW\nSAVE ONE thou-"),
         ("article", 1, (10, 55, 210, 115), "SAVE ONE thousand dollars today"),
         ("article", 2, (12, 56, 202, 114), "SAVE ONE thousand dollars today")],
        ["WINTER STOCK CLEARANCE NOW SAVE ONE thou-", "thousand dollars today", ""]),
    "a phrase printed above too": (
        {30: SALE, 60: "NEW HOMES", 90: SALE, 120: "FOR RENT NEAR MAIN STREET OPEN DAILY"},
        [("article", 0, (10, 25, 450, 145), f"{SALE}\nNEW HOMES\nFOR RENT NEAR MAIN STREET OPEN DAILY"),
         ("article", 1, (10, 55, 210, 115), f"NEW HOMES\n{SALE}")],
        [f"{SALE} NEW HOMES FOR RENT NEAR MAIN STREET OPEN DAILY", SALE]),
    "one phrase can't be the copy of two": (
        {30: "HOUSE FOR SALE BY OWNER CALL TODAY", 60: "HOUSE FOR SALE", 90: "FOR SALE BY OWNER CALL TODAY", 120: "END"},
        [("article", 0, (10, 25, 450, 145), "HOUSE FOR SALE BY OWNER CALL TODAY\nEND"),
         ("article", 1, (10, 55, 390, 115), "HOUSE FOR SALE\nFOR SALE BY OWNER CALL TODAY")],
        ["HOUSE FOR SALE BY OWNER CALL TODAY END", "HOUSE FOR SALE FOR SALE BY OWNER CALL TODAY"]),
    "words placed on the article's own heading": (
        {30: "CIVIC NEWS", 60: "CITY COUNCIL MEETS", 120: "every Monday.", 150: "MORE REPORTS INSIDE"},
        [("headline", 0, (10, 25, 210, 85), "CIVIC NEWS\nCITY COUNCIL MEETS"),
         ("article", 0, (10, 25, 210, 145), "City council meets every Monday."),
         ("table", 1, (10, 55, 210, 175), "CITY COUNCIL MEETS\nMORE REPORTS INSIDE")],
        ["CIVIC NEWS CITY COUNCIL MEETS", "City council meets every Monday.", "MORE REPORTS INSIDE"]),
    "a heading that is the larger box": (
        {30: "AT THE NEW STORE", 60: "EVERY CUSTOMER CAN BUY NOW"},
        [("headline", 0, (10, 25, 260, 85), "AT THE NEW STORE\nEVERY CUSTOMER CAN"),
         ("cartoon_or_advertisement", 1, (10, 55, 320, 85), "EVERY CUSTOMER CAN BUY NOW")],
        ["AT THE NEW STORE", "EVERY CUSTOMER CAN BUY NOW"]),
    "a short number": (
        {60: "PRICE WAS $30", 90: "MORE NEWS BELOW"},
        [("headline", 0, (10, 55, 210, 85), "PRICE WAS $36"),
         ("article", 1, (10, 55, 210, 115), "PRICE WAS $30\nMORE NEWS BELOW")],
        ["PRICE WAS $36", "PRICE WAS $30 MORE NEWS BELOW"]),
    "a decimal point": (
        {60: "PRICE WAS $3.00", 90: "MORE NEWS BELOW"},
        [("headline", 0, (10, 55, 210, 85), "PRICE WAS $300"),
         ("article", 1, (10, 55, 210, 115), "PRICE WAS $3.00\nMORE NEWS BELOW")],
        ["PRICE WAS $300", "PRICE WAS $3.00 MORE NEWS BELOW"]),
    "a sign only one box has": (
        {30: "BIG SALE TODAY", 60: "SAVE NOW 100 %"},
        [("article", 0, (10, 25, 200, 85), "BIG SALE TODAY\nSAVE NOW 100"),
         ("article", 1, (10, 55, 260, 85), "SAVE NOW 100 %")],
        ["BIG SALE TODAY SAVE NOW 100", "%"]),
    "a misread number beside a repeat": (
        {60: "PRICE WAS $300", 90: "SALE ENDS TODAY", 120: "MORE NEWS BELOW"},
        [("headline", 0, (10, 55, 210, 115), "PRICE WAS $360\nSALE ENDS TODAY"),
         ("article", 1, (10, 55, 210, 145), "PRICE WAS $300\nSALE ENDS TODAY\nMORE NEWS BELOW")],
        ["SALE ENDS TODAY", "PRICE WAS $300 MORE NEWS BELOW"]),
    "what one removal makes a repeat": (
        {30: "BAKERY SPECIAL THIS WEEK ONLY", 60: "RED BLUE GREEN GOLD BLACK", 90: (140, "CASH SALES ONLY")},
        [("article", 0, (10, 20, 320, 85), "BAKERY SPECIAL THIS WEEK ONLY\nRED BLUE"),
         ("article", 1, (10, 55, 320, 85), "RED BLUE GREEN GOLD BLACK"),
         ("article", 2, (135, 55, 320, 115), "GREEN GOLD BLACK\nCASH SALES ONLY")],
        ["BAKERY SPECIAL THIS WEEK ONLY RED BLUE", "", "GREEN GOLD BLACK CASH SALES ONLY"]),
    "a split word the text has in two": (
        {30: "Huge winter clearance", 60: "Save one thou-", 90: "sand dollars today", 120: "Extra words here",
         150: "More news below"},
        [("article", 0, (10, 25, 240, 180), "Huge winter clearance\nSave one thou-\nsand dollars today\nMore news below"),
         ("article", 1, (10, 55, 240, 145), "Save one thou-\nsand dollars today\nExtra words here")],
        ["Huge winter clearance Save one thou- sand dollars today More news below", "Extra words here"]),
    "the same phrase higher up is no copy": (
        {30: "NEW HOMES FOR SALE", 60: "NEW HOMES", 90: "FOR SALE", 120: "OPEN HOUSE SATURDAY AND SUNDAY"},
        [("article", 0, (10, 25, 330, 145), "NEW HOMES FOR SALE\nNEW HOMES\nOPEN HOUSE SATURDAY AND SUNDAY"),
         ("article", 1, (10, 55, 210, 115), "NEW HOMES\nFOR SALE")],
        ["NEW HOMES FOR SALE NEW HOMES OPEN HOUSE SATURDAY AND SUNDAY", "FOR SALE"]),
    "two words the detector ran together": (
        {30: "SPECIAL NOTICE FOR SHOPPERS", 60: "WE ARE NOTOPEN TODAY"},
        [("article", 0, (10, 25, 320, 85), "SPECIAL NOTICE FOR SHOPPERS\nWE ARE OPEN TODAY"),
         ("article", 1, (10, 55, 320, 85), "WE ARE NOT OPEN TODAY")],
        ["SPECIAL NOTICE FOR SHOPPERS WE ARE OPEN TODAY", "NOT"]),
    "a heading printed again further down": (
        {30: "LEGAL NOTICES", 60: COURT, 90: "Smith against Jones for debt", 120: COURT, 150: "Brown against Green for land"},
        [("headline", 0, (10, 55, 560, 85), COURT),
         ("cartoon_or_advertisement", 1, (10, 20, 560, 175),
          f"LEGAL NOTICES\n{COURT}\nSmith against Jones for debt\n{COURT}\nBrown against Green for land")],
        [COURT, f"LEGAL NOTICES Smith against Jones for debt {COURT} Brown against Green for land"]),
    "a percent sign set close to its number": (
        {30: "SPECIAL OFFERS", 60: "SAVE 50"},
        [("article", 0, (10, 25, 150, 85), "SPECIAL OFFERS\nSAVE 50"),
         ("article", 1, (10, 55, 150, 85), "SAVE 50 %")],
        ["SPECIAL OFFERS SAVE 50", "%"]),
    "one word read as two": (
        {30: "EVENING SPECIALS", 60: "OPEN TONIGHT ONLY"},
        [("article", 0, (10, 25, 210, 85), "EVENING SPECIALS\nOPEN TONIGHT ONLY"),
         ("article", 1, (10, 55, 210, 85), "OPEN TO NIGHT ONLY")],
        ["EVENING SPECIALS OPEN TONIGHT ONLY", ""]),
    "pounds and dollars": (
        {60: "PRICE WAS £50", 90: "MORE NEWS BELOW"},
        [("headline", 0, (10, 55, 210, 85), "PRICE WAS $50"),
         ("article", 1, (10, 55, 210, 115), "PRICE WAS £50\nMORE NEWS BELOW")],
        ["PRICE WAS $50", "PRICE WAS £50 MORE NEWS BELOW"]),
    "a leading decimal point": (
        {60: "PRICE WAS $.50", 90: "MORE NEWS BELOW"},
        [("headline", 0, (10, 55, 210, 85), "PRICE WAS $50"),
         ("article", 1, (10, 55, 210, 115), "PRICE WAS $.50\nMORE NEWS BELOW")],
        ["PRICE WAS $50", "PRICE WAS $.50 MORE NEWS BELOW"]),
    "a cent sign": (
        {60: "PRICE WAS 50¢", 90: "MORE NEWS BELOW"},
        [("headline", 0, (10, 55, 210, 85), "PRICE WAS $50"),
         ("article", 1, (10, 55, 210, 115), "PRICE WAS 50¢\nMORE NEWS BELOW")],
        ["PRICE WAS $50", "PRICE WAS 50¢ MORE NEWS BELOW"]),
    "a sign between numbers": (
        {30: "SALE ENDS SOON", 60: "ALL LOTS 50 × 100"},
        [("article", 0, (10, 25, 200, 85), "SALE ENDS SOON\nALL LOTS 50"),
         ("article", 1, (10, 55, 320, 85), "ALL LOTS 50 × 100")],
        ["SALE ENDS SOON ALL LOTS 50", "× 100"]),
    "half a word that stayed": (
        {30: (320, "SALE"), 60: "BEST PRICES EVER NEW CARS HERE", 90: "ACT TODAY AND SAVE ONE thou-",
         120: (200, "sand dollars today")},
        [("article", 0, (195, 25, 380, 115), "SALE\nNEW CARS HERE\nSAVE ONE thou-"),
         ("article", 1, (195, 55, 380, 145), "NEW CARS HERE\nSAVE ONE thou-\nsand dollars today"),
         ("article", 2, (10, 55, 320, 115), "BEST PRICES EVER NEW CARS\nACT TODAY AND SAVE ONE")],
        ["SALE HERE", "thou- sand dollars today", "BEST PRICES EVER NEW CARS ACT TODAY AND SAVE ONE"]),
    "a slogan again under the headlines": (
        {30: "CLEARANCE SALE", 60: "EVERYTHING MUST GO", 90: "LAST DAY TODAY", 120: "Everything must go before closing."},
        [("headline", 0, (10, 25, 210, 85), "CLEARANCE SALE\nEVERYTHING MUST GO"),
         ("headline", 0, (10, 85, 210, 115), "LAST DAY TODAY"),
         ("article", 1, (10, 85, 320, 145), "LAST DAY TODAY\nEverything must go before closing.")],
        ["CLEARANCE SALE EVERYTHING MUST GO", "LAST DAY TODAY", "Everything must go before closing."]),
    "a word that looks like an ALTO attribute": (
        {60: 'BUY ITEM ID="123"', 90: "MORE NEWS BELOW", 120: "LOCAL EVENTS LISTED"},
        [("article", 0, (10, 55, 240, 145), 'BUY ITEM ID="123"\nLOCAL EVENTS LISTED'),
         ("article", 1, (10, 55, 240, 115), 'BUY ITEM ID="123"\nMORE NEWS BELOW')],
        ['BUY ITEM ID="123" LOCAL EVENTS LISTED', "MORE NEWS BELOW"]),
}


@pytest.mark.parametrize("case", CASES)
def test_no_print_is_lost_and_a_second_run_changes_nothing(case):
    rows, regions, want = CASES[case]
    assert _read_page(rows, regions) == want


def test_words_missing_from_a_file_are_no_copy():
    from newspaper_ocr.fixes import fix_page
    row, rest = "bridge bonds today", ("local news below", 90)
    doc, words, alto = _page_files([[(row, 60), rest], [(row, 60)]])
    doc["regions"][0]["text"], words["regions"][0]["lines"][:1] = rest[0], []
    doc, words, alto, changes = fix_page(doc, words, alto, trim=False, repeats=True)
    assert [r["text"] for r in doc["regions"]] == [rest[0], row] and [c["region"] for c in changes] == [0]


def test_repeats_stay_without_a_word_detector():
    arts = [[_r("article", 10, 50, 500, 170)], [_r("article", 10, 80, 500, 140)]]
    out = page_outputs(Image.new("RGB", (900, 600), "white"), arts, {(0, 0): Read(TEXT), (1, 0): Read(TEXT)}, None,
                       repeats=True)
    assert [r["text"] for r in out["json"]["regions"]] == [TEXT, TEXT] and "repeated" not in out


def test_a_repeated_list_that_docTR_read_is_not_called_counting():
    lots = [str(n) for n in range(101, 191)]
    det = [w for k in range(6) for w in _words(" ".join(lots[k * 15:k * 15 + 15]), 10, 60 + 30 * k, 40)]
    det += _words("Tickets at the door.", 10, 250) + _words("More local news below the list.", 10, 350)
    arts = [[_r("article", 10, 50, 850, 300)], [_r("article", 10, 50, 850, 450)]]
    reads = {(0, 0): Read(" ".join(lots) + " Tickets at the door."), (1, 0): Read(" ".join(lots) + " More local news below the list.")}
    regs = page_outputs(Image.new("RGB", (900, 500), "white"), arts, reads, Det(det), page_path="p.jpg", messages=True,
                        repeats=True)["json"]["regions"]
    assert sum("101 102" in r["text"] for r in regs) == 1                    # one copy went, as print read twice
    assert ["repeat"] in [r.get("fixes") for r in regs] and not any("counted" in r.get("flags", []) for r in regs)


def _row(text, x0, y0):
    return _words(text, x0, y0, 30)


def test_short_numbers_stay_on_their_own_lines():
    det = _row("Lots 1 2 3 4 5", 20, 60) + _row("6 7 8 9 10", 20, 90)
    text = "Lots 1 2 3 4 5\n6 7 8 9 10 " + " ".join(map(str, range(11, 101)))
    out = page_outputs(Image.new("RGB", (900, 600), "white"), [[_r("article", 10, 50, 300, 200)]], {(0, 0): Read(text)},
                       Det(det), messages=True, repeats=True)
    assert [[w[4] for w in ln] for ln in out["words"]["regions"][0]["lines"]] == [["Lots", *"12345"], [*"6789", "10"]]
    assert out["alto"].count("<TextLine") == 2


def test_the_copy_that_counted_on_is_not_the_better_one():
    det = _row("Lots 1 2 3 4 5 6 7 8 9 10", 20, 60) + _row("SOLD AT AUCTION", 20, 90)
    arts = [[_r("article", 10, 50, 500, 120)], [_r("article", 10, 50, 495, 120)]]
    lots = "Lots " + " ".join(map(str, range(1, 11)))
    reads = {(0, 0): Read(lots + "\nSOLD AT AUCTION"), (1, 0): Read(lots + " " + " ".join(map(str, range(11, 101))) + "\nSOLO IN ACTION")}
    out = page_outputs(Image.new("RGB", (900, 600), "white"), arts, reads, Det(det), messages=True, repeats=True)
    assert out["json"]["regions"][0]["text"] == lots + "\nSOLD AT AUCTION"


@pytest.mark.parametrize("numbers, missed", [(range(1, 100), (15, 45, 75)), (range(100, 180), range(170, 180)),
                                             (range(100, 180), (140,))])
def test_a_printed_list_docTR_nearly_read_stays(numbers, missed):
    text = " ".join(map(str, numbers))
    det = [DetWord(20 + 45 * (k % 15), 60 + 30 * (k // 15), 50 + 45 * (k % 15), 80 + 30 * (k // 15), 0.9, str(n))
           for k, n in enumerate(numbers) if n not in missed]
    out = page_outputs(Image.new("RGB", (900, 600), "white"), [[_r("article", 10, 50, 800, 550)]], {(0, 0): Read(text)},
                       Det(det), messages=True, repeats=True)
    assert out["json"]["regions"][0]["text"] == text and "counted" not in out["json"]["regions"][0].get("flags", [])


@pytest.mark.parametrize("printed, invented", [
    ("Lots " + " ".join(map(str, range(1, 86))), range(500, 600)), ("The gov-\nernment sold Lots " + " ".join(map(str, range(1, 86))), ()),
    ("The gov-\nernment met last night", range(1, 101)), ("Lots " + " ".join(map(str, range(1, 86))), range(86, 151))])
def test_a_printed_list_beside_invented_numbers_stays(printed, invented):
    det = [DetWord(20 + 50 * (k % 15), 60 + 30 * (n + k // 15), 60 + 50 * (k % 15), 80 + 30 * (n + k // 15), 0.9, w)
           for n, ln in enumerate(printed.split("\n")) for k, w in enumerate(ln.split())]
    text = (printed + "\n" + " ".join(map(str, invented))).strip()
    out = page_outputs(Image.new("RGB", (900, 600), "white"), [[_r("article", 10, 50, 800, 550)]], {(0, 0): Read(text)},
                       Det(det), messages=True, repeats=True)
    texts = _texts(out)
    assert texts[0] == [" ".join(printed.split())] and texts[1][0] == texts[0][0].replace("-", "")


def test_neither_copy_of_a_list_is_surer():
    lots = " ".join(map(str, range(1, 61)))
    det = [DetWord(20 + 30 * (k % 15), 60 + 30 * (k // 15), 45 + 30 * (k % 15), 80 + 30 * (k // 15), 0.9, w)
           for k, w in enumerate(lots.split())] + _row("SOLD AT AUCTION", 20, 180)
    arts = [[_r("article", 10, 50, 500, 210)], [_r("article", 10, 50, 495, 210)]]
    reads = {(0, 0): Read(lots + "\nSOLD AT AUCTION"), (1, 0): Read(" ".join(map(str, range(1, 85))) + "\nSOLO IN ACTION")}
    out = page_outputs(Image.new("RGB", (900, 600), "white"), arts, reads, Det(det), messages=True, repeats=True)
    assert "AUCTION" in out["json"]["regions"][0]["text"]


def test_a_number_on_the_region_s_edge_is_printed():
    det = [DetWord(710, 60, 780, 80, 0.9, "PAGE"), DetWord(796, 60, 806, 80, 0.9, "1")]
    out = page_outputs(Image.new("RGB", (900, 600), "white"), [[_r("article", 680, 50, 800, 240)]],
                       {(0, 0): Read("PAGE " + " ".join(map(str, range(1, 101))))}, Det(det), messages=True)
    assert out["json"]["regions"][0]["text"] == "PAGE 1"


def test_numbers_beside_a_run_and_a_picture_note_stay():
    text = "1. 2. 3. 4. 5. " + " ".join(map(str, range(6, 101))) + " [picture of a man]"
    out = page_outputs(Image.new("RGB", (900, 600), "white"), [[_r("article", 10, 50, 800, 550)]], {(0, 0): Read(text)},
                       Det(_row("1. 2. 3. 4. 5.", 20, 60)), messages=True, repeats=True)
    assert out["json"]["regions"][0]["text"] == "1. 2. 3. 4. 5." and _texts(out)[1] == ["1. 2. 3. 4. 5."]


@pytest.mark.parametrize("text, seen, left", [
    ("PAGE " + " ".join(map(str, range(1, 101))), "PAGF 1", "PAGE 1"),                 # the word before it misread
    ("VOL. 1 PAGE " + " ".join(map(str, range(1, 101))), "VOL. I PAGF 1", "VOL. 1 PAGE 1"),       # and another 1
    (" ".join(f"{n}." for n in range(1, 101)), "1.", "1."),                            # nothing before it
    (" ".join(f"{n}." for n in range(1, 101)), "7.", ""),                              # a speck further on is no print
    (" ".join(f"{n}." for n in range(1, 11)) + " " + " ".join(map(str, range(11, 101))) + " [picture of a man]",
     " ".join(f"{n}." for n in range(1, 11)), " ".join(f"{n}." for n in range(1, 11)))])
def test_numbers_the_model_counted_on_from_stay(text, seen, left):
    out = page_outputs(Image.new("RGB", (900, 600), "white"), [[_r("article", 10, 50, 800, 550)]], {(0, 0): Read(text)},
                       Det(_row(seen, 20, 60)), messages=True, repeats=True)
    assert out["json"]["regions"][0]["text"] == left


def test_margins_read_as_text_are_blanked():
    """A cut-off strip of the next page and a tall blank lose their text; real print that docTR missed elsewhere, and a
    column at the page's side that docTR bears out, keep it."""
    invented = "It will be used to regulate the use of the land by all"
    boxes = {"strip": (0, 100, 40, 900), "column": (50, 100, 450, 480), "side": (990, 100, 1400, 480),
             "missed": (500, 100, 900, 480), "short": (1360, 500, 1400, 700), "tall": (910, 100, 980, 900),
             "ad": (0, 920, 60, 990)}
    arts = [[_r("cartoon_or_advertisement" if k == "ad" else "article", *b)] for k, b in boxes.items()]
    said = {k: TEXT if k in ("column", "side") else "ing ter ed of the" if k == "strip" else invented for k in boxes}
    reads = {(i, 0): Read(said[k]) for i, k in enumerate(boxes)}
    det = Det(_words(TEXT, 60, 120, 20, 5) + _words(TEXT, 1000, 120, 20, 5) + _words("x", 5, 200, 20))
    page = Image.new("RGB", (1400, 1000), "white")

    def run(words, **kw):
        out = page_outputs(page, arts, dict(reads), words, page_path="p.jpg", **kw)
        regs = dict(zip(boxes, out["json"]["regions"]))
        return out, {k for k, r in regs.items() if r["status"] == "margin"}, regs
    out, gone, regs = run(det, margins=True)
    assert gone == {"strip", "tall"}
    assert all(r["text"] == ("" if k in gone else said[k]) for k, r in regs.items())
    assert regs["strip"]["raw_text"] == said["strip"] and regs["strip"]["fixes"] == ["margin"]
    assert 'CONTENT="ter"' not in out["alto"] and {r["i"] for r in out["words"]["regions"]} == {1, 2, 3, 4, 6}
    assert run(det)[1] == run(None, margins=True)[1] == run(Det([]), margins=True)[1] == set()
    import re
    from itertools import product
    column = " ".join("".join(t) for t in product("bcdfghpt", "aeio", "lmnr"))  # 128 different words: real print docTR missed
    reads[5, 0] = Read(column)
    assert run(det, margins=True)[1] == {"strip"} and len(re.findall(r"\w+", column)) == 128


def test_margins_keep_what_doctr_cannot_judge():
    """Prices in a strip have no word docTR could bear out; words a few px outside the box are its words; and a region
    that could not be read keeps its status."""
    arts = [[_r("article", 0, 100, 40, 480)], [_r("article", 50, 100, 450, 480)], [_r("article", 1360, 100, 1400, 900)],
            [_r("article", 0, 500, 300, 600)]]
    (w,) = _words("x", 0, 0, 20)
    w.x0, w.x1, w.y0, w.y1 = 295, 309, 540, 550                    # centred 2 px outside the last box
    det = Det(_words(TEXT, 60, 120, 20, 5) + _words("12 50", 5, 200, 10) + [w])
    page = Image.new("RGB", (1400, 1000), "white")
    last = Read("It will be used to regulate the use", ["error: 500"])
    out = page_outputs(page, arts, {(0, 0): Read("12 50 13 75 9 40"), (1, 0): Read(TEXT), (2, 0): last,
                                    (3, 0): Read("It will be used to regulate")}, det,
                       page_path="p.jpg", margins=True)
    regs = out["json"]["regions"]
    assert regs[0]["status"] == "ok" and regs[0]["text"] and regs[1]["status"] == "ok"
    assert regs[2]["status"] != "margin" and regs[3]["status"] == "ok"


def test_a_line_trimmed_from_a_heading_is_not_blanked_below_it_too():
    """The heading gave its copy of "ing ter ed of the" up to the strip under it: blanked there, no copy would be left."""
    from newspaper_ocr import verdict
    page = Image.new("RGB", (1400, 1000), "white")
    det = Det(_words(TEXT, 60, 120, 20, 5))
    for head, trimmed in (("LOCAL NEWS ing ter ed of the", True), ("LOCAL NEWS", False)):
        arts = [[_r("headline", 0, 70, 40, 98)], [_r("article", 0, 100, 40, 900)], [_r("article", 50, 100, 450, 480)]]
        reads = {(0, 0): Read(head), (1, 0): Read("ing ter ed of the same and more"), (2, 0): Read(TEXT)}
        verdict.before_words(arts, reads, trim_spill=True)
        regs = page_outputs(page, arts, reads, det, page_path="p.jpg", margins=True)["json"]["regions"]
        assert regs[0]["text"] == "LOCAL NEWS"
        assert (regs[1]["status"], bool(regs[1]["text"])) == (("ok", True) if trimmed else ("margin", False))


def test_a_narrow_column_with_the_long_s_put_back_is_no_margin():
    """docTR reads the long s as f too, so it bears out none of the words put right."""
    arts = [[_r("article", 0, 100, 40, 900)], [_r("article", 50, 100, 450, 480)]]
    body, seen = _words(TEXT, 60, 120, 20, 5), _words("fuch fhould fome", 2, 110, 10, 2)
    for det, fixes, status in ((Det(seen + body), ["long_s"], "ok"), (Det(seen + body), [], "margin"),
                               (Det(body), ["long_s"], "ok"), (Det(body), [], "margin")):       # or docTR sees nothing
        strip = Read("such should some")
        if fixes:
            strip.raw_text, strip.fixes = "fuch fhould fome", fixes
        regs = page_outputs(Image.new("RGB", (1400, 1000), "white"), arts, {(0, 0): strip, (1, 0): Read(TEXT)}, det,
                            page_path="p.jpg", margins=True)["json"]["regions"]
        assert regs[0]["status"] == status
