"""Review round 3 of #81: census judged in page context, every addition detected, the final text
written, hyphen joins only into words, old pickles, non-finite merge geometry."""
import re
from pathlib import Path

import pytest
from PIL import Image

from newspaper_ocr import word_geometry as wg
from newspaper_ocr.alto_merge import fill_from_existing
from newspaper_ocr.formatters.alto import AltoFormatter
from newspaper_ocr.models import BBox, Line, PageLayout, Region, Word
from newspaper_ocr.word_geometry import DetWord, region_words, replacement_ok

needs_wordfreq = pytest.mark.skipif(not wg.has_wordfreq(), reason="needs wordfreq")
NS = "http://www.loc.gov/standards/alto/ns-v2#"
XSD = Path(__file__).parent / "fixtures" / "alto-v2.0.xsd"
WORDS = ("one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
         "seventeen eighteen nineteen twenty").split()
OTHER = [f"other{i}" for i in range(20)]


def _valid(xml):
    etree = pytest.importorskip("lxml.etree")
    schema = etree.XMLSchema(etree.parse(str(XSD)))
    assert schema.validate(etree.fromstring(xml.encode())), schema.error_log


def _strings(xml):
    return re.findall(r'<(?:\w+:)?String [^>]*? CONTENT="([^"]*)"', xml)


def _layout(regions, size=(600, 300)):
    return PageLayout(image=Image.new("RGB", size, "white"), regions=regions, width=size[0], height=size[1])


def _columns(left, right):
    det = []
    for i, w in enumerate(left + [f"pad{i}" for i in range(30 - len(left))]):
        det.append(DetWord(10 + 40 * (i % 5), 30 * (i // 5), 45 + 40 * (i % 5), 30 * (i // 5) + 20, 1, w, i // 5))
    for i, w in enumerate(right + [f"pad{i}" for i in range(30 - len(right))]):
        det.append(DetWord(300 + 40 * (i % 5), 30 * (i // 5), 335 + 40 * (i % 5), 30 * (i // 5) + 20, 1, w, i // 5))
    return det


class _ByColumn:
    def __init__(self, reads):
        self.reads = reads

    def recognize(self, region):
        return Region(bbox=region.bbox, image=region.image, label=region.label,
                      text=self.reads.get(0 if region.bbox.x0 < 150 else 520, ""), status="ok")   # left or right column


# --- 1. census judged on what survives the page-wide cleanup ---------------------------------------

@needs_wordfreq
@pytest.mark.parametrize("cjk", [60, 70, 80])
def test_census_keeps_the_original_when_page_cleanup_removes_it(cjk):
    from newspaper_ocr.pipeline import Pipeline
    pipe = Pipeline(detector="as_yolo", recognizer="tesseract", region_dedup=False)
    det = _columns(WORDS, OTHER)
    pipe.word_detector, pipe.text_census = (lambda image: det), True
    han = [chr(0x4E00 + 2 * i) + chr(0x4E01 + 2 * i) for i in range(cjk)]   # distinct, so no repeated passage
    pipe.recognizer = _ByColumn({0: " ".join(WORDS) + " " + " ".join(han), 520: " ".join(OTHER)})
    r = Region(bbox=BBox(0, 0, 520, 200), image=None, label="plain_text", text=" ".join(WORDS), id="r0")
    layout = pipe._word_geometry(_layout([r]))
    kept = " ".join(x.text for x in layout.regions)
    assert all(w in kept.split() for w in WORDS) and chr(0x4E00) not in kept


# --- 2. every added word must be one the detector saw --------------------------------------------

@pytest.mark.parametrize("new,reads", [
    (WORDS[:18] + ["free", "cash"], WORDS),                         # two invented words
    (WORDS[:18] + ["free", "cash", "is", "on", "tv"], WORDS),
    (["123"] + ["no"] * 19, ["123"]),                               # '123 to to ...' -> '123 no no ...'
    (WORDS + ["free"], WORDS + ["tree"]),                           # 'free' isn't 'tree'
])
def test_replacement_needs_every_addition_detected(new, reads):
    old = " ".join(["123"] + ["to"] * 19) if new[0] == "123" else " ".join(WORDS)
    assert not replacement_ok(old, [" ".join(new)], reads)


def test_replacement_accepts_one_edit_reads_of_long_words():
    assert replacement_ok(" ".join(WORDS), [" ".join(WORDS + ["tobacco"])], WORDS + ["tobaeco"])


def test_census_split_with_invented_words_is_rejected():
    det = _columns(WORDS, OTHER)
    reader = _ByColumn({0: " ".join(WORDS[:18] + ["free", "cash", "is", "on", "tv"]), 520: " ".join(OTHER)})
    r = Region(bbox=BBox(0, 0, 520, 200), image=None, label="plain_text", text=" ".join(WORDS))
    layout, stats = wg.census_repair(_layout([r]), det, reader, Image.new("RGB", (600, 300), "white"),
                                     inside=False)          # the split alone (step 3 recovers the right column)
    assert [x.text for x in layout.regions] == [" ".join(WORDS)] and not stats


# --- 3. the formatter writes the final text -------------------------------------------------------

def _region(final, line_words, status="ok"):
    ws, x = [], 0
    for t in line_words:
        ws.append(Word(BBox(x, 10, x + 10 * len(t), 30), t, 0.5, "interp"))
        x += 10 * len(t) + 10
    return Region(bbox=BBox(0, 0, 600, 60), image=None, label="plain_text", text=final, status=status,
                  lines=[Line(BBox(0, 10, x, 30), None, " ".join(line_words), words=ws)])


@pytest.mark.parametrize("final,line,expected", [
    ("Total $1.00", ["Total", "$100"], ["Total", "$1.00"]),
    ("now here", ["nowhere"], ["now", "here"]),
    ("中文", ["日本"], ["中文"]),
    ("The market was steady", ["The", "market", "漢字", "was", "steady"], ["The", "market", "was", "steady"]),
    ("Market prices rose", ["**Market**", "prices", "rose"], ["Market", "prices", "rose"]),
])
def test_formatter_writes_the_final_tokens(final, line, expected):
    layout = PageLayout(image=Image.new("RGB", (600, 800)), regions=[_region(final, line)], width=600, height=800)
    xml = AltoFormatter().format(layout)
    _valid(xml)
    assert _strings(xml) == expected


def test_one_corrected_word_keeps_the_others_in_place():
    r = _region("the price of cotton", ["the", "prize", "of", "cotton"])
    xml = AltoFormatter(units="pixel").format(PageLayout(image=Image.new("RGB", (600, 800)), regions=[r], width=600, height=800))
    boxes = dict((m.group(2), int(m.group(1))) for m in re.finditer(r'HPOS="(\d+)" VPOS="\d+" CONTENT="([^"]*)"', xml))
    # line words: the 0-30, prize 40-90, of 100-120, cotton 130-190 (4 inch1200 units a pixel at 300 dpi: pixel units here)
    assert boxes["the"] == 0 and boxes["of"] == 100 and boxes["cotton"] == 130 and 30 <= boxes["price"] < 100


# --- 4. hyphen joins only into dictionary words; merge judges a failed compound's halves alone ------

@needs_wordfreq
@pytest.mark.parametrize("text,joined", [("state- local", None), ("NOW- OPEN", None), ("go with- out it", "without")])
def test_line_end_joins_only_into_words(text, joined):
    t = text.split()
    det = [DetWord(0, 0, 40, 20, 1, t[0], 0), DetWord(50, 0, 100, 20, 1, t[1], 0)] if len(t) == 4 else \
          [DetWord(50, 0, 100, 20, 1, t[0], 0)]
    rest = t[2:] if len(t) == 4 else t[1:]
    det += [DetWord(10 + 50 * i, 30, 50 + 50 * i, 50, 1, w, 1) for i, w in enumerate(rest)]
    words = [w for ln in region_words(text, (0, 0, 200, 50), det, 8.0) for w in ln.words]
    fulls = {w.full for w in words if w.hyphen}
    assert fulls == ({joined} if joined else set())


def _existing(*lines):
    out = []
    for li, words in enumerate(lines):
        ss = ""
        for t, x, st, sc, *rest in words:
            sub = (f' SUBS_TYPE="{st}"' if st else "") + (f' SUBS_CONTENT="{sc}"' if sc else "")
            width = rest[0] if rest else 'WIDTH="200"'
            ss += f'<String HPOS="{x * 4}" VPOS="{(100 + 30 * li) * 4}" {width} HEIGHT="80" CONTENT="{t}"{sub}/>'
        out.append(f"<TextLine>{ss}</TextLine>")
    return (f'<?xml version="1.0"?><alto xmlns="{NS}"><Layout><Page WIDTH="2400" HEIGHT="3200"><PrintSpace><TextBlock>'
            + "".join(out) + "</TextBlock></PrintSpace></Page></Layout></alto>")


def _empty():
    return AltoFormatter().format(PageLayout(image=Image.new("RGB", (600, 800)), regions=[], width=600, height=800))


@needs_wordfreq
@pytest.mark.parametrize("a,b,expected", [("state", "local", ["state", "local"]), ("NOW", "OPEN", ["NOW", "OPEN"])])
def test_merge_judges_halves_of_a_non_word_compound(a, b, expected):
    merged, _ = fill_from_existing(_empty(), _existing([(a, 100, "HypPart1", a + b)], [(b, 100, "HypPart2", a + b)]))
    _valid(merged)
    assert _strings(merged) == expected and "HypPart" not in merged


# --- 5. a Pipeline pickled before word geometry ----------------------------------------------------

def test_pipeline_pickled_before_word_geometry_loads():
    from newspaper_ocr.pipeline import Pipeline
    p = Pipeline(detector="as_yolo", recognizer="tesseract")
    old = {k: v for k, v in p.__dict__.items() if k not in ("word_detector", "text_census", "_local")}
    q = Pipeline.__new__(Pipeline)
    q.__setstate__(old)
    assert q.word_detector is None and q.text_census == "auto" and getattr(q._local, "nested", False) is False


# --- 6. non-finite geometry in the existing file ----------------------------------------------------

@needs_wordfreq
def test_merge_skips_non_finite_geometry():
    existing = _existing([("Raleigh", 100, None, None), ("market", 300, None, None)])
    existing = existing.replace('HPOS="400"', 'HPOS="NaN"', 1).replace('HEIGHT="80" CONTENT="market"', 'HEIGHT="INF" CONTENT="market"')
    merged, n = fill_from_existing(_empty(), existing)
    assert n == 0 and merged == _empty()


# --- non-blocking ------------------------------------------------------------------------------------

@needs_wordfreq
def test_merge_pairs_only_adjacent_strings_and_checks_both_halves():
    # a String without WIDTH after Caro: Caro isn't last on its line, so no pair
    merged, _ = fill_from_existing(_empty(), _existing([("Caro", 100, "HypPart1", "Carolina"), ("x", 300, None, None, "")],
                                                       [("lina", 100, "HypPart2", "Carolina")]))
    _valid(merged)
    assert "HypPart" not in merged
    # ours already has 'lina' where the second half is: no pair, just the first half
    ours = _existing([], [("lina", 100, None, None)]).replace("<alto ", '<alto ', 1)
    ours = AltoFormatter().format(PageLayout(image=Image.new("RGB", (600, 800)), width=600, height=800, regions=[
        Region(bbox=BBox(100, 130, 150, 150), image=None, label="text", text="lina",
               lines=[Line(BBox(100, 130, 150, 150), None, "lina", words=[Word(BBox(100, 130, 150, 150), "lina", 1.0, "anchor")])])]))
    merged, _ = fill_from_existing(ours, _existing([("Caro", 450, "HypPart1", "Carolina")], [("lina", 100, "HypPart2", "Carolina")]))
    _valid(merged)
    assert _strings(merged) == ["lina", "Caro"] and "HypPart" not in merged


@needs_wordfreq
def test_merge_without_styles_writes_no_stylerefs():
    page = (f'<alto xmlns="{NS}"><Description><MeasurementUnit>inch1200</MeasurementUnit></Description>'
            '<Layout><Page ID="P" WIDTH="2400" HEIGHT="3200" PHYSICAL_IMG_NR="1"/></Layout></alto>')
    merged, n = fill_from_existing(page, _existing([("Raleigh", 100, None, None)]))
    _valid(merged)
    assert n == 1 and "STYLEREFS" not in merged
