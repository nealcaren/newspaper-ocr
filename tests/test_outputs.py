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
