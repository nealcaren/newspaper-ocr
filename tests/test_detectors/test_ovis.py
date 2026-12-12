"""Tests for the OvisOCR3 detector and recognizer, with a fake server client."""

from __future__ import annotations

import json

from PIL import Image, ImageDraw

from newspaper_ocr import _ovis
from newspaper_ocr.detectors.ovis import OvisOcr3Detector
from newspaper_ocr.models import BBox, Region
from newspaper_ocr.recognizers.ovis import OvisOcr3Recognizer


def blocks_json(*blocks) -> str:
    return json.dumps([{"bbox": b, "category": c, "content": t} for b, c, t in blocks])


class FakeClient:
    """Answers structured prompts from a function of the crop size, plain prompts
    with a fixed string, and records every call."""

    def __init__(self, structured, plain="crop text", tokens=100):
        self.structured, self.plain, self.tokens = structured, plain, tokens
        self.calls = []

    def chat(self, image, prompt, max_tokens):
        self.calls.append((image.size, "structured" if prompt == _ovis.STRUCTURED_PROMPT else "plain"))
        if prompt == _ovis.STRUCTURED_PROMPT:
            text, tokens = self.structured(image.size)
            return _ovis.Reply(text=text, completion_tokens=tokens, truncated=tokens >= max_tokens)
        return _ovis.Reply(text=self.plain, completion_tokens=self.tokens)


def page(w=400, h=300):
    return Image.new("RGB", (w, h), "white")


# --- parsing ---------------------------------------------------------------

def test_parse_blocks_whole_and_truncated():
    raw = blocks_json(([0, 0, 500, 500], "text", "a"), ([500, 0, 999, 500], "text", "b"))
    blocks, whole = _ovis.parse_blocks(raw)
    assert whole and [b["content"] for b in blocks] == ["a", "b"]
    blocks, whole = _ovis.parse_blocks(raw[:-30])          # cut off inside the 2nd block
    assert not whole and [b["content"] for b in blocks] == ["a"]


def test_parse_blocks_strips_fences_and_drops_bad_boxes():
    raw = "```json\n" + json.dumps([{"bbox": [1, 2, 3], "category": "text"},
                                    {"bbox": [0, 0, 10, 10], "category": "text", "content": "ok"}]) + "\n```"
    blocks, whole = _ovis.parse_blocks(raw)
    assert whole and len(blocks) == 1


def test_to_pixels_sorts_swapped_corners():
    # bottom above top, as the model sometimes returns
    assert _ovis.to_pixels([100, 600, 300, 400], 0, 0, 1000, 1000) == (100, 400, 300, 600)
    assert _ovis.to_pixels([0, 0, 500, 1000], 200, 0, 400, 100) == (200, 0, 400, 100)


def test_band_cuts_land_in_a_gutter():
    img = page(1200, 400)
    d = ImageDraw.Draw(img)
    for x0, x1 in ((20, 560), (700, 1180)):                 # two inked columns, gutter 560-700
        for y in range(20, 380, 12):
            d.rectangle((x0, y, x1, y + 6), fill="black")
    cut = _ovis.band_cuts(img, k=2)[1]
    assert 560 < cut < 700


# --- detector --------------------------------------------------------------

def test_detector_single_call_keeps_order_text_and_pictures_empty():
    client = FakeClient(lambda size: (blocks_json(
        ([0, 0, 1000, 100], "doc_title", "# THE NEWS"),
        ([0, 100, 500, 1000], "text", "Left column."),
        ([500, 100, 1000, 600], "image", '<img src="images/bbox_500_100_1000_600.jpg" />'),
        ([500, 600, 1000, 1000], "vision_footnote", "A caption."),
    ), 500))
    layout = OvisOcr3Detector(client=client).detect(page())
    assert layout.ordered and not layout.lines_detected
    assert [r.label for r in layout.regions] == ["doc_title", "text", "image", "vision_footnote"]
    assert layout.regions[1].text == "Left column." and layout.regions[1].engine == "ovis"
    assert layout.regions[2].text == "" and layout.regions[2].engine == ""
    assert layout.regions[1].bbox == BBox(0, 30, 200, 300)
    assert len(client.calls) == 1


def test_detector_reads_dense_page_in_overlapping_bands():
    w, h = 2400, 4000                                        # 9.6 MP -> 2 bands
    img = page(w, h)
    d = ImageDraw.Draw(img)
    for x0, x1 in ((40, 900), (1100, 2360)):                 # gutter 900-1100
        for y in range(40, h - 40, 30):
            d.rectangle((x0, y, x1, y + 12), fill="black")
    cut = _ovis.band_cuts(img)[1]
    ov = round(0.04 * w)
    left_w, right_w = cut + ov, w - (cut - ov)
    assert left_w != right_w

    def structured(size):
        if size == (w, h):                                   # the whole page: too long
            return blocks_json(([0, 0, 1000, 1000], "text", "whole page")), 25000
        bw = size[0]
        side = 1000 * 60 // bw                                # a 60 px sliver of the neighbour
        if bw == left_w:                                      # neighbour on the right
            return blocks_json(([0, 0, 1000 - 2 * side, 1000], "text", "left column"),
                               ([1000 - side, 0, 999, 1000], "text", "sliver")), 3000
        return blocks_json(([0, 0, side, 1000], "text", "sliver"),
                           ([2 * side, 0, 999, 1000], "text", "right column")), 3000

    client = FakeClient(structured)
    det = OvisOcr3Detector(client=client)
    layout = det.detect(img)
    assert det.last_bands == 2
    assert [r.text for r in layout.regions] == ["left column", "right column"]
    assert {size for size, _ in client.calls[1:]} == {(left_w, h), (right_w, h)}


def test_detector_without_dense_fallback_keeps_single_read():
    client = FakeClient(lambda size: (blocks_json(([0, 0, 1000, 1000], "text", "x")), 25000))
    layout = OvisOcr3Detector(client=client, dense_tokens=None).detect(page(3000, 3000))
    assert [r.text for r in layout.regions] == ["x"] and len(client.calls) == 1


# --- recognizer ------------------------------------------------------------

def test_recognizer_keeps_detector_text_and_reads_the_rest():
    img = page()
    read = Region(bbox=BBox(0, 0, 10, 10), image=img.crop((0, 0, 10, 10)), label="text",
                  text="from the page call", engine="ovis")
    hole = Region(bbox=BBox(0, 0, 10, 10), image=img.crop((0, 0, 10, 10)), label="text", source="hole")
    pic = Region(bbox=BBox(0, 0, 10, 10), image=img.crop((0, 0, 10, 10)), label="image")
    client = FakeClient(lambda s: ("[]", 1), plain="hole text")
    out = OvisOcr3Recognizer(client=client).recognize_regions(img, [read, hole, pic])
    assert [r.text for r in out] == ["from the page call", "hole text", ""]
    assert len(client.calls) == 1 and client.calls[0][1] == "plain"


def test_recognizer_marks_a_cut_off_read():
    img = page()
    r = Region(bbox=BBox(0, 0, 10, 10), image=img.crop((0, 0, 10, 10)), label="text")
    client = FakeClient(lambda s: ("[]", 1), plain="word " * 50, tokens=8192)
    OvisOcr3Recognizer(client=client).recognize_regions(img, [r])
    assert r.status == "repetition"


def test_pipeline_end_to_end_with_fake_server():
    from newspaper_ocr import Pipeline
    client = FakeClient(lambda size: (blocks_json(
        ([0, 0, 1000, 150], "paragraph_title", "## Headline"),
        ([0, 150, 1000, 1000], "text", "Body **text** here."),
    ), 200))
    pipe = Pipeline(detector=OvisOcr3Detector(client=client),
                    recognizer=OvisOcr3Recognizer(client=client),
                    short_read_check=False)
    layout = pipe.analyze(page())
    assert [r.text for r in layout.regions] == ["Headline", "Body text here."]
    assert [r.id for r in layout.regions] == ["r0", "r1"]


# --- review fixes -------------------------------------------------------------

def test_parse_blocks_salvage_keeps_braces_and_rejects_odd_shapes():
    raw = blocks_json(([0, 0, 500, 500], "text", "Price {two} dollars"),
                      ([0, 500, 999, 999], "display_formula", r"\frac{a}{b}"))
    blocks, whole = _ovis.parse_blocks(raw[:-10])
    assert not whole and [b["content"] for b in blocks] == ["Price {two} dollars"]
    one = json.dumps({"bbox": [0, 0, 10, 10], "category": "text", "content": "solo"})
    assert [b["content"] for b in _ovis.parse_blocks(one)[0]] == ["solo"]
    assert _ovis.parse_blocks("null") == ([], False)
    assert _ovis.parse_blocks("42") == ([], False)


def test_band_cuts_keep_every_overlapping_crop_within_budget():
    img = page(4000, 4000)
    ov = 160
    cuts = _ovis.band_cuts(img, overlap=ov)
    for a, b in zip(cuts, cuts[1:]):
        assert (min(4000, b + ov) - max(0, a - ov)) * 4000 <= _ovis.BAND_SLACK * _ovis.MAX_PIXELS


def test_small_page_cut_off_is_split_and_unrecovered_cut_is_flagged():
    w, h = 1200, 1000                                         # 1.2 MP: one band by size
    def structured(size):
        if size == (w, h):
            return blocks_json(([0, 0, 1000, 1000], "text", "cut off")), 32768
        return blocks_json(([100, 0, 900, 1000], "text", f"band {size[0]}")), 32768   # still cut off
    client = FakeClient(structured)
    det = OvisOcr3Detector(client=client)
    layout = det.detect(page(w, h))
    assert len(client.calls) > 1                              # re-read in bands
    assert det.last_incomplete
    assert any(r.status == "chunked_partial" for r in layout.regions)


def test_block_spanning_a_cut_is_read_once():
    w, h = 2400, 4000
    img = page(w, h)
    d = ImageDraw.Draw(img)
    for x0, x1 in ((40, 900), (1100, 2360)):
        for y in range(400, h - 40, 30):
            d.rectangle((x0, y, x1, y + 12), fill="black")
    ov = round(0.04 * w)
    cut = _ovis.band_cuts(img, overlap=ov)[1]
    left_w = cut + ov

    def structured(size):
        if size == (w, h):
            return "[", 25000
        if size[0] == left_w:     # headline runs off this band's right edge
            return blocks_json(([20, 0, 1000, 80], "doc_title", "THE GREAT NEWS"),
                               ([20, 100, 700, 1000], "text", "left")), 2000
        return blocks_json(([0, 0, 600, 80], "doc_title", "GREAT NEWS OF THE DAY"),
                           ([300, 100, 990, 1000], "text", "right")), 2000

    client = FakeClient(structured, plain="THE GREAT NEWS OF THE DAY")
    layout = OvisOcr3Detector(client=client).detect(img)
    titles = [r.text for r in layout.regions if r.label == "doc_title"]
    assert titles == ["THE GREAT NEWS OF THE DAY"]                 # one read of the whole headline
    assert [kind for _, kind in client.calls].count("plain") == 1


def test_recognizer_checks_detector_text_for_repetition():
    img = page()
    looped = Region(bbox=BBox(0, 0, 10, 10), image=img.crop((0, 0, 10, 10)), label="text",
                    text="the end of the war " * 40, engine="ovis")
    OvisOcr3Recognizer(client=FakeClient(lambda s: ("[]", 1))).recognize_regions(img, [looped])
    assert looped.status == "repetition" and len(looped.text) < len(looped.text_primary)


def test_ovis_defaults_skip_picture_and_short_reads_but_allow_opt_in():
    from newspaper_ocr import Pipeline
    client = FakeClient(lambda size: ("[]", 1))
    pipe = Pipeline(detector=OvisOcr3Detector(client=client), recognizer=OvisOcr3Recognizer(client=client))
    assert not pipe.read_pictures and not pipe.short_read_check
    pipe = Pipeline(detector=OvisOcr3Detector(client=client), recognizer=OvisOcr3Recognizer(client=client),
                    read_pictures=True, short_read_check=True)
    assert pipe.read_pictures and pipe.short_read_check


# --- second review --------------------------------------------------------------

def _wide_page(w=5400, h=4000, cols=((40, 1000), (1200, 2700), (2900, 4400), (4600, 5360))):
    img = page(w, h)
    d = ImageDraw.Draw(img)
    for x0, x1 in cols:
        for y in range(600, h - 40, 30):
            d.rectangle((x0, y, x1, y + 12), fill="black")
    return img






def test_cut_off_reply_is_split_even_without_a_density_threshold():
    w, h = 1200, 1000
    client = FakeClient(lambda size: (blocks_json(([0, 0, 1000, 1000], "text", "x")),
                                      32768 if size == (w, h) else 100))
    det = OvisOcr3Detector(client=client, dense_tokens=None)
    det.detect(page(w, h))
    kinds = [kind for _, kind in client.calls]
    assert kinds.count("structured") == 3 and not det.last_incomplete      # page + 2 bands
    assert kinds.count("plain") == 1               # the block both bands saw, read whole once


def test_band_cuts_fit_the_budget_on_a_very_wide_page():
    w, h, ov = 20000, 5000, 360
    cuts = _ovis.band_cuts(page(w, h), overlap=ov)
    assert len(cuts) - 1 > 12                                   # past the old cap
    for a, b in zip(cuts, cuts[1:]):
        assert (min(w, b + ov) - max(0, a - ov)) * h <= _ovis.BAND_SLACK * _ovis.MAX_PIXELS


# --- PR #63 review ---------------------------------------------------------------


# --- seams: one rule (PR #63 round 4) --------------------------------------------

def _seam(img, pieces, reread_text="WHOLE READ"):
    from newspaper_ocr.detectors.ovis import _settle_seams
    calls = []
    def reread(box):
        calls.append(box)
        return reread_text(box) if callable(reread_text) else reread_text
    return _settle_seams(img, pieces, 100, reread), calls


def _r(x0, x1, text, label="text", y0=100, y1=200, status="ok"):
    return Region(bbox=BBox(x0, y0, x1, y1), image=None, label=label, text=text, status=status)


def test_seam_copies_halves_and_tables_all_get_one_whole_read():
    img = page(2000, 1000)
    cases = {
        "crossing centres": (_r(900, 1110, "block"), _r(880, 1098, "block")),
        "shifted duplicate": (_r(870, 1080, "CITY COUNCIL APPROVES NEW PARK", "doc_title"),
                              _r(900, 1110, "CITY COUNCIL APPROVES THE NEW PARK", "doc_title")),
        "halves": (_r(780, 1100, "GREAT FIRE", "doc_title"), _r(900, 1220, "FIRE IN TOWN", "doc_title")),
        "asymmetric halves": (_r(800, 1100, "GREAT FIRE", "doc_title"), _r(900, 1250, "FIRE IN TOWN", "doc_title")),
        "table halves": (_r(700, 1100, "Wheat 1.20 Corn 0.80 Oats 0.40", "table"),
                         _r(900, 1300, "Wheat 1.20 Corn 0.80 Rye 0.60", "table")),
    }
    for name, (l, r) in cases.items():
        out, calls = _seam(img, [(0, 1000, [l]), (1000, 2000, [r])])
        assert [x.text for x in out] == ["WHOLE READ"] and out[0].status == "ok", name
        assert calls == [BBox(min(l.bbox.x0, r.bbox.x0), 100, max(l.bbox.x1, r.bbox.x1), 200)], name


def test_seam_empty_prediction_takes_no_part():
    img = page(2000, 1000)
    out, calls = _seam(img, [(0, 1000, [_r(900, 1100, "", "doc_title")]),
                             (1000, 2000, [_r(900, 1300, "THE HEADLINE", "doc_title")])])
    assert [x.text for x in out] == ["THE HEADLINE"] and calls == []


def test_seam_failed_whole_read_keeps_the_fullest_read_flagged():
    img = page(2000, 1000)
    out, _ = _seam(img, [(0, 1000, [_r(800, 1100, "GREAT FIRE")]),
                         (1000, 2000, [_r(900, 1250, "GREAT FIRE IN TOWN")])], reread_text=None)
    assert [x.text for x in out] == ["GREAT FIRE IN TOWN"] and out[0].status == "chunked_partial"


def test_seam_group_spanning_three_bands_is_read_once():
    img = page(3000, 1000)
    pieces = [(0, 1000, [_r(500, 1100, "a")]), (1000, 2000, [_r(900, 2100, "b")]),
              (2000, 3000, [_r(1900, 2500, "c", status="chunked_partial")])]
    out, calls = _seam(img, pieces)
    assert [x.text for x in out] == ["WHOLE READ"] and out[0].status == "ok"
    assert calls == [BBox(500, 100, 2500, 200)]


def test_seam_leaves_columns_at_the_gutter_and_drops_slivers():
    img = page(2000, 1000)
    left_col, right_col = _r(40, 980, "left column"), _r(1020, 1960, "right column")
    sliver_of_right = _r(1030, 1095, "rig")                # left band also saw the right column's edge
    out, calls = _seam(img, [(0, 1000, [left_col, sliver_of_right]), (1000, 2000, [right_col])])
    assert [x.text for x in out] == ["left column", "WHOLE READ"] or [x.text for x in out] == ["left column", "right column"]
    assert "rig" not in [x.text for x in out]

