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

    layout = OvisOcr3Detector(client=FakeClient(structured)).detect(img)
    titles = [r.text for r in layout.regions if r.label == "doc_title"]
    assert titles == ["THE GREAT NEWS OF THE DAY"]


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


def test_block_spanning_three_pieces_keeps_every_part():
    from newspaper_ocr.detectors.ovis import _join_spanning
    img = page(3000, 1000)
    mk = lambda x0, x1, t, status="ok": Region(bbox=BBox(x0, 0, x1, 80), image=None, label="doc_title",
                                               text=t, status=status)
    ov = 100
    # pieces with cores [0,1000) [1000,2000) [2000,3000); the title runs across all three
    pieces = [(0, 1000, [mk(50, 1100, "ONE")]),
              (1000, 2000, [mk(900, 2100, "TWO")]),
              (2000, 3000, [mk(1900, 2900, "THREE", "chunked_partial")])]
    out = _join_spanning(img, pieces, ov)
    assert [r.text for r in out] == ["ONE TWO THREE"] and out[0].status == "chunked_partial"
    assert out[0].bbox.x0 == 50 and out[0].bbox.x1 == 2900


def test_spanning_merge_needs_the_same_kind_of_block():
    from newspaper_ocr.detectors.ovis import _join_spanning
    img = page(2000, 1000)
    a = Region(bbox=BBox(50, 0, 1100, 80), image=None, label="doc_title", text="HEADLINE")
    b = Region(bbox=BBox(900, 0, 1900, 80), image=None, label="text", text="body text")
    out = _join_spanning(img, [(0, 1000, [a]), (1000, 2000, [b])], 100)
    assert [r.text for r in out] == ["HEADLINE", "body text"]


def test_cut_off_reply_is_split_even_without_a_density_threshold():
    w, h = 1200, 1000
    client = FakeClient(lambda size: (blocks_json(([0, 0, 1000, 1000], "text", "x")),
                                      32768 if size == (w, h) else 100))
    det = OvisOcr3Detector(client=client, dense_tokens=None)
    det.detect(page(w, h))
    assert len(client.calls) == 3 and not det.last_incomplete


def test_band_cuts_fit_the_budget_on_a_very_wide_page():
    w, h, ov = 20000, 5000, 360
    cuts = _ovis.band_cuts(page(w, h), overlap=ov)
    assert len(cuts) - 1 > 12                                   # past the old cap
    for a, b in zip(cuts, cuts[1:]):
        assert (min(w, b + ov) - max(0, a - ov)) * h <= _ovis.BAND_SLACK * _ovis.MAX_PIXELS


# --- PR #63 review ---------------------------------------------------------------

def test_block_straddling_a_cut_keeps_one_copy_even_when_centres_cross():
    from newspaper_ocr.detectors.ovis import _own
    img = page(2000, 1000)
    ov = 100
    # each copy's centre lies in the other band's core (cut at 1000)
    left = Region(bbox=BBox(900, 100, 1110, 200), image=None, label="text", text="block")
    right = Region(bbox=BBox(880, 100, 1098, 200), image=None, label="text", text="block")
    pieces = _own(img, [(0, 1000, [left]), (1000, 2000, [right])], ov)
    kept = [r for _, _, rs in pieces for r in rs]
    assert len(kept) == 1


def test_multi_line_block_across_a_seam_is_read_again_whole():
    from newspaper_ocr.detectors.ovis import _join_spanning
    img = page(2000, 1000)
    l = Region(bbox=BBox(500, 100, 1100, 400), image=None, label="text",
               text="first line left\nsecond line left\nthird line left")
    r = Region(bbox=BBox(900, 100, 1500, 400), image=None, label="text",
               text="first line right\nsecond line right\nthird line right")
    seen = []
    def reread(box):
        seen.append(box)
        return "the whole block, read once"
    out = _join_spanning(img, [(0, 1000, [l]), (1000, 2000, [r])], 100, reread)
    assert [x.text for x in out] == ["the whole block, read once"] and seen[0] == BBox(500, 100, 1500, 400)


def test_two_halves_of_a_wide_block_are_both_kept_and_joined():
    from newspaper_ocr.detectors.ovis import _join_spanning, _own
    img = page(2000, 1000)
    # cut 1000, overlap 100: both reach their images' edges (1100 and 900)
    l = Region(bbox=BBox(780, 100, 1100, 160), image=None, label="doc_title", text="GREAT FIRE")
    r = Region(bbox=BBox(900, 100, 1220, 160), image=None, label="doc_title", text="FIRE IN TOWN")
    pieces = _own(img, [(0, 1000, [l]), (1000, 2000, [r])], 100)
    out = _join_spanning(img, pieces, 100)
    assert [x.text for x in out] == ["GREAT FIRE IN TOWN"]


def test_failed_union_reread_is_flagged():
    from newspaper_ocr.detectors.ovis import _join_spanning
    img = page(2000, 1000)
    l = Region(bbox=BBox(500, 100, 1100, 400), image=None, label="text", text="a\nb\nc")
    r = Region(bbox=BBox(900, 100, 1500, 400), image=None, label="text", text="d\ne\nf")
    out = _join_spanning(img, [(0, 1000, [l]), (1000, 2000, [r])], 100, lambda box: None)
    assert len(out) == 1 and out[0].status == "chunked_partial"


def test_two_reads_of_one_headline_are_a_duplicate_not_halves():
    from newspaper_ocr.detectors.ovis import _join_spanning, _own
    img = page(2000, 1000)
    l = Region(bbox=BBox(870, 100, 1080, 160), image=None, label="doc_title",
               text="CITY COUNCIL APPROVES NEW PARK")
    r = Region(bbox=BBox(900, 100, 1110, 160), image=None, label="doc_title",
               text="CITY COUNCIL APPROVES THE NEW PARK")
    out = _join_spanning(img, _own(img, [(0, 1000, [l]), (1000, 2000, [r])], 100), 100)
    assert [x.text for x in out] == ["CITY COUNCIL APPROVES THE NEW PARK"]


def test_whole_union_reread_clears_an_earlier_seam_failure():
    from newspaper_ocr.detectors.ovis import _join_spanning
    img = page(3000, 1000)
    mk = lambda x0, x1, t: Region(bbox=BBox(x0, 100, x1, 400), image=None, label="text", text=t)
    pieces = [(0, 1000, [mk(500, 1100, "a\nb\nc")]),
              (1000, 2000, [mk(900, 2100, "d\ne\nf")]),
              (2000, 3000, [mk(1900, 2500, "g\nh\ni")])]
    calls = []
    def reread(box):
        calls.append(box)
        return None if len(calls) == 1 else "the whole block"   # first seam fails, second covers all
    out = _join_spanning(img, pieces, 100, reread)
    assert [x.text for x in out] == ["the whole block"] and out[0].status == "ok"
    assert calls[-1] == BBox(500, 100, 2500, 400)
