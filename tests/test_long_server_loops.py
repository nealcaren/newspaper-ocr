"""Server-stopped loops whose cycle is longer than LOOP_MAX_UNIT (issue #73).

vLLM's repetition_detection compares tokens (max_pattern_size 64), and 64
tokens of prose run ~250-300 characters, so the server stops loops whose unit
is longer than the 200 characters truncate_server_loop used to look for. Those
reads were kept whole, ~30 copies of the cycle, both as a region's own read and
as one band of a chunked_partial region.
"""
import random
import time

from PIL import Image

from newspaper_ocr import repetition
from newspaper_ocr.detectors.base import Detector
from newspaper_ocr.models import BBox, PageLayout, Region
from newspaper_ocr.pipeline import Pipeline
from newspaper_ocr.recognizers.openai_compat import OpenAiCompatRecognizer

# dallas-express 1928-11-17 p. 4: a 228-character cycle, ~30 copies (7,566 chars
# there; this reconstruction is 7,459)
CYCLE_228 = ("The Negro next Tuesday will spit it out and the Negro next Wednesday will "
             "join him and place his hand on a ticket to the end of time. The equal parts. "
             "Both parties are flesh poke of Egypt are always appealer to him for support. ")
PREFIX = ("change of time and circumstances, not cure the hurt of the soul by the present "
          "election is held in profer of a full dinner pal. The party is to be held in the "
          "city, where who places his back to the careful analysis of the situation, his "
          "face and his face to the past the ")
DALLAS = PREFIX + CYCLE_228 * 31 + CYCLE_228[:120]

# seattle-republican 1900-10-26 p. 4: the looping band of a chunked_partial region
CYCLE_SEATTLE = ("claiming or having an interest or estate in and to the herder described real "
                 "property. You and each of you are hereby notified the above-mentioned "
                 "plaintiff, Mrs. Amelia T. Boltton, her owners, of, and all persons unknown, ")

PROSE_WORDS = ("the court of said county notice is hereby given that estate deceased "
               "administrator final account settlement hearing October day place time "
               "superior judge clerk deputy seal witness exceptions writing contest").split()


def _prose(n_words, seed=0):
    rnd = random.Random(seed)
    return " ".join(rnd.choice(PROSE_WORDS) + rnd.choice(["", "", "", ",", "."])
                    for _ in range(n_words))


def test_cycle_228_is_cut_after_two_units():
    assert len(CYCLE_228) == 228
    out = repetition.truncate_server_loop(DALLAS)
    assert out.startswith(PREFIX.strip())
    assert out.count("flesh poke of Egypt") == 2
    assert len(out) <= len(PREFIX) + 2 * len(CYCLE_228)


def test_cycle_350_is_cut_after_two_units():
    unit = _prose(70, seed=3)[:349] + " "
    assert len(unit) == 350
    text = "Opening paragraph that is not repeated. " + unit * 20 + unit[:200]
    start, period = repetition._server_tail(text)
    assert period == 350
    out = repetition.truncate_server_loop(text)
    assert out == ("Opening paragraph that is not repeated. " + unit * 2).strip()


def test_near_periodic_loop_keeps_the_varied_copies():
    # Only an exactly periodic tail is cut. Copies that differ (an OCR variation
    # in each early copy) are kept; the run of identical copies at the end is
    # cut to two units.
    varied = [CYCLE_228.replace("Tuesday", day) for day in ("Monday", "Friday", "Sunday")]
    text = PREFIX + "".join(varied) + CYCLE_228 * 25
    out = repetition.truncate_server_loop(text)
    assert all(v.strip() in out for v in varied)
    # the periodic run starts inside the last varied copy, at the "day" that
    # "Sunday" shares with "Tuesday", where the copies begin to agree; it is cut to two units, so the last
    # varied copy's ending is the first unit and one identical copy follows
    assert out.count("flesh poke of Egypt") == 4
    assert len(out) <= len(PREFIX) + 5 * len(CYCLE_228)


def test_every_copy_different_is_not_cut():
    # a list whose entries all differ (a number changes) isn't periodic
    text = "".join(f"Lot {i}, block {i + 7}: {CYCLE_SEATTLE}" for i in range(30))
    assert repetition.truncate_server_loop(text) == text.strip()


def test_long_non_periodic_prose_is_untouched():
    text = _prose(12000, seed=1)  # ~70k characters, no loop
    t = time.perf_counter()
    assert repetition.truncate_server_loop(text) == text.strip()
    assert time.perf_counter() - t < 1.0


def test_long_loop_with_prefix_is_cut_quickly():
    # a 16k-token read: the shortest-period loops are the expensive case (every
    # multiple of the period is periodic too); bounded by bisection
    for text in (_prose(200) + " ." * 32000, _prose(200) + CYCLE_228 * 280):
        t = time.perf_counter()
        out = repetition.truncate_server_loop(text)
        assert time.perf_counter() - t < 1.0
        assert len(out) < len(_prose(200)) + 2 * len(CYCLE_228) + 2


def test_unit_beyond_the_server_limit_is_kept_whole():
    unit = _prose(200, seed=5)[:repetition.SERVER_LOOP_MAX_UNIT + 50]
    text = "Head. " + unit * 4
    assert repetition.truncate_server_loop(text) == text.strip()


def test_unit_limit_is_inclusive():
    for size, cut in ((repetition.SERVER_LOOP_MAX_UNIT, True),
                      (repetition.SERVER_LOOP_MAX_UNIT + 1, False)):
        unit = _prose(200, seed=11)[:size - 1] + "|"   # ends in a character that occurs once
        text = "Head. " + unit * 4
        out = repetition.truncate_server_loop(text)
        assert out == (("Head. " + unit * 2) if cut else text), size


def test_tail_search_matches_old_walk_for_short_units():
    # the bisected run search finds the same (start, period) as walking back
    # character by character, which is what the old code did
    def walk(text, max_unit):
        t = text.rstrip()
        best = None
        for period in range(1, min(max_unit, len(t) // 3) + 1):
            start = len(t) - period
            while start > 0 and t[start - 1] == t[start - 1 + period]:
                start -= 1
            if len(t) - start >= max(3 * period, 6) and (best is None or start < best[0]):
                best = (start, period)
                if start == 0:
                    break
        return best

    rnd = random.Random(7)
    for _ in range(5000):
        alpha = rnd.choice(["ab", "abc", "ab .", "abcdefgh "])
        pre = "".join(rnd.choice(alpha) for _ in range(rnd.randint(0, 30)))
        unit = "".join(rnd.choice(alpha) for _ in range(rnd.randint(1, 12)))
        text = pre + unit * rnd.randint(0, 8) + unit[:rnd.randint(0, len(unit))]
        assert repetition._server_tail(text, max_unit=200) == walk(text, 200), text


# --- a chunked_partial region with one looping band --------------------------

class _Resp:
    status_code = 200
    text = ""

    def __init__(self, content, finish):
        self.content, self.finish = content, finish

    def raise_for_status(self):
        pass

    def json(self):
        return {"choices": [{"message": {"content": self.content}, "finish_reason": self.finish}]}


class _Client:
    def __init__(self, replies):
        self.replies = list(replies)

    def post(self, url, headers=None, json=None):
        return _Resp(*self.replies.pop(0))


def _recognizer(replies):
    rec = OpenAiCompatRecognizer(model="m", api_key="k", max_retries=0)
    rec._client = _Client(replies)
    return rec


def _region(h):
    return Region(bbox=BBox(0, 0, 300, h), image=Image.new("RGB", (300, h), "white"),
                  label="plain_text", text="", status="ok")


TOP = "IN THE SUPERIOR COURT OF THE State of Washington, for King County."
LOOP_BAND = "You and each of you are hereby notified, " + CYCLE_SEATTLE * 32 + CYCLE_SEATTLE[:90]
BOTTOM = "GEO. M. HOLLOWAY, Clerk. By EARLE K. JENNER, Deputy Clerk."


def _banded(replies):
    """A 900-px region read in two bands (band_tall_regions): _join_bands."""
    pipe = Pipeline(detector=None, recognizer=_recognizer(replies), output="text",
                    band_tall_regions=500, chunk_overlap=0, layout_processing=False,
                    residual_ocr=False, short_read_check=False, region_dedup=False)
    layout = PageLayout(image=Image.new("RGB", (300, 900)), regions=[_region(900)],
                        width=300, height=900)
    pipe.detector = type("D", (Detector,), {"detect": lambda self, img: layout})()
    (region,) = pipe.analyze(Image.new("RGB", (300, 900))).regions
    return region


def test_banded_region_with_a_server_stopped_band_keeps_two_units():
    region = _banded([(TOP, "stop"), (LOOP_BAND, "repetition")])
    assert region.status == "chunked_partial"
    assert TOP in region.text
    assert region.text.count("herder described real property") == 2


def test_banded_region_with_a_token_limit_band_is_cut_too():
    # the library's own detector (finish "length"): truncate_runaway, not the
    # server path, also cuts the band before it is stitched
    region = _banded([(TOP, "stop"), (LOOP_BAND, "length")])
    assert region.status == "chunked_partial"
    assert TOP in region.text
    assert "You and each of you are hereby notified," in region.text  # the band isn't dropped
    assert 1 <= region.text.count("herder described real property") <= 2


def test_chunked_region_with_a_server_stopped_band_keeps_two_units():
    """A 1200-px region that looped whole is re-read in three bands
    (chunk_tall_regions): _merge_bands."""
    pipe = Pipeline(detector=None, recognizer=_recognizer(
        [(TOP, "stop"), (LOOP_BAND, "repetition"), (BOTTOM, "stop")]), output="text",
        chunk_tall_regions=True, chunk_height=500, chunk_overlap=0)
    region = _region(1200)
    region.status, region.text = "repetition", LOOP_BAND
    (out,) = pipe._chunk_regions([region])
    assert out.status == "chunked_partial"
    assert TOP in out.text and BOTTOM in out.text
    assert out.text.count("herder described real property") == 2
