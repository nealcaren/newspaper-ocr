"""The scheme's server reader (newspaper_ocr.recognizers.server): bands, the reply cap, strip re-reads, enlargement."""
import io

from PIL import Image

from newspaper_ocr.recognizers import server as R

LOOP = "the same words again " * 40


def _crop(w, h):
    buf = io.BytesIO()
    Image.new("L", (w, h), 255).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _no_gaps(w, h):
    """A crop with ink in every row, so that its bands overlap."""
    im = Image.new("L", (w, h), 230)
    im.putdata([20 if (x + y) % 9 < 3 else 230 for y in range(h) for x in range(w)])
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


class Fake(R.ServerReader):
    """A server that answers by the image's size: *answer(w, h, max_tokens)* -> (text, finish)."""

    def __init__(self, answer, **kw):
        super().__init__(**kw)
        self.answer, self.calls = answer, []

    def _post(self, body):
        url = body["messages"][0]["content"][0]["image_url"]["url"]
        import base64
        w, h = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).size
        self.calls.append((w, h, body["max_tokens"]))
        text, finish = self.answer(w, h, body["max_tokens"])
        if text is None:
            raise OSError("server down")
        return {"choices": [{"message": {"content": text}, "finish_reason": finish}]}


def test_reply_cap_by_area_and_retry():
    r = Fake(lambda w, h, m: ("short text", "stop"))
    assert r.max_tokens_for(_crop(100, 100)) == 250                  # 10,000 px / 40
    assert r.max_tokens_for(_crop(20, 20)) == 96                     # floor
    assert r.max_tokens_for(_crop(1000, 1000)) == 4096               # ceiling
    assert R.ServerReader(scale=2).max_tokens_for(_crop(200, 200)) == 250   # px as served, before enlargement
    # a read that hits the cap without looping is read again at 4096
    r = Fake(lambda w, h, m: ("a long honest list of prices and goods", "length" if m < 4096 else "stop"))
    out = r.read_all([_crop(100, 100)])
    assert out[0].text == "a long honest list of prices and goods" and out[0].flags == []
    assert [c[2] for c in r.calls] == [250, 4096]
    # a loop at the cap isn't retried at 4096
    r = Fake(lambda w, h, m: (LOOP, "length"))
    r.read_all([_crop(100, 100)])
    assert [c[2] for c in r.calls] == [250]


def test_bands_and_fence():
    r = Fake(lambda w, h, m: (f"```markdown\nband {h}\n```", "stop"))
    out = r.read_all([_crop(200, 900), _no_gaps(200, 2000)])
    assert out[0].text == "band 900"
    assert len([c for c in r.calls if c[1] < 2000]) == 1 + 3          # 2000 px: three 1000-px bands, 60 px overlap
    assert all(c[1] <= 1000 for c in r.calls)


def test_looping_band_is_reread_in_strips():
    # the whole band loops; its 250-px strips read cleanly
    r = Fake(lambda w, h, m: (LOOP, "stop") if h > 250 else (f"strip of {h}", "stop"))
    out = r.read_all([_crop(300, 600)])
    assert out[0].flags == ["reread:0"] and "strip of" in out[0].text and "same words" not in out[0].text
    # a strip that still loops is cut and flagged
    r = Fake(lambda w, h, m: (LOOP, "stop"))
    out = r.read_all([_crop(300, 600)])
    assert out[0].flags == ["repetition:0"] and len(out[0].text) < len(LOOP)
    # too short to split: the first read, cut
    r = Fake(lambda w, h, m: (LOOP, "stop"))
    out = r.read_all([_crop(300, 200)])
    assert out[0].flags == ["repetition:0"] and 0 < len(out[0].text) < len(LOOP)


class Stopping(Fake):
    """A server that ends a reply of more than 250 px, or any with *always*, as a loop when asked to."""

    def __init__(self, free, always=False, **kw):
        super().__init__(None, stop_loops=32, **kw)
        self.free, self.always = free, always

    def _post(self, body):
        self.answer = lambda w, h, m: (("No. 1 . . . . . .", "repetition") if "repetition_detection" in body
                                       and (h > 250 or self.always) else self.free(w, h, m))
        return super()._post(body)


def test_a_loop_the_server_stopped_is_reread():
    # stopped early, its text is too short for is_runaway: the finish reason tells
    assert not R.rep.is_runaway("No. 1 . . . . . .")
    out = Stopping(lambda w, h, m: (f"strip of {h}", "stop")).read_all([_crop(300, 600)])
    assert out[0].flags == ["reread:0"] and "strip of" in out[0].text and ". ." not in out[0].text


def test_print_that_looks_like_a_loop_is_read_without_the_stop():
    lineup = "Smith . . . . . left end, Jones . . . . . right end"
    for height, calls in ((200, 2), (600, None)):                    # too short to split; strips that are stopped too
        r = Stopping(lambda w, h, m: (lineup, "stop"), always=True)
        out = r.read_all([_crop(300, height)])
        assert out[0].flags == ["reread:0"] and "Jones" in out[0].text
        assert calls is None or len(r.calls) == calls
    # a real loop is still cut, and a failed read keeps what there was
    out = Stopping(lambda w, h, m: (LOOP, "stop"), always=True).read_all([_crop(300, 200)])
    assert out[0].flags == ["repetition:0"] and 0 < len(out[0].text) < len(LOOP)
    out = Stopping(lambda w, h, m: (None, None), always=True).read_all([_crop(300, 200)], max_error_share=1)
    assert out[0].flags == ["error:0", "repetition:0"] and out[0].text == "No. 1 . ."


class Strips(R.ServerReader):
    """Answers a 300x600 band and its three strips in order; the first strip is stopped, and *free* is its read without."""

    def __init__(self, free, **kw):
        super().__init__(stop_loops=32, concurrency=1, unsure=1.0, **kw)
        self.free, self.asked = free, []
        self.stopping = iter([("No. 1 . . . . . .", "repetition", -9.0), ("Row Alpha . . . . . .", "repetition", -4.0),
                              ("Row Beta", "stop", -0.25), ("Row Gamma", "stop", -0.5)])

    def _post(self, body):
        self.asked.append("repetition_detection" in body)
        text, finish, lp = next(self.stopping) if self.asked[-1] else self.free
        if text is None:
            raise OSError("server down")
        return {"choices": [{"message": {"content": text}, "finish_reason": finish,
                             "logprobs": {"content": [{"token": text or "x", "logprob": lp}]}}]}


def test_a_stopped_strip_is_read_without_the_stop():
    r = Strips(("Row Alpha to the end", "stop", -0.3))
    out = r.read_all([_crop(300, 600)])[0]
    assert out.text.split("\n") == ["Row Alpha to the end", "Row Beta", "Row Gamma"]
    assert out.flags == ["reread:0"] and out.doubt == 0.25           # of "Row Gamma", not of the stopped reads
    assert r.asked == [True, True, False, True, True]


def test_a_stopped_strip_is_never_dropped():
    # its read without the stop is empty, markup alone, or fails: the stopped one stays, cut, with its own doubt
    for free in ("", "---", r"$\ldots$", "```\n```", "<table><tr><td></td></tr></table>", None):
        r = Strips((free, "stop", -9.0))
        out = r.read_all([_crop(300, 600)], max_error_share=1)[0]
        assert out.text.split("\n") == ["Row Alpha . .", "Row Beta", "Row Gamma"] and out.flags[0] == "repetition:0"
        assert out.doubt == 0.5                                      # the stopped strip's, not its next read's
        assert r.asked == [True, True] + [False] * (2 if free is None else 1) + [True, True]


def test_a_read_without_the_stop_is_treated_as_if_there_were_no_stop():
    unit = ("The Negro next Tuesday will spit it out and the Negro next Wednesday will join him and place his hand on a "
            "ticket to the end of time. Both parties are always appealing to him for support of their own candidates. ")
    replies = [("May wheat 98 98 98 98", "stop"), (LOOP, "stop"), ("Lot 47 sold. " + unit * 20, "stop"),
               ("<table><tr><td>Albany</td><td>9.15</td></tr><tr><td>Buffalo . . . .</td></tr></table>", "stop"),
               ("$100 Preferred $87.50 " + " ".join(f"{i} National Biscuit Company pfd" for i in range(99)), "length")]
    for reply in replies:
        on = Stopping(lambda w, h, m: reply, always=True).read_all([_crop(300, 200)])[0]
        off = Fake(lambda w, h, m: reply).read_all([_crop(300, 200)])[0]
        assert on.text == off.text


def test_a_stopped_table_of_empty_cells_does_not_take_the_next_strip():
    empty = "<table><tr>" + "<td></td>" * 40 + "</tr></table>"
    r = Strips((empty, "stop", -0.3), plain=True)
    r.stopping = iter([("No. 1 . . . . . .", "repetition", -9.0), ("<table><tr>" + "<td></td>" * 31 + "<td></td", "repetition", -4.0),
                       ("Buffalo $8.00", "stop", -0.25), ("Troy $9.00", "stop", -0.5)])
    out = r.read_all([_crop(300, 600)])[0]
    assert "Buffalo $8.00" in out.text and "Troy $9.00" in out.text and "<td" not in out.text


def test_cut_markup_from_the_read_without_the_stop_does_not_take_the_next_strip():
    r = Strips(("<table><tr>" + "<td></td>" * 40 + "</td", "length", -9.0), plain=True)
    r.stopping = iter([("No. 1 . . . . . .", "repetition", -9.0), ("<td></td>" * 32, "repetition", -4.0),
                       ("Buffalo $8.00", "stop", -0.25), ("Troy $9.00", "stop", -0.5)])
    out = r.read_all([_crop(300, 600)])[0]
    assert "Buffalo $8.00" in out.text and "Troy $9.00" in out.text and "td" not in out.text
    assert out.flags == ["reread:0"] and out.doubt == 0.25 and r.asked[-2:] == [True, True]      # the band isn't read whole


def test_a_stopped_strip_without_words_goes_when_its_next_read_fails():
    r = Strips((None, "stop", -9.0), plain=True)
    r.stopping = iter([("No. 1 . . . . . .", "repetition", -9.0),
                       ("<table><tr>" + "<td></td>" * 31 + "<td></td", "repetition", -4.0),
                       ("Buffalo $8.00", "stop", -0.25), ("Troy $9.00", "stop", -0.5)])
    out = r.read_all([_crop(300, 600)], max_error_share=1)[0]
    assert out.text.split("\n") == ["Buffalo $8.00", "Troy $9.00"]
    assert out.flags == ["repetition:0"] and out.doubt == 0.25


def test_the_doubt_of_strips_that_are_not_kept_does_not_count():
    r = Strips(("Albany $5.00 Buffalo $8.00", "stop", -0.2))
    r.stopping = iter([("Albany . . . . . .", "repetition", -9.0), ("---", "stop", -5.0), ("---", "stop", -3.0),
                       ("---", "stop", -3.0)])
    out = r.read_all([_crop(300, 600)])[0]
    assert out.text == "Albany $5.00 Buffalo $8.00" and out.flags == ["reread:0"] and out.doubt == 0.05         # 0.2 over four words


def test_a_stopped_band_whose_strips_have_no_words_is_read_whole():
    class Blank(Fake):
        def _post(self, body):
            n = len(self.calls)
            self.answer = lambda *a: (("Albany . . . . . .", "repetition") if n == 0 else
                                      ("", "stop") if "repetition_detection" in body else ("Albany $5.00 Buffalo $8.00", "stop"))
            return super()._post(body)

    out = Blank(None, stop_loops=32, concurrency=1).read_all([_crop(300, 400)])[0]
    assert out.text == "Albany $5.00 Buffalo $8.00" and out.flags == ["reread:0"]


def test_a_stopped_band_whose_strips_have_no_words_stays():
    class Ruled(Fake):
        def _post(self, body):
            n = len(self.calls)
            self.answer = lambda *a: ("Albany Troy Utica . . . . . .", "repetition") if n == 0 else ("---", "stop")
            return super()._post(body)

    out = Ruled(None, stop_loops=32, concurrency=1).read_all([_crop(300, 400)])[0]
    assert out.text == "Albany Troy Utica . ." and out.flags == ["repetition:0"]


def test_a_repetition_nobody_asked_about_is_a_read_like_any_other():
    r = Fake(lambda w, h, m: ("Row Alpha . . . . . .", "repetition"))
    out = r.read_all([_crop(300, 600)])[0]
    assert out.text == "Row Alpha . . . . . ." and out.flags == [] and len(r.calls) == 1


def test_stop_loops_is_asked_for_only_when_set():
    seen = []

    class Bodies(Fake):
        def _post(self, body):
            seen.append(body.get("repetition_detection"))
            return super()._post(body)

    for n in (0, 32):
        Bodies(lambda w, h, m: ("fine", "stop"), stop_loops=n).read_all([_crop(100, 100)])
    assert seen == [None, {"max_pattern_size": 64, "min_pattern_size": 1, "min_count": 32}]


def test_errors_and_truncation():
    import pytest
    r = Fake(lambda w, h, m: (None, None))
    with pytest.raises(R.ServerFailing):                             # a dead server: no batch of empty reads
        r.read_all([_crop(100, 100)])
    assert len(r.calls) == 2                                         # one retry
    r = Fake(lambda w, h, m: (None, None) if w == 77 else ("fine", "stop"))
    out = r.read_all([_crop(77, 100)] + [_crop(100, 100)] * 20)      # 1 failure in 21: under 5%
    assert out[0].failed and out[0].text == "" and out[1].text == "fine"
    r = Fake(lambda w, h, m: ("cut off mid", "length"))
    out = r.read_all([_crop(1000, 900)])                             # cap already 4096: nothing to retry
    assert out[0].flags == ["truncated:0"]


def test_enlarged_crops():
    r = Fake(lambda w, h, m: ("text", "stop"), scale=2)
    r.read_all([_crop(100, 300), _no_gaps(100, 700)])
    assert sorted(c[:2] for c in r.calls) == [(200, 460), (200, 600), (200, 1000)]
    # enlarged twice; 700 px -> 1400 enlarged px, read in bands of enlarged px (1000, then 460 with the overlap)


def test_sizes_are_checked():
    import pytest
    for kw in (dict(band=0), dict(small=30), dict(scale=1.5)):
        with pytest.raises(ValueError):
            R.ServerReader(**kw)


def test_crop_and_implausible():
    page = Image.new("RGB", (500, 400), "black")
    c = Image.open(io.BytesIO(R.crop_jpeg(page, (100, 100, 200, 150), mask=[(90, 90, 150, 130)])))
    assert c.size == (124, 74) and c.mode == "L"                     # 12 px of page each side
    assert c.getpixel((5, 5)) > 200 and c.getpixel((100, 60)) < 50    # masked corner white, the rest as on the page
    assert R.crop_jpeg(page, (0, 0, 10, 10)) and Image.open(io.BytesIO(R.crop_jpeg(page, (0, 0, 10, 10)))).size == (22, 22)
    assert R.implausible("x" * 30, (0, 0, 5, 5))                      # 30 chars on 29x29 px (0.036/px): invented
    assert not R.implausible("x" * 19, (0, 0, 1, 1))                  # under 20 characters: kept
    assert not R.implausible("a real paragraph of text " * 4, (0, 0, 400, 100))


def test_a_long_overlap_is_found_from_the_bands_positions():
    """Over 160 characters printed in the overlap, one letter missed in the second read of it."""
    before = "\n".join(f"No. {i}, a parcel of land in the town of Hope, sold for taxes." for i in range(60))
    ad = ("WANTED, A SITUATION AS HOUSEKEEPER in a widower's family preferred; or would do general housework in a small "
          "family; would go for low wages where she could have her boy, aged 10 years, with her; good seamstress.")
    after = "\n".join(f"Lot {i}, a house and barn on the river road, to be let." for i in range(60))
    second = ad.replace("would do", "woul do")
    replies = {1000: f"{before}\n{ad}", 960: f"{second}\n{after}"}
    r = Fake(lambda w, h, m: (replies[h], "stop"))
    assert r.read_all([_no_gaps(400, 1900)])[0].text == f"{before}\n{second}\n{after}"


def test_bands_cut_between_lines_are_joined_without_an_overlap():
    r = Fake(lambda w, h, m: ("", "stop"))
    im = Image.new("L", (200, 1500), 230)
    for y in range(0, 1500, 20):
        im.paste(20, (14, y, 186, y + 12))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    crop = buf.getvalue()
    first, second = r.spans(crop)
    assert first.y1 == second.y0 and first.y1 < 1000
    assert [Image.open(io.BytesIO(b)).height for b in r.bands(crop)] == [first.y1, 1500 - first.y1]
    replies = {first.y1: "33, Carrick-street was then the impor-", 1500 - first.y1: "tant one"}
    r = Fake(lambda w, h, m: (replies[h], "stop"))
    assert r.read_all([crop])[0].text == "33, Carrick-street was then the important one"
    # the band above read badly: what it ends with isn't joined to the next one
    r = Fake(lambda w, h, m: (LOOP, "stop") if h == first.y1 else
             ("" if h < 250 else "impor-", "stop") if h <= 250 else ("tant one", "stop"))
    assert r.read_all([crop])[0].text.endswith("impor-\ntant one")
    # and so for the band below: its first strip came back empty
    r = Fake(lambda w, h, m: ("impor-", "stop") if h == first.y1 else (LOOP, "stop") if h > 250 else
             ("" if h == 250 else "tant one", "stop"))
    out = r.read_all([crop])[0]
    assert out.flags == ["reread:1"] and out.text == "impor-\ntant one"


def test_touching_bands_without_a_cut_are_not_run_on():
    r = Fake(lambda w, h, m: ("impor-" if h == 1000 else "tant one", "stop"), overlap=0)
    assert r.read_all([_no_gaps(200, 1500)])[0].text == "impor-\ntant one"
