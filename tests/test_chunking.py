"""Tests for vertical chunking helpers."""

import pytest

from newspaper_ocr import chunking


class TestChunkSpans:
    def test_short_region_is_a_single_span(self):
        assert chunking.chunk_spans(400, chunk_height=500) == [(0, 400)]
        assert chunking.chunk_spans(500, chunk_height=500) == [(0, 500)]

    def test_tall_region_splits_with_overlap(self):
        spans = chunking.chunk_spans(1200, chunk_height=500, overlap=50)
        # bands: 0-500, 450-950, 900-1200
        assert spans == [(0, 500), (450, 950), (900, 1200)]

    def test_spans_cover_full_height_and_end_exactly(self):
        spans = chunking.chunk_spans(1337, chunk_height=500, overlap=50)
        assert spans[0][0] == 0
        assert spans[-1][1] == 1337
        # consecutive bands overlap by exactly `overlap`
        for (a0, a1), (b0, b1) in zip(spans, spans[1:]):
            assert a1 - b0 == 50

    def test_overlap_not_smaller_than_chunk_height_does_not_hang(self):
        # overlap >= chunk_height would make y never advance; it must be clamped.
        spans = chunking.chunk_spans(1000, chunk_height=100, overlap=100)
        assert spans[0] == (0, 100)
        assert spans[-1][1] == 1000
        starts = [s for s, _ in spans]
        assert starts == sorted(starts)
        assert len(set(starts)) == len(starts)  # strictly advancing, finite


class TestMergeChunkTexts:
    def test_empty(self):
        assert chunking.merge_chunk_texts([]) == ""

    def test_single(self):
        assert chunking.merge_chunk_texts(["hello world"]) == "hello world"

    def test_overlap_is_deduplicated(self):
        # end of chunk A repeats at the start of chunk B
        a = "the quick brown fox jumps over the lazy dog"
        b = "over the lazy dog and then went to sleep"
        merged = chunking.merge_chunk_texts([a, b])
        assert merged == "the quick brown fox jumps over the lazy dog and then went to sleep"
        assert merged.count("over the lazy dog") == 1

    def test_no_overlap_joins_with_newline(self):
        merged = chunking.merge_chunk_texts(["first paragraph here", "totally different second"])
        assert merged == "first paragraph here\ntotally different second"


def test_a_heading_repeated_above_the_seam_is_not_the_overlap():
    """Codex review of #65: the next band's opening found earlier in the result
    used to splice there and drop the unique paragraph after it."""
    out = chunking.merge_chunk_texts(["PUBLIC NOTICE\nUnique paragraph here", "PUBLIC NOTICE\nMore text"])
    assert "Unique paragraph here" in out and "More text" in out


def test_a_near_seam_match_still_splices():
    a = "the sheriff arrived at noon and the crowd dispersed quickly."
    b = "the crowd dispersed quickly. Later that evening"
    out = chunking.merge_chunk_texts([a + " ", b])
    assert out.count("the crowd dispersed quickly") == 1 and out.endswith("Later that evening")


def test_entries_that_differ_only_in_a_number_are_both_kept():
    """Codex round 2: a 13-char head matched 7 chars before the seam."""
    out = chunking.merge_chunk_texts(["PUBLIC NOTICE\nLot 12", "PUBLIC NOTICE\nLot 13"])
    assert "Lot 12" in out and "Lot 13" in out


def test_a_misread_that_would_use_up_the_previous_chunk_keeps_both():
    """Round 2 merged these; since round 5 a fuzzy match may not consume the
    whole previous chunk (a short entry would vanish into a lookalike). Real
    bands are far longer than their overlap, so this only costs a duplicate."""
    a, b = "They arrived at the station before sunrise.", "They arrived at the statlon before sunrise. Next day"
    assert chunking.merge_chunk_texts([a, b]) == a + "\n" + b


class TestSeamsAreLineLevel:
    """Codex round 3: only lines in the pixel overlap may be merged."""

    def test_no_pixel_overlap_keeps_everything(self):
        out = chunking.merge_chunk_texts(["John Smith & Co., grocers", "John Smyth & Co., grocers"],
                                         overlap_px=0)
        assert "Smith" in out and "Smyth" in out

    def test_the_overlapped_line_read_two_ways_is_kept_once(self):
        out = chunking.merge_chunk_texts(["Wholesale dealers\nJohn Smith & Co., grocers",
                                          "John Smyth & Co., grocers\nPeter Brown, druggist"],
                                         overlap_px=60, heights=[500, 500])
        assert out.count("& Co., grocers") == 1 and out.startswith("Wholesale") and out.endswith("druggist")

    @pytest.mark.parametrize("a,b", [
        ("12 Main Street, wholesale grocers", "13 Main Street, wholesale grocers"),
        ("The evening edition is now on sale", "The morning edition is now on sale"),
        ("PUBLIC NOTICE\nLot 12", "PUBLIC NOTICE\nLot 13"),
        ("PUBLIC NOTICE\nUnique paragraph here", "PUBLIC NOTICE\nMore text"),
    ])
    def test_different_entries_are_both_kept(self, a, b):
        out = chunking.merge_chunk_texts([a, b], overlap_px=60, heights=[500, 500])
        assert out == a + "\n" + b

    def test_a_short_fuzzy_seam_that_would_use_up_the_previous_chunk_keeps_both(self):
        out = chunking.merge_chunk_texts(["At the station today", "At the statlon today and more"])
        assert out == "At the station today\nAt the statlon today and more"

    def test_only_the_overlap_lines_are_compared(self):
        """A repeat further back than the overlap is a different entry."""
        prev = "\n".join(["John Smith & Co., grocers"] + [f"Entry number {i} here" for i in range(8)])
        out = chunking.merge_chunk_texts([prev, "John Smyth & Co., grocers\nmore"],
                                         overlap_px=20, heights=[450, 450])
        assert "Smith" in out and "Smyth" in out


class TestSeamsInParagraphs:
    """VLMs return a paragraph as one line: the overlap sits mid-line (round 3's
    line-level merge duplicated it on NewsBench), and digits anywhere in the
    aligned text must agree (Codex round 4)."""

    def test_a_hyphen_split_overlap_mid_paragraph_is_kept_once(self):
        prev = ("Politicians may talk to you about the cause of the war. But first put down the "
                "insurgents—first whip them, and then talk about the")
        nxt = ("gents-first whip them, and then talk about the cause, if you have nothing else "
               "to engage your attention.")
        out = chunking.merge_chunk_texts([prev, nxt], overlap_px=60, heights=[1000, 1000])
        assert out.count("whip them") == 1 and out.endswith("attention.") and "Politicians" in out

    def test_a_misread_in_a_mid_paragraph_overlap_is_kept_once(self):
        prev = "x " * 200 + "He has been the friend and correspondent of General Neal Dow, and has given a wide circulation in Great Britain to"
        nxt = "the friend and correspondent of General Near Dow, and has given a wide circulation in Great Britain to the letters sent"
        out = chunking.merge_chunk_texts([prev, nxt], overlap_px=60, heights=[1000, 1000])
        assert out.count("wide circulation") == 1 and out.endswith("letters sent")

    def test_an_exact_long_overlap_mid_paragraph_is_kept_once(self):
        shared = "and the committee resolved that the bridge be built at once, the cost to be met by a county levy of"
        prev = "y " * 300 + "At the meeting on Tuesday " + shared
        nxt = shared + " two mills on the dollar."
        out = chunking.merge_chunk_texts([prev, nxt], overlap_px=60, heights=[1000, 1000])
        assert out.count("county levy") == 1 and out.endswith("dollar.")

    def test_long_lines_that_differ_only_in_a_late_number_are_both_kept(self):
        common = "The following described property will be sold at public auction to the highest bidder for cash " * 2
        a, b = common + "Lot 12", common + "Lot 13"
        out = chunking.merge_chunk_texts(["Notices\n" + a, b + "\nMore notices"], overlap_px=60, heights=[500, 500])
        assert "Lot 12" in out and "Lot 13" in out

    def test_a_short_entry_isnt_swallowed_by_a_longer_one(self):
        out = chunking.merge_chunk_texts(["Entry for 12", "Entry for 123 Main Street"], overlap_px=60, heights=[500, 500])
        assert "Entry for 12\n" in out and "123 Main Street" in out

    def test_chunks_that_dont_overlap_are_joined_as_is(self):
        out = chunking.merge_chunk_texts(["John Smith & Co., grocers", "John Smyth & Co., grocers"],
                                         spans=[(0, 500), (900, 1400)])
        assert "Smith" in out and "Smyth" in out


class TestSeamsKeepBothWhenUnsure:
    """Codex round 5: four ways a seam lost text; each now keeps both copies."""

    def test_a_seam_never_reaches_back_past_the_previous_chunk(self):
        out = chunking.merge_chunk_texts(
            ["John Smith & Co., grocers", "PUBLIC NOTICE", "John Smyth & Co., grocers\nPUBLIC NOTICE\nmore"],
            spans=[(0, 500), (450, 950), (900, 1400)])
        assert "Smith" in out and "Smyth" in out

    def test_a_blank_middle_read_doesnt_open_a_path_either(self):
        out = chunking.merge_chunk_texts(["John Smith & Co., grocers", "  ", "John Smyth & Co., grocers"],
                                         spans=[(0, 500), (450, 950), (900, 1400)])
        assert "Smith" in out and "Smyth" in out

    @pytest.mark.parametrize("a,b", [
        ("John Smith & Co., grocers", "John Smyth & Co., grocers and bakers"),
        ("Lots 12\u201313 for sale", "Lots 12.13 for sale today"),
    ])
    def test_a_short_entry_isnt_swallowed_by_a_fuzzy_lookalike(self, a, b):
        out = chunking.merge_chunk_texts([a, b], overlap_px=60, heights=[500, 500])
        assert out == a + "\n" + b

    def test_a_cut_never_lands_inside_a_number(self):
        out = chunking.merge_chunk_texts(["112 Main Street", "12 Main Street, apt B"],
                                         overlap_px=60, heights=[500, 500])
        assert out == "112 Main Street\n12 Main Street, apt B"

    def test_repeated_copy_keeps_every_copy(self):
        p = "Buy our soap. "
        prev = "News of the day. " * 18 + p * 2
        nxt = p * 2 + "Today only."
        out = chunking.merge_chunk_texts([prev, nxt], overlap_px=60, heights=[500, 500])
        assert out.count("Buy our soap.") >= 3

    def test_repeated_directory_copy_with_a_misread_keeps_every_copy(self):
        e = "Smith & Co., grocers, 14 Bay St. "
        prev = "News of the day. " * 18 + e * 2
        nxt = e.replace("grocers", "grocera") + e + "Brown & Co."
        out = chunking.merge_chunk_texts([prev, nxt], overlap_px=60, heights=[500, 500])
        assert out.count("& Co., groc") >= 3

    def test_spans_must_match_texts(self):
        with pytest.raises(ValueError):
            chunking.merge_chunk_texts(["a", "b"], spans=[(0, 10)])


# How GLM-OCR read the ends of two bands of a New York Herald column (1873), an ad in the overlap each time.
_BEFORE = "WANTED, A GIRL TO COOK, WASH AND IRON; CALL AT 9 PEARL ST.\n" * 30


@pytest.mark.parametrize("upper, lower, joined", [
    ("232 EAST 22D ST., SEOOND FLOOR.\u2014A RESPECTABLE Protestant young woman as good plain cook; good reference.",   # capitals
     "232 EAST 22D ST., SEOOND FLOOR.-A RESpectable Protestant young woman as good plain cook; good reference.\nNEXT",
     "232 EAST 22D ST., SEOOND FLOOR.-A RESpectable Protestant young woman as good plain cook; good reference.\nNEXT"),
    ("117 WEST 24TH ST., REAR, FIRST FLOOR.\u2014A respectable young girl to do general housework in",                 # a hyphen
     "117 WEST 24TH ST., REAR, FIRST FLOOR.\u2014A RE-spectable young girl to do general housework in a small family.",
     "117 WEST 24TH ST., REAR, FIRST FLOOR.\u2014A RE-spectable young girl to do general housework in a small family."),
    ("WANTED\u2014BY AN AMERICAN WIDOW, SITUATION as housekeeper, in a widower's family preferred; or would do general "  # long
     "housework in a small family; would go for low wages where she could have her boy, aged 10 years, with her; good "
     "seamstress. Address Mrs. C.",
     "as housekeeper, in a widower's family preferred; or woul do general housework in a small family; would go for low "
     "wages where she could have her boy, aged 10 years, with her; good seamstress. Address Mrs. C. YOUNG, Brooklyn.",
     "WANTED\u2014BY AN AMERICAN WIDOW, SITUATION as housekeeper, in a widower's family preferred; or woul do general "
     "housework in a small family; would go for low wages where she could have her boy, aged 10 years, with her; good "
     "seamstress. Address Mrs. C. YOUNG, Brooklyn."),
])
def test_an_ad_read_twice_at_a_join_is_kept_once(upper, lower, joined):
    after = "\n" + "SITUATION WANTED BY A COACHMAN; SOBER; CALL AT 12 OAK ST.\n" * 30
    got = chunking.merge_chunk_texts([_BEFORE + upper, lower + after], spans=[(0, 1000), (940, 1940)], strict_window=160)
    assert got == _BEFORE + joined + after


def test_a_join_that_can_not_be_told_keeps_both():
    a = "130 WEST 19TH ST., BETWEEN 5TH AND 6TH avs., rear.\u2014A respectable girl as chambermaid; call for two days."
    b = "130 avs., rear.\u2014A respectable girl as chambermaid; call for two days."
    assert chunking.merge_chunk_texts([_BEFORE + a, b], spans=[(0, 1000), (940, 1940)]) == _BEFORE + a + "\n" + b
    a, b = "SMITH, John, laborer, h 14 Oak.", "SMITH, Jane, laborer, h 14 Oak."          # two people
    assert chunking.merge_chunk_texts([_BEFORE + a, b], spans=[(0, 1000), (940, 1940)]) == _BEFORE + a + "\n" + b


def _join(a, b):
    return chunking.merge_chunk_texts([_BEFORE + a, b], spans=[(0, 1000), (940, 1940)], strict_window=160)[len(_BEFORE):]


@pytest.mark.parametrize("a, b", [
    ("THE SENATE CAUCUS.", "The Senate caucus met last night and named Mr. Hill."),               # a heading, its story
    ("do do do do do", "do do do do do"),                                                         # ditto marks
])
def test_print_that_only_looks_alike_is_kept(a, b):
    assert _join(a, b) == a + "\n" + b


def test_a_cut_falls_at_the_next_bands_first_letters():
    a = "A. Smith, grocer, sells the best teas, coffees and sugars at the lowest prices in town"
    b = "B" + a[1:]                                                          # not "AB. Smith": two entries
    assert chunking.merge_chunk_texts([a, b], spans=[(0, 1000), (940, 1940)], strict_window=160) == a + "\n" + b
    assert _join(a, b.upper()) == a + "\n" + b.upper()


def test_a_short_overlap_is_found_beside_longer_copy_further_back():
    copy = "FURNISHED ROOMS TO LET TO GENTLEMEN ONLY, WITH OR WITHOUT BOARD; REFERENCES EXCHANGED; TERMS LOW."
    a = copy + "\n" + "Lost, a black and tan dog; finder will be paid by bringing it to the druggist at the corner. " * 2
    b = "LAUNDRESSES, &c.\n" + copy + " Apply at 12 Oak."
    assert _join(a + "\nLAUNDRESSES, &c.", b) == a + "\n" + b


_NOTICE = ("ness carried on at 3{}, Carrick-street, Ayr, by the late firm of Brown & Son, bootmakers, has been taken over by "
           "Mr. James Reid, who hopes by strict attention to merit a share of the public's support. {}")


def test_a_long_overlap_with_one_digit_misread_is_kept_once():
    """The lower band's edge cuts its first line, so the upper band's digit stays."""
    a, b = "Notice. The busi" + _NOTICE.format(3, "Repairs"), _NOTICE.format(5, "Repairs promptly done.")
    assert _join(a, b) == "Notice. The busi" + _NOTICE.format(3, "Repairs promptly done.")


def test_a_digit_near_the_upper_bands_edge_is_the_lower_bands():
    text = ("Reid, who hopes by strict attention to merit a share of the public's support, begs to say that all repairs are "
            "promptly done at lowest prices. Telephone 4{}")
    assert _join("Mr. James " + text.format(3), text.format("8. Open late.")) == "Mr. James " + text.format("8. Open late.")


@pytest.mark.parametrize("a, b", [
    ("Lot 12, a brick dwelling of six rooms on Oak street", "Lot 13, a brick dwelling of six rooms on Oak street"),    # short
    (_NOTICE.format(3, "Repairs 14"), _NOTICE.format(5, "Repairs 17")),                                              # two digits
    (_NOTICE.format(3, "Repairs"), _NOTICE.format("", "Repairs")),                                                  # a digit short
])
def test_other_numbers_keep_both(a, b):
    assert _join(a, b) == a + "\n" + b


_LOT = ("Lot 1{}, a brick dwelling of six rooms on Oak Street, with a garden, stable and carriage house, to be sold on "
        "Monday at the Court House door.")


@pytest.mark.parametrize("before, after", [("SALE.\n", "\nTerms cash."), ("SALE. ", " Terms cash."), ("SALE.\n", ""),
                                           ("SALE.\n\t", "\nTerms."), ("SALE.\n• ", "\nTerms."),
                                           ("SALE.—", "\nTerms.")])
def test_two_whole_entries_with_one_digit_apart_are_both_kept(before, after):
    a, b = _LOT.format(2), _LOT.format(3)
    assert len(a) >= chunking.SEAM_DIGIT_CHARS
    assert _join(before + a, b + after) == before + a + "\n" + b + after
    b = b.replace("six", "five")
    assert _join(before + a, b + after) == before + a + "\n" + b + after


def test_a_digit_on_the_upper_bands_cut_line_is_the_lower_bands():
    s = ("rms of sale.\nPrice ${} per dozen for these fine linen handkerchiefs, embroidered by hand and packed in handsome "
         "boxes ready for delivery")
    a, b = "SALE\nTe" + s.format(3), s.format(5) + " to any address.\nORDER NOW"
    assert _join(a, b) == "SALE\nTe" + b
    b = b.replace("sale.\n", "sale. ")                                    # the line break in one read only
    assert _join(a, b) == "SALE\nTe" + b
