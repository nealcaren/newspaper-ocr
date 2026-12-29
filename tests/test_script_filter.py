"""Tests for dropping CJK hallucinations on Latin-script pages."""

from __future__ import annotations

from PIL import Image

from newspaper_ocr.models import BBox, PageLayout, Region
from newspaper_ocr.script_filter import drop_cjk_hallucinations


def _layout(*texts):
    regions = [Region(bbox=BBox(0, 10 * i, 100, 10 * i + 10), image=None, label="text", text=t)
               for i, t in enumerate(texts)]
    return PageLayout(image=Image.new("RGB", (100, 100)), regions=regions)


STORY = "The Afro-American Council met in Washington on Tuesday evening."


def test_mostly_cjk_region_is_blanked():
    layout = drop_cjk_hallucinations(_layout(STORY, "(1)基因通过控制 通过控制", "信"))
    texts = [r.text for r in layout.regions]
    assert texts == [STORY, "", ""]
    assert [r.status for r in layout.regions] == ["ok", "hallucination", "hallucination"]
    assert layout.regions[1].text_primary == "(1)基因通过控制 通过控制"


def test_stray_cjk_in_latin_text_is_stripped():
    layout = drop_cjk_hallucinations(_layout(STORY, "Mr. Fortune 表 spoke at length tonight."))
    assert layout.regions[1].text == "Mr. Fortune spoke at length tonight."
    assert layout.regions[1].status == "ok"


def test_cjk_page_is_left_alone():
    layout = drop_cjk_hallucinations(_layout("基因通过控制蛋白质的合成", "表 Table 1"))
    assert [r.text for r in layout.regions] == ["基因通过控制蛋白质的合成", "表 Table 1"]


def test_latin_page_without_cjk_is_unchanged():
    layout = drop_cjk_hallucinations(_layout(STORY, "Café prices, 5¢."))
    assert [r.text for r in layout.regions] == [STORY, "Café prices, 5¢."]
    assert all(r.text_primary == "" for r in layout.regions)


# --- other scripts (DP cleanup) ---------------------------------------------

from newspaper_ocr.script_filter import (  # noqa: E402
    drop_foreign_hallucinations, fix_homoglyphs, strip_foreign, stray_foreign_regions)


import pytest  # noqa: E402


@pytest.mark.parametrize("text", [
    "النادي الثقافي",    # Arabic
    "א. מ. מ. מ. מ.",                                    # Hebrew
    "প্রতিষ্ঠান",                # Bengali
    "เปลล์",                                              # Thai
    "ག་",                                                                # Tibetan
    "привет",                                        # Cyrillic
    "��",                                                                # U+FFFD
    "٦٨",                                                                # Arabic-Indic digits
])
def test_a_region_in_another_script_is_blanked(text):
    layout = drop_foreign_hallucinations(_layout(STORY, text))
    assert layout.regions[1].text == "" and layout.regions[1].status == "hallucination"
    assert layout.regions[1].text_primary == text


@pytest.mark.parametrize("text,clean", [
    ("so far as theிரupper is to be", "so far as theupper is to be"),            # Tamil
    ("R. J. Roberts 225 Cutག་ Grove Ave., Chicago", "R. J. Roberts 225 Cut Grove Ave., Chicago"),
    ("the home of the Allग, the ballroom.", "the home of the All, the ballroom."),     # Devanagari
    ("Mrs. L�s Baxter Harris of Jersey City", "Mrs. Ls Baxter Harris of Jersey City"),
    ("a quite of�aryness here", "a quite ofaryness here"),
])
def test_a_stray_fragment_is_stripped(text, clean):
    layout = drop_foreign_hallucinations(_layout(STORY, text))
    assert layout.regions[1].text == clean and layout.regions[1].status == "ok"


def test_greek_letter_societies_survive():
    """The Black press prints fraternity and sorority names in Greek."""
    texts = ["ΑΦΑ",                                     # ΑΦΑ
             "The ΚΑΨ dance was held at the hall.",     # ΚΑΨ
             "ΔΣΘ Sorority",                             # ΔΣΘ
             "Members of ΑΚΑ met 草 Tuesday."]       # with a stray CJK char
    layout = drop_foreign_hallucinations(_layout(STORY, *texts))
    assert [r.text for r in layout.regions] == [
        STORY, "ΑΦΑ", "The ΚΑΨ dance was held at the hall.",
        "ΔΣΘ Sorority", "Members of ΑΚΑ met Tuesday."]
    assert [r.status for r in layout.regions] == ["ok"] * 5


def test_a_greek_only_page_region_is_not_foreign():
    assert not stray_foreign_regions(_layout(STORY, "ΑΦΑ ΔΣΘ"))


def test_cyrillic_look_alikes_inside_latin_words_become_latin():
    # GLM wrote "nthе" with a Cyrillic "е": stripping would leave "nth"
    assert fix_homoglyphs("on nthе social") == "on nthe social"
    assert fix_homoglyphs("привет") == "привет"
    layout = drop_foreign_hallucinations(_layout(STORY, "lectures on nthе social background"))
    assert layout.regions[1].text == "lectures on nthe social background"
    # a region whose only foreign letters were look-alikes needs no re-read
    assert not stray_foreign_regions(_layout(STORY, "lectures on nthе social background"))


def test_stripping_keeps_tabs():
    assert strip_foreign("\tPrice\t草\t$5") == "\tPrice\t\t$5"
    assert strip_foreign("Steam  草  boats") == "Steam boats"


@pytest.mark.parametrize("texts", [
    ("النادي الثقافي العربي",
     "Page 2"),
    ("привет мир друзья", "No. 4"),
])
def test_a_page_in_another_script_is_left_alone(texts):
    layout = drop_foreign_hallucinations(_layout(*texts))
    assert [r.text for r in layout.regions] == list(texts)


def test_stray_regions_cover_other_scripts():
    layout = _layout(STORY, "so far as theிரupper is to be", "א. מ. מ.")
    assert stray_foreign_regions(layout) == [layout.regions[1]]


def test_an_ideographic_space_is_a_space():
    # gpt-6-luna pads a dateline with U+3000; removing it glued "floor.Oct."
    text = "street, lower floor.\u3000\u3000\u3000Oct. 7. \u8349"
    assert strip_foreign(text) == "street, lower floor. Oct. 7."
    # on its own it isn't foreign script
    assert not stray_foreign_regions(_layout(STORY, "lower floor.\u3000\u3000Oct. 7."))


# --- Codex review of the wider filter ---------------------------------------


def test_a_greek_name_with_a_stray_character_is_not_blanked():
    layout = drop_foreign_hallucinations(_layout(STORY, "\u0391\u03a6\u0391\ufffd"))
    assert layout.regions[1].text == "\u0391\u03a6\u0391" and layout.regions[1].status == "ok"


def test_look_alikes_are_fixed_before_the_page_count():
    # "Sаlе" (Cyrillic а, е): two foreign, two Latin before fixing
    layout = drop_foreign_hallucinations(_layout("S\u0430l\u0435 today"))
    assert layout.regions[0].text == "Sale today"


def test_a_multiword_fragment_and_bidi_marks_go_whole():
    text = "The morning \u200f\u0627\u0644\u0646\u0627\u062f\u064a \u0627\u0644\u062b\u0642\u0627\u0641\u064a\u200f came early on Monday."
    assert strip_foreign(text) == "The morning came early on Monday."


def test_old_keyword_arguments_still_work():
    from newspaper_ocr.script_filter import drop_cjk_hallucinations, is_mostly_cjk, stray_cjk_regions
    assert is_mostly_cjk("\u8349 ab", region_cjk_max=0.3)
    assert stray_cjk_regions(_layout(STORY), region_cjk_max=0.3) == []
    drop_cjk_hallucinations(_layout(STORY), region_cjk_max=0.3)


# --- which scripts are foreign (foreign_scripts / scripts=) ------------------

from newspaper_ocr.script_filter import (  # noqa: E402
    ALL, SCRIPTS, is_mostly_foreign, resolve_scripts)

YIDDISH = "די פארווערטס"   # די פארווערטס
RUSSIAN = ("Новое Русское "
           "Слово")                                     # Новое Русское Слово


@pytest.mark.parametrize("spec,expected", [
    ("all", ALL), (True, ALL), ("ALL", ALL),
    ("cjk", frozenset({"cjk"})),
    ("none", frozenset()), (None, frozenset()), (False, frozenset()), ([], frozenset()),
    ({"cjk", "arabic"}, frozenset({"cjk", "arabic"})),
    (["cjk", "replacement"], frozenset({"cjk", "replacement"})),
    ("hebrew", frozenset({"hebrew"})),
])
def test_resolve_scripts(spec, expected):
    assert resolve_scripts(spec) == expected


@pytest.mark.parametrize("spec", ["latin", "greek", ["cjk", "klingon"], 3, [None]])
def test_resolve_scripts_rejects_unknown_names(spec):
    with pytest.raises(ValueError):
        resolve_scripts(spec)


def test_presets_name_real_scripts():
    assert ALL == frozenset(SCRIPTS) and "cjk" in SCRIPTS and "cyrillic" in SCRIPTS


def test_cjk_setting_keeps_hebrew_and_cyrillic_but_still_drops_cjk():
    """A paper that prints Yiddish or Russian (or an English page with such an
    ad) runs with "cjk": those lines stay, invented CJK still goes."""
    layout = drop_foreign_hallucinations(
        _layout(STORY, YIDDISH, RUSSIAN, "(1)基因通过控制 通过控制", "Mr. Fortune 表 spoke."),
        scripts="cjk")
    assert [r.text for r in layout.regions] == [STORY, YIDDISH, RUSSIAN, "", "Mr. Fortune spoke."]
    assert [r.status for r in layout.regions] == ["ok", "ok", "ok", "hallucination", "ok"]
    assert layout.regions[1].text_primary == "" and layout.regions[2].text_primary == ""


def test_default_still_drops_hebrew_and_cyrillic():
    layout = drop_foreign_hallucinations(_layout(STORY, STORY, YIDDISH, RUSSIAN))
    assert [r.status for r in layout.regions] == ["ok", "ok", "hallucination", "hallucination"]


def test_non_foreign_script_counts_as_the_pages_own_letters():
    """On a Yiddish page run with "cjk", Hebrew outnumbers the stray CJK, so the
    CJK is stripped and the Hebrew line is not blanked for it."""
    page = _layout(YIDDISH + " " + YIDDISH, YIDDISH + " 表")
    layout = drop_foreign_hallucinations(page, scripts="cjk")
    assert [r.text for r in layout.regions] == [YIDDISH + " " + YIDDISH, YIDDISH]
    assert not is_mostly_foreign(YIDDISH + " 表", scripts="cjk")
    assert is_mostly_foreign(YIDDISH + " 表")


def test_none_setting_keeps_everything():
    texts = (STORY, YIDDISH, RUSSIAN, "(1)基因通过控制", "Mr. Fortune 表 spoke.",
             "nthе New York�")
    layout = drop_foreign_hallucinations(_layout(*texts), scripts="none")
    assert tuple(r.text for r in layout.regions) == texts
    assert stray_foreign_regions(_layout(*texts), scripts=None) == []
    assert strip_foreign("Mr. Fortune 表 spoke.", scripts=False) == "Mr. Fortune 表 spoke."


def test_a_set_of_scripts_picks_them_one_by_one():
    layout = drop_foreign_hallucinations(
        _layout(STORY, YIDDISH, "النادي الثقافي", "信"), scripts={"cjk", "arabic"})
    assert [r.status for r in layout.regions] == ["ok", "ok", "hallucination", "hallucination"]


def test_homoglyphs_are_fixed_only_when_cyrillic_is_foreign():
    word = "nthе"                       # Cyrillic е
    assert fix_homoglyphs(word) == "nthe"
    assert fix_homoglyphs(word, scripts="cjk") == word
    assert fix_homoglyphs(word, scripts={"cjk", "hebrew"}) == word
    assert fix_homoglyphs(word, scripts={"cyrillic"}) == "nthe"
    layout = drop_foreign_hallucinations(_layout(STORY, "Go to " + word + " 表 hall."),
                                         scripts="cjk")
    assert layout.regions[1].text == "Go to " + word + " hall."
    assert strip_foreign(word + " 表", scripts="cjk") == word


def test_cjk_setting_lists_only_cjk_strays():
    layout = _layout(STORY, "Mr. Fortune 表 spoke.", "Cutག་ Grove Ave.",
                     "the " + YIDDISH)
    assert [r.text for r in stray_foreign_regions(layout, scripts="cjk")] == [
        "Mr. Fortune 表 spoke."]


def test_a_region_with_print_in_it_keeps_its_words():
    from newspaper_ocr.verdict import foreign_fixes
    invented = "\u4ec0\u4e48\u662f\u533a\u5757\u94fe" * 6
    mixed = "Rev. Smith of Savannah will preach Sunday " + invented
    assert not is_mostly_foreign(mixed) and is_mostly_foreign(invented + " the of w1 x")
    assert is_mostly_foreign(invented + " word" * 9)                         # one word over and over isn't print
    assert is_mostly_foreign(invented + " Smith Savannah will preach")       # four words, then five
    assert not is_mostly_foreign(invented + " Smith Savannah will preach \u00c9t\u00e9")
    assert is_mostly_foreign(invented + " Smith Savannah will preach \u0161\u010d\u017e")
    page = {"a": mixed, "b": invented, "c": "The council met last night and voted bonds for the new bridge " * 3}
    assert foreign_fixes(page) == {"a": ("Rev. Smith of Savannah will preach Sunday", "foreign_strip"),
                                   "b": ("", "foreign_script")}
