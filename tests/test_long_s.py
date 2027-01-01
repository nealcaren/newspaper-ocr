"""The old long s read as f ("fuch"), put back as s on pages that show it, and only there."""
from types import SimpleNamespace

import pytest
from PIL import Image

pytest.importorskip("wordfreq")
from newspaper_ocr import long_s as L, profiles as P, verdict as V
from newspaper_ocr.models import BBox, PageLayout, Region
from newspaper_ocr.pipeline import Pipeline
from newspaper_ocr.recognizers.base import RegionRecognizer

OLD = "The Houfe met on the firft day of the month, and a large affortment of goods was prefent."


def fixed(text, page=OLD):
    return L.fix_page({0: page, 1: text}).get(1, text)


def test_words_that_are_none_as_read():
    assert L.fix_page({0: OLD}) == {
        0: "The House met on the first day of the month, and a large assortment of goods was present."}
    assert fixed("for the bufinefs of Mr. Rofs, efq; fuch lofs") == "for the business of Mr. Ross, esq; such loss"


def test_words_either_way_need_their_neighbours():
    assert fixed("To be fold by the printer, at the fame time") == "To be sold by the printer, at the same time"
    for real in ("a fold of sheep", "his fame and fortune", "they found the fort", "if the crops fail again",
                 "five fine feather beds", "the wife of the chief", "a safe and sound roof"):
        assert fixed(real) == real


def test_never_a_capital_a_final_f_or_a_name():
    for real in ("FIRFT", "Fifh", "half of the roof", "Jefferson and Suffolk", "the forenoon"):
        assert fixed(real).endswith("f") == real.endswith("f") and fixed(real)[0] == real[0]
    assert fixed("Jefferson of Suffolk, the forenoon") == "Jefferson of Suffolk, the forenoon"
    assert fixed("FIRFT") == "FIRFT"


def test_other_pages_stay_as_they_are():
    later = "To be fold by the printer, at the fame time; a fack of flour"
    assert L.fix_page({0: later}) == {} and L.fix_page({0: later + " and an affortment"}) == {}     # one word only
    assert L.fix_page({0: later + " affortment, affortment"}) == {}
    for dialect in ("the fauces were seen from the rooft", "he fales at his profe-shun of the law"):
        assert L.fix_page({0: dialect}) == {}                          # two, neither of them long
    assert L.fix_page({0: "the fauces were seen from the rooft, and the refort"}) != {}
    assert L.fix_page({0: "a sugar sifter of the old kind and two ash sifters"}) == {}        # one word, and its plural
    assert L.fix_page({}) == {} and L.fix_page({0: None, 1: ""}) == {}


def test_other_languages_are_left_alone():
    german = "Der Kaifer und die Kaiferin waren mit dem Profeffor auf der Reife, und das Waffer war nicht gut"
    assert L.fix_page({0: german}) == {}
    assert fixed(german) == german
    assert L.fix_page({0: german, 1: "Wafhington, Bofton, Maffachufetts"}) == {}


def test_text_around_the_words_is_kept():
    assert fixed("  fuch\n\n| lofs |\tpaft—  ") == "  such\n\n| loss |\tpast—  "


def test_in_a_profile_the_read_is_kept():
    def reads():
        return {(0, 0): SimpleNamespace(text=OLD, flags=[]), (0, 1): SimpleNamespace(text="A new roof", flags=[])}
    r = reads()
    V.before_words([], r, long_s=True)
    assert r[0, 0].text.startswith("The House met") and r[0, 0].raw_text == OLD and r[0, 0].fixes == ["long_s"]
    assert not hasattr(r[0, 1], "fixes")
    r = reads()
    V.before_words([], r)
    assert r[0, 0].text == OLD
    for name in P.PROFILES:
        assert P.get(name).long_s and P.get(name, long_s=False).settings()["changed"] == {"long_s": False}


class _Reader(RegionRecognizer):
    def recognize(self, region):
        region.text = OLD
        return region


class _Det:
    def detect(self, image):
        return PageLayout(image=image, width=900, height=900, regions=[
            Region(bbox=BBox(50, 50, 850, 850), image=image.crop((50, 50, 850, 850)), label="text", id="r0")])


@pytest.mark.parametrize("words", [False, True])
def test_in_the_page_command(words):
    page = Image.effect_noise((900, 900), 90).convert("RGB")
    kw = dict(detector=_Det(), recognizer=_Reader(), layout_processing=False, residual_ocr=False, short_read_check=False,
              word_geometry=(lambda image: []) if words else None)
    on, = Pipeline(**kw).analyze(page).regions
    off, = Pipeline(**kw, long_s=False).analyze(page).regions
    assert "House met on the first" in on.text and off.text == OLD
    if words:
        assert [w.text for ln in on.lines for w in ln.words][:2] == ["The", "House"]
