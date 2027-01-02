"""The old long s read as f ("fuch"), put back as s on pages that show it, and only there."""
from types import SimpleNamespace

import pytest
from PIL import Image

pytest.importorskip("wordfreq")
from newspaper_ocr import long_s as L, profiles as P, verdict as V
from newspaper_ocr.models import BBox, Line, PageLayout, Region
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
                 "five fine feather beds", "the wife of the chief", "a safe and sound roof", "the fame of Washington"):
        assert fixed(real) == real


def test_neighbours_are_in_the_same_sentence():
    for real in ("They paid a fee. The charge was small.", "the 10 ft. ladder", "a fee\n\nthe charge"):
        assert fixed(real) == real


def test_never_a_capital_or_a_final_f_or_a_name():
    for real in ("FIRFT", "half of the roof", "Jefferson of Suffolk, the forenoon", "a flour sifter, in fine fettle"):
        assert fixed(real) == real
    assert fixed("Fifh") == "Fish" and fixed("Foft") == "Foft"


def test_other_pages_stay_as_they_are():
    later = "To be fold by the printer, at the fame time; a fack of flour"
    assert L.fix_page({0: later}) == {} and L.fix_page({0: later + " and an affortment"}) == {}     # one word only
    assert L.fix_page({0: later + " affortment, affortment"}) == {}
    for dialect in ("the fauces were seen from the rooft", "he fales at his profe-shun of the law"):
        assert L.fix_page({0: dialect}) == {}                          # two, neither of them long
    assert L.fix_page({0: "the fauces were seen from the rooft, and the refentment"}) != {}
    assert L.fix_page({0: "a sugar sifter of the old kind and two ash sifters"}) == {}        # one word, and its plural
    for real in ("The fizzling fireworks were half the fun. The band was in fine fettle.",
                 "The foundry needs a fettler for the fettling shop",
                 "Resift the flour even if it was resifted yesterday."):
        assert L.fix_page({0: real}) == {}
    assert L.fix_page({}) == {} and L.fix_page({0: None, 1: ""}) == {}


def test_other_languages_are_left_alone():
    german = "Der Kaifer und die Kaiferin waren mit dem Profeffor auf der Reife, und das Waffer war nicht gut"
    assert L.fix_page({0: german}) == {}
    assert fixed(german) == german
    assert L.fix_page({0: german, 1: "Wafhington, Bofton, Maffachufetts"}) == {}


def test_a_page_with_no_common_english_words_is_left_alone():
    for real in ("Grand confort, aucune fuite, refort, affortment", "Máximo confort. Últimas filas",
                 "Die maffe hond is bang voor liften. Hij blaft altijd."):
        assert L.fix_page({0: real}) == {}


def test_without_wordfreq_nothing_changes(monkeypatch):
    from newspaper_ocr import word_geometry
    monkeypatch.setattr(word_geometry, "has_wordfreq", lambda: False)
    r = {(0, 0): SimpleNamespace(text=OLD, flags=[])}
    V.before_words([], r, long_s=True)
    assert r[0, 0].text == OLD


def test_a_word_cut_at_a_line_end_is_one():
    assert fixed("fuch bufi-\nnefs and an affort-\n  ment") == "such busi-\nness and an assort-\n  ment"
    assert L.fix_page({0: "The gas-\nfed lamps and the short-\nlift crane"}) == {}
    assert L.fix_page({0: "The Houfe of Reprefentatives-", 1: "ADVERTISEMENTS"})[0] == "The House of Representatives-"
    for cut in ("-\n", "- ", "‐\n"):                                 # words cut at a line's end show nothing
        plain = f"The ef{cut}fects of the in{cut}fection, a con{cut}fession. The cafe is open all night."
        assert L.fix_page({0: plain}) == {}
        assert fixed(plain.split(" The cafe")[0]) == plain.split(" The cafe")[0]
    assert fixed("fuper-\nfine, refpect-\nfully") == "super-\nfine, respect-\nfully"
    for real in ("a gas-\nfed lamp", "a con-\nfession", "de-\nfeated", "the de-\nfense of the coun-\ntry", "his profe-\nssion"):
        assert fixed(real) == real


def test_a_hyphen_and_a_space_between_two_words():
    page = {0: "The Houfe of Reprefentatives- The bill was read a fecond time.", 1: "For the ufe of the public."}
    assert L.fix_page(page) == {0: "The House of Representatives- The bill was read a second time.",
                                1: "For the use of the public."}
    assert fixed("For fale- A large affortment") == "For sale- A large assortment"
    assert fixed("A well- furnifhed Houfe") == "A well- furnished House"
    assert fixed("bufi- nefs") == "busi- ness"
    assert fixed("The affortment at the Court- Houfe") == "The assortment at the Court- House"
    for text in ("The danger of re- in-\nfection.", "The plea was self- de-\nfense.", "The after- ef-\nfects of it"):
        assert fixed(text) == text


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


def _box(label, x0, y0, x1, y1):
    return SimpleNamespace(label=label, bbox=BBox(x0, y0, x1, y1))


def test_after_the_spill_trim_and_without_what_will_be_blanked():
    arts = [[_box("headline", 0, 0, 900, 60), _box("article", 0, 62, 900, 900)], [_box("article", 1000, 0, 1900, 900)]]
    r = {(0, 0): SimpleNamespace(text="NOTICE Let him fee", flags=[]),
         (0, 1): SimpleNamespace(text="Let him fee the goods.", flags=[]), (1, 0): SimpleNamespace(text=OLD, flags=[])}
    V.before_words(arts, r, trim_spill=True, long_s=True)
    assert r[0, 0].text == "NOTICE" and r[0, 1].text == "Let him see the goods."
    r = {(0, 0): SimpleNamespace(text="NOTICE The Houfe met", flags=[]),                    # the line read two ways
         (0, 1): SimpleNamespace(text="The House met on Monday.", flags=[]), (1, 0): SimpleNamespace(text=OLD, flags=[])}
    V.before_words(arts, r, trim_spill=True, long_s=True)
    assert r[0, 0].text == "NOTICE"
    r = {(0, 0): SimpleNamespace(text="MARKETS The price of beef", flags=[]),
         (0, 1): SimpleNamespace(text="The price of bees has risen.", flags=[]), (1, 0): SimpleNamespace(text=OLD, flags=[])}
    V.before_words(arts, r, trim_spill=True, long_s=True)
    assert r[0, 0].text == "MARKETS The price of beef"
    r[0, 1] = None                                                                          # a read that is missing
    V.before_words(arts, r, long_s=True)
    speck = [[_box("article", 0, 0, 2, 2), _box("article", 0, 100, 900, 900)]]
    r = {(0, 0): SimpleNamespace(text=OLD * 9, flags=[]), (0, 1): SimpleNamespace(text="The fun is over.", flags=[])}
    V.before_words(speck, r, long_s=True)
    assert r[0, 1].text == "The fun is over."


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


def _page(*regions):
    return PageLayout(image=None, width=900, height=900, regions=list(regions))


def _region(text, lines=()):
    return Region(bbox=BBox(0, 0, 900, 400), image=None, label="text", text=text, lines=list(lines))


def test_what_is_read_later_goes_by_the_page():
    """The census's regions and a picture's, read when the page's own misread words are corrected already."""
    pipe = Pipeline(detector=_Det(), recognizer=_Reader(), layout_processing=False, residual_ocr=False, short_read_check=False)
    later = "To be fold by the printer"
    assert pipe._fix_long_s(_page(_region(later))).regions[0].text == later
    assert pipe._fix_long_s(_page(_region(OLD))).regions[0].text != OLD
    assert pipe._fix_long_s(_page(_region(later))).regions[0].text == "To be sold by the printer"
    pipe._local.nested = True
    assert pipe._fix_long_s(_page(_region(later))).regions[0].text == "To be sold by the printer"
    pipe._local.has_long_s = False
    assert pipe._fix_long_s(_page(_region(OLD))).regions[0].text == OLD                 # a picture alone doesn't settle it
    pipe._local.nested = False
    pipe._fix_long_s(_page(_region(OLD)))
    pipe.recognizer.recognize = lambda region: setattr(region, "text", later) or region
    page = Image.effect_noise((900, 900), 90).convert("RGB")
    assert pipe.analyze(page).regions[0].text == later                                  # the next page is asked anew


def test_regions_with_words_of_their_own_stay():
    pipe = Pipeline(detector=_Det(), recognizer=_Reader(), residual_ocr=False, short_read_check=False)
    with_lines = _region(OLD, [Line(bbox=BBox(0, 0, 900, 40), image=None, text=OLD)])
    got = pipe._fix_long_s(_page(_region(OLD), with_lines)).regions
    later = pipe._fix_long_s(_page(_region("To be fold by the printer"), with_lines)).regions
    assert later[0].text == "To be sold by the printer" and later[1].text == OLD             # but they show the long s
    assert got[0].text != OLD and got[1].text == OLD == got[1].lines[0].text


def test_off_from_the_command_line(monkeypatch, tmp_path):
    from click.testing import CliRunner
    from newspaper_ocr import cli
    seen = {}

    def stop(*a, **kw):
        seen.update(kw)
        raise SystemExit
    from newspaper_ocr.recognizers import RECOGNIZERS
    monkeypatch.setattr(RECOGNIZERS, "get", lambda name: _Reader)
    monkeypatch.setattr(Pipeline, "from_profile", stop)
    monkeypatch.setattr(Pipeline, "__init__", stop)
    Image.new("L", (50, 50)).save(tmp_path / "p.png")
    (tmp_path / "batch").mkdir()
    CliRunner().invoke(cli.main, [str(tmp_path / "p.png"), "--profile", "newsprint-2026", "--no-long-s"])
    assert seen.pop("long_s") is False
    CliRunner().invoke(cli.main, [str(tmp_path / "p.png"), "--no-long-s"])
    assert seen.pop("long_s") is False
    CliRunner().invoke(cli.main, [str(tmp_path / "p.png")])
    assert seen.pop("long_s") is True
    for more in (["--profile", "ndnp-2026"], []):
        r = CliRunner().invoke(cli.ndnp, [str(tmp_path / "batch"), "--outdir", str(tmp_path / "out"), "--no-long-s", *more])
        assert seen.pop("long_s", None) is False, r.output
