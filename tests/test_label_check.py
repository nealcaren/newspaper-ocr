"""Article or ad, by the words in a box (check_labels)."""
import json

import numpy as np
import pytest
from PIL import Image

from newspaper_ocr import label_check as L
from newspaper_ocr import profiles as P
from newspaper_ocr import runner
from newspaper_ocr.crops import AD
from newspaper_ocr.models import BBox, Region
from newspaper_ocr.outputs import page_outputs
from newspaper_ocr.recognizers.server import Read
from newspaper_ocr.word_geometry import DetWord

NEWS = "The council met last night and voted bonds"
SALE = "Big sale of winter coats this week only"


def _file(path):
    """A small model: "sale" makes an ad, "council" an article."""
    text = lambda *t: np.frombuffer("\n".join(t).encode(), np.uint8)                                  # noqa: E731
    keys = lambda *t: np.array([L.key(x) for x in t], np.uint64)                                      # noqa: E731
    np.savez(path, settings=text(json.dumps(dict(ad_to_article_below=0.1, article_to_ad_above=0.8, min_words=4))),
             bias=0.0, word_keys=keys("sale", "council", "council met"), word_idf=np.float32([1, 1, 1]),
             word_weight=np.float32([5, -5, 0]), letter_keys=keys(" sal", " a "), letter_idf=np.float32([1, 1]),
             letter_weight=np.float32([1, 0]))


@pytest.fixture
def small(tmp_path, monkeypatch):
    _file(tmp_path / "label_check.npz")
    monkeypatch.setattr(L, "MODEL", tmp_path / "label_check.npz")
    L.model.cache_clear(), L.model_id.cache_clear()
    yield
    L.model.cache_clear(), L.model_id.cache_clear()


def _words(text, x0, y0):
    return [DetWord(x0 + 60 * i, y0, x0 + 60 * i + 50, y0 + 20, 0.9, t) for i, t in enumerate(text.split())]


def _r(label, y0):
    return Region(bbox=BBox(10, y0, 800, y0 + 50), image=None, label=label)


def _page(**kw):
    arts = [[_r("headline", 10), _r(AD, 60)], [_r("article", 160)], [_r("article", 260)], [_r(AD, 360)], [_r("article", 460)]]
    texts = {(0, 0): "BIG SALE", (0, 1): NEWS, (1, 0): SALE, (2, 0): NEWS, (3, 0): "For sale", (4, 0): ""}
    det = [w for (a, b), t in texts.items() for w in _words(t, 20, arts[a][b].bbox.y0 + 10)]
    return page_outputs(Image.new("RGB", (900, 600), "white"), arts, {k: Read(t) for k, t in texts.items()},
                        lambda image, regions=None, outside=False: det, page_path="p.jpg", **kw)


def test_only_the_labels_change(small):
    off, on = _page(), _page(check_labels=True)
    regs = on["json"]["regions"]
    assert [r["label"] for r in regs] == ["headline", "article", AD, "article", AD, "article"]
    assert [r.get("model_label") for r in regs] == [None, AD, "article", None, None, None]
    assert ["ad_score" in r for r in regs] == [False, True, True, True, False, False]     # two words; no text
    assert [r.label for r in on["layout"].regions] == [r["label"] for r in regs]
    for r in regs:
        r["label"] = r.pop("model_label", r["label"])
        r.pop("ad_score", None)
    assert regs == off["json"]["regions"] and on["words"] == off["words"]
    strip = lambda a: [ln for ln in a.splitlines() if "rocessing" not in ln]                           # noqa: E731
    assert strip(on["alto"]) == strip(off["alto"])


def test_without_words_nothing_is_checked(small, tmp_path):
    out = page_outputs(Image.new("RGB", (900, 600), "white"), [[_r("article", 60)]], {(0, 0): Read(SALE)}, None,
                       check_labels=True)
    assert out["json"]["regions"][0]["label"] == "article" and "ad_score" not in out["json"]["regions"][0]
    with pytest.raises(ValueError, match="check_labels needs the word detector"):
        runner.run([], tmp_path, P.get("newsprint-2026", check_labels=True), words=None)


def test_words_of_a_box_line_by_line():
    words = _words("second line", 20, 40) + _words("first line", 20, 10) + _words("elsewhere", 900, 10)
    assert L.box_text(words, (0, 0, 800, 100)) == "first line second line"
    assert L.box_text(words, (0, 200, 800, 300)) == ""


def test_off_by_default_and_recorded_when_on(small):
    off, on = P.get("newsprint-2026"), P.get("newsprint-2026", check_labels=True)
    assert "check_labels" not in off.settings() and "label_check" not in off.pipeline()
    got = on.pipeline()
    assert got["settings"]["changed"] == {"check_labels": True}
    assert got["label_check"]["model"].startswith("label_check.npz@") and got["label_check"]["article_to_ad_above"] == 0.8


def test_a_second_reading_cuts_the_crops_the_first_reader_saw(monkeypatch):
    from newspaper_ocr import crops, second_reader
    seen = []
    monkeypatch.setattr(crops, "crops", lambda image, articles, **kw: seen.extend(g.label for a in articles for g in a) or [])
    doc = dict(regions=[dict(label=AD, model_label="article", bbox=[0, 0, 9, 9], article="a"),
                        dict(label="article", bbox=[0, 9, 9, 19], article="b")])
    second_reader.region_crops(None, doc, [0], P.get("newsprint-2026"))
    assert seen == ["article", "article"]


def test_the_file_holds_no_words():
    with np.load(L.MODEL, allow_pickle=False) as z:
        assert not [k for k in z.files if z[k].dtype == np.uint8 and k != "settings"]
        assert {z["word_keys"].dtype, z["letter_keys"].dtype} == {np.dtype(np.uint64)}


@pytest.mark.parametrize("label, text, want, score", [
    (AD, "The county commissioners met on Tuesday evening and voted to repair the bridge over Mill Creek before the "
         "winter rains.", "article", 0.001886),
    ("article", "Big sale of winter coats, only $4.98 each. Best prices in town at Harper & Doyle's store, 12 Main "
                "street.", AD, 0.999894),
    ("article", "Mr. and Mrs. Oliver Finch returned on Monday from a visit to their daughter in Springfield.", "article",
     0.000189),
    (AD, "Dr. Bell's Tonic cures weak kidneys. For sale by all druggists. 50 cents a bottle. Ask for it.", AD, 0.999999),
    ("article", "For rent. Two rooms.", AD, 0.998646),
    ("article", "For rent.", "article", None),
])
def test_the_model_in_the_package(label, text, want, score):
    got = L.model().label(label, text)
    assert got[0] == want and (got[1] is None if score is None else got[1] == pytest.approx(score, abs=1e-5))
