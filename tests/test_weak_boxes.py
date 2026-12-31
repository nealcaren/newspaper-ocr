"""Another layout model for AsYoloDetector (layout_model) and its unsure boxes (weak_boxes)."""
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner
from PIL import Image

from newspaper_ocr import print_once as O
from newspaper_ocr import profiles as P
from newspaper_ocr import runner
from newspaper_ocr.detectors import as_yolo as Y
from newspaper_ocr.models import BBox, Region

AD = "cartoon_or_advertisement"
LABELS = {v: k for k, v in Y.LAYOUT_CLASSES.items()}


def test_sure_boxes_then_weak_ones_where_little_is_covered():
    found = [("article", (0, 0, 100, 1000), 0.9),
             ("article", (100, 0, 200, 400), 0.51),                 # under an article's cutoff: weak, but on its own
             (AD, (110, 10, 190, 390), 0.45),                       # sure for an ad: goes in before the weak one...
             ("table", (300, 0, 400, 400), 0.27),                   # weak, on its own
             ("article", (0, 900, 100, 1300), 0.2),                 # weak, 25% of it covered
             ("article", (0, 700, 100, 1000), 0.15),                # weak, all of it covered
             ("headline", (300, 500, 400, 520), 0.14),              # a headline is sure from here
             ("article", (290, 450, 410, 1450), 0.1),               # weak, holds the headline
             ("article", (500, 0, 600, 100), 0.02)]                 # too weak to look at
    got = Y.WeakBoxes().pick(found)
    assert got == [("article", (0, 0, 100, 1000), False), (AD, (110, 10, 190, 390), False),
                   ("headline", (300, 500, 400, 520), False),
                   ("table", (300, 0, 400, 400), True), ("article", (0, 900, 100, 1300), True)]
    #   ...so the weak article around that ad stays out
    assert Y.WeakBoxes().pick([]) == []


class _Session:
    """A layout model that gives the same boxes (in px of its 1280 square) for every page."""

    def __init__(self, boxes, names=None):
        self.boxes, self.names = boxes, names

    def get_inputs(self):
        return [type("I", (), dict(name="images", shape=[1, 3, 1280, 1280]))()]

    def get_modelmeta(self):
        return type("M", (), dict(custom_metadata_map={} if self.names is None else {"names": str(self.names)}))()

    def run(self, _, feed):
        out = np.zeros((1, 4 + len(LABELS), len(self.boxes)), dtype=np.float32)
        for k, (label, (x0, y0, x1, y1), conf) in enumerate(self.boxes):
            out[0, :4, k] = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
            out[0, 4 + LABELS[label], k] = conf
        return [out]


BOXES = [("article", (10, 10, 210, 610), 0.9), ("article", (14, 30, 206, 600), 0.8),          # overlap .87: one goes
         ("headline", (250, 10, 450, 40), 0.3), ("article", (250, 45, 450, 1245), 0.2),       # taller than TALL
         ("article", (60, 100, 160, 300), 0.1)]


@pytest.fixture
def model(tmp_path, monkeypatch):
    """A stand-in model file; ONNX Runtime opens it as a :class:`_Session`."""
    f = tmp_path / "tuned.onnx"
    f.write_bytes(b"model")
    monkeypatch.setattr(Y.ort, "InferenceSession", lambda path, **kw: _Session(BOXES, Y.LAYOUT_CLASSES))
    return f


def _found(det, page=None):
    return [(r.label, r.bbox.to_tuple(), r.source) for r in det.detect(page or Image.new("RGB", (1280, 1280))).regions]


def test_the_detector_with_a_model_from_a_path(model):
    det = Y.AsYoloDetector(layout_model=model, skip_lines=True, weak_boxes=True)
    page = det.detect(Image.new("RGB", (1280, 1280)))
    assert [(r.label, r.bbox.to_tuple(), r.source) for r in page.regions] == [
        ("article", (10, 10, 210, 610), ""), ("headline", (250, 10, 450, 40), ""),
        ("article", (250, 45, 450, 1245), "weak")]
    assert {r.confidence for r in page.regions} == {1.0} and page.regions[2].image.size == (200, 1200)
    # off: every box as before, whatever its confidence, none of them marked
    plain = _found(Y.AsYoloDetector(layout_model=model, skip_lines=True))
    assert plain == _found(Y.AsYoloDetector(layout_model=model, skip_lines=True, weak_boxes=False))
    assert [b for _, b, _ in plain] == [(10, 10, 210, 610), (250, 10, 450, 40), (250, 45, 450, 1245)]
    assert {s for *_, s in plain} == {""}
    # other values than the tuned model's
    strict = Y.AsYoloDetector(layout_model=model, skip_lines=True, weak_boxes=Y.WeakBoxes(headline=0.5, lowest=0.25))
    assert _found(strict) == [("article", (10, 10, 210, 610), ""), ("headline", (250, 10, 450, 40), "weak")]


@pytest.mark.parametrize("has_small", [True, False])
def test_a_tall_column_is_looked_at_again_and_picked_the_same_way(model, monkeypatch, has_small):
    det = Y.AsYoloDetector(layout_model=model, skip_lines=True, weak_boxes=True)
    first = _Session([("article", (0, 0, 200, 900), 0.9), ("article", (300, 0, 500, 900), 0.2),
                      ("article", (600, 0, 800, 900), 0.9), ("article", (900, 0, 1100, 500), 0.9)])
    # the page drawn at 896 px: a box to 1200 px of the page ends at 840
    k, edge = 896 / 1280, 0 if has_small else 192
    def at(x0, x1, y1):
        return tuple(v * k + edge for v in (x0, 0, x1, y1))
    second = _Session([("article", at(0, 200, 1200), 0.9), ("article", at(300, 500, 1200), 0.2),
                       ("article", at(600, 800, 1200), 0.02),               # too weak to look at
                       ("article", at(900, 1100, 1200), 0.9)])              # its first box isn't tall
    asked, looks = [], iter([first, second])
    monkeypatch.setattr(det, "_shaped_layout_session", lambda *shape: asked.append(shape) or (second if has_small else None))
    if has_small:
        monkeypatch.setattr(det, "_layout_session", first)
    else:
        monkeypatch.setattr(det, "_layout_session", type("S", (), dict(run=lambda _, *a: next(looks).run(*a)))())
    got = _found(det)
    assert asked == [(896, 896)] and [s for *_, s in got] == ["", "", "", "weak"]
    ends = {b[0]: b[3] for _, b, _ in got}
    assert abs(ends[0] - 1200) <= 2 and abs(ends[300] - 1200) <= 2 and (ends[600], ends[900]) == (900, 500)


def test_a_page_without_a_tall_column_is_looked_at_once(model, monkeypatch):
    det = Y.AsYoloDetector(layout_model=model, skip_lines=True, weak_boxes=True)
    monkeypatch.setattr(det, "_layout_session", _Session([("article", (0, 0, 200, 800), 0.9)]))
    monkeypatch.setattr(det, "_shaped_layout_session", lambda *shape: pytest.fail("looked again"))
    assert _found(det) == [("article", (0, 0, 200, 800), "")]


def test_a_model_with_other_labels_or_no_file_is_refused(model, tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError):
        Y.AsYoloDetector(layout_model=tmp_path / "none.onnx", skip_lines=True)
    monkeypatch.setattr(Y.ort, "InferenceSession", lambda path, **kw: _Session(BOXES, {0: "title", 1: "plain text"}))
    with pytest.raises(ValueError, match="other labels"):
        Y.AsYoloDetector(layout_model=model, skip_lines=True)
    monkeypatch.setattr(Y.ort, "InferenceSession", lambda path, **kw: _Session(BOXES))
    Y.AsYoloDetector(layout_model=model, skip_lines=True)            # a file that doesn't list its labels: taken as is


def _print(page, box):
    for y in range(box[1] + 4, box[3] - 16, 24):
        for x in range(box[0] + 4, box[2] - 6, 6):
            page.paste((30, 30, 30), (x, y, x + 3, y + 13))


def test_a_weak_box_that_grows_is_no_longer_weak():
    weak = lambda *b: Region(BBox(*b), None, "article", source="weak")   # noqa: E731
    grown, = O.join_boxes([weak(100, 100, 500, 900), weak(110, 660, 490, 1000)], 1500, 2000)
    assert grown.bbox.to_tuple() == (100, 100, 500, 1000) and grown.source == ""
    same, = O.join_boxes([weak(100, 100, 500, 900), weak(110, 300, 490, 500)], 1500, 2000)
    assert same.source == "weak"


def test_profile_records_the_model_by_content_and_only_where_set(model, tmp_path):
    plain = P.get("newsprint-2026")
    assert not {"layout_model", "weak_boxes"} & set(plain.settings())
    assert plain.pipeline()["layout_model"] == "American Stories YOLO (newspaper-ocr AsYoloDetector)"
    prof = P.get("newsprint-2026", layout_model=str(model), weak_boxes=True)
    s, name = prof.settings(), Y.layout_model_id(str(model))
    assert name.startswith("tuned.onnx@") and len(name) == len("tuned.onnx@") + 12
    assert s["layout_model"] == s["changed"]["layout_model"] == name and s["changed"]["weak_boxes"] is True
    assert str(tmp_path) not in json.dumps(prof.pipeline()) + prof.alto_settings()
    assert prof.pipeline()["layout_model"] == f"{name} (newspaper-ocr AsYoloDetector)"
    (tmp_path / "best.pt").write_bytes(b"x")
    with pytest.raises(ValueError, match="yolo export"):
        Y.layout_model_id(str(tmp_path / "best.pt"))


def test_crop_shards_keep_weak_boxes_and_the_model(model, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "_DETECTOR", None)
    page = Image.new("RGB", (1280, 1280), "white")
    _print(page, (0, 0, 1280, 1280))
    (tmp_path / "in").mkdir()
    page.save(tmp_path / "in/a.png")
    prof = P.get("newsprint-2026", layout_model=str(model), weak_boxes=True, join_boxes=True)
    shards = {}
    for images in (True, False):
        shards[images] = tmp_path / f"{images}.parquet"
        runner.write_crops([tmp_path / "in/a.png"], shards[images], prof, workers=0, crop_images=images)
    (p,), (q,) = (list(runner._shard_pages([s], prof)) for s in shards.values())
    weak = [g.bbox.to_tuple() for a in p.articles for g in a if g.source == "weak"]
    assert weak == [(250, 45, 450, 1245)]
    cut = runner._cut_if_needed(q, prof)                              # crops cut later are the same crops
    assert [c.jpeg for c in cut.crops] == [c.jpeg for c in p.crops] and len(p.crops) > 1
    # the same model elsewhere will do; another one, or none, won't
    other = tmp_path / "moved" / "tuned.onnx"
    other.parent.mkdir()
    other.write_bytes(b"model")
    assert len(list(runner._shard_pages([shards[True]], prof.with_(layout_model=str(other))))) == 1
    other.write_bytes(b"another model")
    Y.layout_model_id.cache_clear()
    for bad in (prof.with_(layout_model=str(other)), prof.with_(layout_model=""), prof.with_(weak_boxes=False)):
        with pytest.raises(ValueError, match="other settings"):
            list(runner._shard_pages([shards[True]], bad))


def test_the_worker_detector_follows_the_profile(model, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "_DETECTOR", None)
    made = []

    class Det:
        def __init__(self, **kw):
            made.append((kw["layout_model"], kw["weak_boxes"]))

        def detect(self, image):
            raise RuntimeError("no page")

    monkeypatch.setattr(Y, "AsYoloDetector", Det)
    page = Image.new("RGB", (100, 100))
    tuned = P.get("newsprint-2026", layout_model=str(model), weak_boxes=True)
    for prof in (P.get("newsprint-2026"), P.get("newsprint-2026"), tuned, tuned):
        runner.prepare(page, prof)
    assert made == [(None, False), (str(model), True)]


def test_the_command_takes_both(model, tmp_path, monkeypatch):
    from newspaper_ocr import cli
    seen = {}
    monkeypatch.setattr(runner, "write_crops", lambda pages, dest, prof, **kw: seen.update(p=prof) or {})
    (tmp_path / "p.png").write_bytes(b"")
    r = CliRunner().invoke(cli.run_profile, [str(tmp_path / "p.png"), "--layout-only", "--crops-out", "x.parquet",
                                             "--layout-model", str(model), "--weak-boxes"])
    assert r.exit_code == 0, r.output
    assert (Path(seen["p"].layout_model), seen["p"].weak_boxes) == (model, True)


NAME = "newsprint-layout-yolov8m"


def test_a_published_model_by_name(model, tmp_path, monkeypatch):
    repo, filename, revision, sha256 = Y.PUBLISHED_LAYOUT_MODELS[NAME]
    asked = []
    hub = types.ModuleType("huggingface_hub")
    hub.hf_hub_download = lambda **kw: asked.append(kw) or str(model)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr(Y, "_DEFAULT_CACHE_DIR", tmp_path / "models")
    prof = P.get("newsprint-2026", layout_model=NAME)
    assert prof.weak_boxes and prof.settings()["layout_model"] == f"{filename}@{sha256[:12]}" and not asked   # no download
    det = Y.AsYoloDetector(layout_model=prof.layout_model, weak_boxes=prof.weak_boxes, skip_lines=True)
    assert [s for *_, s in _found(det)] == ["", "", "weak"]
    assert asked == [dict(repo_id=repo, filename=filename, revision=revision)]
    # a copy in the model folder is used as it is
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / filename).write_bytes(b"model")
    Y.AsYoloDetector(layout_model=NAME, skip_lines=True)
    assert len(asked) == 1


def test_a_published_model_that_cant_be_had_is_an_error_not_another_model(model, tmp_path, monkeypatch):
    hub = types.ModuleType("huggingface_hub")

    def offline(**kw):
        raise OSError("offline")

    hub.hf_hub_download = offline
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr(Y, "_DEFAULT_CACHE_DIR", tmp_path / "models")
    with pytest.raises(FileNotFoundError, match="hf download NealCaren/newsprint-layout-yolov8m"):
        Y.AsYoloDetector(layout_model=NAME, skip_lines=True)


def test_weak_boxes_follow_the_layout_model(model):
    plain = P.get("newsprint-2026")
    for default in ("american-stories", "", None):
        assert P.get("newsprint-2026", layout_model=default) == plain
    assert not P.get("newsprint-2026", layout_model=str(model)).weak_boxes          # another model: only if asked for
    assert P.get("newsprint-2026", layout_model=str(model), weak_boxes=True).weak_boxes
    assert not P.get("newsprint-2026", layout_model=NAME, weak_boxes=False).weak_boxes


def test_the_layout_model_option(model):
    from click.testing import CliRunner
    from newspaper_ocr.cli import run_profile
    run = lambda m: CliRunner().invoke(run_profile, ["--layout-model", m, "--print-vllm-command"])   # noqa: E731
    for m in (NAME, "american-stories", str(model)):
        assert run(m).exit_code == 0, run(m).output
    bad = run("newsprint-layout-yolov9")
    assert bad.exit_code == 2 and "does not exist" in bad.output


def test_each_published_model_has_its_own_values(model, tmp_path):
    assert set(Y.PUBLISHED_WEAK_BOXES) == set(Y.PUBLISHED_LAYOUT_MODELS)
    v2 = NAME + "-v2"
    values = Y.PUBLISHED_WEAK_BOXES[v2]
    assert (values.article, values.cartoon_or_advertisement, values.headline, values.other) == (0.46, 0.52, 0.28, 0.16)
    assert P.get("newsprint-2026", layout_model=v2).weak_boxes
    named = tmp_path / f"{v2}.onnx"                              # the published file given by its path has them too
    named.write_bytes(Path(model).read_bytes())
    assert Y.AsYoloDetector(layout_model=named, weak_boxes=True, skip_lines=True)._weak_boxes == values
    assert Y.AsYoloDetector(layout_model=model, weak_boxes=True, skip_lines=True)._weak_boxes == Y.WeakBoxes()
    mine = Y.WeakBoxes(article=0.9)
    assert Y.AsYoloDetector(layout_model=named, weak_boxes=mine, skip_lines=True)._weak_boxes is mine
