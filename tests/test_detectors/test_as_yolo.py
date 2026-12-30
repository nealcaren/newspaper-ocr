"""Tests for the AsYoloDetector."""

from pathlib import Path

import pytest
from PIL import Image
import numpy as np

from newspaper_ocr.detectors import as_yolo
from newspaper_ocr.detectors.as_yolo import (
    LAYOUT_INPUT_SIZE,
    LINE_INPUT_SIZE,
    AsYoloDetector,
    _grid,
    _lengthen,
    _letterbox,
    _model_input_spec,
    _resized_model,
    _resolve_model_path,
    _run_layout_detection,
    _run_line_detection,
    _shape_for,
    _xywh2xyxy,
)
from newspaper_ocr.models import PageLayout


# ---------------------------------------------------------------------------
# Model availability check
# ---------------------------------------------------------------------------

# Models resolve from the local cache, then the Hugging Face Hub
# (NealCaren/american-stories-onnx). Skip the model-backed tests only when the
# layout model can't be obtained at all (e.g. offline with a cold cache).
def _models_available() -> bool:
    try:
        _resolve_model_path(None, "layout_model_new.onnx", None)
        return True
    except Exception:
        return False


_MODELS_AVAILABLE = _models_available()

_JP2_PATH = Path(
    "/Volumes/Lightning/chronicling-america/loc_downloads/sn84025908/1856-08-30/seq-4.jp2"
)
_JP2_AVAILABLE = _JP2_PATH.is_file()


# ---------------------------------------------------------------------------
# Unit tests for helpers (no models needed)
# ---------------------------------------------------------------------------


class TestLetterbox:
    def test_square_image(self):
        img = np.zeros((640, 640, 3), dtype=np.uint8)
        result, ratios, padding = _letterbox(img, (640, 640))
        assert result.shape == (640, 640, 3)

    def test_tall_image(self):
        img = np.zeros((1000, 500, 3), dtype=np.uint8)
        result, ratios, padding = _letterbox(img, (640, 640))
        assert result.shape[0] == 640
        assert result.shape[1] == 640

    def test_wide_image(self):
        img = np.zeros((500, 1000, 3), dtype=np.uint8)
        result, ratios, padding = _letterbox(img, (640, 640))
        assert result.shape[0] == 640
        assert result.shape[1] == 640


class TestXywh2xyxy:
    def test_basic_conversion(self):
        import torch

        boxes = torch.tensor([[50.0, 50.0, 20.0, 30.0]])
        result = _xywh2xyxy(boxes)
        assert result[0, 0].item() == pytest.approx(40.0)
        assert result[0, 1].item() == pytest.approx(35.0)
        assert result[0, 2].item() == pytest.approx(60.0)
        assert result[0, 3].item() == pytest.approx(65.0)


# ---------------------------------------------------------------------------
# Integration tests requiring ONNX models
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _MODELS_AVAILABLE, reason="ONNX models not found")
class TestAsYoloDetectorWithModels:
    @pytest.fixture(scope="class")
    def detector(self):
        # models resolve from cache / the Hugging Face Hub (no local path needed)
        return AsYoloDetector()

    def test_random_noise_image(self, detector):
        """Random noise should not crash; may produce zero or some detections."""
        rng = np.random.default_rng(42)
        noise = rng.integers(0, 256, (800, 600, 3), dtype=np.uint8)
        img = Image.fromarray(noise, "RGB")
        layout = detector.detect(img)

        assert isinstance(layout, PageLayout)
        assert layout.width == 600
        assert layout.height == 800

    def test_blank_white_image(self, detector):
        """A blank white image should produce no or few detections."""
        img = Image.new("RGB", (1000, 1500), color=(255, 255, 255))
        layout = detector.detect(img)
        assert isinstance(layout, PageLayout)

    def test_grayscale_input(self, detector):
        """Grayscale images should be handled without error."""
        img = Image.new("L", (800, 1200), color=200)
        layout = detector.detect(img)
        assert isinstance(layout, PageLayout)

    @pytest.mark.skipif(not _JP2_AVAILABLE, reason="JP2 test file not available")
    def test_real_newspaper_jp2(self, detector):
        """Real newspaper scan should detect many regions and lines."""
        img = Image.open(_JP2_PATH).convert("RGB")
        layout = detector.detect(img)

        assert isinstance(layout, PageLayout)
        assert layout.width == img.width
        assert layout.height == img.height

        total_lines = sum(len(r.lines) for r in layout.regions)
        print(f"\nReal JP2 results: {len(layout.regions)} regions, {total_lines} lines")

        # Print breakdown by label
        from collections import Counter

        label_counts = Counter(r.label for r in layout.regions)
        for label, count in label_counts.most_common():
            lines_in_label = sum(
                len(r.lines) for r in layout.regions if r.label == label
            )
            print(f"  {label}: {count} regions, {lines_in_label} lines")

        assert len(layout.regions) >= 50, (
            f"Expected 50+ regions, got {len(layout.regions)}"
        )
        assert total_lines >= 500, (
            f"Expected 500+ lines, got {total_lines}"
        )

        # Verify line crops are valid PIL images
        for region in layout.regions:
            for line in region.lines:
                assert isinstance(line.image, Image.Image)
                assert line.image.size[0] > 0
                assert line.image.size[1] > 0
                assert line.bbox.x0 < line.bbox.x1
                assert line.bbox.y0 < line.bbox.y1


# ---------------------------------------------------------------------------
# Model input size (no models needed)
# ---------------------------------------------------------------------------


class _FakeInput:
    def __init__(self, name, shape):
        self.name = name
        self.shape = shape


class _FakeSession:
    """Stands in for an InferenceSession, recording what it was fed."""

    def __init__(self, shape, name="images"):
        self._inputs = [_FakeInput(name, shape)]
        self.fed = []

    def get_inputs(self):
        return self._inputs

    def run(self, output_names, input_feed):
        self.fed.append(next(iter(input_feed.values())).shape)
        raise _StopInference


class _StopInference(Exception):
    """Raised by the fake session once it has recorded its input."""


class TestModelInputSpec:
    def test_reads_the_size_from_the_model(self):
        name, size = _model_input_spec(_FakeSession([1, 3, 640, 640]), LAYOUT_INPUT_SIZE)
        assert (name, size) == ("images", 640)

    def test_layout_and_line_models_have_different_sizes(self):
        """The published models differ — 1280 and 640 — so this can't be shared."""
        _, layout = _model_input_spec(_FakeSession([1, 3, 1280, 1280]), LAYOUT_INPUT_SIZE)
        _, line = _model_input_spec(_FakeSession([1, 3, 640, 640]), LINE_INPUT_SIZE)
        assert (layout, line) == (1280, 640)

    @pytest.mark.parametrize(
        "shape",
        [
            [1, 3, "height", "width"],  # dynamic axes
            [1, 3, -1, -1],  # unspecified
            [1, 3, 640, 800],  # non-square
        ],
    )
    def test_falls_back_when_the_model_does_not_pin_a_square_size(self, shape):
        _, size = _model_input_spec(_FakeSession(shape), LINE_INPUT_SIZE)
        assert size == LINE_INPUT_SIZE

    def test_input_name_still_comes_from_the_model(self):
        name, _ = _model_input_spec(_FakeSession([1, 3, 640, 640], name="input0"), 640)
        assert name == "input0"


class TestLineDetectionInputSize:
    """Regression: line inference was fed 1280 while the model wanted 640.

    The existing detect() tests never caught it because noise and blank pages
    produce no article regions, so line inference was never reached.
    """

    def _crops(self):
        return [("article", (0, 0, 200, 400), Image.new("RGB", (200, 400), "white"))]

    def test_feeds_the_size_the_model_asked_for(self):
        session = _FakeSession([1, 3, 640, 640])
        with pytest.raises(_StopInference):
            _run_line_detection(session, "images", self._crops(), size=640)
        assert session.fed[0][-2:] == (640, 640)

    def test_a_different_model_size_is_honoured(self):
        session = _FakeSession([1, 3, 1280, 1280])
        with pytest.raises(_StopInference):
            _run_line_detection(session, "images", self._crops(), size=1280)
        assert session.fed[0][-2:] == (1280, 1280)


class _FindsTheBlackBox:
    """A model that finds the black box in the square it is given."""

    def run(self, _, feed):
        im = next(iter(feed.values()))[0]
        ys, xs = np.nonzero(im.max(axis=0) < 0.1)
        x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        out = np.zeros((1, 4 + 9, 1), dtype=np.float32)
        out[0, :5, 0] = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0, 0.9
        return [out]


@pytest.mark.parametrize("w, h", [(1934, 800), (800, 1934), (3850, 5600), (1500, 1500), (500, 300), (300, 500),
                                  (1280, 700), (700, 1281)])
def test_boxes_land_where_the_print_is(w, h):
    page = np.full((h, w, 3), 255, dtype=np.uint8)
    box = (w // 4, h // 4, w // 2, h // 2)
    page[box[1]:box[3], box[0]:box[2]] = 0
    px = max(1, max(w, h) / 1280) + 2                                     # a pixel of the model's square, and rounding
    (_, found), = _run_layout_detection(_FindsTheBlackBox(), "images", page, 1280)
    assert all(abs(a - b) <= px for a, b in zip(found, box)), (found, box)
    if h <= 2 * w:                                                        # (a taller crop is read in chunks)
        crops = [("article", (0, 0, w, h), Image.fromarray(page))]
        (_, _, _, y, _), = _run_line_detection(_FindsTheBlackBox(), "images", crops, size=640)
        px = max(1, max(w, h) / 640) + 2
        assert abs(y[1] - box[1]) <= px and abs(y[3] - box[3]) <= px, (y, box)


class _Capped:
    """A model that finds the black columns in its square, none of its boxes over 960 px tall (as the real one)."""

    def __init__(self):
        self.runs = 0

    def run(self, _, feed):
        self.runs += 1
        im = next(iter(feed.values()))[0].max(axis=0) < 0.1
        cols = np.flatnonzero(np.diff(np.concatenate([[0], im.any(axis=0).astype(int), [0]])))
        boxes = []
        for x0, x1 in zip(cols[::2], cols[1::2]):
            rows = np.flatnonzero(np.diff(np.concatenate([[0], im[:, x0:x1].any(axis=1).astype(int), [0]])))
            for y0, y1 in zip(rows[::2], rows[1::2]):
                boxes.append((x0, y0, x1, min(y1, y0 + 960)))
        out = np.zeros((1, 4 + 9, len(boxes)), dtype=np.float32)
        for k, (x0, y0, x1, y1) in enumerate(boxes):
            out[0, :5, k] = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0, 0.9
        return [out]


def _columns(*boxes, size=(2000, 2560)):
    page = np.full((size[1], size[0], 3), 255, dtype=np.uint8)
    for x0, y0, x1, y1 in boxes:
        page[y0:y1, x0:x1] = 0
    return page


def test_a_column_taller_than_the_model_can_draw_is_read_to_its_end():
    model = _Capped()
    full, short = (100, 100, 400, 2500), (600, 100, 900, 1500)
    got = [b for _, b in _run_layout_detection(model, "images", _columns(full, short), 1280)]
    assert model.runs == 2 and len(got) == 2
    assert all(abs(a - b) <= 6 for g, w in zip(sorted(got), (full, short)) for a, b in zip(g, w))
    model = _Capped()                                                       # nothing tall: one look, as before
    _run_layout_detection(model, "images", _columns(short), 1280)
    assert model.runs == 1


def test_a_lengthened_box_stops_at_the_region_below():
    tall, below, beside = ("article", (100, 100, 400, 2020)), ("headline", (90, 2200, 410, 2260)), ("article", (600, 2100, 900, 2500))
    again = [("article", (102, 90, 399, 2500))]
    assert _lengthen([tall, below, beside], again, 1792) == [("article", (100, 90, 400, 2200)), below, beside]
    header, across = ("newspaper_header", (0, 60, 900, 130)), ("article", (100, 1990, 400, 2300))
    assert _lengthen([tall, header], again, 1792) == [("article", (100, 100, 400, 2500)), header]
    assert _lengthen([tall, across], again, 1792) == [("article", (100, 90, 400, 2020)), across]
    for near in (("headline", (100, 1990, 400, 2040)), ("headline", (100, 90, 400, 120))):     # short, across an end
        (_, box), _ = _lengthen([tall, near], again, 1792)
        assert box == ((100, 90, 400, 2020) if near[1][1] > 1000 else (100, 100, 400, 2500))
    assert _lengthen([tall], [("article", (300, 90, 700, 2500))], 1792) == [tall]        # another column
    assert _lengthen([tall], [("table", (100, 90, 400, 2500))], 1792) == [tall]          # another kind
    assert _lengthen([tall], [("article", (100, 100, 400, 1500))], 1792) == [tall]       # never shorter
    ads = [("cartoon_or_advertisement", (100, 90, 400, 2500))]                           # classified ads: either kind
    assert _lengthen([tall], ads, 1792) == [("article", (100, 90, 400, 2500))]


@pytest.mark.skipif(not _MODELS_AVAILABLE, reason="ONNX models not found")
class TestDetectorAdoptsModelSizes:
    def test_sizes_come_from_the_loaded_models(self):
        detector = AsYoloDetector()
        layout_shape = detector._layout_session.get_inputs()[0].shape
        line_shape = detector._line_session.get_inputs()[0].shape

        assert detector._layout_input_size == layout_shape[-1]
        assert detector._line_input_size == line_shape[-1]


class TestSessionSettings:
    """Sessions get explicit thread counts and a provider list (CUDA when the
    ONNX Runtime build has it)."""

    @staticmethod
    def _build(monkeypatch, tmp_path, available, **kw):
        import newspaper_ocr.detectors.as_yolo as m
        seen = []

        def fake_session(path, sess_options=None, providers=None):
            seen.append((sess_options, providers))
            return _FakeSession([1, 3, 1280, 1280])

        monkeypatch.setattr(m.ort, "InferenceSession", fake_session)
        monkeypatch.setattr(m.ort, "get_available_providers", lambda: available)
        model = tmp_path / "layout.onnx"
        model.write_bytes(b"")
        m.AsYoloDetector(layout_model=model, skip_lines=True, **kw)
        return seen[0]

    def test_one_thread_by_default(self, monkeypatch, tmp_path):
        opts, _ = self._build(monkeypatch, tmp_path, ["CPUExecutionProvider"])
        assert opts.intra_op_num_threads == 1 and opts.inter_op_num_threads == 1

    def test_cuda_first_when_available(self, monkeypatch, tmp_path):
        _, providers = self._build(monkeypatch, tmp_path,
                                   ["CUDAExecutionProvider", "CPUExecutionProvider"])
        assert providers == ["CUDAExecutionProvider", "CPUExecutionProvider"]

    def test_cpu_only_build(self, monkeypatch, tmp_path):
        _, providers = self._build(monkeypatch, tmp_path,
                                   ["AzureExecutionProvider", "CPUExecutionProvider"])
        assert providers == ["CPUExecutionProvider"]

    def test_threads_none_keeps_onnx_runtime_default(self, monkeypatch, tmp_path):
        opts, _ = self._build(monkeypatch, tmp_path, ["CPUExecutionProvider"], threads=None)
        assert opts.intra_op_num_threads == 0      # ONNX Runtime's "use its default"


class TestCudaFallback:
    """Codex review of #68: a CUDA session that fails to start falls back to CPU
    when CUDA was chosen automatically, for the line model too."""

    class _NativeFail(Exception):
        """Like onnxruntime's native Fail: not a RuntimeError."""

    @classmethod
    def _build(cls, monkeypatch, tmp_path, **kw):
        import newspaper_ocr.detectors.as_yolo as m
        seen = []

        def fake_session(path, sess_options=None, providers=None):
            seen.append((Path(path).name, providers))
            if providers and providers[0] == "CUDAExecutionProvider":
                raise cls._NativeFail("libcudnn.so.9: cannot open shared object file")
            return _FakeSession([1, 3, 1280, 1280])

        monkeypatch.setattr(m.ort, "InferenceSession", fake_session)
        monkeypatch.setattr(m.ort, "get_available_providers",
                            lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
        for name in ("layout.onnx", "line.onnx"):
            (tmp_path / name).write_bytes(b"")
        det = m.AsYoloDetector(layout_model=tmp_path / "layout.onnx",
                               line_model=tmp_path / "line.onnx", skip_lines=False, **kw)
        return det, seen

    def test_auto_cuda_falls_back_to_cpu_for_both_models(self, monkeypatch, tmp_path, caplog):
        det, seen = self._build(monkeypatch, tmp_path)
        assert seen == [("layout.onnx", ["CUDAExecutionProvider", "CPUExecutionProvider"]),
                        ("layout.onnx", ["CPUExecutionProvider"]),
                        ("line.onnx", ["CUDAExecutionProvider", "CPUExecutionProvider"]),
                        ("line.onnx", ["CPUExecutionProvider"])]
        assert det._line_session is not None
        assert "using CPU" in caplog.text

    @pytest.mark.parametrize("name", ["InvalidProtobuf", "InvalidGraph", "NoSuchFile", "NoModel"])
    def test_a_broken_model_is_not_retried_on_cpu(self, monkeypatch, tmp_path, name):
        import newspaper_ocr.detectors.as_yolo as m
        ModelError = type(name, (Exception,), {})
        calls = []

        def fake_session(path, sess_options=None, providers=None):
            calls.append(providers)
            raise ModelError("bad model file")

        monkeypatch.setattr(m.ort, "InferenceSession", fake_session)
        monkeypatch.setattr(m.ort, "get_available_providers",
                            lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
        (tmp_path / "layout.onnx").write_bytes(b"junk")
        with pytest.raises(ModelError):
            m.AsYoloDetector(layout_model=tmp_path / "layout.onnx", skip_lines=True)
        assert len(calls) == 1

    def test_cpu_retry_failure_carries_the_cuda_error(self, monkeypatch, tmp_path, caplog):
        import newspaper_ocr.detectors.as_yolo as m

        def fake_session(path, sess_options=None, providers=None):
            if providers[0] == "CUDAExecutionProvider":
                raise self._NativeFail("libcudnn.so.9 missing")
            raise RuntimeError("CPU failed too")

        monkeypatch.setattr(m.ort, "InferenceSession", fake_session)
        monkeypatch.setattr(m.ort, "get_available_providers",
                            lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
        (tmp_path / "layout.onnx").write_bytes(b"")
        with pytest.raises(RuntimeError, match="CPU failed too") as ei:
            m.AsYoloDetector(layout_model=tmp_path / "layout.onnx", skip_lines=True)
        assert isinstance(ei.value.__cause__, self._NativeFail)
        assert "using CPU" not in caplog.text

    def test_thread_count_reaches_the_line_session(self, monkeypatch, tmp_path):
        import newspaper_ocr.detectors.as_yolo as m
        seen = []

        def fake_session(path, sess_options=None, providers=None):
            seen.append((Path(path).name, sess_options.intra_op_num_threads))
            return _FakeSession([1, 3, 1280, 1280])

        monkeypatch.setattr(m.ort, "InferenceSession", fake_session)
        monkeypatch.setattr(m.ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
        for name in ("layout.onnx", "line.onnx"):
            (tmp_path / name).write_bytes(b"")
        m.AsYoloDetector(layout_model=tmp_path / "layout.onnx", line_model=tmp_path / "line.onnx",
                         skip_lines=False, threads=3)
        assert seen == [("layout.onnx", 3), ("line.onnx", 3)]

    def test_explicit_cuda_is_not_second_guessed(self, monkeypatch, tmp_path):
        with pytest.raises(self._NativeFail):
            self._build(monkeypatch, tmp_path, providers=["CUDAExecutionProvider"])


def test_a_page_is_looked_at_without_the_grey_beside_it():
    assert _shape_for(2000, 2800, 896) == (896, 768) and _shape_for(2800, 2000, 896) == (768, 896)
    assert _shape_for(736, 896, 896) == (896, 768) and _shape_for(737, 896, 896) == (896, 896)           # 16 px a side
    assert _shape_for(500, 700, 896) == (896, 768)                          # smaller than the model's square: as it is
    assert _shape_for(2000, 2800, 1280) == (1280, 1280)                     # the first look: always the square
    assert _shape_for(400, 600, 640) == (640, 640)                          # a model of another size: its square


@pytest.mark.parametrize("w, h", [(1934, 800), (800, 1934), (3850, 5600), (1500, 1500), (500, 300), (300, 500),
                                  (1280, 700), (700, 1281), (2001, 2701)])
def test_boxes_land_where_the_print_is_in_any_shape(w, h, monkeypatch):
    monkeypatch.setitem(as_yolo.SHORT_SIDE, 1280, 1024)
    page, shapes = np.full((h, w, 3), 255, dtype=np.uint8), []
    box = (w // 4, h // 4, w // 2, h // 2)
    page[box[1]:box[3], box[0]:box[2]] = 0

    class Shaped(_FindsTheBlackBox):
        def run(self, _, feed):
            shapes.append(next(iter(feed.values())).shape[2:])
            return super().run(_, feed)
    (_, found), = _run_layout_detection(Shaped(), "images", page, 1280, lambda *shape: Shaped())
    px = max(1, max(w, h) / 1280) + 2
    assert shapes == [_shape_for(w, h, 1280)] and all(abs(a - b) <= px for a, b in zip(found, box)), (found, box)


def test_only_the_second_look_uses_the_shaped_model():
    full, short = (100, 100, 400, 2500), (600, 100, 900, 1500)
    square, shaped, asked = _Capped(), _Capped(), []

    def make(*shape):
        asked.append(shape)
        return shaped
    page = _columns(full, short, size=(1900, 2560))
    got = [b for _, b in _run_layout_detection(square, "images", page, 1280, make)]
    assert (square.runs, shaped.runs, asked) == (1, 1, [(896, 768)])
    assert all(abs(a - b) <= 6 for g, w in zip(sorted(got), (full, short)) for a, b in zip(g, w))
    square = _Capped()                                                      # they can't be made: the square, as before
    got = [b for _, b in _run_layout_detection(square, "images", page, 1280, lambda *shape: None)]
    assert square.runs == 2 and len(got) == 2 and abs(max(b[3] for b in got) - 2500) <= 6


def _export(path, size, points=None):
    """A model with a YOLOv8 export's fixed grid, strides and Reshape target; it gives the grid times the strides."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto as T, helper as h, numpy_helper as nh
    grid, strides = _grid(size, size)
    n = strides.size
    const = lambda name, a: h.make_node("Constant", [], [name], value=nh.from_array(a))
    nodes = [const("points", grid if points is None else points), const("strides", strides),
             h.make_node("Mul", ["points", "strides"], ["boxes"]),
             h.make_node("ReduceMax", ["images"], ["top"], keepdims=0), h.make_node("Mul", ["boxes", "top"], ["lit"]),
             h.make_node("Reshape", ["lit", "shape"], ["out"])]
    graph = h.make_graph(nodes, "g", [h.make_tensor_value_info("images", T.FLOAT, [1, 3, size, size])],
                         [h.make_tensor_value_info("out", T.FLOAT, [1, 2, n])],
                         [nh.from_array(np.array([1, 2, n], dtype=np.int64), "shape")])
    onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 11)], ir_version=7), str(path))


def test_a_model_is_resized_with_its_grid(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    _export(tmp_path / "m.onnx", 1280)
    session = ort.InferenceSession(_resized_model(tmp_path / "m.onnx", 1280, (896, 768)), providers=["CPUExecutionProvider"])
    assert session.get_inputs()[0].shape == [1, 3, 896, 768]
    out, = session.run(None, {"images": np.ones((1, 3, 896, 768), dtype=np.float32)})
    assert out.shape == (1, 2, 112 * 96 + 56 * 48 + 28 * 24)
    assert out[0, :, 0].tolist() == [4, 4] and out[0, :, -1].tolist() == [752, 880]       # x, then y
    _export(tmp_path / "other.onnx", 1280, points=_grid(1280, 1280)[0] + 1)
    with pytest.raises(ValueError, match="not a YOLOv8 export"):
        _resized_model(tmp_path / "other.onnx", 1280, (896, 768))
