import importlib.util
from unittest import mock

import pytest
from newspaper_ocr import Pipeline


def _spec(*present):
    """find_spec stub: truthy for module names in *present*, None otherwise."""
    return lambda name: object() if name in present else None


def test_auto_detector_prefers_doclayout_when_available():
    with mock.patch.object(importlib.util, "find_spec",
                           side_effect=_spec("doclayout_yolo", "paddlex")):
        assert Pipeline._resolve_detector_name("auto") == "doclayout_yolo"


def test_auto_detector_prefers_paddlex_when_no_doclayout():
    with mock.patch.object(importlib.util, "find_spec", side_effect=_spec("paddlex")):
        assert Pipeline._resolve_detector_name("auto") == "paddlex"


def test_auto_detector_falls_back_to_as_yolo_with_warning():
    with mock.patch.object(importlib.util, "find_spec", return_value=None):
        with pytest.warns(UserWarning, match="as_yolo"):
            assert Pipeline._resolve_detector_name("auto") == "as_yolo"


def test_explicit_detector_name_passes_through():
    assert Pipeline._resolve_detector_name("as_yolo") == "as_yolo"
    assert Pipeline._resolve_detector_name("paddlex") == "paddlex"


def test_pipeline_from_strings():
    try:
        pipe = Pipeline(detector="as_yolo", recognizer="tesseract", output="text")
    except (ImportError, KeyError, FileNotFoundError):
        pytest.skip("Required backends not available")
    assert pipe.detector is not None
    assert pipe.recognizer is not None
    assert pipe.formatter is not None


def test_pipeline_default():
    try:
        pipe = Pipeline()
    except (ImportError, KeyError, FileNotFoundError):
        pytest.skip("Default backends not available")
    assert pipe.detector is not None


def test_pipeline_with_layout_processing_disabled():
    try:
        pipe = Pipeline(layout_processing=False)
    except (ImportError, KeyError, FileNotFoundError):
        pytest.skip("Required backends not available")
    assert not pipe.layout_processor.enabled


def test_hole_fill_detector_wraps_primary_in_union():
    from PIL import Image
    from newspaper_ocr.detectors.base import Detector
    from newspaper_ocr.detectors.union import UnionDetector
    from newspaper_ocr.models import PageLayout

    class Empty(Detector):
        def detect(self, image):
            return PageLayout(image=image, width=image.size[0], height=image.size[1])

    primary, secondary = Empty(), Empty()
    pipe = Pipeline(detector=primary, hole_fill_detector=secondary,
                    recognizer=lambda img: "", residual_ocr=False)
    assert isinstance(pipe.detector, UnionDetector)
    assert pipe.detector.primary is primary and pipe.detector.secondary is secondary
    assert pipe.analyze(Image.new("RGB", (50, 50), "white")).regions == []

    assert Pipeline(detector=primary, recognizer=lambda img: "",
                    residual_ocr=False).detector is primary


def test_region_recognizer_batch_hook_reads_page_once():
    from PIL import Image
    from newspaper_ocr.detectors.base import Detector
    from newspaper_ocr.models import BBox, PageLayout, Region
    from newspaper_ocr.recognizers.base import RegionRecognizer

    class TwoBoxes(Detector):
        def detect(self, image):
            regions = [Region(bbox=BBox(0, 0, 10, 10), image=image.crop((0, 0, 10, 10)),
                              label="text", confidence=1.0),
                       Region(bbox=BBox(0, 20, 10, 30), image=image.crop((0, 20, 10, 30)),
                              label="text", confidence=1.0)]
            return PageLayout(image=image, regions=regions, width=50, height=50,
                              ordered=True)

    class Batched(RegionRecognizer):
        calls = 0

        def recognize(self, region):
            raise AssertionError("per-region path should not run")

        def recognize_regions(self, page_image, regions):
            Batched.calls += 1
            for i, r in enumerate(regions):
                r.text = f"t{i}"
            return regions

    pipe = Pipeline(detector=TwoBoxes(), recognizer=Batched(), residual_ocr=False)
    layout = pipe.analyze(Image.new("RGB", (50, 50), "white"))
    assert Batched.calls == 1
    assert [r.text for r in layout.regions] == ["t0", "t1"]


@pytest.mark.parametrize("residual_ocr, ordered, expect_run", [
    ("auto", False, True),
    ("auto", True, False),   # detector-supplied order: auto skips residual
    (True, True, True),      # explicit True still forces it
])
def test_residual_auto_skips_ordered_layouts(residual_ocr, ordered, expect_run):
    from PIL import Image
    from newspaper_ocr.detectors.base import Detector
    from newspaper_ocr.models import PageLayout

    class Empty(Detector):
        def detect(self, image):
            return PageLayout(image=image, width=50, height=50, ordered=ordered)

    pipe = Pipeline(detector=Empty(), recognizer=lambda img: "",
                    residual_ocr=residual_ocr)
    ran = []
    pipe.residual.recover = lambda layout: ran.append(1) or layout
    pipe.analyze(Image.new("RGB", (50, 50), "white"))
    assert bool(ran) == expect_run


def test_layout_overlaps_follow_the_detector():
    from newspaper_ocr.detectors.as_yolo import AsYoloDetector
    from newspaper_ocr.detectors.base import Detector
    from newspaper_ocr.detectors.union import UnionDetector
    from newspaper_ocr.models import PageLayout

    class Blocks(Detector):
        def detect(self, image):
            return PageLayout(image=image, width=image.size[0], height=image.size[1])

    class Units(Blocks):
        layout_overlaps = "keep"

    assert AsYoloDetector.layout_overlaps == "keep" and Detector.layout_overlaps == "merge"
    kw = dict(recognizer=lambda img: "", residual_ocr=False)
    assert Pipeline(detector=Blocks(), **kw).layout_processor.overlaps == "merge"
    assert Pipeline(detector=Units(), **kw).layout_processor.overlaps == "keep"
    assert Pipeline(detector=Units(), hole_fill_detector=Blocks(), **kw).layout_processor.overlaps == "keep"
    assert UnionDetector(Units(), Blocks()).layout_overlaps == "keep"
    assert Pipeline(detector=Units(), layout_overlaps="merge", **kw).layout_processor.overlaps == "merge"
    with pytest.raises(ValueError):
        Pipeline(detector=Units(), layout_overlaps="trim", **kw)


def test_later_settings_are_last_so_positional_calls_keep_working():
    import inspect
    params = list(inspect.signature(Pipeline.__init__).parameters)
    assert params[-4:] == ["layout_overlaps", "page_order", "stray_mark_filter", "long_s"]          # added later, in this order
    assert params[params.index("layout_processing") + 1] == "text_cleaning"


def test_layout_processor_pickled_before_overlaps_keeps_merging():
    import pickle
    from newspaper_ocr.layout_processor import LayoutProcessor
    lp = LayoutProcessor()
    del lp.__dict__["overlaps"]                     # as pickled before the attribute existed
    q = pickle.loads(pickle.dumps(lp))
    assert q.overlaps == "merge"
    from PIL import Image
    from newspaper_ocr.models import BBox, PageLayout, Region
    img = Image.new("RGB", (1000, 1500), "white")
    regs = [Region(bbox=BBox(100, 100, 500, 300), image=img.crop((100, 100, 500, 300)), label="text", confidence=0.9),
            Region(bbox=BBox(100, 310, 500, 500), image=img.crop((100, 310, 500, 500)), label="text", confidence=0.9)]
    out = q.process(PageLayout(image=img, regions=regs, width=1000, height=1500))
    assert len(out.regions) == 1                    # still merges stacked blocks, as before


def test_keep_preserves_a_nested_headline_with_its_own_amount():
    """End to end: AS-style nested boxes, both read; dedup keeps the nested read's amount."""
    from PIL import Image
    from newspaper_ocr.detectors.base import Detector
    from newspaper_ocr.models import BBox, PageLayout, Region
    from newspaper_ocr.recognizers.base import RegionRecognizer

    texts = {(100, 100, 600, 900): "The town council met last night.\nBonds amount to the sum voted.",
             (100, 500, 600, 560): "Bonds amount to $50,000 the sum voted."}

    class Units(Detector):
        layout_overlaps = "keep"

        def detect(self, image):
            regs = [Region(bbox=BBox(*b), image=image.crop(b), label=lab, confidence=0.9)
                    for b, lab in zip(texts, ("article", "headline"))]
            return PageLayout(image=image, regions=regs, width=image.size[0], height=image.size[1])

    class Lookup(RegionRecognizer):
        def recognize(self, region):
            region.text = texts[region.bbox.to_tuple()]
            return region

    page = Pipeline(detector=Units(), recognizer=Lookup(), residual_ocr=False).analyze(
        Image.new("RGB", (1000, 1500), "white"))
    assert sorted(r.text for r in page.regions) == sorted(texts.values())


def test_region_dedup_auto_runs_for_line_recognizers_when_boxes_are_kept():
    """The base install's default, AS YOLO + Tesseract: nested boxes would otherwise be read twice."""
    from newspaper_ocr.detectors.base import Detector
    from newspaper_ocr.models import PageLayout
    from newspaper_ocr.recognizers.base import LineRecognizer

    class Blocks(Detector):
        def detect(self, image):
            return PageLayout(image=image, width=image.size[0], height=image.size[1])

    class Units(Blocks):
        layout_overlaps = "keep"

    class Lines(LineRecognizer):
        def recognize(self, line):
            return line

    kw = dict(recognizer=Lines(), residual_ocr=False)
    assert Pipeline(detector=Units(), **kw)._dedup_regions()
    assert not Pipeline(detector=Blocks(), **kw)._dedup_regions()            # unchanged for merge layouts
    assert not Pipeline(detector=Units(), region_dedup=False, **kw)._dedup_regions()
    assert Pipeline(detector=Blocks(), region_dedup=True, **kw)._dedup_regions()


def test_keep_line_recognizer_reads_a_nested_headline_once():
    """End to end with a line recognizer: the nested headline, read inside its article too, comes out once."""
    from PIL import Image
    from newspaper_ocr.detectors.base import Detector
    from newspaper_ocr.models import BBox, Line, PageLayout, Region
    from newspaper_ocr.recognizers.base import LineRecognizer

    words = {(100, 100, 600, 140): "THE COUNCIL MEETS", (100, 200, 600, 240): "The council meets tonight.",
             (100, 250, 600, 290): "Bonds amount to $1.00 each."}

    def lines(*keys):
        return [Line(bbox=BBox(*k), image=None) for k in keys]

    class Units(Detector):
        layout_overlaps = "keep"

        def detect(self, image):
            art = Region(bbox=BBox(100, 100, 600, 900), image=image.crop((100, 100, 600, 900)), label="article",
                         confidence=0.9, lines=lines(*words))
            head = Region(bbox=BBox(100, 100, 600, 150), image=image.crop((100, 100, 600, 150)), label="headline",
                          confidence=0.9, lines=lines((100, 100, 600, 140)))
            return PageLayout(image=image, regions=[art, head], width=image.size[0], height=image.size[1],
                              lines_detected=True)

    class Lookup(LineRecognizer):
        def recognize(self, line):
            line.text = words[line.bbox.to_tuple()]
            line.confidence = 95
            return line

    page = Pipeline(detector=Units(), recognizer=Lookup(), residual_ocr=False, text_cleaning=False).analyze(
        Image.new("RGB", (1000, 1500), "white"))
    text = "\n".join(r.text for r in page.regions)
    assert text.count("THE COUNCIL MEETS") == 1 and "$1.00" in text


def test_contained_only_dedup_is_for_kept_layouts():
    from newspaper_ocr.detectors.base import Detector
    from newspaper_ocr.models import PageLayout
    from newspaper_ocr.recognizers.base import LineRecognizer

    class Blocks(Detector):
        def detect(self, image):
            return PageLayout(image=image, width=image.size[0], height=image.size[1])

    class Units(Blocks):
        layout_overlaps = "keep"

    class Lines(LineRecognizer):
        def recognize(self, line):
            return line

    kw = dict(recognizer=Lines(), residual_ocr=False)
    assert Pipeline(detector=Units(), **kw)._dedup_contained_only()
    assert not Pipeline(detector=Blocks(), region_dedup=True, **kw)._dedup_contained_only()   # as before


@pytest.mark.parametrize("outer, inner", [("Wholesale prices this week.", "SALE"),
                                          ("Tickets $100. Coat check $1.00.", "Tickets $1.00")])
def test_keep_does_not_dedup_a_nested_read_that_only_looks_contained(outer, inner):
    from PIL import Image
    from newspaper_ocr.detectors.base import Detector
    from newspaper_ocr.models import BBox, PageLayout, Region
    from newspaper_ocr.recognizers.base import RegionRecognizer

    texts = {(100, 100, 600, 900): outer, (100, 100, 600, 160): inner}

    class Units(Detector):
        layout_overlaps = "keep"

        def detect(self, image):
            regs = [Region(bbox=BBox(*b), image=image.crop(b), label=lab, confidence=0.9)
                    for b, lab in zip(texts, ("article", "headline"))]
            return PageLayout(image=image, regions=regs, width=image.size[0], height=image.size[1])

    class Lookup(RegionRecognizer):
        def recognize(self, region):
            region.text = texts[region.bbox.to_tuple()]
            return region

    page = Pipeline(detector=Units(), recognizer=Lookup(), residual_ocr=False).analyze(
        Image.new("RGB", (1000, 1500), "white"))
    assert sorted(r.text for r in page.regions) == sorted([outer, inner])
