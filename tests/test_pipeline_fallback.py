"""Region-level chunking and do-no-harm fallback in the Pipeline."""

import pytest
from PIL import Image

from newspaper_ocr.detectors.base import Detector
from newspaper_ocr.models import BBox, Line, PageLayout, Region
from newspaper_ocr.pipeline import Pipeline
from newspaper_ocr.recognizers.base import LineRecognizer, RegionRecognizer


class _NoopDetector(Detector):
    def detect(self, image):
        return PageLayout(image=image, regions=[], width=0, height=0)


class _HeightSensitive(RegionRecognizer):
    """Times out on images taller than *tall_px*, otherwise returns band text."""

    def __init__(self, tall_px=500):
        self.tall_px = tall_px
        self.seen_heights = []

    def recognize(self, region):
        h = region.image.size[1]
        self.seen_heights.append(h)
        if h > self.tall_px:
            region.text, region.status = "[OCR timeout]", "timeout"
        else:
            region.text, region.status = f"band{h}", "ok"
        return region


class _Fixed(RegionRecognizer):
    def __init__(self, text, status):
        self.text, self.status = text, status

    def recognize(self, region):
        region.text, region.status = self.text, self.status
        return region


class _PerCall(RegionRecognizer):
    """Returns a preset (text, status) for each successive call."""

    def __init__(self, results):
        self.results = list(results)
        self.i = 0

    def recognize(self, region):
        text, status = self.results[self.i]
        self.i += 1
        region.text, region.status = text, status
        return region


class _LineRec(LineRecognizer):
    def recognize(self, line):
        return line


def _pipe(recognizer, fallback=None, **kw):
    return Pipeline(
        detector=_NoopDetector(),
        recognizer=recognizer,
        output="text",
        fallback=fallback,
        **kw,
    )


def _region(h, status="timeout", text="[OCR timeout]"):
    return Region(
        bbox=BBox(0, 0, 300, h),
        image=Image.new("RGB", (300, h), "white"),
        label="plain_text",
        text=text,
        status=status,
    )


class TestChunkRegion:
    def test_all_bands_ok_gives_ok(self):
        pipe = _pipe(_HeightSensitive(tall_px=500), chunk_tall_regions=True,
                     chunk_height=500, chunk_overlap=50)
        out = pipe._chunk_region(_region(1200))
        assert out.status == "ok"
        assert "band" in out.text
        # three bands: 500, 500, 300 -> all <= 500, none time out
        assert pipe.recognizer.seen_heights == [500, 500, 300]

    def test_some_band_timeout_gives_chunked_partial(self):
        # tall_px=400 => the 500px bands time out, the 300px tail is read
        pipe = _pipe(_HeightSensitive(tall_px=400), chunk_tall_regions=True,
                     chunk_height=500, chunk_overlap=50)
        out = pipe._chunk_region(_region(1200))
        assert out.status == "chunked_partial"
        assert out.text == "band300"

    def test_nothing_recovered_keeps_timeout(self):
        pipe = _pipe(_HeightSensitive(tall_px=100), chunk_tall_regions=True,
                     chunk_height=500, chunk_overlap=50)
        out = pipe._chunk_region(_region(1200))
        assert out.status == "timeout"
        assert out.text == "[OCR timeout]"

    def test_errored_band_is_chunked_partial_not_ok(self):
        # bands: ok, error (empty -> content lost), ok. Must not report "ok".
        rec = _PerCall([("top text", "ok"), ("", "error"), ("bottom text", "ok")])
        pipe = _pipe(rec, chunk_tall_regions=True, chunk_height=500, chunk_overlap=50)
        out = pipe._chunk_region(_region(1200))
        assert out.status == "chunked_partial"
        assert "top text" in out.text and "bottom text" in out.text


class _Batching(_HeightSensitive):
    """_HeightSensitive with a ``recognize_regions`` that records each call's size."""

    def __init__(self, tall_px=500):
        super().__init__(tall_px)
        self.calls = []

    def recognize_regions(self, page_image, regions):
        self.calls.append(len(regions))
        return [self.recognize(r) for r in regions]


class _OneDetector(Detector):
    def __init__(self, heights):
        self.heights = heights

    def detect(self, image):
        regions, y = [], 0
        for h in self.heights:            # stacked, one column, no overlaps
            regions.append(Region(bbox=BBox(0, y, 300, y + h), image=image.crop((0, y, 300, y + h)),
                                  label="plain_text", confidence=0.9))
            y += h + 20
        return PageLayout(image=image, regions=regions, width=image.width, height=image.height)


class TestChunkBatch:
    def test_bands_of_every_region_go_in_one_call(self):
        # two tall regions time out whole; their 3 + 2 bands are re-read in one batch
        rec = _Batching(tall_px=500)
        pipe = _pipe(rec, chunk_tall_regions=True, chunk_height=500, chunk_overlap=50)
        out = pipe._chunk_regions([_region(1200), _region(800)])
        assert rec.calls == [5]
        assert [r.status for r in out] == ["ok", "ok"]
        assert rec.seen_heights == [500, 500, 300, 500, 350]

    def test_ladder_batches_chunk_rereads_on_a_page(self):
        rec = _Batching(tall_px=500)
        pipe = Pipeline(detector=_OneDetector([1200, 300, 800]), recognizer=rec, output="text",
                        chunk_tall_regions=True, chunk_height=500, chunk_overlap=50,
                        residual_ocr=False, short_read_check=False)
        layout = pipe.analyze(Image.new("RGB", (300, 2400), "gray"))
        # first pass: all 3 regions in one call; then both timed-out regions' bands in one call
        assert rec.calls == [3, 5]
        assert all(r.status == "ok" for r in layout.regions)

    def test_looping_bands_rechunked_in_one_call(self):
        # band_tall_regions splits the 1,800-px region into bands that all time out
        # (> 500 px); every band's sub-bands are then re-read in a single call
        rec = _Batching(tall_px=500)
        pipe = Pipeline(detector=_OneDetector([1800]), recognizer=rec, output="text",
                        band_tall_regions=1000, chunk_tall_regions=True, chunk_height=500,
                        chunk_overlap=50, residual_ocr=False, short_read_check=False)
        layout = pipe.analyze(Image.new("RGB", (300, 2400), "gray"))
        assert len(rec.calls) == 2 and rec.calls[0] == 2
        assert layout.regions[0].status == "ok"

    def test_short_batch_result_raises_instead_of_shifting_text(self):
        class _Short(_Batching):
            def recognize_regions(self, page_image, regions):
                return super().recognize_regions(page_image, regions)[:-1]

        pipe = _pipe(_Short(tall_px=500), chunk_tall_regions=True, chunk_height=500, chunk_overlap=50)
        with pytest.raises(RuntimeError, match="4 reads for 5 bands"):
            pipe._chunk_regions([_region(1200), _region(800)])

    def test_bands_sent_in_bounded_batches(self, monkeypatch):
        rec = _Batching(tall_px=500)
        pipe = _pipe(rec, chunk_tall_regions=True, chunk_height=500, chunk_overlap=50)
        monkeypatch.setattr(Pipeline, "CHUNK_BATCH", 2)
        out = pipe._chunk_regions([_region(1200), _region(800)])
        assert rec.calls == [2, 2, 1]
        assert [r.status for r in out] == ["ok", "ok"]

    def test_bands_of_each_region_keep_their_own_text(self):
        # distinct text per band, a failed middle band in the first region
        class _ByHeight(_Batching):
            def recognize(self, region):
                self.seen_heights.append(region.image.size[1])
                y = region.bbox.y0
                region.text, region.status = (("", "error") if (region.bbox.y1 - region.bbox.y0 == 500 and y == 450)
                                              else (f"y{y}", "ok"))
                return region

        rec = _ByHeight()
        pipe = _pipe(rec, chunk_tall_regions=True, chunk_height=500, chunk_overlap=50)
        a, b = _region(1200), _region(800)
        b.bbox = BBox(0, 5000, 300, 5800)
        out = pipe._chunk_regions([a, b])
        assert out[0].status == "chunked_partial" and "y0" in out[0].text and "y900" in out[0].text
        assert out[1].status == "ok" and "y5000" in out[1].text and "y0" not in out[1].text

    def test_batch_that_shortens_its_input_in_place_still_raises(self):
        class _Shrink(_Batching):
            def recognize_regions(self, page_image, regions):
                out = super().recognize_regions(page_image, regions)
                del regions[-1]
                return regions

        pipe = _pipe(_Shrink(tall_px=500), chunk_tall_regions=True, chunk_height=500, chunk_overlap=50)
        with pytest.raises(RuntimeError, match="4 reads for 5 bands"):
            pipe._chunk_regions([_region(1200), _region(800)])

    def test_crops_released_between_batches(self, monkeypatch):
        import gc
        import weakref
        alive = []

        class _Track(_Batching):
            def recognize_regions(self, page_image, regions):
                gc.collect()
                self.calls.append(sum(r() is not None for r in alive))
                alive.extend(weakref.ref(r.image) for r in regions)
                return [self.recognize(r) for r in regions]

        rec = _Track(tall_px=500)
        pipe = _pipe(rec, chunk_tall_regions=True, chunk_height=500, chunk_overlap=50)
        monkeypatch.setattr(Pipeline, "CHUNK_BATCH", 2)
        pipe._chunk_regions([_region(1200), _region(800)])
        assert rec.calls == [0, 0, 0]          # no earlier batch's crops still alive

    def test_without_recognize_regions_bands_read_one_by_one(self):
        rec = _HeightSensitive(tall_px=500)
        pipe = _pipe(rec, chunk_tall_regions=True, chunk_height=500, chunk_overlap=50)
        out = pipe._chunk_regions([_region(1200), _region(800)])
        assert [r.status for r in out] == ["ok", "ok"]
        assert rec.seen_heights == [500, 500, 300, 500, 350]


class TestRegionFallback:
    def test_timeout_replaced_by_any_usable_read(self):
        pipe = _pipe(_Fixed("x", "ok"), fallback=_Fixed("recovered text", "ok"))
        out = pipe._apply_region_fallback(_region(200, "timeout", "[OCR timeout]"))
        assert out.status == "ok"
        assert out.text == "recovered text"
        assert out.text_primary == "[OCR timeout]"
        assert out.engine == "_Fixed"

    def test_no_loss_accepts_repetition(self):
        pipe = _pipe(_Fixed("x", "ok"), fallback=_Fixed("looped bits", "repetition"))
        out = pipe._apply_region_fallback(_region(200, "error", ""))
        assert out.status == "repetition"
        assert out.text == "looped bits"

    def test_partial_not_replaced_by_repetition(self):
        pipe = _pipe(_Fixed("x", "ok"), fallback=_Fixed("still looping", "repetition"))
        region = _region(200, "repetition", "partial real text")
        out = pipe._apply_region_fallback(region)
        # do no harm: partial text stays because the fallback read isn't clean
        assert out.status == "repetition"
        assert out.text == "partial real text"
        assert out.text_primary == ""

    def test_partial_replaced_only_by_clean_read(self):
        pipe = _pipe(_Fixed("x", "ok"), fallback=_Fixed("clean full text", "ok"))
        out = pipe._apply_region_fallback(_region(200, "repetition", "partial"))
        assert out.status == "ok"
        assert out.text == "clean full text"
        assert out.text_primary == "partial"

    def test_ok_region_is_untouched(self):
        fb = _Fixed("should not run", "ok")
        pipe = _pipe(_Fixed("x", "ok"), fallback=fb)
        out = pipe._apply_region_fallback(_region(200, "ok", "good text"))
        assert out.text == "good text"
        assert out.engine == ""

    def test_useless_fallback_read_is_ignored(self):
        pipe = _pipe(_Fixed("x", "ok"), fallback=_Fixed("[OCR timeout]", "timeout"))
        out = pipe._apply_region_fallback(_region(200, "timeout", "[OCR timeout]"))
        assert out.status == "timeout"
        assert out.text_primary == ""

    def test_line_fallback_for_region_primary_is_rejected(self):
        with pytest.raises(ValueError, match="region-level fallback"):
            _pipe(_Fixed("x", "ok"), fallback=_LineRec())


class TestAnalyzeIntegration:
    def test_ladder_chunk_then_fallback(self):
        # primary always times out (whole region and every band), so chunking
        # recovers nothing and the fallback recognizer recovers the region.
        pipe = _pipe(
            _Fixed("[OCR timeout]", "timeout"),
            fallback=_Fixed("fallback recovered", "ok"),
            chunk_tall_regions=True,
            layout_processing=False,
        )
        layout = PageLayout(
            image=Image.new("RGB", (300, 1200)),
            regions=[_region(1200)],
            width=300,
            height=1200,
        )
        # drive just the region-recognition stage via analyze() with a prebuilt layout
        pipe.detector = type("D", (Detector,), {"detect": lambda self, img: layout})()
        out = pipe.analyze(Image.new("RGB", (300, 1200)))
        r = out.regions[0]
        assert r.status == "ok"
        assert r.text == "fallback recovered"
        assert r.engine == "_Fixed"

    def test_looping_tall_region_is_reread_in_bands(self):
        """A tall region that looped is re-read in bands, so the text after the
        loop point isn't lost; the raw read stays in text_primary (#35)."""

        class LoopsWhenTall(_HeightSensitive):
            def recognize(self, region):
                h = region.image.size[1]
                self.seen_heights.append(h)
                if h > self.tall_px:
                    region.text_primary = "start loop loop loop loop"
                    region.text, region.status = "start loop loop", "repetition"
                else:
                    region.text, region.status = f"band{h}", "ok"
                return region

        pipe = _pipe(LoopsWhenTall(tall_px=500), chunk_tall_regions=True,
                     layout_processing=False, residual_ocr=False)
        layout = PageLayout(image=Image.new("RGB", (300, 1200)),
                            regions=[_region(1200, status="ok", text="")],
                            width=300, height=1200)
        pipe.detector = type("D", (Detector,), {"detect": lambda self, img: layout})()
        r = pipe.analyze(Image.new("RGB", (300, 1200))).regions[0]
        assert r.status == "ok"
        assert "band" in r.text and "loop" not in r.text
        assert r.text_primary == "start loop loop loop loop"


class TestBandTallRegions:
    """band_tall_regions: regions taller than N px are read as bands up front."""

    @staticmethod
    def _analyze(pipe, regions, h=1200):
        layout = PageLayout(image=Image.new("RGB", (300, h)), regions=regions,
                            width=300, height=h)
        pipe.detector = type("D", (Detector,), {"detect": lambda self, img: layout})()
        return pipe.analyze(Image.new("RGB", (300, h))).regions

    def test_tall_regions_are_read_in_bands_and_short_ones_whole(self):
        class Distinct(_HeightSensitive):
            # each band's text names its top, so the seam merge sees different lines
            def recognize(self, region):
                r = super().recognize(region)
                if r.image.size[1] != 300:
                    r.text = f"band{r.image.size[1]} from y={r.bbox.y0}"
                return r

        rec = Distinct(tall_px=10_000)
        pipe = _pipe(rec, band_tall_regions=500, chunk_overlap=50,
                     layout_processing=False, residual_ocr=False, short_read_check=False,
                     region_dedup=False)  # the test boxes overlap
        tall, short = self._analyze(pipe, [_region(1200, "ok", ""), _region(300, "ok", "")])
        assert sorted(rec.seen_heights) == [300, 433, 433, 434]   # three even bands; 300 whole
        assert tall.status == "ok" and tall.text.count("band") == 3
        assert short.text == "band300"

    def test_bands_go_through_one_batched_call(self):
        class Batched(RegionRecognizer):
            calls, sizes = 0, []

            def recognize(self, region):
                raise AssertionError("per-region path should not run")

            def recognize_regions(self, page_image, regions):
                Batched.calls += 1
                Batched.sizes = [r.image.size[1] for r in regions]
                for r in regions:
                    r.text, r.status = f"read{r.image.size[1]}", "ok"
                return regions

        pipe = _pipe(Batched(), band_tall_regions=500, chunk_overlap=50,
                     layout_processing=False, residual_ocr=False, short_read_check=False,
                     region_dedup=False)  # the test boxes overlap
        tall, short = self._analyze(pipe, [_region(1200, "ok", ""), _region(300, "ok", "")])
        assert Batched.calls == 1
        assert Batched.sizes == [433, 433, 434, 300]
        assert tall.status == "ok" and short.text == "read300"

    def test_a_looping_band_marks_the_region_partial(self):
        class LoopsOnSecond(RegionRecognizer):
            def __init__(self):
                self.n = 0

            def recognize(self, region):
                self.n += 1
                if self.n == 2:
                    region.text_primary = "x x x x x x"
                    region.text, region.status = "x x", "repetition"
                else:
                    region.text, region.status = f"part{self.n}", "ok"
                return region

        pipe = _pipe(LoopsOnSecond(), band_tall_regions=500, chunk_overlap=50,
                     layout_processing=False, residual_ocr=False, short_read_check=False,
                     region_dedup=False)  # the test boxes overlap
        (r,) = self._analyze(pipe, [_region(1200, "ok", "")])
        assert r.status == "chunked_partial"
        assert "part1" in r.text and "part3" in r.text
        assert r.text_primary == "part1\nx x x x x x\npart3"     # the whole raw read, not only the looping band

    def test_off_by_default(self):
        rec = _HeightSensitive(tall_px=10_000)
        pipe = _pipe(rec, layout_processing=False, residual_ocr=False, short_read_check=False,
                     region_dedup=False)  # the test boxes overlap
        self._analyze(pipe, [_region(1200, "ok", "")])
        assert rec.seen_heights == [1200]


class TestLoopingBandsAreReread:
    """With chunk_tall_regions, a band that loops is re-read in chunk_height bands
    before the region's bands are joined."""

    def test_a_looping_band_is_reread_smaller(self):
        class LoopsAbove(RegionRecognizer):
            def __init__(self, px):
                self.px, self.heights = px, []

            def recognize(self, region):
                h = region.image.size[1]
                self.heights.append(h)
                if h > self.px:
                    region.text_primary = "loop loop loop loop"
                    region.text, region.status = "loop", "repetition"
                else:
                    region.text, region.status = f"line{len(self.heights)}", "ok"
                return region

        rec = LoopsAbove(px=250)
        pipe = _pipe(rec, band_tall_regions=500, chunk_overlap=20, chunk_tall_regions=True,
                     chunk_height=250, layout_processing=False, residual_ocr=False,
                     short_read_check=False, region_dedup=False)
        layout = PageLayout(image=Image.new("RGB", (300, 900)),
                            regions=[_region(900, "ok", "")], width=300, height=900)
        pipe.detector = type("D", (Detector,), {"detect": lambda self, img: layout})()
        (r,) = pipe.analyze(Image.new("RGB", (300, 900))).regions
        assert r.status == "ok"
        assert "loop" not in r.text and "line" in r.text
        assert max(h for h in rec.heights[2:]) <= 250      # the re-reads were small bands

    def test_without_chunk_tall_regions_the_loop_stands(self):
        class AlwaysLoops(RegionRecognizer):
            calls = 0

            def recognize(self, region):
                AlwaysLoops.calls += 1
                region.text, region.status = "loop", "repetition"
                return region

        pipe = _pipe(AlwaysLoops(), band_tall_regions=500, chunk_overlap=20,
                     layout_processing=False, residual_ocr=False, short_read_check=False)
        layout = PageLayout(image=Image.new("RGB", (300, 900)),
                            regions=[_region(900, "ok", "")], width=300, height=900)
        pipe.detector = type("D", (Detector,), {"detect": lambda self, img: layout})()
        (r,) = pipe.analyze(Image.new("RGB", (300, 900))).regions
        assert r.status == "chunked_partial"
        assert AlwaysLoops.calls == 2                        # the two bands, no re-reads


class TestBandTallRegionsChecks:
    """Codex review of #65: argument checks, even bands, the full raw read."""

    @pytest.mark.parametrize("bad", [0, -1, True, 2.5, "1000"])
    def test_band_height_must_be_a_positive_int(self, bad):
        with pytest.raises(ValueError):
            _pipe(_Fixed("x", "ok"), band_tall_regions=bad)

    def test_overlap_must_be_under_half_a_band(self):
        with pytest.raises(ValueError):
            _pipe(_Fixed("x", "ok"), band_tall_regions=100, chunk_overlap=50)

    def test_new_parameters_come_after_the_old_ones(self):
        """Inserting band_tall_regions mid-signature turned a positional
        residual_ocr into a band height: new keywords go at the end."""
        import inspect
        params = list(inspect.signature(Pipeline.__init__).parameters)
        assert params.index("band_tall_regions") > params.index("read_pictures")
        assert params.index("refusal_filter") > params.index("band_tall_regions")
        assert params.index("foreign_scripts") > params.index("refusal_filter")

    @pytest.mark.parametrize("height,band,ov", [(1001, 1000, 50), (2501, 50, 0), (6421, 100, 20),
                                                (1200, 500, 50), (999, 1000, 60), (3000, 101, 50)])
    def test_bands_are_even_and_cover_the_region(self, height, band, ov):
        pipe = _pipe(_Fixed("x", "ok"), band_tall_regions=band, chunk_overlap=ov)
        spans = pipe._even_spans(height)
        sizes = [b - a for a, b in spans]
        assert spans[0][0] == 0 and spans[-1][1] == height
        assert max(sizes) <= band and max(sizes) - min(sizes) <= 1
        assert all(spans[k][1] - spans[k + 1][0] == ov for k in range(len(spans) - 1))

    def test_overlap_just_under_half_a_band_is_allowed(self):
        _pipe(_Fixed("x", "ok"), band_tall_regions=101, chunk_overlap=50)

    @pytest.mark.parametrize("kw", [{"chunk_height": 0}, {"chunk_height": -5},
                                    {"chunk_overlap": 2.5}, {"chunk_overlap": True}])
    def test_chunk_settings_are_checked(self, kw):
        with pytest.raises(ValueError):
            _pipe(_Fixed("x", "ok"), **kw)

    def test_raw_read_covers_every_band(self):
        class LoopsOnSecond(RegionRecognizer):
            n = 0

            def recognize(self, region):
                LoopsOnSecond.n += 1
                if LoopsOnSecond.n == 2:
                    region.text_primary = "middle middle middle middle"
                    region.text, region.status = "middle", "repetition"
                else:
                    region.text, region.status = f"part{LoopsOnSecond.n}", "ok"
                return region

        pipe = _pipe(LoopsOnSecond(), band_tall_regions=500, chunk_overlap=20,
                     layout_processing=False, residual_ocr=False, short_read_check=False)
        layout = PageLayout(image=Image.new("RGB", (300, 1200)), regions=[_region(1200, "ok", "")],
                            width=300, height=1200)
        pipe.detector = type("D", (Detector,), {"detect": lambda self, img: layout})()
        (r,) = pipe.analyze(Image.new("RGB", (300, 1200))).regions
        assert "part1" in r.text_primary and "middle middle" in r.text_primary and "part3" in r.text_primary


class TestLoopBandRetryBudget:
    """Codex review of #67: with a recognizer that always times out, no region is
    re-read more than once (a whole read, its bands, and one chunk retry each)."""

    class AlwaysTimesOut(RegionRecognizer):
        def __init__(self):
            self.heights, self.boxes = [], []

        def recognize(self, region):
            self.heights.append(region.image.size[1]); self.boxes.append(region.bbox)
            region.text, region.status = "", "timeout"
            return region

    def _run(self, h):
        rec = self.AlwaysTimesOut()
        pipe = _pipe(rec, band_tall_regions=500, chunk_overlap=20, chunk_tall_regions=True,
                     chunk_height=250, layout_processing=False, residual_ocr=False,
                     short_read_check=False, region_dedup=False)
        layout = PageLayout(image=Image.new("RGB", (300, h)), regions=[_region(h, "ok", "")],
                            width=300, height=h)
        pipe.detector = type("D", (Detector,), {"detect": lambda self, img: layout})()
        pipe.analyze(Image.new("RGB", (300, h)))
        return rec

    def test_an_unbanded_region_is_chunked_once(self):
        rec = self._run(400)                      # read whole, then one chunk retry: 400, 250, 170
        assert rec.heights == [400, 250, 170]

    def test_a_banded_region_is_chunked_once_per_band(self):
        rec = self._run(900)                      # two bands, each re-read in 250-px chunks once
        bands = [h for h in rec.heights if h > 250]
        assert len(bands) == 2
        assert len(rec.heights) == 2 + 2 * 2      # no ladder retry after the join

    def test_retry_crops_carry_their_own_page_box(self):
        rec = self._run(400)
        assert [(b.y0, b.y1) for b in rec.boxes[1:]] == [(0, 250), (230, 400)]


def test_bands_with_no_pixel_overlap_keep_lookalike_entries():
    """Codex round 3: with chunk_overlap=0 two disjoint bands shared no line,
    yet "John Smyth & Co." replaced "John Smith & Co." with status ok."""
    class Directory(RegionRecognizer):
        def recognize(self, region):
            region.text = "John Smith & Co., grocers" if region.bbox.y0 == 0 else "John Smyth & Co., grocers"
            region.status = "ok"
            return region

    pipe = _pipe(Directory(), band_tall_regions=500, chunk_overlap=0, layout_processing=False,
                 residual_ocr=False, short_read_check=False, region_dedup=False)
    layout = PageLayout(image=Image.new("RGB", (300, 1000)), regions=[_region(1000, "ok", "")],
                        width=300, height=1000)
    pipe.detector = type("D", (Detector,), {"detect": lambda self, img: layout})()
    (r,) = pipe.analyze(Image.new("RGB", (300, 1000))).regions
    assert "Smith" in r.text and "Smyth" in r.text


class TestAFailedBandLeavesAGap:
    """Codex round 4: with the middle band timed out, the bands either side
    were merged as if they overlapped, and "John Smith & Co." was lost."""

    class Directory(RegionRecognizer):
        def recognize(self, region):
            y = region.bbox.y0
            region.status = "ok"
            if region.image.size[1] > 520 or 400 < y < 600:
                region.text, region.status = "", "timeout"
            elif y < 400:
                region.text = "John Smith & Co., grocers"
            else:
                region.text = "John Smyth & Co., grocers"
            return region

    def _run(self, **kw):
        pipe = _pipe(self.Directory(), layout_processing=False, residual_ocr=False,
                     short_read_check=False, region_dedup=False, **kw)
        layout = PageLayout(image=Image.new("RGB", (300, 1400)), regions=[_region(1400, "ok", "")],
                            width=300, height=1400)
        pipe.detector = type("D", (Detector,), {"detect": lambda self, img: layout})()
        (r,) = pipe.analyze(Image.new("RGB", (300, 1400))).regions
        return r

    def test_in_band_join(self):
        r = self._run(band_tall_regions=500, chunk_overlap=50)
        assert "Smith" in r.text and "Smyth" in r.text


class TestAFailedChunkLeavesAGap(TestAFailedBandLeavesAGap):
    """The same, in the chunk ladder's retry (needs retry crops with their own
    page box, which this branch adds)."""

    def test_in_chunk_retry(self):
        r = self._run(chunk_tall_regions=True, chunk_height=500, chunk_overlap=50)
        assert "Smith" in r.text and "Smyth" in r.text
