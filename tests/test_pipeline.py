import pytest
from newspaper_ocr.pipeline import Pipeline
from newspaper_ocr.models import BBox, Line, Region, PageLayout
from newspaper_ocr.detectors.base import Detector
from newspaper_ocr.recognizers.base import LineRecognizer, RegionRecognizer
from newspaper_ocr.formatters.base import Formatter
from PIL import Image
import numpy as np


class MockDetector(Detector):
    def detect(self, image):
        w, h = image.size
        line_img = image.crop((0, 0, w, 30))
        line = Line(bbox=BBox(0, 0, w, 30), image=line_img)
        region = Region(bbox=BBox(0, 0, w, h), image=image, label="article", lines=[line])
        return PageLayout(image=image, regions=[region], width=w, height=h)


class MockRecognizer(LineRecognizer):
    def recognize(self, line):
        line.text = "mock text"
        line.confidence = 0.99
        return line


class MockFormatter(Formatter):
    def format(self, layout):
        return layout.text


def test_pipeline_end_to_end():
    pipe = Pipeline(
        detector=MockDetector(),
        recognizer=MockRecognizer(),
        output=MockFormatter(),
        layout_processing=False,
    )
    img = Image.fromarray(np.zeros((100, 200, 3), dtype=np.uint8))
    result = pipe.run(img)
    assert "mock text" in result


def test_load_image_accepts_path(tmp_path):
    p = tmp_path / "page.png"
    Image.fromarray(np.zeros((20, 30, 3), dtype=np.uint8)).save(str(p))
    for arg in (str(p), p):
        img = Pipeline._load_image(arg)
        assert isinstance(img, Image.Image)
        assert img.mode == "RGB"


def test_load_image_converts_grayscale():
    gray = Image.new("L", (30, 20))
    assert Pipeline._load_image(gray).mode == "RGB"


def test_load_image_rejects_non_image():
    import pytest

    with pytest.raises(TypeError):
        Pipeline._load_image(42)


def test_analyze_accepts_grayscale_and_path(tmp_path):
    # A grayscale page must not crash the detector path (regression: passing a
    # non-RGB image or a path used to fail deep inside detect()).
    p = tmp_path / "gray.png"
    Image.new("L", (200, 100)).save(str(p))
    pipe = Pipeline(
        detector=MockDetector(),
        recognizer=MockRecognizer(),
        output=MockFormatter(),
        layout_processing=False,
    )
    assert "mock text" in pipe.run(str(p))
    assert "mock text" in pipe.run(Image.new("L", (200, 100)))


def test_pipeline_ocr_from_path(tmp_path):
    img = Image.fromarray(np.zeros((100, 200, 3), dtype=np.uint8))
    img_path = tmp_path / "test.png"
    img.save(str(img_path))
    pipe = Pipeline(
        detector=MockDetector(),
        recognizer=MockRecognizer(),
        output=MockFormatter(),
        layout_processing=False,
    )
    result = pipe.ocr(str(img_path))
    assert "mock text" in result


def test_pipeline_batch(tmp_path):
    img = Image.fromarray(np.zeros((100, 200, 3), dtype=np.uint8))
    paths = []
    for i in range(3):
        p = tmp_path / f"test_{i}.png"
        img.save(str(p))
        paths.append(str(p))
    pipe = Pipeline(
        detector=MockDetector(),
        recognizer=MockRecognizer(),
        output=MockFormatter(),
        layout_processing=False,
    )
    results = pipe.ocr_batch(paths)
    assert len(results) == 3
    assert all("mock text" in r for r in results)


# ---------------------------------------------------------------------------
# Fallback recognizer tests
# ---------------------------------------------------------------------------

class LowConfRecognizer(LineRecognizer):
    """Primary recognizer that always returns low-confidence results."""
    def recognize(self, line):
        line.text = "low conf"
        line.confidence = 0.3  # 30 on 0-100 scale — below default threshold of 70
        return line


class HighConfRecognizer(LineRecognizer):
    """Primary recognizer that always returns high-confidence results."""
    def recognize(self, line):
        line.text = "high conf"
        line.confidence = 0.95  # 95 on 0-100 scale — above threshold
        return line


class FallbackLineRecognizer(LineRecognizer):
    """Fallback recognizer (LineRecognizer variant)."""
    def __init__(self):
        self.call_count = 0

    def recognize(self, line):
        self.call_count += 1
        line.text = "fallback text"
        line.confidence = 0.95
        return line


class FallbackRegionRecognizer(RegionRecognizer):
    """Fallback recognizer (RegionRecognizer variant)."""
    def __init__(self):
        self.call_count = 0

    def recognize(self, region):
        self.call_count += 1
        region.text = "region fallback"
        return region


def _make_img():
    return Image.fromarray(np.zeros((100, 200, 3), dtype=np.uint8))


def test_fallback_triggered_when_confidence_low():
    """Fallback LineRecognizer is invoked when primary confidence is below threshold."""
    fallback = FallbackLineRecognizer()
    pipe = Pipeline(
        detector=MockDetector(),
        recognizer=LowConfRecognizer(),
        fallback=fallback,
        fallback_threshold=70,
        output=MockFormatter(),
        layout_processing=False,
        text_cleaning=False,
    )
    result = pipe.run(_make_img())
    assert "fallback text" in result
    assert fallback.call_count == 1


def test_fallback_not_triggered_when_confidence_high():
    """Fallback is NOT invoked when primary confidence exceeds threshold."""
    fallback = FallbackLineRecognizer()
    pipe = Pipeline(
        detector=MockDetector(),
        recognizer=HighConfRecognizer(),
        fallback=fallback,
        fallback_threshold=70,
        output=MockFormatter(),
        layout_processing=False,
        text_cleaning=False,
    )
    result = pipe.run(_make_img())
    assert "high conf" in result
    assert fallback.call_count == 0


def test_fallback_none_does_not_change_behavior():
    """Pipeline without fallback works exactly as before."""
    pipe = Pipeline(
        detector=MockDetector(),
        recognizer=LowConfRecognizer(),
        fallback=None,
        output=MockFormatter(),
        layout_processing=False,
        text_cleaning=False,
    )
    result = pipe.run(_make_img())
    assert "low conf" in result


def test_fallback_region_recognizer_wraps_line():
    """A RegionRecognizer used as fallback is wrapped correctly around a line."""
    fallback = FallbackRegionRecognizer()
    pipe = Pipeline(
        detector=MockDetector(),
        recognizer=LowConfRecognizer(),
        fallback=fallback,
        fallback_threshold=70,
        output=MockFormatter(),
        layout_processing=False,
        text_cleaning=False,
    )
    result = pipe.run(_make_img())
    assert "region fallback" in result
    assert fallback.call_count == 1


def test_fallback_threshold_boundary():
    """Line with confidence exactly at threshold is NOT sent to fallback."""
    fallback = FallbackLineRecognizer()

    class ExactThresholdRecognizer(LineRecognizer):
        def recognize(self, line):
            line.text = "exact"
            line.confidence = 0.70  # exactly 70 on 0-100 scale
            return line

    pipe = Pipeline(
        detector=MockDetector(),
        recognizer=ExactThresholdRecognizer(),
        fallback=fallback,
        fallback_threshold=70,
        output=MockFormatter(),
        layout_processing=False,
        text_cleaning=False,
    )
    result = pipe.run(_make_img())
    assert "exact" in result
    assert fallback.call_count == 0


class MarkupRecognizer(RegionRecognizer):
    def recognize(self, region):
        region.text = "<table><tr><td>A</td><td>1</td></tr></table>"
        return region


def _markup_pipeline(**kwargs):
    return Pipeline(
        detector=MockDetector(), recognizer=MarkupRecognizer(),
        output=MockFormatter(), layout_processing=False, residual_ocr=False, **kwargs,
    )


def test_markup_stripped_by_default():
    img = Image.fromarray(np.zeros((100, 200, 3), dtype=np.uint8))
    assert _markup_pipeline().run(img) == "A\t1"


def test_markup_raw_keeps_model_output():
    img = Image.fromarray(np.zeros((100, 200, 3), dtype=np.uint8))
    assert "<td>" in _markup_pipeline(markup="raw").run(img)


def test_markup_rejects_unknown_mode():
    import pytest
    with pytest.raises(ValueError):
        _markup_pipeline(markup="html")


class OverlapDetector(Detector):
    """A page whose layout reads the same paragraph twice (outer + inner box)."""

    def detect(self, image):
        w, h = image.size
        boxes = [BBox(0, 0, w, h), BBox(5, 5, w - 5, h // 2)]
        regions = [Region(bbox=b, image=image.crop(b.to_tuple()), label="text") for b in boxes]
        return PageLayout(image=image, regions=regions, width=w, height=h, ordered=True)


class SameTextRecognizer(RegionRecognizer):
    def recognize(self, region):
        region.text = "Duff withdraws from the race for student body president."
        return region


def _dedup_pipeline(**kwargs):
    return Pipeline(detector=OverlapDetector(), recognizer=SameTextRecognizer(),
                    output=MockFormatter(), residual_ocr=False,
                    layout_processing=False, **kwargs)


def test_region_dedup_on_by_default_for_region_recognizers():
    img = Image.fromarray(np.zeros((100, 200, 3), dtype=np.uint8))
    assert len(_dedup_pipeline().analyze(img).regions) == 1


def test_region_dedup_can_be_turned_off():
    img = Image.fromarray(np.zeros((100, 200, 3), dtype=np.uint8))
    assert len(_dedup_pipeline(region_dedup=False).analyze(img).regions) == 2


# --- empty-read rescue -------------------------------------------------------


class ClassifiedsDetector(Detector):
    """One page-sized primary region (a classifieds page boxed as a 'table'),
    plus a second detector's paragraph boxes inside it as alternates."""

    def __init__(self, label="table"):
        self.label = label

    def detect(self, image):
        w, h = image.size
        big = Region(bbox=BBox(0, 0, w, h), image=image, label=self.label)
        alts = [Region(bbox=BBox(10, 10 + 40 * k, w // 2, 40 + 40 * k), image=None,
                       label="plain_text") for k in range(3)]
        alts.append(Region(bbox=BBox(w // 2, 10, w - 10, 60), image=None, label="figure"))
        return PageLayout(image=image, regions=[big], width=w, height=h,
                          ordered=True, alternates=alts)


class EmptyBigReadRecognizer(RegionRecognizer):
    """Reads the page-sized region as empty and each small box as an ad."""

    def recognize(self, region):
        region.text = "" if region.bbox.x0 == 0 and region.bbox.y0 == 0 else \
            f"FOR RENT: room near campus, ad {region.bbox.y0}"
        return region


def _rescue_pipeline(label="table", **kwargs):
    return Pipeline(detector=ClassifiedsDetector(label), recognizer=EmptyBigReadRecognizer(),
                    output=MockFormatter(), residual_ocr=False, layout_processing=False,
                    **kwargs)


def _page_img():
    return Image.fromarray(np.full((200, 300, 3), 255, dtype=np.uint8))


def test_empty_big_read_is_rescued_from_alternates():
    regions = _rescue_pipeline().analyze(_page_img()).regions
    assert [r.source for r in regions] == ["rescue"] * 3          # figure alternate skipped
    assert all(r.text.startswith("FOR RENT") for r in regions)
    assert [r.bbox.y0 for r in regions] == [10, 50, 90]            # reading order kept


def test_headline_regions_are_not_rescued():
    regions = _rescue_pipeline(label="title").analyze(_page_img()).regions
    assert len(regions) == 1 and regions[0].label == "title"


def test_rescue_can_be_turned_off():
    regions = _rescue_pipeline(rescue_empty_reads=False).analyze(_page_img()).regions
    assert len(regions) == 1 and regions[0].text == ""


def test_rescue_keeps_region_when_alternates_read_less():
    class AllEmpty(RegionRecognizer):
        def recognize(self, region):
            region.text = ""
            return region
    pipe = Pipeline(detector=ClassifiedsDetector(), recognizer=AllEmpty(), output=MockFormatter(),
                    residual_ocr=False, layout_processing=False)
    regions = pipe.analyze(_page_img()).regions
    assert len(regions) == 1 and regions[0].label == "table"


def test_empty_html_table_counts_as_empty():
    class EmptyTable(EmptyBigReadRecognizer):
        def recognize(self, region):
            region = super().recognize(region)
            if region.text == "":
                region.text = "<table>" + "<tr><td></td><td></td></tr>" * 10 + "</table>"
            return region
    pipe = Pipeline(detector=ClassifiedsDetector(), recognizer=EmptyTable(), output=MockFormatter(),
                    residual_ocr=False, layout_processing=False)
    regions = pipe.analyze(_page_img()).regions
    assert [r.source for r in regions] == ["rescue"] * 3


# --- CJK filter --------------------------------------------------------------


class CjkTailRecognizer(RegionRecognizer):
    """Reads the top half as English and the bottom half as invented Chinese."""

    def recognize(self, region):
        region.text = "信" if region.bbox.y0 else "The council met on Tuesday evening."
        return region


class TwoBoxDetector(Detector):
    def detect(self, image):
        w, h = image.size
        regions = [Region(bbox=BBox(0, 0, w, h // 2), image=image, label="text"),
                   Region(bbox=BBox(0, h // 2, w, h), image=image, label="text")]
        return PageLayout(image=image, regions=regions, width=w, height=h)


def _cjk_pipeline(**kwargs):
    return Pipeline(detector=TwoBoxDetector(), recognizer=CjkTailRecognizer(),
                    output=MockFormatter(), residual_ocr=False, layout_processing=False,
                    **kwargs)


def test_cjk_hallucination_is_blanked_by_default():
    regions = _cjk_pipeline().analyze(_page_img()).regions
    assert regions[1].text == "" and regions[1].status == "hallucination"


def test_cjk_hallucination_is_reread_from_a_bigger_crop():
    """A blanked region gets one more read from a padded, upscaled crop (#35)."""
    seen = []

    class ReadsWhenBig(RegionRecognizer):
        def recognize(self, region):
            seen.append(region.image.size)
            if not region.bbox.y0:
                region.text = "The council met on Tuesday evening."
            elif region.image.size[1] > 200:  # the re-read crop is upscaled
                region.text = "CITY NEWS"
            else:
                region.text = "信"
            return region

    pipe = Pipeline(detector=TwoBoxDetector(), recognizer=ReadsWhenBig(),
                    output=MockFormatter(), residual_ocr=False, layout_processing=False)
    page = _page_img()
    regions = pipe.analyze(page).regions
    assert regions[1].text == "CITY NEWS" and regions[1].status == "ok"
    assert regions[1].text_primary == "信"
    w, h = page.size
    assert seen[-1] == (2 * w, 2 * (h - h // 2 + Pipeline.REREAD_PAD))


class StrayCjk(RegionRecognizer):
    """Swaps one word for its Chinese translation unless the crop is upscaled."""

    def __init__(self, reread_text="Steamers are on the way by rail from other towns."):
        self.reread_text, self.sizes = reread_text, []

    def recognize(self, region):
        self.sizes.append(region.image.size)
        if region.bbox.y0:
            region.text = "The council met on Tuesday evening."
        elif len(self.sizes) > 2:                     # the re-read of the upscaled crop
            region.text = self.reread_text
        else:
            region.text = "Steam船 are on the way by rail from other towns."
        return region


def _stray_pipeline(rec):
    return Pipeline(detector=TwoBoxDetector(), recognizer=rec, output=MockFormatter(),
                    residual_ocr=False, layout_processing=False)


def test_a_word_swapped_for_cjk_is_reread_upscaled():
    """GLM-OCR wrote "Steam船" for "Steamers" (as-reocr): stripping loses the
    word; a 1.5x upscaled re-read recovers it."""
    rec = StrayCjk()
    page = _page_img()
    r = _stray_pipeline(rec).analyze(page).regions[0]
    assert r.text == "Steamers are on the way by rail from other towns."
    w, h = page.size
    assert rec.sizes[-1] == (round(w * 1.5), round(h // 2 * 1.5))


@pytest.mark.parametrize("reread", ["Steam船 are on the way by rail from other towns.",
                                    "Notice to all creditors of the estate of John Brown, deceased."])
def test_a_stray_cjk_reread_that_still_has_cjk_or_disagrees_is_not_used(reread):
    r = _stray_pipeline(StrayCjk(reread)).analyze(_page_img()).regions[0]
    assert r.text == "Steam are on the way by rail from other towns."


def test_a_word_swapped_for_another_script_is_reread_upscaled():
    """GLM-OCR puts a Tamil (or Tibetan, Arabic, U+FFFD) fragment where a word
    was; that region is re-read like a CJK one and the word spliced in."""
    rec_first = "Steam\u0bbf\u0bb0 are on the way by rail from other towns."

    class StrayTamil(StrayCjk):
        def recognize(self, region):
            region = super().recognize(region)
            if region.text.startswith("Steam\u8239"):
                region.text = rec_first
            return region

    r = _stray_pipeline(StrayTamil()).analyze(_page_img()).regions[0]
    assert r.text == "Steamers are on the way by rail from other towns."
    assert r.text_primary == rec_first


def test_cjk_filter_can_be_turned_off():
    regions = _cjk_pipeline(cjk_filter=False).analyze(_page_img()).regions
    assert regions[1].text == "信"


class HebrewTail(RegionRecognizer):
    """English on top, a printed Yiddish line below (with one stray CJK char
    when *cjk*)."""

    def __init__(self, tail="די פארווערטס"):
        self.tail = tail

    def recognize(self, region):
        region.text = self.tail if region.bbox.y0 else "The council met on Tuesday evening."
        return region


def _script_pipeline(rec, **kwargs):
    return Pipeline(detector=TwoBoxDetector(), recognizer=rec, output=MockFormatter(),
                    residual_ocr=False, layout_processing=False, **kwargs)


def test_foreign_scripts_cjk_keeps_a_printed_hebrew_line():
    yiddish = HebrewTail().tail
    assert _script_pipeline(HebrewTail()).analyze(_page_img()).regions[1].status == "hallucination"
    r = _script_pipeline(HebrewTail(), foreign_scripts="cjk").analyze(_page_img()).regions[1]
    assert r.text == yiddish and r.status == "ok"
    r = _script_pipeline(HebrewTail(yiddish + " 表"),
                         foreign_scripts="cjk").analyze(_page_img()).regions[1]
    assert r.text == yiddish                      # the CJK still goes


def test_foreign_scripts_cjk_still_blanks_cjk():
    regions = _cjk_pipeline(foreign_scripts="cjk").analyze(_page_img()).regions
    assert regions[1].text == "" and regions[1].status == "hallucination"


@pytest.mark.parametrize("off", ["none", None, False])
def test_foreign_scripts_none_keeps_everything(off):
    assert _cjk_pipeline(foreign_scripts=off).analyze(_page_img()).regions[1].text == "信"
    r = _script_pipeline(HebrewTail(), foreign_scripts=off).analyze(_page_img()).regions[1]
    assert r.text == HebrewTail().tail


def test_cjk_filter_false_overrides_foreign_scripts():
    pipe = _cjk_pipeline(cjk_filter=False, foreign_scripts="all")
    assert pipe.foreign_scripts == frozenset()
    assert pipe.analyze(_page_img()).regions[1].text == "信"
    pipe.cjk_filter = True                       # the attribute still works as a switch
    assert pipe.foreign_scripts == _cjk_pipeline().foreign_scripts


def test_foreign_scripts_rejects_a_bad_value():
    with pytest.raises(ValueError):
        _cjk_pipeline(foreign_scripts="latin")
    with pytest.raises(ValueError):
        _cjk_pipeline(cjk_filter=False, foreign_scripts="latin")


def test_cjk_setting_accepts_a_hebrew_reread_of_a_blanked_region():
    """A Yiddish heading read as Chinese is blanked; under "cjk" the bigger-crop
    re-read in Hebrew is a real read and replaces the blank."""
    yiddish = HebrewTail().tail

    class ReadsWhenBig(RegionRecognizer):
        def recognize(self, region):
            if not region.bbox.y0:
                region.text = "The council met on Tuesday evening."
            else:
                region.text = yiddish if region.image.size[1] > 200 else "信"
            return region

    r = _script_pipeline(ReadsWhenBig(), foreign_scripts="cjk").analyze(_page_img()).regions[1]
    assert r.text == yiddish and r.status == "ok"
    r = _script_pipeline(ReadsWhenBig()).analyze(_page_img()).regions[1]
    assert r.text == "" and r.status == "hallucination"      # "all": Hebrew isn't a read


def test_cjk_setting_splices_a_hebrew_word_back():
    first = "Der Forverts 表 is a daily paper."
    reread = "Der Forverts די is a daily paper."
    assert Pipeline._splice_recovered(first, reread, "cjk") == reread
    assert Pipeline._splice_recovered(first, reread) is None       # "all": Hebrew is foreign
    assert Pipeline._splice_recovered(first, "Der Forverts ве is a daily paper.",
                                      {"cjk", "cyrillic"}) is None


def test_a_stray_tamil_fragment_is_left_for_cjk_setting():
    """With "cjk" a Tamil fragment isn't foreign: no re-read, no strip."""
    first = "Steamிர are on the way by rail from other towns."

    class StrayTamil(StrayCjk):
        def recognize(self, region):
            region = super().recognize(region)
            if region.text.startswith("Steam船"):
                region.text = first
            return region

    rec = StrayTamil()
    r = _script_pipeline(rec, foreign_scripts="cjk").analyze(_page_img()).regions[0]
    assert r.text == first and len(rec.sizes) == 2


# --- reading pictures --------------------------------------------------------


class PictureDetector(Detector):
    """A page-wide picture with an already-boxed text block inside it."""

    def detect(self, image):
        w, h = image.size
        pic = Region(bbox=BBox(0, 0, w, h), image=image, label="image")
        inner = Region(bbox=BBox(10, 10, 60, 40), image=image.crop((10, 10, 60, 40)),
                       label="text")
        return PageLayout(image=image, regions=[pic, inner], width=w, height=h, ordered=True)


class PictureReader(RegionRecognizer):
    """Skips pictures like MinerU; reads any 'text' crop as *answer*."""

    picture_reads = True

    def __init__(self, answer="KEMP'S BALSAM THE BEST COUGH CURE"):
        self.answer = answer
        self.crops = []

    def recognize(self, region):
        if region.label == "image":
            region.text = ""
        elif region.bbox.x0 == 0:          # the picture, re-read as text
            self.crops.append(region.image)
            region.text = self.answer
        else:
            region.text = "Already read."
        return region


def _picture_pipeline(rec, **kwargs):
    return Pipeline(detector=PictureDetector(), recognizer=rec, output=MockFormatter(),
                    residual_ocr=False, layout_processing=False, **kwargs)


def _ink_page():
    return Image.fromarray(np.zeros((100, 200, 3), dtype=np.uint8))


def test_picture_text_is_read_and_label_kept():
    rec = PictureReader()
    regions = _picture_pipeline(rec).analyze(_ink_page()).regions
    assert regions[0].label == "image"
    assert regions[0].text == "KEMP'S BALSAM THE BEST COUGH CURE"
    # The text box inside the picture was whited out before the re-read.
    crop = np.asarray(rec.crops[0])
    assert crop[20:30, 20:50].min() == 255 and crop[60:90, 100:190].max() == 0


def test_picture_reads_need_three_words_and_no_latex():
    for answer in ("B-A-T", r"\( \frac{1 + u}{7} = 70\% \)"):
        regions = _picture_pipeline(PictureReader(answer)).analyze(_ink_page()).regions
        assert regions[0].text == ""


def test_read_pictures_follows_the_recognizer_unless_forced():
    class Plain(PictureReader):
        picture_reads = False
    assert _picture_pipeline(Plain()).analyze(_ink_page()).regions[0].text == ""
    forced = _picture_pipeline(Plain(), read_pictures=True).analyze(_ink_page())
    assert forced.regions[0].text.startswith("KEMP'S")
    off = _picture_pipeline(PictureReader(), read_pictures=False).analyze(_ink_page())
    assert off.regions[0].text == ""


# --- picture text filter (#55) ----------------------------------------------


class NoisyPictureReader(RegionRecognizer):
    """Reads the text region as prose, one figure as photo noise and one
    figure as ad copy that shares the page's words."""

    def recognize(self, region):
        region.text = {
            "plain_text": "The steamers of the Royal Mail Line sail weekly for Liverpool.",
            "figure": ("Ae ee a a Maes aie oR atime Wost Sek Sees" if region.bbox.y0 < 100
                       else "Royal Mail Steamers to Liverpool weekly"),
        }[region.label]
        return region


class NoisyPictureDetector(Detector):
    def detect(self, image):
        w, h = image.size
        regions = [Region(bbox=BBox(0, 0, w, 90), image=image, label="figure"),
                   Region(bbox=BBox(0, 100, w, 150), image=image, label="plain_text"),
                   Region(bbox=BBox(0, 160, w, 200), image=image, label="figure")]
        return PageLayout(image=image, regions=regions, width=w, height=h)


def test_photo_noise_is_dropped_but_ad_copy_kept():
    pipe = Pipeline(detector=NoisyPictureDetector(), recognizer=NoisyPictureReader(),
                    output=MockFormatter(), residual_ocr=False, layout_processing=False,
                    picture_text_filter=True)
    pipe.PICTURE_TEXT_MIN_PAGE_WORDS = 5     # the toy page has ten words
    regions = pipe.analyze(_page_img()).regions
    by_y = {r.bbox.y0: r for r in regions}
    assert by_y[0].text == "" and by_y[0].text_primary.startswith("Ae ee")
    assert by_y[160].text == "Royal Mail Steamers to Liverpool weekly"


def test_picture_text_filter_can_be_turned_off():
    pipe = Pipeline(detector=NoisyPictureDetector(), recognizer=NoisyPictureReader(),
                    output=MockFormatter(), residual_ocr=False, layout_processing=False,
                    picture_text_filter=False)
    regions = pipe.analyze(_page_img()).regions
    assert {r.bbox.y0: r for r in regions}[0].text.startswith("Ae ee")


def test_picture_text_filter_auto_is_off_for_region_recognizers():
    """VLM reads of pictures are real copy, so "auto" leaves them alone."""
    pipe = Pipeline(detector=NoisyPictureDetector(), recognizer=NoisyPictureReader(),
                    output=MockFormatter(), residual_ocr=False, layout_processing=False)
    assert not pipe.picture_text_filter


def test_picture_text_kept_when_there_is_nothing_to_compare():
    """Codex repros: too little page text outside pictures, or too few words
    in the read, means the read isn't judged."""
    pipe = Pipeline(detector=NoisyPictureDetector(), recognizer=NoisyPictureReader(),
                    output=MockFormatter(), residual_ocr=False, layout_processing=False,
                    picture_text_filter=True)
    pipe.PICTURE_TEXT_MIN_PAGE_WORDS = 10_000
    regions = pipe.analyze(_page_img()).regions
    assert {r.bbox.y0: r for r in regions}[0].text.startswith("Ae ee")


def test_a_vlm_refusal_is_blanked_and_reread():
    """A read that is only chatter is blanked as a hallucination and read again
    from the bigger crop; real text elsewhere is untouched."""
    class Refuses(RegionRecognizer):
        def recognize(self, region):
            if not region.bbox.y0:
                region.text = "The council met on Tuesday evening."
            elif region.image.size[1] > 200:          # the bigger re-read crop
                region.text = "CITY NEWS"
            else:
                region.text = "This image contains no text."
            return region

    pipe = Pipeline(detector=TwoBoxDetector(), recognizer=Refuses(), output=MockFormatter(),
                    residual_ocr=False, layout_processing=False, refusal_filter=True)
    top, bottom = pipe.analyze(_page_img()).regions
    assert top.text == "The council met on Tuesday evening."
    assert bottom.text == "CITY NEWS" and bottom.text_primary == "This image contains no text."


def test_the_refusal_filter_can_be_turned_off():
    class Refuses(RegionRecognizer):
        def recognize(self, region):
            region.text = "This image contains no text." if region.bbox.y0 else "The council met."
            return region

    pipe = Pipeline(detector=TwoBoxDetector(), recognizer=Refuses(), output=MockFormatter(),
                    residual_ocr=False, layout_processing=False, cjk_filter=False, refusal_filter=False)
    assert pipe.analyze(_page_img()).regions[1].text == "This image contains no text."


def test_refusals_are_removed_by_default():
    class Refuses(RegionRecognizer):
        def recognize(self, region):
            region.text = "This image contains no text." if region.bbox.y0 else "The council met."
            return region

    pipe = Pipeline(detector=TwoBoxDetector(), recognizer=Refuses(), output=MockFormatter(),
                    residual_ocr=False, layout_processing=False, cjk_filter=False)
    r = pipe.analyze(_page_img()).regions[1]
    assert r.text == "" and r.status == "hallucination"


def test_a_refusal_repeated_by_the_reread_is_not_accepted():
    """Codex review of #70: the bigger-crop re-read gave the same refusal and it
    was taken as an ok read."""
    class AlwaysRefuses(RegionRecognizer):
        def recognize(self, region):
            region.text = "This image contains no text." if region.bbox.y0 else "The council met."
            return region

    pipe = Pipeline(detector=TwoBoxDetector(), recognizer=AlwaysRefuses(), output=MockFormatter(),
                    residual_ocr=False, layout_processing=False, refusal_filter=True, cjk_filter=False)
    r = pipe.analyze(_page_img()).regions[1]
    assert r.text == "" and r.status == "hallucination"


def test_a_short_cjk_region_accepts_the_recovered_word():
    """Codex review of #70: "甜菜 market" re-read as "steady market" scored 0.63
    against the stripped text and was refused."""
    rec = StrayCjk()
    rec.recognize = lambda region, _r=rec: _short(region, _r)
    r = _stray_pipeline(rec).analyze(_page_img()).regions[0]
    assert r.text == "steady market"


def _short(region, rec):
    rec.sizes.append(region.image.size)
    if region.bbox.y0:
        region.text = "The council met on Tuesday evening."
    elif len(rec.sizes) > 2:
        region.text = "steady market"
    else:
        region.text = "甜菜 market"
    region.status = "ok"
    return region


def test_a_stray_cjk_reread_keeps_the_earlier_raw_read():
    """text_primary from before (a loop's raw read) isn't overwritten by the CJK filter."""
    from newspaper_ocr.script_filter import drop_cjk_hallucinations
    page = _page_img()
    w, h = page.size
    regions = [Region(bbox=BBox(0, 0, w, h // 2), image=page, label="text"),
               Region(bbox=BBox(0, h // 2, w, h), image=page, label="text")]
    regions[0].text, regions[0].text_primary = "Steam船 are on the way.", "Steam船 are on the way. loop loop loop"
    regions[1].text = "The council met on Tuesday evening."
    out = drop_cjk_hallucinations(PageLayout(image=page, regions=regions, width=w, height=h))
    assert out.regions[0].text_primary == "Steam船 are on the way. loop loop loop"


class TestStrayCjkSplice:
    """Codex round 2 of #70: only the recovered word comes from the re-read."""

    @staticmethod
    def _run(first, reread):
        class Rec(RegionRecognizer):
            calls = 0

            def recognize(self, region):
                Rec.calls += 1
                region.status = "ok"
                if region.bbox.y0:
                    region.text = "The council met on Tuesday evening."
                else:
                    region.text = reread if Rec.calls > 2 else first
                return region

        pipe = Pipeline(detector=TwoBoxDetector(), recognizer=Rec(), output=MockFormatter(),
                        residual_ocr=False, layout_processing=False)
        return pipe.analyze(_page_img()).regions[0].text

    @pytest.mark.parametrize("first,reread,expected", [
        ("甜菜 market at $18", "steady market at $99", "steady market at $18"),
        ("甜菜 market. John Smith paid $125 on Tuesday.", "steady market. John Smyth paid $925 on Tuesday.",
         "steady market. John Smith paid $125 on Tuesday."),
        ("甜菜 market. John Smith paid $125 on Tuesday.", "market. John Smyth paid $925 on Tuesday.",
         "market. John Smith paid $125 on Tuesday."),            # nothing recovered: stripped, nothing rewritten
        ("quiet and甜菜 market", "quiet and 1,000 market", "quiet and market"),   # not a word
    ])
    def test_names_and_amounts_stay_as_first_read(self, first, reread, expected):
        assert self._run(first, reread) == expected

    def test_a_refusal_as_the_reread_recovers_nothing(self):
        assert self._run("Steam船 are on the way.", "This image contains no text.") == "Steam are on the way."


@pytest.mark.parametrize("first,reread,expected", [
    # Codex round 3 of #70: the recovery sits between the first read's own context
    ("The head船 appeared", "The headland appeared", "The headland appeared"),
    ("The 船market rose", "The stock market rose", "The stock market rose"),
    ("Steam船 1,000", "Steam room 1,000", "Steam room 1,000"),
    ("The 船-水 fell", "The A-B fell", "The A-B fell"),
    ("Steam\t\tboats 船 here", "Steam\t\tboats dock here", "Steam\t\tboats dock here"),   # tabs untouched
    ("a 船 b", "a ship ship b", None),                                 # a repeated word
    ("The 船 rose", "The a b c d e f g h rose", None),                  # more than 3 words
    ("The the 船 the", "The the dock the", None),                       # an anchor that isn't unique
    # other foreign scripts are spliced the same way
    ("so far as the\u0bbf\u0bb0upper is", "so far as the supper is", "so far as the supper is"),
    ("Roberts 225 Cut\u0f42\u0f0b Grove Ave.", "Roberts 225 Cutage Grove Ave.",
     "Roberts 225 Cutage Grove Ave."),
    # the first read's own letters around the run aren't rewritten ("Cut" -> "Cottage")
    ("Roberts 225 Cut\u0f42\u0f0b Grove Ave.", "Roberts 225 Cottage Grove Ave.", None),
    ("Mrs. L\ufffds Baxter Harris", "Mrs. Lois Baxter Harris", "Mrs. Lois Baxter Harris"),
    # a multiword fragment, and one wrapped in bidi marks, is one run (Codex review)
    ("The morning \u0627\u0644\u0646\u0627\u062f\u064a \u0627\u0644\u062b\u0642\u0627\u0641\u064a came early on Monday.",
     "The morning train came early on Monday.", "The morning train came early on Monday."),
    ("The morning \u200f\u0627\u0644\u0646\u0627\u062f\u064a\u200f came early on Monday.",
     "The morning train came early on Monday.", "The morning train came early on Monday."),
])
def test_splice_by_context(first, reread, expected):
    assert Pipeline._splice_recovered(first, reread) == expected
