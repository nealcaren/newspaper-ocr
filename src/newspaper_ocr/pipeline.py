from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Callable
from PIL import Image
from newspaper_ocr import chunking
from newspaper_ocr.models import BBox, Line, PageLayout, Region
from newspaper_ocr.page_image import to_rgb
from newspaper_ocr.labels import FORMULA, FURNITURE, NOISE, PICTURE, TITLE, labels_with
from newspaper_ocr.detectors.base import Detector
from newspaper_ocr.recognizers.base import LineRecognizer, RegionRecognizer
from newspaper_ocr.formatters.base import Formatter

#: Region statuses that make a region eligible for fallback re-OCR.
#:   no-loss  — nothing usable to preserve, so any usable fallback read wins
#:   partial  — real but degraded text, so only a clean fallback read replaces it
_FALLBACK_NO_LOSS = {"timeout", "error"}
_FALLBACK_PARTIAL = {"repetition", "chunked_partial"}


def _inside(a: BBox, b: BBox) -> float:
    """Fraction of box *a* that lies inside box *b*."""
    ix = max(0, min(a.x1, b.x1) - max(a.x0, b.x0))
    iy = max(0, min(a.y1, b.y1) - max(a.y0, b.y0))
    area = max(0, a.x1 - a.x0) * max(0, a.y1 - a.y0)
    return ix * iy / area if area else 0.0


class Pipeline:
    def __init__(
        self,
        detector: Detector | str = "auto",
        recognizer: LineRecognizer | RegionRecognizer | str | Callable = "tesseract",
        output: Formatter | str = "text",
        recognizer_model: str | Path | None = None,
        model_cache_dir: str | Path | None = None,
        layout_processing: bool = True,
        text_cleaning: bool = True,
        spell_check: bool = False,
        device: str = "cpu",
        fallback: LineRecognizer | RegionRecognizer | str | Callable | None = None,
        fallback_threshold: float = 70,
        skip_lines: bool = False,
        chunk_tall_regions: bool = False,
        chunk_height: int = chunking.CHUNK_HEIGHT,
        chunk_overlap: int = chunking.CHUNK_OVERLAP,
        residual_ocr: bool | str = "auto",
        hole_fill_detector: Detector | str | None = None,
        markup: str = "plain",
        region_dedup: bool | str = "auto",
        rescue_empty_reads: bool = True,
        cjk_filter: bool = True,
        picture_text_filter: bool | str = "auto",
        short_read_check: bool | str = "auto",
        read_pictures: bool | str = "auto",
        band_tall_regions: int | None = None,
        refusal_filter: bool = True,
        foreign_scripts="all",
        word_geometry: str | bool | Callable | None = None,
        text_census: bool | str = "auto",
        layout_overlaps: str = "auto",
        page_order: bool = False,
        stray_mark_filter: bool = True,
        long_s: bool = True,
    ):
        from newspaper_ocr.detectors import DETECTORS
        from newspaper_ocr.recognizers import RECOGNIZERS
        from newspaper_ocr.formatters import FORMATTERS
        from newspaper_ocr.layout_processor import LayoutProcessor

        # Resolve detector
        def build_detector(spec):
            if not isinstance(spec, str):
                return spec
            det_cls = DETECTORS.get(self._resolve_detector_name(spec))
            return det_cls(model_dir=model_cache_dir, skip_lines=skip_lines)

        self.detector = build_detector(detector)

        # Optional hole fill: a second detector adds only the inked regions the
        # first one missed (see newspaper_ocr.detectors.union.UnionDetector).
        if hole_fill_detector is not None:
            from newspaper_ocr.detectors.union import UnionDetector
            self.detector = UnionDetector(
                self.detector, build_detector(hole_fill_detector)
            )

        # Resolve recognizer
        if isinstance(recognizer, str):
            rec_cls = RECOGNIZERS.get(recognizer)
            rec_kwargs = {}
            if recognizer_model:
                # TesseractRecognizer uses "model", EffocrRecognizer uses "model_dir"
                import inspect
                params = inspect.signature(rec_cls.__init__).parameters
                if "model" in params:
                    rec_kwargs["model"] = str(recognizer_model)
                elif "model_dir" in params:
                    rec_kwargs["model_dir"] = str(recognizer_model)
            self.recognizer = rec_cls(**rec_kwargs)
        else:
            self.recognizer = self._as_recognizer(recognizer)

        self.formatter = FORMATTERS.get(output)() if isinstance(output, str) else output

        # Resolve fallback recognizer (optional)
        if isinstance(fallback, str):
            fb_cls = RECOGNIZERS.get(fallback)
            self.fallback = fb_cls()
        elif fallback is None:
            self.fallback = None
        else:
            self.fallback = self._as_recognizer(fallback)

        # A region-level primary can only fall back to a region-level recognizer:
        # the region path re-OCRs whole regions, and the line-level fallback path
        # never runs for a region primary — so a line fallback would be silently
        # ignored. Reject it loudly instead.
        if (
            self.fallback is not None
            and isinstance(self.recognizer, RegionRecognizer)
            and not isinstance(self.fallback, RegionRecognizer)
        ):
            raise ValueError(
                "A region-level recognizer needs a region-level fallback; "
                f"got fallback={type(self.fallback).__name__}. Use a "
                "RegionRecognizer such as 'paddleocr-vl'."
            )

        # Threshold is on Tesseract's 0-100 scale; store as-is, compare against
        # line.confidence * 100 at runtime.
        self.fallback_threshold = fallback_threshold

        # Tall-region splitting for region-level recognizers (see _chunk_region).
        self.chunk_tall_regions = chunk_tall_regions
        self.chunk_height = chunk_height
        self.chunk_overlap = chunk_overlap
        # Read regions taller than this many pixels as overlapping bands from
        # the start, not only after a loop or timeout (see _split_tall).
        # None reads every region whole.
        if band_tall_regions is not None and (
            isinstance(band_tall_regions, bool) or not isinstance(band_tall_regions, int)
            or band_tall_regions <= 0
        ):
            raise ValueError(f"band_tall_regions must be a positive int (pixels) or None, "
                             f"got {band_tall_regions!r}")
        if isinstance(chunk_overlap, bool) or not isinstance(chunk_overlap, int) or chunk_overlap < 0:
            raise ValueError(f"chunk_overlap must be an int >= 0, got {chunk_overlap!r}")
        if isinstance(chunk_height, bool) or not isinstance(chunk_height, int) or chunk_height <= 0:
            raise ValueError(f"chunk_height must be a positive int, got {chunk_height!r}")
        if band_tall_regions is not None and not 2 * chunk_overlap < band_tall_regions:
            raise ValueError(f"chunk_overlap ({chunk_overlap}) must be under half of "
                             f"band_tall_regions ({band_tall_regions})")
        self.band_height = band_tall_regions
        # Cut the sentences a VLM writes about the image instead of a reading,
        # from a list of ones seen in real output (refusal_filter).
        if refusal_filter not in (False, True):
            raise ValueError(f"refusal_filter must be True or False; got {refusal_filter!r}")
        self.refusal_filter = refusal_filter

        # Word positions for region reads (word_geometry): "doctr" detects and
        # reads every word on the page and lays the recognizer's words on those
        # boxes; a callable (image -> list[word_geometry.DetWord]) supplies them.
        # text_census ("auto": on with word_geometry for region recognizers) uses
        # the same words to recover text the layout lost (word_geometry.census_repair).
        if word_geometry in (None, False):
            self.word_detector = None
        elif word_geometry in (True, "doctr", "doctr-regions"):
            from newspaper_ocr.word_geometry import DoctrWords
            # GPU when available; "doctr-regions" reads each region on its own crop
            self.word_detector = DoctrWords(scope="regions" if word_geometry == "doctr-regions" else "page")
        elif callable(word_geometry):
            self.word_detector = word_geometry
        else:
            raise ValueError(f'word_geometry must be None, "doctr", "doctr-regions" or a callable; '
                             f'got {word_geometry!r}')
        if self.word_detector is not None:
            from newspaper_ocr.word_geometry import has_wordfreq
            if not has_wordfreq():
                raise ImportError('word_geometry needs wordfreq for its dictionary checks: '
                                  'pip install "newspaper-ocr[words]"')
        if text_census not in (True, False, "auto"):
            raise ValueError(f'text_census must be True, False or "auto"; got {text_census!r}')
        self.text_census = text_census
        import threading
        self._local = threading.local()      # nested analysis (_expand_big_pictures), per thread

        # Layout post-processing
        # "auto": the detector's own policy (AS YOLO keeps its boxes; the
        # others dedup and merge); "merge" or "keep" overrides it.
        if layout_overlaps == "auto":
            layout_overlaps = getattr(self.detector, "layout_overlaps", "merge")
        self.layout_processor = LayoutProcessor(enabled=layout_processing,
                                                overlaps=layout_overlaps, page_order=page_order)

        # Text cleaning (dehyphenation + line joining)
        from newspaper_ocr.text_cleaner import TextCleaner
        self.text_cleaner = TextCleaner(enabled=text_cleaning)

        # Optional spell correction (off by default — it's aggressive)
        from newspaper_ocr.spell_checker import SpellChecker
        self.spell_checker = SpellChecker(enabled=spell_check)

        # VLMs answer in HTML tables, LaTeX and Markdown; "plain" (default)
        # strips that to newspaper text, "raw" keeps the model's markup.
        from newspaper_ocr.markup import MODES
        if markup not in MODES:
            raise ValueError(f"markup must be one of {MODES}; got {markup!r}")
        self.markup = markup

        # Drop regions that re-read another region's text (see
        # region_repair.drop_duplicate_regions). "auto" runs it for
        # region-level recognizers, whose overlapping boxes are each read whole.
        self.region_dedup = region_dedup

        # Re-read a large region that came back empty from the hole-fill
        # detector's boxes inside it (see _rescue_empty_reads).
        self.rescue_empty_reads = rescue_empty_reads

        # Blank CJK and other non-Latin text (Arabic, Hebrew, Cyrillic, Indic,
        # Thai, Tibetan, U+FFFD; not Greek) a VLM invented on a Latin-script
        # page (see newspaper_ocr.script_filter).  foreign_scripts picks which
        # scripts count as foreign: "all" (default), "cjk" (CJK, kana, Hangul
        # only: for papers that print Hebrew, Cyrillic, Arabic or Indic
        # script), "none"/None/False, or a collection of names from
        # script_filter.SCRIPTS.  cjk_filter is the older switch, kept for
        # callers: cjk_filter=False turns script filtering off whatever
        # foreign_scripts says (it is the same as foreign_scripts="none").
        from newspaper_ocr.script_filter import resolve_scripts
        self._foreign_scripts_setting = resolve_scripts(foreign_scripts)  # ValueError if bad
        self.cjk_filter = cjk_filter

        # Drop picture reads that don't look like the page's text (see
        # _filter_picture_text).  "auto" runs it for line recognizers such as
        # Tesseract, which read photos as letter noise; VLMs don't, and their
        # reads of an illustrated ad are real copy with words found nowhere
        # else on the page.
        if picture_text_filter == "auto":
            picture_text_filter = isinstance(self.recognizer, LineRecognizer)
        self.picture_text_filter = bool(picture_text_filter)

        # Drop the smudges, specks and column rules Tesseract reads as letters
        # (see stray_marks).  Only regions with Tesseract's word boxes are touched.
        self.stray_mark_filter = stray_mark_filter

        # The old long s that a region recognizer read as f ("fuch") back to s, on pages that show it (long_s).
        # Needs wordfreq; without it the text stays as read.
        self.long_s = long_s

        # Re-read boxes a region recognizer read short, judged by Tesseract
        # reads of the few sparse boxes (see short_reads; issue #54).  "auto"
        # turns it on for region recognizers when Tesseract is installed.
        if short_read_check == "auto":
            import shutil
            short_read_check = (isinstance(self.recognizer, RegionRecognizer)
                                and shutil.which("tesseract") is not None)
        self.short_read_check = bool(short_read_check)

        # Read the text in picture regions (see _read_pictures).  "auto" runs
        # it for recognizers that flag themselves safe for it (MinerU).
        if read_pictures == "auto":
            read_pictures = getattr(self.recognizer, "picture_reads", False)
        self.read_pictures = bool(read_pictures)

        # Residual second-pass recovery (mask detected boxes -> re-OCR leftover
        # ink). "auto" (default) enables it for recognizers that read whole
        # regions (region-level VLMs, and Tesseract in its default region mode),
        # gated block by block on text-likeness; it stays off for recognizers
        # reading detected lines, and "auto" also skips pages whose detector supplied
        # its own reading order (e.g. MinerU): its fine boxes leave little real
        # residue, and on NewsBench the pass only added duplicates there
        # (MinerU + DocLayout holes: 0.974 without, 0.966 with). True forces it
        # on for any region-capable recognizer; False disables it. See
        # newspaper_ocr.residual_ocr.ResidualOcr.
        self.residual = None
        self._residual_auto = residual_ocr == "auto"
        if residual_ocr:
            is_region = isinstance(self.recognizer, RegionRecognizer)
            # A line recognizer reading whole regions (Tesseract's default
            # mode="region") reads residual blocks the same way (#42).
            reads_regions = (getattr(self.recognizer, "mode", None) == "region"
                             and hasattr(self.recognizer, "recognize_region"))
            enable = (is_region or reads_regions) if residual_ocr == "auto" else True
            if enable:
                if not (is_region or hasattr(self.recognizer, "recognize_region")):
                    raise ValueError(
                        "residual_ocr needs a region-capable recognizer (a "
                        "RegionRecognizer, or a line recognizer exposing "
                        f"recognize_region); got {type(self.recognizer).__name__}."
                    )
                from newspaper_ocr.residual_ocr import ResidualOcr
                self.residual = ResidualOcr(recognizer=self.recognizer)
                if isinstance(self.fallback, RegionRecognizer):
                    self.residual.fallback = self.fallback

    @property
    def foreign_scripts(self) -> frozenset:
        """The scripts treated as foreign on a Latin-script page (empty: no
        script filtering).  Empty whenever ``cjk_filter`` is False."""
        return self._foreign_scripts_setting if self.cjk_filter else frozenset()

    @foreign_scripts.setter
    def foreign_scripts(self, value) -> None:
        from newspaper_ocr.script_filter import resolve_scripts
        self._foreign_scripts_setting = resolve_scripts(value)

    @staticmethod
    def _resolve_detector_name(detector: str) -> str:
        """Map the ``"auto"`` detector to the best available concrete detector.

        Preference order, best first: **DocLayout-YOLO**, then PaddleX
        (PP-DocLayout), then ``as_yolo``.  On NewsBench (dense, multi-column
        newspaper pages) DocLayout-YOLO + GLM-OCR leads PaddleX + GLM-OCR
        (0.970 vs 0.937 overall) — it proposes finer, more complete regions and
        needs no residual recovery — so ``"auto"`` prefers it when the
        ``doclayout-yolo`` package is installed, falls back to PaddleX when only
        that is present, and to ``as_yolo`` otherwise (with a warning, since it
        underperforms on broadsheets).  Any explicit name is returned unchanged
        (and resolves normally, erroring if unavailable).

        Install the preferred detector with ``newspaper-ocr[doclayout]`` (or
        ``[paddlex]``).
        """
        if detector != "auto":
            return detector
        import importlib.util

        if importlib.util.find_spec("doclayout_yolo") is not None:
            return "doclayout_yolo"
        if importlib.util.find_spec("paddlex") is not None:
            return "paddlex"
        import warnings

        warnings.warn(
            "Neither DocLayout-YOLO nor PaddleX is installed, so the 'auto' "
            "detector is falling back to 'as_yolo', which underperforms on dense "
            "newspaper pages. Install newspaper-ocr[doclayout] (best) or "
            "newspaper-ocr[paddlex] for substantially better layout detection.",
            stacklevel=3,
        )
        return "as_yolo"

    @staticmethod
    def _as_recognizer(recognizer):
        """Normalize a user-supplied recognizer into a recognizer object.

        Recognizer instances (or anything duck-typing ``recognize``) pass
        through untouched. A plain ``fn(image) -> text`` callable is wrapped in
        :class:`~newspaper_ocr.recognizers.custom.CallableRegionRecognizer` so
        folks can plug in their own OCR device — e.g. a call to OpenAI or
        OpenRouter — without subclassing.
        """
        if isinstance(recognizer, (LineRecognizer, RegionRecognizer)):
            return recognizer
        if hasattr(recognizer, "recognize") or hasattr(recognizer, "recognize_region"):
            return recognizer
        if callable(recognizer):
            from newspaper_ocr.recognizers.custom import CallableRegionRecognizer
            return CallableRegionRecognizer(recognizer)
        raise TypeError(
            "recognizer must be a name, a LineRecognizer/RegionRecognizer, or a "
            f"callable taking a PIL image and returning text; got {type(recognizer).__name__}"
        )

    def _fallback_recognize_line(self, recognizer, line):
        """Re-recognize a single line with any recognizer (line or region): the line, and why it could not be read."""
        if isinstance(recognizer, LineRecognizer):
            return recognizer.recognize(line), ""
        elif isinstance(recognizer, RegionRecognizer):
            # Wrap the line as a temporary single-line region so RegionRecognizers
            # (e.g. GlmOcrRecognizer) can handle it without modification.
            temp_region = Region(
                bbox=line.bbox,
                image=line.image,
                label="text",
                lines=[line],
            )
            result = recognizer.recognize(temp_region)
            if result.status in ("timeout", "error") or not result.text.strip():
                return line, result.error                  # the fallback gave nothing usable: keep the first read
            line.text = result.text
            line.confidence = 1.0  # VLM fallback is trusted
            return line, ""
        return line, ""

    #: Labels never rescued: headlines and running heads are legitimately
    #: short, and pictures/containers are skipped by the recognizer anyway.
    RESCUE_SKIP = labels_with(TITLE, FURNITURE, NOISE, PICTURE, FORMULA) | {"list"}
    #: Alternate labels never used as rescue boxes.
    RESCUE_EXCLUDE = labels_with(PICTURE, NOISE) - {"cartoon_or_advertisement"}
    RESCUE_MIN_AREA = 0.05   # fraction of the page
    RESCUE_MAX_CHARS = 50    # a read this short from a region this big is "empty"
    RESCUE_INSIDE = 0.8      # fraction of an alternate box that must lie inside

    def _rescue_empty_reads(self, layout: PageLayout) -> PageLayout:
        """Re-read large empty regions from the hole-fill detector's boxes.

        A layout model can box a whole classifieds page as one ``table`` and then
        return nothing for it — the read is ``ok`` but empty, and the second
        detector's paragraph boxes inside it were never used because the big box
        "covered" them.  For each region of at least ``RESCUE_MIN_AREA`` of the
        page (not a headline, running head or picture) whose text is under
        ``RESCUE_MAX_CHARS``, read the alternates lying inside it instead.  The
        swap happens only if they produce more text, so it can't lose anything.
        """
        from newspaper_ocr.markup import to_plain

        page_area = max(1, layout.width * layout.height)
        alternates = [a for a in layout.alternates if a.label not in self.RESCUE_EXCLUDE]
        keep, rescued = [], []
        for region in layout.regions:
            b = region.bbox
            area = max(0, b.x1 - b.x0) * max(0, b.y1 - b.y0)
            # Judge emptiness on markup-free text: an empty table comes back as
            # "<table><tr><td></td>..." — long, but nothing in it.
            text = to_plain(region.text or "").strip()
            if (region.label in self.RESCUE_SKIP or area < self.RESCUE_MIN_AREA * page_area
                    or len(text) >= self.RESCUE_MAX_CHARS):
                keep.append(region)
                continue
            inside = [a for a in alternates if _inside(a.bbox, b) >= self.RESCUE_INSIDE]
            if not inside:
                keep.append(region)
                continue
            for a in inside:
                if a.image is None:
                    a.image = layout.image.crop(a.bbox.to_tuple())
            reads = self._read_regions(layout.image, inside)
            reads = [r for r in reads if to_plain(r.text or "").strip()]
            if sum(len(to_plain(r.text).strip()) for r in reads) <= len(text):
                keep.append(region)
                continue
            for r in reads:
                r.source = "rescue"
            alternates = [a for a in alternates if all(a is not r for r in inside)]
            rescued.extend(reads)
        if not rescued:
            return layout
        if layout.ordered:
            from newspaper_ocr.layout_processor import insert_in_order
            layout.regions = insert_in_order(keep, rescued)
        else:
            layout.regions = keep + rescued
        return layout

    #: Labels of the picture regions _read_pictures reads.
    PICTURE_LABELS = labels_with(PICTURE)
    #: A picture read needs this many words (2+ letters) to be kept.
    PICTURE_MIN_WORDS = 3
    _MATH = re.compile(r"\\\(|\\\[|\\frac|\$\$")
    _WORD = re.compile(r"[A-Za-z]{2,}")

    def _read_pictures(self, layout: PageLayout) -> PageLayout:
        """Read the text in picture regions the recognizer skipped.

        Layout models file illustrated ads under ``image``, and the recognizer
        skips pictures, so their copy is lost: on 200 pages of 1900-1932 Black
        newspapers, MinerU's ``image`` regions held about 8,000 words that
        PaddleX + GLM-OCR read (issue #30).  Each empty picture region is read
        as text, with any other region's box inside it whited out so text
        already read isn't read twice.  A read is kept only if it is a clean
        read of at least ``PICTURE_MIN_WORDS`` words and has no LaTeX: a text
        read of a photo comes back empty, as a stray letter or two, or as an
        invented equation.  The region keeps its picture label.
        """
        from PIL import ImageDraw

        pics = [r for r in layout.regions
                if r.label in self.PICTURE_LABELS and not (r.text or "").strip()]
        if not pics:
            return layout
        crops = []
        for pic in pics:
            b = pic.bbox
            crop = layout.image.crop(b.to_tuple())
            draw = ImageDraw.Draw(crop)
            for r in layout.regions:
                o = r.bbox
                if r is pic or r.label in self.PICTURE_LABELS:
                    continue
                if min(b.x1, o.x1) > max(b.x0, o.x0) and min(b.y1, o.y1) > max(b.y0, o.y0):
                    draw.rectangle((o.x0 - b.x0, o.y0 - b.y0, o.x1 - b.x0, o.y1 - b.y0),
                                   fill="white")
            crops.append(Region(bbox=b, image=crop, label="text"))
        reads = self._read_regions(layout.image, crops)
        for pic, read in zip(pics, reads):
            text = read.text or ""
            if (read.status == "ok" and not self._MATH.search(text)
                    and len(self._WORD.findall(text)) >= self.PICTURE_MIN_WORDS):
                pic.text, pic.read_words = text, read.read_words
        return layout

    #: A picture read is kept when at least this share of its words (3+
    #: letters) also occur in the page's other regions.
    PICTURE_TEXT_MIN_SHARED = 0.3
    #: With Tesseract's word boxes: a read with a smaller share of boxes holding
    #: such a word is blanked, and a box without one is kept only from this
    #: confidence (0-100).
    PICTURE_KNOWN_SHARE = 0.05
    PICTURE_SURE = 50.0
    #: Too few words to judge: a read with fewer is kept (a short heading, a
    #: brand name, non-Latin text), and so is every read on a page with too
    #: little text outside its pictures to compare against.
    PICTURE_TEXT_MIN_WORDS = 5
    PICTURE_TEXT_MIN_PAGE_WORDS = 50
    _WORD3 = re.compile(r"[a-z]{3,}")

    def _filter_picture_text(self, layout: PageLayout) -> PageLayout:
        """Blank picture reads that don't look like the page's text.

        Every region is read, pictures included, and Tesseract reads a photo
        or engraving as strings of letter-like noise ("Ae ee a a Maes ae aie").
        Real text inside a picture (an ad's copy, a ship line's name) mostly
        uses words that occur elsewhere on the page; the noise doesn't.  On
        the NewsBench pages the noise reads shared at most 20% of their words
        with the rest of the page and the real ones at least 33%, and dropping
        the noise was worth +0.0056 overall with DocLayout + Tesseract
        (issue #55).  The original read is kept in ``text_primary``.

        A read with Tesseract's word boxes is judged more closely.  Most scraps
        are too short for that rule, and it blanked whole ads for their names and
        prices.  The read is blanked when under ``PICTURE_KNOWN_SHARE`` of its
        words occur elsewhere on the page; otherwise the words that don't are
        dropped one by one where Tesseract was unsure of them.
        """
        from newspaper_ocr.labels import PICTURE_LABELS
        from newspaper_ocr.stray_marks import cut_words, word_spans
        pics = [r for r in layout.regions if r.label in PICTURE_LABELS and (r.text or "").strip()]
        if not pics:
            return layout
        page_words = [w for r in layout.regions if r.label not in PICTURE_LABELS
                      for w in self._WORD3.findall((r.text or "").lower())]
        if len(page_words) < self.PICTURE_TEXT_MIN_PAGE_WORDS:
            return layout
        vocab = set(page_words)
        for r in pics:
            spans = word_spans(r.text, r.read_words) if r.read_words else None
            if spans:
                letters = [c for c in r.text if c.isalpha()]
                if sum(not c.isascii() for c in letters) > len(letters) / 2:
                    continue                            # a script the page's a-z words can't vouch for
                known = [any(t in vocab for t in self._WORD3.findall(w.text.lower())) for w in r.read_words]
                few = sum(known) < self.PICTURE_KNOWN_SHARE * len(known)
                keep = [not few and (k or w.confidence >= self.PICTURE_SURE) for k, w in zip(known, r.read_words)]
                if not all(keep):
                    r.text_primary = r.text_primary or r.text
                    r.text = cut_words(r.text, [s for s, k in zip(spans, keep) if not k])
                    r.read_words = [w for w, k in zip(r.read_words, keep) if k]
                    if r.lines:                         # they still hold the words that went
                        rows: dict = {}
                        for w in r.read_words:
                            rows.setdefault(w.line, []).append(w)
                        r.lines = [Line(bbox=BBox(int(min(w.box[0] for w in ws)), int(min(w.box[1] for w in ws)),
                                                  math.ceil(max(w.box[2] for w in ws)),
                                                  math.ceil(max(w.box[3] for w in ws))),
                                        image=None, text=" ".join(w.text for w in ws), confidence=r.confidence)
                                   for ws in rows.values()]
                    if not r.text:
                        r.confidence = 0.0
                continue
            words = self._WORD3.findall(r.text.lower())
            if len(words) < self.PICTURE_TEXT_MIN_WORDS:
                continue
            if sum(w in vocab for w in words) / len(words) < self.PICTURE_TEXT_MIN_SHARED:
                r.text_primary = r.text_primary or r.text
                r.text = ""
                r.lines = []   # or hOCR would still print the noise
        return layout

    #: Context (px) and scale for re-reading a region blanked as a hallucination.
    REREAD_PAD = 20
    REREAD_SCALE = 2

    def _reread_hallucinations(self, layout: PageLayout) -> PageLayout:
        """Re-read regions blanked as hallucinations, once, from a bigger crop.

        The blanked regions are mostly tiny headings (median 65 x 14 px on a
        2,800 px page), and the model answers a crop that small in Chinese.
        Each is read again from a crop padded by ``REREAD_PAD`` and scaled up
        ``REREAD_SCALE`` times; a clean read that isn't mostly foreign script
        replaces the blank (issue #35).  The original read stays in ``text_primary``.
        """
        from newspaper_ocr.script_filter import fix_homoglyphs, is_mostly_foreign, strip_foreign
        scripts = self.foreign_scripts
        blanked = [r for r in layout.regions if r.status == "hallucination"]
        if not blanked or layout.image is None:
            return layout
        page_w, page_h = layout.image.size
        pad, scale = self.REREAD_PAD, self.REREAD_SCALE
        crops = []
        for r in blanked:
            b = r.bbox
            box = (max(0, b.x0 - pad), max(0, b.y0 - pad),
                   min(page_w, b.x1 + pad), min(page_h, b.y1 + pad))
            crop = layout.image.crop(box)
            crop = crop.resize((crop.width * scale, crop.height * scale),
                               Image.LANCZOS)
            crops.append(Region(bbox=BBox(*box), image=crop, label=r.label))
        for r, read in zip(blanked, self._read_regions(layout.image, crops)):
            text = self._plain(read.text or "")
            text = fix_homoglyphs(text, scripts)
            text = strip_foreign(text, scripts) if not is_mostly_foreign(text, scripts=scripts) else ""
            text = self._strip_refusals(text, r.label)[0]      # the same refusal again isn't a read
            if read.status == "ok" and self._word_re(scripts).search(text):
                r.text, r.status = text, "ok"
        return layout

    #: Upscale for re-reading a region where one word came back in CJK (or another
    #: foreign script).
    STRAY_SCALE = 1.5

    def _strip_refusals(self, text: str, label: str | None = None) -> tuple[str, int]:
        if not self.refusal_filter:
            return text, 0
        from newspaper_ocr.refusal_filter import strip_refusals
        return strip_refusals(text, label)

    #: A recovered word: Latin letters, spaces, ' and -; at most 30 chars, 3 words.
    _RECOVERED = re.compile(r"[A-Za-z][A-Za-z'’ \-]*")

    @classmethod
    def _word_re(cls, scripts):
        """``_WORD``, also matching the letters of scripts that aren't foreign
        (Hebrew under ``foreign_scripts="cjk"``); ``_WORD`` itself under "all"."""
        from newspaper_ocr.script_filter import patterns
        own = patterns(scripts).own_scripts
        return re.compile(f"[A-Za-z{own}]{{2,}}") if own else cls._WORD

    @classmethod
    def _recovered_re(cls, scripts):
        """``_RECOVERED``, also allowing the letters of scripts that aren't foreign."""
        from newspaper_ocr.script_filter import patterns
        own = patterns(scripts).own_scripts
        return (re.compile(f"[A-Za-z{own}][A-Za-z{own}'’ \\-]*") if own
                else cls._RECOVERED)

    #: Characters of first-read text either side of a foreign-script run that anchor it in the re-read.
    SPLICE_ANCHOR = 8

    @classmethod
    def _splice_recovered(cls, cjk_read: str, new: str, scripts="all") -> str | None:
        """*cjk_read* with each foreign-script run (CJK, Arabic, Tamil, U+FFFD,
        ...; see :mod:`~newspaper_ocr.script_filter`) replaced by what *new* has
        in its place.

        A run is anchored by the first read's text just before and after it
        (``SPLICE_ANCHOR`` chars, not past a neighbouring run). Each anchor must
        occur in the re-read exactly once, in order; what lies between them is
        the recovered text, with its own spacing ("The head船 appeared" +
        "The headland appeared" -> "land"). It must be Latin letters, or letters
        of a script that isn't foreign (spaces, ' and - allowed), at most 30 chars and 3 words, with no word repeated.
        Nothing outside the runs changes, so a re-read that differs elsewhere
        (a name, an amount) can't rewrite it. A run with no recovery is dropped;
        None if no run was recovered.  *scripts* is which scripts are foreign
        (see :func:`~newspaper_ocr.script_filter.resolve_scripts`).
        """
        from newspaper_ocr.script_filter import patterns
        run = patterns(scripts).run
        if run is None:
            return None
        runs = list(run.finditer(cjk_read))
        recovered = cls._recovered_re(scripts)
        k = cls.SPLICE_ANCHOR
        words: dict[int, str] = {}
        for n, m in enumerate(runs):
            lo = runs[n - 1].end() if n else 0
            hi = runs[n + 1].start() if n + 1 < len(runs) else len(cjk_read)
            before = cjk_read[max(lo, m.start() - k):m.start()]
            after = cjk_read[m.end():min(hi, m.end() + k)]
            if not before.strip() and not after.strip():
                continue
            if before:
                if new.count(before) != 1:
                    continue
                i = new.index(before) + len(before)
            elif m.start() == 0:
                i = 0
            else:
                continue
            if after:
                if new.count(after) != 1 or new.index(after) < i:
                    continue
                j = new.index(after)
            elif m.end() == len(cjk_read):
                j = len(new)
            else:
                continue
            got = new[i:j]
            w = got.split()
            if (got.strip() and recovered.fullmatch(got.strip()) and len(got.strip()) <= 30
                    and len(w) <= 3 and len({x.lower() for x in w}) == len(w)):
                words[n] = got
        if not words:
            return None
        out, last = [], 0
        for n, m in enumerate(runs):
            out.append(cjk_read[last:m.start()])
            out.append(words.get(n, ""))
            last = m.end()
        out.append(cjk_read[last:])
        return "".join(out)

    def _reread_stray_cjk(self, layout: PageLayout,
                          stray: list[tuple[Region, str]]) -> PageLayout:
        """Re-read regions where a word came back as CJK, from a 1.5x upscaled crop.

        :func:`~newspaper_ocr.script_filter.drop_foreign_hallucinations` strips the
        CJK, which loses the word it replaced. On 300 such boxes from Chronicling
        America (GLM-OCR), a 1.5x upscale came back CJK-free 96% of the time
        (the same crop 67%, 250-px bands 88%) and recovered the word ("proved
        effectual", "terms of pacification"). Only the recovered word is taken
        from the re-read and spliced into the first read (:meth:`_splice_recovered`):
        a re-read can also start elsewhere, garble other lines or change a name
        or an amount. *stray* pairs each region with its read before the CJK was
        stripped.

        The same goes for the other foreign scripts: GLM-OCR puts a Tamil,
        Telugu, Tibetan or Arabic fragment, or U+FFFD, where it couldn't read a
        word ("theிரupper", "Cutག་ Grove Ave."), the same
        word-for-word swap as the CJK one, so those regions are re-read and
        spliced the same way.
        """
        from newspaper_ocr.script_filter import fix_homoglyphs, patterns
        scripts = self.foreign_scripts
        foreign = patterns(scripts).foreign
        stray = [(r, t) for r, t in stray if r.status != "hallucination"]
        if not stray or layout.image is None:
            return layout
        crops = []
        for r, _ in stray:
            b = r.bbox
            crop = layout.image.crop(b.to_tuple())
            crop = crop.resize((round(crop.width * self.STRAY_SCALE),
                                round(crop.height * self.STRAY_SCALE)), Image.LANCZOS)
            crops.append(Region(bbox=b, image=crop, label=r.label))
        for (r, cjk_read), read in zip(stray, self._read_regions(layout.image, crops)):
            text = self._plain(read.text or "")
            text = fix_homoglyphs(self._strip_refusals(text, r.label)[0], scripts)
            if read.status != "ok" or not text.strip() or foreign.search(text):
                continue
            spliced = self._splice_recovered(cjk_read, text, scripts)
            if spliced is not None:
                r.text = spliced              # status and engine stay the first read's
        return layout

    def _read_regions(self, page_image, regions: list[Region]) -> list[Region]:
        """Read *regions* with whatever region-level entry point the recognizer has."""
        batch = getattr(self.recognizer, "recognize_regions", None)
        if batch is not None:
            return batch(page_image, regions)
        if hasattr(self.recognizer, "recognize_region"):
            for r in regions:
                self.recognizer.recognize_region(r)
            return regions
        if isinstance(self.recognizer, RegionRecognizer):
            return [self.recognizer.recognize(r) for r in regions]
        return []  # a line-only recognizer can't read a bare region

    def _needs_chunking(self, region: Region) -> bool:
        """A read that looped or timed out on a crop taller than ``chunk_height``."""
        return (region.status in ("timeout", "repetition")
                and region.image is not None
                and region.image.size[1] > self.chunk_height)

    def _chunk_region(self, region: Region, page_image=None) -> Region:
        """Re-OCR a tall region by splitting it into vertical bands.

        Called when the primary recognizer timed out or looped on a region
        taller than ``chunk_height`` (a loop cuts the read short; the bands
        recover the text after the loop point). Each band is OCR'd with the
        same recognizer and the texts are stitched back together. Status
        becomes ``ok`` only if every band was a clean read, ``chunked_partial``
        if any band failed (timed out, errored, or looped) but others produced
        text; if nothing came back the primary's read is kept.
        """
        return self._chunk_regions([region], page_image)[0]

    #: Most bands :meth:`_chunk_regions` crops and sends in one call.
    CHUNK_BATCH = 128

    def _chunk_regions(self, regions: list[Region], page_image=None) -> list[Region]:
        """:meth:`_chunk_region` for several regions. With a recognizer that has
        ``recognize_regions`` (concurrent requests, or one batch), the bands of
        every region go in together, up to :attr:`CHUNK_BATCH` per call, so they
        are read side by side instead of one after another (issue #69). Each
        band is the same crop as before. A recognizer without it reads one band
        at a time, region by region, as before.
        """
        batch = getattr(self.recognizer, "recognize_regions", None)
        plans = [(region, chunking.chunk_spans(region.image.size[1], self.chunk_height,
                                               self.chunk_overlap)) for region in regions]
        if batch is None:
            # one crop alive at a time, as before
            return [self._merge_bands(region, spans,
                                      (self._result(self.recognizer.recognize(self._band(region, y0, y1)))
                                       for y0, y1 in spans))
                    for region, spans in plans]
        jobs = [(k, y0, y1) for k, (region, spans) in enumerate(plans) for y0, y1 in spans]
        reads: list[tuple[str, str]] = []       # (status, text) only: crops are let go per batch
        for at in range(0, len(jobs), self.CHUNK_BATCH):
            bands = [self._band(plans[k][0], y0, y1) for k, y0, y1 in jobs[at:at + self.CHUNK_BATCH]]
            expected = len(bands)
            got = batch(page_image, bands)
            if len(got) != expected:
                raise RuntimeError(f"recognize_regions returned {len(got)} reads for "
                                   f"{expected} bands")
            reads.extend(self._result(r) for r in got)
            del bands, got
        out, at = [], 0
        for region, spans in plans:
            out.append(self._merge_bands(region, spans, reads[at:at + len(spans)]))
            at += len(spans)
        return out

    @staticmethod
    def _band(region: Region, y0: int, y1: int) -> Region:
        b = region.bbox
        return Region(
            bbox=BBox(b.x0, b.y0 + y0, b.x1, b.y0 + y1),
            image=region.image.crop((0, y0, region.image.size[0], y1)),
            label=region.label,
        )

    @staticmethod
    def _result(band: Region) -> tuple[str, str]:
        return band.status, band.text

    @staticmethod
    def _merge_bands(region: Region, spans, bands) -> Region:
        """Stitch a region's band reads, ``(status, text)`` per span, back
        together (see :meth:`_chunk_region`)."""
        texts: list[str] = []
        kept: list[tuple[int, int]] = []
        any_incomplete = False
        for (y0, y1), (status, text) in zip(spans, bands):
            # Any non-clean band (timeout, error, repetition) means the merged
            # text may be missing or degraded content -> not a clean "ok".
            if status != "ok":
                any_incomplete = True
            # Skip the timeout placeholder; keep real text (incl. truncated).
            if status != "timeout" and text:
                texts.append(text)
                kept.append((y0, y1))
        if not texts:
            return region  # keep the primary's text/status
        region.text = chunking.merge_chunk_texts(texts, spans=kept)   # real overlaps: a failed band leaves a gap
        region.status = "chunked_partial" if any_incomplete else "ok"
        return region

    def _split_tall(self, regions: list[Region]) -> tuple[list[Region], list[tuple[int, int]]]:
        """Regions to read, with each region taller than ``band_height`` cut
        into overlapping bands (``chunk_overlap``), and for each original
        region the (start, count) of its reads in that list.

        A whole newspaper column is a few thousand pixels tall at a page scale
        GLM-OCR reads well (~3,850 px), and a region-level VLM read of it skips
        and loops more often than reads of 1,000-px bands: on 60 Chronicling
        America pages, bands found more of LoC's words (0.889 vs 0.885) in less
        time (2.67 vs 2.85 s/page).
        """
        reads: list[Region] = []
        groups: list[tuple[int, int]] = []
        for r in regions:
            img = r.image
            if img is None or img.size[1] <= self.band_height:
                groups.append((len(reads), 1))
                reads.append(r)
                continue
            width = img.size[0]
            spans = self._even_spans(img.size[1])
            groups.append((len(reads), len(spans)))
            for y0, y1 in spans:
                reads.append(Region(
                    bbox=BBox(r.bbox.x0, r.bbox.y0 + y0, r.bbox.x1, r.bbox.y0 + y1),
                    image=img.crop((0, y0, width, y1)), label=r.label,
                    confidence=r.confidence))
        return reads, groups

    def _even_spans(self, height: int) -> list[tuple[int, int]]:
        """The fewest bands, at most ``band_height`` tall and overlapping by
        ``chunk_overlap``, that cover *height*, with boundaries spread evenly
        (start k = floor(k*D/n), D = height - overlap), so no band is a sliver:
        1001 px in 1000-px bands is two ~525-px bands, not 1000 + 51."""
        ov = self.chunk_overlap
        d = height - ov
        n = max(1, -(-d // (self.band_height - ov)))
        cuts = [k * d // n for k in range(n + 1)]
        return [(cuts[k], cuts[k + 1] + ov) for k in range(n)]

    def _join_bands(self, originals: list[Region], reads: list[Region],
                    groups: list[tuple[int, int]]) -> list[Region]:
        """Put each banded region back together from its band reads, as
        :meth:`_chunk_region` does: the stitched text, ``ok`` only if every
        band read clean, ``chunked_partial`` if some band didn't."""
        out = []
        for region, (start, n) in zip(originals, groups):
            if n == 1:
                out.append(reads[start])
                continue
            bands = reads[start:start + n]
            kept = [b for b in bands if b.status != "timeout" and b.text]
            texts = [b.text for b in kept]
            region.text = chunking.merge_chunk_texts(       # a failed band leaves a gap, not an overlap
                texts, spans=[(b.bbox.y0, b.bbox.y1) for b in kept])
            bad = [b.status for b in bands if b.status != "ok"]
            region.error = next((b.error for b in bands if b.error), "")
            if not texts:
                region.status = bad[0] if bad else "ok"
            else:
                region.status = "chunked_partial" if bad else "ok"
            if any(b.text_primary for b in bands):
                # the whole region's raw read: each band's untruncated read where it
                # has one, its kept text otherwise, stitched like the text
                raw = [b for b in bands if b.text_primary or b.text]
                region.text_primary = chunking.merge_chunk_texts(
                    [b.text_primary or b.text for b in raw], spans=[(b.bbox.y0, b.bbox.y1) for b in raw])
            out.append(region)
        return out

    def _apply_region_fallback(self, region: Region) -> Region:
        """Re-OCR a failed region with the fallback recognizer, do no harm.

        For no-loss statuses (timeout/error) any usable fallback read is taken;
        for partial statuses (repetition/chunked_partial) the fallback read only
        replaces the primary text if it is a clean ``ok``. The original text is
        preserved in ``region.text_primary`` so the swap is reversible.
        """
        no_loss = region.status in _FALLBACK_NO_LOSS
        if not (no_loss or region.status in _FALLBACK_PARTIAL):
            return region

        result = self.fallback.recognize(
            Region(bbox=region.bbox, image=region.image, label=region.label)
        )
        if not result.text.strip() or result.status in ("timeout", "error"):
            return region  # fallback gave nothing usable

        accept = result.status in ("ok", "repetition") if no_loss else result.status == "ok"
        if accept:
            # Keep an untruncated read the recognizer already stashed there.
            region.text_primary = region.text_primary or region.text
            region.text = result.text
            region.status = result.status
            region.error = ""
            region.engine = type(self.fallback).__name__
        return region

    @staticmethod
    def _load_image(image: Image.Image | str | Path) -> Image.Image:
        """Normalize an input into an RGB :class:`PIL.Image.Image`.

        Accepts an open image or a path (loaded from disk), and converts any
        non-RGB mode — grayscale scans are common; 16-bit and transparent
        ones need care, see :mod:`newspaper_ocr.page_image` — so detectors and recognizers
        get a consistent 3-channel image. Anything else raises a clear
        ``TypeError`` instead of failing cryptically deep in a detector.
        """
        if isinstance(image, (str, Path)):
            image = Image.open(str(image))
        if not isinstance(image, Image.Image):
            raise TypeError(
                "expected a PIL Image or a path to one, got "
                f"{type(image).__name__}"
            )
        if image.mode != "RGB" or image.has_transparency_data:
            image = to_rgb(image)
        return image

    def _dedup_regions(self) -> bool:
        """Whether region_dedup runs: True, or "auto" with a region recognizer
        or a layout that kept its boxes.

        A kept layout (AS YOLO, ``overlaps="keep"``) has nested boxes (a
        headline inside its article) that are each read, whatever reads them:
        the default base install, AS YOLO with Tesseract (a line recognizer),
        would otherwise print every nested headline twice."""
        if self.region_dedup != "auto":
            return self.region_dedup is True
        return (isinstance(self.recognizer, RegionRecognizer)
                or getattr(self.layout_processor, "overlaps", "merge") == "keep")

    def _dedup_contained_only(self) -> bool:
        """On a kept layout a line recognizer's regions only lose whole
        repeated regions: its text is built from lines (joined into
        paragraphs), so trimming lines out of it would drop unique
        continuations and leave ``lines`` stale.  Merge layouts are unchanged."""
        return (not isinstance(self.recognizer, RegionRecognizer)
                and getattr(self.layout_processor, "overlaps", "merge") == "keep")

    def analyze(self, image: Image.Image | str | Path) -> PageLayout:
        """Detect, recognize and post-process a page, returning the layout.

        This is :meth:`run` without the formatting step, for callers that need
        the regions themselves — a review site, an article-segmentation pass, or
        anything that wants to emit more than one representation of a page
        without OCRing it twice.

        ``image`` may be an open :class:`PIL.Image.Image` or a path; non-RGB
        inputs (e.g. grayscale scans) are converted automatically.
        """
        if not getattr(self._local, "nested", False):
            self._local.has_long_s = False               # asked anew for each page (_fix_long_s)
        image = self._load_image(image)
        layout = self.detector.detect(image)
        layout = self.layout_processor.process(layout)

        # Stable per-page handles for downstream consumers, in reading order.
        for i, region in enumerate(layout.regions):
            if not region.id:
                region.id = f"r{i}"

        # Region-level recognition: recognizer has recognize_region and mode == "region"
        if (
            hasattr(self.recognizer, "recognize_region")
            and getattr(self.recognizer, "mode", "line") == "region"
        ):
            for region in layout.regions:
                self.recognizer.recognize_region(region)
        elif isinstance(self.recognizer, LineRecognizer):
            for region in layout.regions:
                if region.lines:
                    region.lines = self.recognizer.recognize_batch(region.lines)
                    region.text = " ".join(line.text for line in region.lines if line.text)
                elif hasattr(self.recognizer, "recognize_region") and region.image is not None:
                    # Regions without detected lines (ads, tables, etc.) —
                    # fall back to region-level OCR
                    self.recognizer.recognize_region(region)
        elif isinstance(self.recognizer, RegionRecognizer):
            # A recognizer that batches a page's regions in one call (e.g.
            # MinerU) reads them all up front; the recovery ladder still runs
            # per region on the results.
            batch = getattr(self.recognizer, "recognize_regions", None)
            groups, tried = None, set()
            if self.band_height:
                # Tall regions go in as bands, read in the same call as every
                # other region so a batching recognizer still batches them.
                originals = layout.regions
                reads, groups = self._split_tall(originals)
                if batch is not None:
                    reads = batch(layout.image, reads)
                else:
                    reads = [self.recognizer.recognize(r) for r in reads]
                tried: set[int] = set()
                if self.chunk_tall_regions:
                    # A band that looped or timed out is re-read in smaller
                    # bands now; once joined, its region is chunked_partial and
                    # the ladder below would no longer retry it. Regions read
                    # whole (one-band groups) are left to the ladder.
                    redo: list[int] = []
                    for k, (start, n) in enumerate(groups):
                        if n == 1:
                            continue
                        for j in range(start, start + n):
                            if self._needs_chunking(reads[j]):
                                redo.append(j)
                                tried.add(k)
                    if redo:
                        for j, read in zip(redo, self._chunk_regions(
                                [reads[j] for j in redo], layout.image)):
                            reads[j] = read
                layout.regions = self._join_bands(originals, reads, groups)
            elif batch is not None:
                layout.regions = batch(layout.image, layout.regions)
            if batch is None:
                # Escalation ladder, region by region: primary -> chunked
                # re-OCR (same model, for a tall region that timed out or
                # looped) -> fallback recognizer.
                for i, region in enumerate(layout.regions):
                    if groups is None:
                        region = self.recognizer.recognize(region)
                    if (self.chunk_tall_regions and self._needs_chunking(region)
                            and not (groups is not None and i in tried)):
                        region = self._chunk_region(region)
                    if isinstance(self.fallback, RegionRecognizer):
                        region = self._apply_region_fallback(region)
                    layout.regions[i] = region
            # The same ladder for a recognizer that batches: every region it
            # chunks is re-read in one call, then the fallback.
            elif self.chunk_tall_regions:
                redo = [i for i, region in enumerate(layout.regions)
                        if self._needs_chunking(region)
                        and not (groups is not None and i in tried)]
                if redo:
                    for i, region in zip(redo, self._chunk_regions(
                            [layout.regions[i] for i in redo], layout.image)):
                        layout.regions[i] = region
            if batch is not None and isinstance(self.fallback, RegionRecognizer):
                layout.regions = [self._apply_region_fallback(r) for r in layout.regions]
            unread = next((r.error for r in layout.regions if r.error), "")
            if unread:
                from newspaper_ocr.recognizers.server import ServerFailing
                raise ServerFailing(unread)                # not an empty page that looks finished

        if self.rescue_empty_reads and layout.alternates:
            layout = self._rescue_empty_reads(layout)

        if self.read_pictures:
            layout = self._read_pictures(layout)

        # Fallback: re-recognize low-confidence lines with the fallback recognizer.
        # Only applies when the primary recognizer is a LineRecognizer (so we have
        # per-line confidence scores) and a fallback has been configured.
        if self.fallback is not None and isinstance(self.recognizer, LineRecognizer):
            unused = ""
            for region in layout.regions:
                by_line = any(line.text for line in region.lines)
                for i, line in enumerate(region.lines):
                    if line.confidence * 100 < self.fallback_threshold:
                        region.lines[i], why = self._fallback_recognize_line(
                            self.fallback, line
                        )
                        unused = unused or why
                # Rebuild region text after any fallback substitutions.  A region that was read whole keeps its text
                # unless the fallback read every one of its lines.
                if region.lines and (by_line or all(line.text for line in region.lines)):
                    region.text = " ".join(
                        line.text for line in region.lines if line.text
                    )
            if unused:
                import warnings
                warnings.warn(f"The fallback recognizer did not read every line it was given: {unused}", stacklevel=2)

        # Residual second pass: recover text the detector never boxed (whole
        # columns/mastheads), then re-sort into reading order. Runs after the
        # recovery ladder so it works on the final pass-1 regions; gated to a
        # no-op when little ink is uncovered.
        if self.residual is not None and not (self._residual_auto and layout.ordered):
            layout = self.residual.recover(layout)

        # After rescue and the residual pass, so boxes they added are checked.
        if self.short_read_check and isinstance(self.recognizer, RegionRecognizer):
            from newspaper_ocr import short_reads
            layout = short_reads.repair(layout, self.recognizer)

        if self.stray_mark_filter and not getattr(self._local, "nested", False):   # nested: once back on its page
            from newspaper_ocr.stray_marks import drop_stray_marks
            layout = drop_stray_marks(layout, getattr(self.recognizer, "model", ""))

        # Text cleaning (dehyphenation, line joining) only for line-level recognizers.
        # Region-level recognizers (GLM-OCR, VLMs) already return clean text.
        if isinstance(self.recognizer, LineRecognizer):
            layout = self.text_cleaner.clean(layout)

        for region in layout.regions:
            region.text = self._plain(region.text)

        if self.picture_text_filter:
            layout = self._filter_picture_text(layout)

        if self.refusal_filter:
            # Cut "This image contains no text" and other refusals a VLM writes
            # instead of a reading (refusal_filter). A region that held nothing
            # else is blanked as a hallucination and gets the bigger-crop re-read.
            from newspaper_ocr.refusal_filter import drop_refusals
            layout = drop_refusals(layout)

        stray = []
        if self.foreign_scripts:
            from newspaper_ocr.script_filter import (
                drop_foreign_hallucinations, fix_homoglyphs, stray_foreign_regions)
            scripts = self.foreign_scripts
            stray = [(r, fix_homoglyphs(r.text, scripts))
                     for r in stray_foreign_regions(layout, scripts=scripts)]
            layout = drop_foreign_hallucinations(layout, scripts=scripts)
        if self.foreign_scripts or self.refusal_filter:
            layout = self._reread_hallucinations(layout)
        if stray:
            layout = self._reread_stray_cjk(layout, stray)

        # After markup cleanup, so text containment compares clean text.
        if self._dedup_regions():
            from newspaper_ocr.region_repair import drop_duplicate_regions
            layout = drop_duplicate_regions(layout, contained_only=self._dedup_contained_only())

        place = self.word_detector is not None and not getattr(self._local, "nested", False)
        if not place or self.spell_checker.enabled:      # else after the census, which compares with the detector's reads
            layout = self._fix_long_s(layout)
        layout = self.spell_checker.check(layout)
        if place:
            layout = self._word_geometry(layout)
        return layout

    def _fix_long_s(self, layout: PageLayout) -> PageLayout:
        """The old long s read as f back to s (long_s), in a region recognizer's reads of a page.  Whether the page has
        it is asked until it does, then kept for what is read later: the census's regions, and a picture's (nested),
        which never settle it themselves.  Regions that came with their own words keep them."""
        from newspaper_ocr import long_s
        if not (self.long_s and isinstance(self.recognizer, RegionRecognizer)):
            return layout
        if not getattr(self._local, "has_long_s", False) and not getattr(self._local, "nested", False):
            self._local.has_long_s = long_s.on_page([r.text for r in layout.regions])
        if getattr(self._local, "has_long_s", False):
            texts = {i: r.text for i, r in enumerate(layout.regions) if not any(ln.text or ln.words for ln in r.lines)}
            for i, text in long_s.fix_regions(texts).items():
                layout.regions[i].text = text
        return layout

    def _word_geometry(self, layout: PageLayout) -> PageLayout:
        """Word boxes for the page (word_geometry), after the census repair (text_census)."""
        import logging
        from newspaper_ocr import word_geometry as wg
        census = self.text_census is True or (
            self.text_census == "auto" and isinstance(self.recognizer, RegionRecognizer))
        if getattr(self.word_detector, "scope", "page") == "regions":
            # each region with text on its own crop; the page outside them only for the census
            boxes = [r.bbox.to_tuple() for r in layout.regions if (r.text or "").strip()]
            detected = self.word_detector(layout.image, regions=boxes, outside=census)
        else:
            detected = self.word_detector(layout.image)
        # ids (by value: the page dedup returns copies) of the regions analyze() produced
        before = {r.id for r in layout.regions if r.id}
        if census:
            replaced = []                  # (original, replacements, detected reads)
            layout = self._expand_big_pictures(layout, detected, record=replaced)
            layout, stats = wg.census_repair(layout, detected, self.recognizer, layout.image,
                                             clean=self._clean_text, record=replaced)
            new = [r for r in layout.regions if (r.id or "").startswith("~census")]
            if new:
                layout = self._clean_new_regions(layout, new)
                layout = self._restore_failed(layout, replaced)
            if stats:
                logging.getLogger(__name__).info("text census: %s", stats)
        # page-unique ids: an original region keeps its id (the first holder of a repeated
        # one does); new regions and later duplicates get the next free rN
        taken, renumber = set(), []
        for region in layout.regions:
            if region.id and region.id in before and region.id not in taken:
                taken.add(region.id)
            else:
                renumber.append(region)
        n = 0
        for region in renumber:
            while f"r{n}" in taken:
                n += 1
            region.id = f"r{n}"
            taken.add(region.id)
        layout = self._fix_long_s(layout)
        import time
        t0 = time.perf_counter()
        layout = wg.add_word_geometry(layout, detected)
        timings = dict(getattr(self.word_detector, "timings", None) or {}, placement=time.perf_counter() - t0)
        logging.getLogger(__name__).debug("word geometry: %s", {k: round(v, 3) if isinstance(v, float) else v
                                                               for k, v in timings.items()})
        return layout

    def _restore_failed(self, layout: PageLayout, replaced: list) -> PageLayout:
        """After the page-wide cleanup: a replacement whose surviving text no longer
        passes word_geometry.replacement_ok gives way to the original region."""
        from newspaper_ocr.word_geometry import replacement_ok
        for orig, reps, reads in replaced:
            gone = {r.id for r in reps}
            alive = [r for r in layout.regions if r.id in gone]
            if replacement_ok(orig.text, [r.text or "" for r in alive], reads):
                continue
            at = next((i for i, r in enumerate(layout.regions) if r.id in gone), len(layout.regions))
            layout.regions = [r for r in layout.regions if r.id not in gone]
            layout.regions.insert(min(at, len(layout.regions)), orig)
        return layout

    def _plain(self, text: str) -> str:
        """A read without the model's markup, unless markup="raw" keeps it."""
        from newspaper_ocr.markup import to_plain
        return to_plain(text) if self.markup == "plain" else text

    def _clean_text(self, text: str) -> str:
        """One read through the cleanup analyze() gives every read (markup,
        refusals, invented scripts); "" when it would be blanked."""
        r = Region(bbox=BBox(0, 0, 1, 1), image=None, label="text", text=text, id="~clean")
        out = self._clean_new_regions(PageLayout(image=None, regions=[r]), [r], dedup=False)
        return out.regions[0].text if out.regions else ""

    def _clean_new_regions(self, layout: PageLayout, new: list[Region], dedup: bool = True) -> PageLayout:
        """The cleanup analyze() gives every read, for regions the census added:
        markup, refusals and invented scripts; then duplicate text page-wide."""
        for r in new:
            r.text = self._plain(r.text)
        sub = PageLayout(image=layout.image, regions=new, width=layout.width, height=layout.height)
        if self.refusal_filter:
            from newspaper_ocr.refusal_filter import drop_refusals
            sub = drop_refusals(sub)
        if self.foreign_scripts:
            from newspaper_ocr.script_filter import drop_foreign_hallucinations
            sub = drop_foreign_hallucinations(sub, scripts=self.foreign_scripts)
        # the filters may return copies: take the cleaned regions back by id (object, if no id)
        key = lambda r: r.id or id(r)
        cleaned = {key(r): r for r in sub.regions}
        ids = {key(r) for r in new}
        layout.regions = [cleaned.get(key(r), r) if key(r) in ids else r for r in layout.regions]
        layout.regions = [r for r in layout.regions
                          if key(r) not in ids or (r.status == "ok" and (r.text or "").strip())]
        if dedup and self._dedup_regions():
            from newspaper_ocr.region_repair import drop_duplicate_regions
            layout = drop_duplicate_regions(layout, contained_only=self._dedup_contained_only())
        return layout

    def _expand_big_pictures(self, layout: PageLayout, detected=(), share: float = 0.10,
                             min_words: int = 20, record: list | None = None) -> PageLayout:
        """A picture region over *share* of the page whose read has *min_words* or
        more (a layout model boxed columns and ads as one figure) is laid out and
        read again on its own crop.  Its regions replace it only if they have at
        least as many words and pass word_geometry.replacement_ok against its
        text and the words detected inside it; otherwise it stays."""
        from dataclasses import replace
        from newspaper_ocr.labels import PICTURE_LABELS
        from newspaper_ocr.word_geometry import _inside, replacement_ok
        W, H = layout.image.size
        out = []
        for r in layout.regions:
            b = r.bbox
            if (r.label in PICTURE_LABELS and (b.x1 - b.x0) * (b.y1 - b.y0) > share * W * H
                    and len((r.text or "").split()) >= min_words):
                self._local.nested = True
                try:
                    sub = self.analyze(layout.image.crop((b.x0, b.y0, b.x1, b.y1)))
                finally:
                    self._local.nested = False
                for x in sub.regions:                        # onto the page
                    x.bbox = BBox(x.bbox.x0 + b.x0, x.bbox.y0 + b.y0, x.bbox.x1 + b.x0, x.bbox.y1 + b.y0)
                    x.read_words = [replace(w, box=(w.box[0] + b.x0, w.box[1] + b.y0, w.box[2] + b.x0,
                                                    w.box[3] + b.y0)) for w in x.read_words]
                if self.stray_mark_filter:
                    from newspaper_ocr.stray_marks import drop_stray_marks
                    drop_stray_marks(replace(layout, regions=[o for o in layout.regions if o is not r] + sub.regions),
                                     getattr(self.recognizer, "model", ""), only=sub.regions)
                parts = [x.text or "" for x in sub.regions if x.status == "ok"]
                reads = [d.text for d in detected if _inside(d, (b.x0, b.y0, b.x1, b.y1))]
                if (sum(len(t.split()) for t in parts) < len(r.text.split())
                        or not replacement_ok(r.text, parts, reads)):
                    out.append(r)
                    continue
                from newspaper_ocr.word_geometry import census_id
                for x in sub.regions:
                    x.source, x.id = "census", census_id()
                    out.append(x)
                if record is not None:
                    record.append((r, list(sub.regions), reads))
            else:
                out.append(r)
        layout.regions = out
        return layout

    @classmethod
    def from_profile(cls, name: str = "newsprint-2026", *, server: str | None = None,
                     output: Formatter | str = "text", **settings) -> "Pipeline":
        """A pipeline that reads pages as ``newspaper-ocr run`` does with a named profile (its layout, crops, rules
        and word positions), instead of one put together from a detector and a recognizer.

        GLM-OCR runs in this process (``pip install "newspaper-ocr[run,glm-ocr]"``), or on the OpenAI-compatible
        *server* (its base URL, ``http://localhost:8000/v1``).  *settings* change the profile's values, as
        ``scale=2``.  See :class:`~newspaper_ocr.profile_pipeline.ProfilePipeline`.
        """
        from newspaper_ocr.profile_pipeline import ProfilePipeline
        return ProfilePipeline(name, server=server, output=output, **settings)

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_local", None)          # threading.local doesn't pickle; it's per-process anyway
        return state

    def __setstate__(self, state):
        import threading
        # a Pipeline pickled before these settings existed lacks their fields
        state.setdefault("word_detector", None)
        state.setdefault("text_census", "auto")
        state.setdefault("stray_mark_filter", True)
        state.setdefault("long_s", True)
        self.__dict__.update(state)
        self._local = threading.local()

    def run(self, image: Image.Image | str | Path) -> str:
        """Analyze a page and render it with the configured formatter."""
        return self.formatter.format(self.analyze(image))

    def ocr(self, path: str | Path, output: str | None = None) -> str:
        return self.run(path)

    def ocr_batch(self, paths: list[str | Path]) -> list[str]:
        return [self.ocr(p) for p in paths]

    def ocr_pdf(
        self,
        path: str | Path,
        rotate: int = 0,
        dpi: int = 300,
        pages: range | list[int] | None = None,
    ) -> list[str]:
        """OCR a multi-page PDF, returning one formatted result per page.

        Each page is taken from its largest embedded image when it has one (the
        first embedded image is often a scanning-service banner, not the page),
        and rendered at *dpi* otherwise.  ``rotate`` turns each page clockwise by
        0, 90, 180 or 270 degrees before layout detection — sideways broadsheets
        produce nothing usable otherwise.

        Use :func:`newspaper_ocr.pdf.page_images` directly to stream pages
        without holding every page's output in memory.
        """
        from newspaper_ocr.pdf import page_images

        return [
            self.run(image)
            for image in page_images(path, dpi=dpi, rotate=rotate, pages=pages)
        ]
