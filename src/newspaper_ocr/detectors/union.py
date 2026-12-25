"""Hole-fill union of two layout detectors.

A *primary* detector supplies the base regions (and, if it has one, their
reading order).  A *secondary* detector contributes only "holes": boxes the
primary missed that contain real ink.  A secondary box is kept as a hole when

* less than ``overlap_max`` of its area is already covered — by the primary
  boxes, or by a hole accepted before it (candidates go in descending
  confidence, so overlapping secondary boxes don't produce duplicate holes); and
* at least ``ink_min`` of its pixels are ink, which screens out margins and
  whitespace-only granularity mismatches between the two detectors.

Primary *picture* regions (``transparent_labels``, MinerU's ``image`` by
default) don't count as coverage for text-like candidates.  The recognizer
skips pictures, so text the primary filed under a picture would otherwise be
lost outright: on the *Daily Tar Heel* pilot MinerU labelled an entire 1963
news page as one ``image`` and the page came back empty.  Candidates that are
themselves pictures (``picture_labels``, DocLayout's ``figure``) still treat
those regions as covered, so photos aren't re-added and read as text.

A primary picture covering more than ``max_picture_frac`` of the page is not
believed at all: no newspaper page is one photo, so it covers nothing, and the
secondary's boxes under it, ``figure`` boxes included, can all become holes.
Otherwise a page MinerU boxed as one ``image`` keeps only the secondary's text
boxes, and on a 1914 *New York Age* page that was 4 holes and 375 of ~5,900
words (issue #30).

On NewsBench, MinerU2.5 boxes plus DocLayout-YOLO holes beat either detector
alone: MinerU's order is excellent but it misses isolated blocks (a poem stanza,
an ad, a side column) that DocLayout covers.  Most pages get few or no holes and
come through unchanged.  See issue #22.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
from PIL import Image

from newspaper_ocr.detectors.base import Detector
from newspaper_ocr.models import PageLayout, Region
from newspaper_ocr.labels import PICTURE_LABELS, UNREAD_PICTURE_LABELS


class UnionDetector(Detector):
    """Primary detector's regions plus the secondary detector's holes.

    Parameters
    ----------
    primary, secondary : Detector
        The base detector and the hole-proposing detector.
    overlap_max : float
        Keep a secondary box only if less than this fraction of it is covered.
    ink_min : float
        Keep a secondary box only if at least this fraction of it is ink.
    ink_thresh : int or None
        Grayscale level below which a pixel counts as ink; ``None`` picks the
        level per page with Otsu's method (safer on dark microfilm).
    exclude_labels : iterable of str
        Secondary labels never used as holes, e.g. ``{"abandon"}`` to skip
        DocLayout-YOLO's header/footer/page-number/noise class.  Empty by
        default, matching the NewsBench prototype.
    transparent_labels : iterable of str
        Primary labels that don't cover text-like candidates (pictures the
        recognizer will skip).
    picture_labels : iterable of str
        Secondary labels that are pictures themselves; they are checked
        against all primary regions, transparent ones included.
    max_picture_frac : float
        A transparent primary region larger than this fraction of the page
        covers nothing, not even for picture candidates.

    The returned layout tags each region's ``source`` as ``"primary"`` or
    ``"hole"``.  If the primary layout is ``ordered``, holes are inserted into
    its reading order (see :func:`~newspaper_ocr.layout_processor.insert_in_order`)
    and the result stays ``ordered``; otherwise holes are appended and layout
    post-processing sorts the page as usual.
    """

    def __init__(
        self,
        primary: Detector,
        secondary: Detector,
        overlap_max: float = 0.15,
        ink_min: float = 0.012,
        ink_thresh: int | None = 128,
        exclude_labels: Iterable[str] = (),
        transparent_labels: Iterable[str] = UNREAD_PICTURE_LABELS,
        picture_labels: Iterable[str] = PICTURE_LABELS,
        max_picture_frac: float = 0.5,
    ):
        self.primary = primary
        self.secondary = secondary
        self.layout_overlaps = getattr(primary, "layout_overlaps", "merge")   # the primary's boxes set the policy
        self.overlap_max = overlap_max
        self.ink_min = ink_min
        self.ink_thresh = ink_thresh
        self.exclude_labels = frozenset(exclude_labels)
        self.transparent_labels = frozenset(transparent_labels)
        self.picture_labels = frozenset(picture_labels)
        self.max_picture_frac = max_picture_frac
        #: Number of holes added on the most recent page, for diagnostics.
        self.last_n_holes = 0

    def detect(self, image: Image.Image) -> PageLayout:
        base = self.primary.detect(image)
        cand = self.secondary.detect(image)
        holes = self.find_holes(image, base.regions, cand.regions)
        self.last_n_holes = len(holes)

        for r in base.regions:
            r.source = "primary"
        for r in holes:
            r.source = "hole"

        if base.ordered:
            from newspaper_ocr.layout_processor import insert_in_order
            regions = insert_in_order(base.regions, holes)
        else:
            regions = base.regions + holes

        used = {id(r) for r in holes}
        return PageLayout(
            image=image,
            regions=regions,
            width=base.width or image.size[0],
            height=base.height or image.size[1],
            # Only claim line detection if every region could have lines.
            lines_detected=base.lines_detected and cand.lines_detected,
            ordered=base.ordered,
            # The secondary's other boxes: the pipeline reads these instead of a
            # primary region that comes back empty (see Pipeline.rescue_empty_reads).
            alternates=[r for r in cand.regions if id(r) not in used],
        )

    def find_holes(
        self,
        image: Image.Image,
        primary: list[Region],
        candidates: list[Region],
    ) -> list[Region]:
        """Return the candidates that fill holes in *primary* coverage."""
        ink = self._ink_mask(image)
        h, w = ink.shape
        # Text candidates see only opaque primary regions; picture candidates
        # see all of them (see the module docstring).
        covered = np.zeros((h, w), dtype=bool)
        covered_all = np.zeros((h, w), dtype=bool)
        for r in primary:
            sl = self._slice(r, w, h)
            if r.label not in self.transparent_labels:
                covered[sl] = True
            elif covered_all[sl].size > self.max_picture_frac * h * w:
                continue  # a "picture" this big is a misread page
            covered_all[sl] = True

        holes: list[Region] = []
        for r in sorted(candidates, key=lambda r: -r.confidence):
            if r.label in self.exclude_labels:
                continue
            sl = self._slice(r, w, h)
            mask = covered_all if r.label in self.picture_labels else covered
            if mask[sl].size == 0:
                continue
            if mask[sl].mean() >= self.overlap_max:
                continue
            if ink[sl].mean() < self.ink_min:
                continue
            holes.append(r)
            covered[sl] = True
            covered_all[sl] = True
        return holes

    def _ink_mask(self, image: Image.Image) -> np.ndarray:
        gray = np.asarray(image.convert("L"))
        if self.ink_thresh is not None:
            return gray < self.ink_thresh
        import cv2
        _, binv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return binv.astype(bool)

    @staticmethod
    def _slice(r: Region, w: int, h: int) -> tuple[slice, slice]:
        # Clamp both ends to the page: a negative stop would wrap around.
        b = r.bbox
        return (slice(min(h, max(0, b.y0)), max(0, min(h, b.y1))),
                slice(min(w, max(0, b.x0)), max(0, min(w, b.x1))))
