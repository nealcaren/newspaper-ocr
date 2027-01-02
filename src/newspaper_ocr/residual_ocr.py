"""Residual second-pass OCR to recover text the detector never boxed.

With a strong region recognizer (e.g. GLM-OCR) and a good detector (PP-DocLayout)
precision is saturated; the remaining error is *recall* — ordinary prose in whole
blocks (mastheads, side columns, inter-block strips) that the detector never
proposed as a region, so the recognizer never saw it.  ``LayoutProcessor`` and
``RegionRepair`` cannot fix this: they only operate *within* the boxes the
detector already produced.

This pass works on the ink the boxes missed.  It runs AFTER recognition and is
**non-destructive**: it returns a new :class:`PageLayout`; the input is untouched
(same contract as :class:`~newspaper_ocr.region_repair.RegionRepair`).

Algorithm (per pass)
--------------------
1. **Ink mask** — threshold the page (Otsu by default) so dark pixels = ink.
2. **Gate** — paint every current region box (padded) as "covered"; measure the
   fraction of ink that lies *outside* every box.  If little ink is uncovered the
   detector already saw ~everything, so the pass is a no-op (do-no-harm on clean
   pages).
3. **Block-ify (recursive XY-cut)** — a detector miss is usually a whole
   *multi-column* area, which a blind connected-components pass either shatters
   into per-line fragments or fuses into one unreadable page-tall blob.  Instead
   we cut the uncovered ink the way a reader parses a page: split at wide vertical
   gutters (columns), then at tall horizontal gaps (blocks within a column),
   recursively, until neither a column gutter nor a block gap remains.  This
   yields a handful of column-shaped blocks in the right shape and reading order.
4. **Recognize** each residual block with the region recognizer (column-sized
   crops — no whole-page blowup, no per-line call storm).
5. **Merge + re-sort** — add the residual regions to the pass-1 set and re-run the
   existing reading-order sort so they land in sequence, not appended.  When the
   detector supplied native order (``PageLayout.ordered``), the pass-1 order is
   kept and the residual regions are inserted into it instead.

Covered ink is erased before step 3, and each block is cropped from a copy of the
page with the covered boxes painted white, so recovered crops **cannot** duplicate
already-captured text even when a block's rectangle spans read regions (a column
whose uncovered ink runs top to bottom XY-cuts into one page-tall block). No lossy
dedup is needed and precision is preserved.

The pass repeats until no meaningful uncovered ink remains (a natural convergence
criterion), bounded by ``max_passes``.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from newspaper_ocr.models import BBox, PageLayout, Region
from newspaper_ocr.recognizers.base import RegionRecognizer


class ResidualOcr:
    """Recover detector-missed text via a mask-and-re-OCR second pass.

    Parameters
    ----------
    recognizer:
        Region-level recognizer used to read each residual crop.  Required — this
        pass exists to OCR blocks the primary run never saw.
    pad:
        Pixels each pass-1 box is grown by before it is treated as "covered", so a
        box's own faint edge ink doesn't reappear as a residual sliver.
    All geometry knobs below (``min_block_*``, ``min_gutter``, ``min_row_gap``,
    ``max_block_w``) default to ``None``, meaning "derive from this page's
    measured column width" (see :meth:`_resolve_scale` and :data:`_SCALE_FRAC`),
    so the pass adapts to a page's DPI and column count.  Pass an int to pin one.
    Pinning any one of them also turns off ink scaling (reading a page whose
    boxes merge columns at the column width measured from the ink, see
    :meth:`_ink_column_width`): a caller who pins a knob has chosen a scale, and
    mixing pinned and ink-derived knobs would be neither.

    min_block_area, min_block_w, min_block_h:
        A residual block smaller than any of these (px / px²) is discarded as a
        speck.  ``None`` -> ~0.06·colW (w/h) and ~0.018·colW² (area).
    min_gutter:
        Minimum width (px) of a near-empty vertical band for the XY-cut to treat
        it as a column gutter and split there.  Below a real gutter, above the
        inter-word gaps inside a column.
    min_row_gap:
        Minimum height (px) of a near-empty horizontal band for the XY-cut to
        split a column into separate blocks.  Above inter-line spacing, so lines
        of a paragraph stay together; around major article/paragraph breaks.
    max_block_w:
        A block wider than this is assumed to span more than one column and is
        force-split at the deepest valley in its vertical ink projection, even
        when a horizontal rule keeps the gutter from projecting fully empty (the
        classic XY-cut failure).  Set near a single column's width.
    proj_frac_eps:
        A projection row/column counts as "empty" when its ink is below this
        fraction of the sub-region's cross length — makes gutter/gap detection
        robust to speckle instead of requiring exactly zero ink.
    ink_thresh:
        Fixed 0-255 threshold for the ink mask, or ``None`` (default) for Otsu
        computed on the pixels inside the detected boxes, with large ink
        components connected to the image edge (a black scan surround) dropped.
        A whole-page Otsu splits a black surround from paper instead of ink from
        paper (#42).
    run_if_uncovered_ink:
        Optional page-level gate: the pass runs only when at least this
        fraction of the printed ink lies outside every box.  Default 0: each
        block is gated on its own by :meth:`_text_like` instead, which catches
        a missed stanza (about 1% of a page's ink) and makes no recognizer
        calls on a clean page.
    max_passes:
        Convergence cap on the mask -> recover -> re-mask loop.
    min_gain_ink:
        Stop early when a pass leaves less than this fraction of page ink still
        uncovered improvement — i.e. it recovered almost nothing new.
    label:
        Label assigned to recovered regions (default ``"text"``).
    """

    #: Geometry knobs, as a fraction of the page's measured column width, used
    #: whenever the corresponding constructor argument is left ``None``.  The
    #: values are the hand-tuned pixel constants divided by the ~665px column
    #: width they were tuned on, so a page at any DPI or column count gets the
    #: same *relative* geometry.  ``min_block_area`` is a fraction of colW².
    _SCALE_FRAC = {
        "min_gutter": 0.045,
        "min_row_gap": 0.090,
        "max_block_w": 1.40,
        "min_block_w": 0.060,
        "min_block_h": 0.060,
    }
    _AREA_FRAC = 0.018          # min_block_area / colW²
    _COLW_FALLBACK = 665        # px, if a page has too few boxes to measure columns

    def __init__(
        self,
        recognizer: RegionRecognizer,
        *,
        pad: int = 6,
        min_block_area: int | None = None,
        min_block_w: int | None = None,
        min_block_h: int | None = None,
        min_gutter: int | None = None,
        min_row_gap: int | None = None,
        max_block_w: int | None = None,
        proj_frac_eps: float = 0.01,
        max_cut_depth: int = 16,
        ink_thresh: int | None = None,
        run_if_uncovered_ink: float = 0.0,
        max_passes: int = 2,
        min_gain_ink: float = 0.02,
        label: str = "text",
    ) -> None:
        if recognizer is None:
            raise ValueError("ResidualOcr needs a region-level recognizer to read "
                             "the residual crops it finds.")
        self.recognizer = recognizer
        #: Reads a block that *recognizer* has no server for (Pipeline sets its own fallback).
        self.fallback = None
        self.pad = pad
        # Geometry knobs: an explicit value pins it; ``None`` means derive it from
        # the page's own column width in :meth:`_resolve_scale` per ``recover`` call.
        self._overrides = {
            "min_block_area": min_block_area,
            "min_block_w": min_block_w,
            "min_block_h": min_block_h,
            "min_gutter": min_gutter,
            "min_row_gap": min_row_gap,
            "max_block_w": max_block_w,
        }
        # Concrete starting values (used by direct _blocks calls before recover
        # resolves them, and as the resolved value for any pinned knob).
        for name, frac in self._SCALE_FRAC.items():
            setattr(self, name, self._overrides[name]
                    if self._overrides[name] is not None
                    else round(frac * self._COLW_FALLBACK))
        self.min_block_area = (min_block_area if min_block_area is not None
                               else round(self._AREA_FRAC * self._COLW_FALLBACK ** 2))
        self.proj_frac_eps = proj_frac_eps
        self.max_cut_depth = max_cut_depth
        self.ink_thresh = ink_thresh
        self.run_if_uncovered_ink = run_if_uncovered_ink
        self.max_passes = max_passes
        self.min_gain_ink = min_gain_ink
        self.label = label
        self.colW: float = float(self._COLW_FALLBACK)  # last measured column width
        self.actions: list[tuple] = []      # (kind, ...) log of what was done

    # -- per-page scale ---------------------------------------------------------
    def _resolve_scale(self, regions: list[Region], page_w: int | None = None) -> None:
        """Set each un-pinned geometry knob from this page's column width.

        The column width is the single measured scale everything derives from
        (see :data:`_SCALE_FRAC`).  It is read from the detected boxes via
        ``LayoutProcessor._find_columns`` — the same routine reading-order uses —
        so the residual pass adapts to a page's DPI and column count instead of
        assuming the ~5000px broadsheets it was tuned on.
        """
        import numpy as np
        from newspaper_ocr.layout_processor import _bbox_tuple, _find_columns

        # Too few boxes to measure columns: the tuned 665 px, but no wider than
        # the boxes there are (or, with none, a third of the page), so a small
        # or low-resolution page isn't held to a broadsheet's scale.
        colW = float(self._COLW_FALLBACK)
        widths = [r.bbox.x1 - r.bbox.x0 for r in regions if r.bbox.x1 > r.bbox.x0]
        if widths:
            # one odd narrow box mustn't shrink the scale below an eighth of
            # the page
            floor = page_w / 8 if page_w else 0.0
            colW = min(colW, max(float(np.median(widths)), floor))
        elif page_w:
            colW = min(colW, page_w / 3)
        if len(regions) >= 3:
            boxes = np.asarray([_bbox_tuple(r) for r in regions], dtype=int)
            cols, median_w = _find_columns(boxes)
            widths = [cr - cl for _, cl, cr in cols]
            if widths:
                colW = float(np.median(widths))
            elif median_w > 0:
                colW = float(median_w)
        self._set_scale(colW)

    def _set_scale(self, colW: float) -> None:
        """Set the column width and every un-pinned geometry knob from it."""
        self.colW = colW
        for name, frac in self._SCALE_FRAC.items():
            if self._overrides[name] is None:
                setattr(self, name, max(1, round(frac * colW)))
        if self._overrides["min_block_area"] is None:
            self.min_block_area = round(self._AREA_FRAC * colW ** 2)

    #: The ink-measured column width replaces the box-measured one when the
    #: boxes say columns are more than this many times wider (see recover).
    INK_SCALE_RATIO = 1.6

    @staticmethod
    def _ink_column_width(ink: np.ndarray, n_strips: int = 12) -> float | None:
        """Median width of the page's text columns, measured from the ink
        itself rather than from the detected boxes.

        The page is cut into *n_strips* horizontal strips; in each, the
        vertical ink profile's gutters (runs under 15% of that strip's own
        median ink) separate column spans, and spans 3-35% of the page wide are
        kept.  Strips are profiled separately so a headline or cut that bridges
        a gutter in one strip doesn't erase it everywhere; the median over all
        strips' spans is the estimate.  On 60 Chronicling America pages it came
        within 0.75-1.33x of the box-measured width on 93% of the pages with
        40+ boxes (median ratio 0.96).

        The boxes are the usual scale, but a layout model sometimes boxes
        several columns as one region (three columns of prose as a ``table`` on
        a 1901 *Potosi Journal* page, giving a 1,225-px column for ~300-px
        type), and the text-likeness gate then rejects a whole unboxed column
        as a strip of line ends.  None when fewer than six spans are found.
        """
        h, w = ink.shape
        if w < 50 or h < n_strips or not ink.any():
            return None
        k = max(3, w // 400)
        spans: list[int] = []
        for i in range(n_strips):
            prof = ink[i * h // n_strips:(i + 1) * h // n_strips].mean(axis=0)
            prof = np.convolve(prof, np.ones(k) / k, mode="same")
            nz = prof[prof > 0]
            if nz.size < 0.2 * w:
                continue
            text = prof >= 0.15 * float(np.median(nz))
            x = 0
            while x < w:
                if text[x]:
                    x0 = x
                    while x < w and text[x]:
                        x += 1
                    if 0.03 * w <= x - x0 <= 0.35 * w:
                        spans.append(x - x0)
                else:
                    x += 1
        return float(np.median(spans)) if len(spans) >= 6 else None

    # -- public entry -----------------------------------------------------------
    def recover(self, layout: PageLayout) -> PageLayout:
        """Run the residual pass(es) and return a new :class:`PageLayout`."""
        self.actions = []
        base = list(layout.regions)
        regions = list(base)
        self._resolve_scale(regions, layout.image.width)
        ink = self._ink_mask(layout.image, regions)
        box_colW = None                     # set when the ink scale replaces the box scale
        # Only when no geometry knob is pinned: a caller who pins one has chosen a
        # scale, and mixing a pinned knob with ink-derived ones would be neither.
        if all(v is None for v in self._overrides.values()):
            ink_colW = self._ink_column_width(ink)
            if ink_colW and self.colW > self.INK_SCALE_RATIO * ink_colW:
                self.actions.append(("ink_scale", round(self.colW), round(ink_colW)))
                box_colW = self.colW
                self._set_scale(ink_colW)
        total_ink = int(ink.sum())
        if total_ink == 0:
            return self._rebuild(layout, regions)

        # The detector's boxes (grown by pad) are covered for good. Ink a
        # residual crop has read with text is tracked by pixel, not by the
        # crop's rectangle: a rectangle also spans ink that was masked out of
        # it or that another crop failed to read.
        det_covered = self._covered_mask(ink.shape, regions)
        read = np.zeros_like(ink)
        retry: list[BBox] = []           # blocks whose read failed: tried once more, as they were
        exhausted: list[BBox] = []       # blocks whose retry failed too: not read again
        for _ in range(self.max_passes):
            uncovered = ink & ~det_covered & ~read
            frac = uncovered.sum() / total_ink
            if frac < self.run_if_uncovered_ink and not retry:
                self.actions.append(("skip", round(float(frac), 4)))
                break

            blocks = self._find_blocks(uncovered)
            if box_colW is not None:
                # Both scales, each judged on its own geometry against the same
                # uncovered ink: the ink scale finds a column the box scale took
                # for line ends; the box scale finds display type the ink
                # scale's glyph sizes reject. Ink-scale blocks are read first;
                # each crop is masked to the ink no earlier crop was sent.
                ink_colW = self.colW
                self._set_scale(box_colW)
                blocks = blocks + self._find_blocks(uncovered)
                self._set_scale(ink_colW)
            # A failed read is retried with the block it had, not rediscovered:
            # once the blocks around it are read, the leftover may no longer
            # pass the gates that found it.
            blocks = retry + [b for b in blocks if b not in retry and b not in exhausted]
            if not blocks:
                self.actions.append(("no_blocks", round(float(frac), 4)))
                break

            recovered, got, failed = self._recognize_blocks(layout.image, blocks, det_covered | read, uncovered)
            exhausted += [b for b in failed if b in retry]
            retry = [b for b in failed if b not in retry and b not in exhausted]
            self.actions.append(("pass", len(recovered), round(float(frac), 4)))
            regions = regions + recovered
            read |= got
            if not recovered and not retry:
                break

            # Convergence: if what these blocks read is a tiny slice of page
            # ink, another pass won't find much either (unless a read to retry).
            if (got & ink).sum() / total_ink < self.min_gain_ink and not retry:
                break

        # Keep pass 1's order and slot the recovered blocks into it. Re-sorting
        # everything let the recovered blocks, which often overlap pass-1 boxes
        # on skewed pages, reorder text pass 1 already had right (#41).
        from newspaper_ocr.layout_processor import insert_in_order
        regions = insert_in_order(base, regions[len(base):])
        return self._rebuild(layout, regions)

    def _find_blocks(self, uncovered: np.ndarray) -> list[BBox]:
        """Text-like residual blocks in the uncovered ink, at the current scale."""
        textish = self._remove_rules(uncovered)
        return [b for b in self._blocks(textish) if self._text_like(textish, b)]

    # -- ink / coverage masks ---------------------------------------------------
    def _ink_mask(self, page_img, regions: list[Region] | None = None) -> np.ndarray:
        """Boolean mask (H, W): True where the printed page has ink.

        With a fixed ``ink_thresh``, every pixel at or below it counts.
        Otherwise the threshold is Otsu over the pixels inside the regions,
        which separates ink from paper even when a black scan surround would
        dominate a whole-page threshold; if the regions hold too little or too
        much ink for that to be meaningful (blank boxes, a box full of a dark
        picture), the whole-page Otsu is used instead.  Large ink components
        connected to the image edge (the surround itself) are then dropped;
        glyphs that merely touch the edge of a tightly cropped scan are kept.
        """
        gray = cv2.cvtColor(np.asarray(page_img.convert("RGB")), cv2.COLOR_RGB2GRAY)
        h, w = gray.shape
        if self.ink_thresh is not None:
            return gray <= self.ink_thresh
        t_page, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        t = t_page
        boxes = [r.bbox for r in regions or []
                 if r.bbox.x1 > r.bbox.x0 and r.bbox.y1 > r.bbox.y0]
        if boxes:
            inside = np.zeros((h, w), dtype=bool)
            for b in boxes:
                inside[max(0, b.y0):min(h, b.y1), max(0, b.x0):min(w, b.x1)] = True
            vals = gray[inside]
            if vals.size:
                t_box, _ = cv2.threshold(vals.reshape(-1, 1), 0, 255,
                                         cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
                if 0.005 <= (vals <= t_box).mean() <= 0.5:
                    t = t_box
        ink = gray <= t
        return ink & ~self._edge_surround(ink)

    def _edge_surround(self, ink: np.ndarray, scale: int = 4) -> np.ndarray:
        """Ink connected to the image edge in components at least half a column
        long: a black scan surround or border, not type.

        The long edge components are found on a mask downsampled *scale* times
        (to keep the label array small on large scans); the pixels to drop are
        then flood-filled at full resolution from their edge pixels, so type
        separated from a border by a pixel or two isn't swept up with it.
        """
        h, w = ink.shape
        small = cv2.resize(ink.astype(np.uint8), (max(1, w // scale), max(1, h // scale)),
                           interpolation=cv2.INTER_AREA) > 0
        _, lab, st, _ = cv2.connectedComponentsWithStats(small.astype(np.uint8), connectivity=8)
        edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        edge = edge[edge > 0]
        span = np.maximum(st[edge, cv2.CC_STAT_WIDTH], st[edge, cv2.CC_STAT_HEIGHT]) * scale
        big = edge[span >= 0.5 * self.colW]
        if not len(big):
            return np.zeros_like(ink)
        near = cv2.resize(np.isin(lab, big).astype(np.uint8), (w, h),
                          interpolation=cv2.INTER_NEAREST).astype(bool)
        fill = ink.astype(np.uint8)
        mask = np.zeros((h + 2, w + 2), np.uint8)
        border = ([(x, 0) for x in range(w)] + [(x, h - 1) for x in range(w)]
                  + [(0, y) for y in range(h)] + [(w - 1, y) for y in range(h)])
        for x, y in border:
            if fill[y, x] == 1 and near[y, x]:
                cv2.floodFill(fill, mask, (x, y), 2, flags=8)
        return fill == 2

    def _remove_rules(self, uncovered: np.ndarray) -> np.ndarray:
        """Drop horizontal and vertical rules (lines at least 0.35 colW long)."""
        n = max(15, int(0.35 * self.colW))
        u8 = uncovered.astype(np.uint8)
        hz = cv2.morphologyEx(u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (n, 1)))
        vt = cv2.morphologyEx(u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, n)))
        rules = cv2.dilate((hz | vt), np.ones((3, 3), np.uint8)).astype(bool)
        return uncovered & ~rules

    #: Text-likeness gate for a residual block (see :meth:`_text_like`), as
    #: fractions of the column width colW where they are sizes.
    GATE_MIN_W = 0.35          # narrower strips are clipped line ends
    GATE_MIN_H = 0.03
    GATE_DENSITY = (0.02, 0.5)
    GATE_GLYPH_INK = 0.5       # share of the block's ink in glyph-sized components
    GATE_MIN_GLYPHS = 15
    GLYPH_H = (0.012, 0.09)    # glyph component height range
    GLYPH_MAX_W = 0.15
    GLYPH_MIN_AREA = 12        # px

    def _text_like(self, mask: np.ndarray, b: BBox) -> bool:
        """Whether a residual block looks like type rather than a rule, a
        border sliver, an ornament or speckle.

        Most of its ink must be in glyph-sized connected components, there must
        be enough of them, and the block must be at least a third of a column
        wide (narrower strips are line starts or ends a slightly tight box left
        outside).  On the NewsBench pages this passed every block of missed
        text, including a stanza at about 1% of the page's ink, and no junk.
        """
        cw = self.colW
        sub = mask[b.y0:b.y1, b.x0:b.x1]
        h, w = sub.shape
        if w < self.GATE_MIN_W * cw or h < self.GATE_MIN_H * cw or not sub.any():
            return False
        n_ink = int(sub.sum())
        lo, hi = self.GATE_DENSITY
        if not lo <= n_ink / (h * w) <= hi:
            return False
        _, _, st, _ = cv2.connectedComponentsWithStats(sub.astype(np.uint8), connectivity=8)
        st = st[1:]
        ch = st[:, cv2.CC_STAT_HEIGHT] / cw
        cwid = st[:, cv2.CC_STAT_WIDTH] / cw
        area = st[:, cv2.CC_STAT_AREA]
        glyph = ((ch >= self.GLYPH_H[0]) & (ch <= self.GLYPH_H[1])
                 & (cwid <= self.GLYPH_MAX_W) & (area >= self.GLYPH_MIN_AREA))
        return (glyph.sum() >= self.GATE_MIN_GLYPHS
                and area[glyph].sum() >= self.GATE_GLYPH_INK * n_ink)

    def _covered_mask(self, shape: tuple[int, int],
                      regions: list[Region]) -> np.ndarray:
        """Boolean mask: True inside any region box (grown by ``pad``)."""
        h, w = shape
        covered = np.zeros((h, w), dtype=bool)
        for r in regions:
            b = r.bbox
            x0 = max(0, b.x0 - self.pad)
            y0 = max(0, b.y0 - self.pad)
            x1 = min(w, b.x1 + self.pad)
            y1 = min(h, b.y1 + self.pad)
            if x1 > x0 and y1 > y0:
                covered[y0:y1, x0:x1] = True
        return covered

    # -- residual blocks (recursive XY-cut) -------------------------------------
    @staticmethod
    def _gap_segments(proj: np.ndarray, eps: float, min_gap: int) -> list[tuple[int, int]]:
        """Split a 1-D ink projection into content runs at empty gaps.

        A position is "empty" when its ink is ``<= eps``.  Runs of empty
        positions at least ``min_gap`` long are treated as separators; content
        segments between them are returned as ``(start, end)`` index pairs, with
        leading/trailing empties trimmed.  Returns a single segment when no gap is
        wide enough to split on.
        """
        empty = proj <= eps
        segments: list[tuple[int, int]] = []
        n = len(proj)
        i = 0
        while i < n:
            if empty[i]:
                i += 1
                continue
            j = i
            while j < n:
                if empty[j]:
                    # look ahead: is this a wide-enough gap to end the segment?
                    k = j
                    while k < n and empty[k]:
                        k += 1
                    if k - j >= min_gap or k == n:
                        break
                    j = k            # narrow gap — stay in the same segment
                else:
                    j += 1
            segments.append((i, j))
            i = j
        return segments

    def _blocks(self, uncovered: np.ndarray) -> list[BBox]:
        """Recursive XY-cut of the uncovered-ink mask into column-shaped blocks."""
        boxes: list[BBox] = []
        # stack items: (x0, y0, x1, y1, depth, cut_axis) — cut_axis alternates so a
        # region that just failed a vertical cut is next tried horizontally.
        stack: list[tuple[int, int, int, int, int, str]] = [
            (0, 0, uncovered.shape[1], uncovered.shape[0], 0, "v")
        ]
        while stack:
            x0, y0, x1, y1, depth, axis = stack.pop()
            sub = uncovered[y0:y1, x0:x1]
            if sub.shape[0] < self.min_block_h or sub.shape[1] < self.min_block_w:
                continue

            split = False
            if depth < self.max_cut_depth:
                if axis == "v":
                    proj = sub.sum(axis=0)          # ink per column
                    eps = self.proj_frac_eps * sub.shape[0]
                    segs = self._gap_segments(proj, eps, self.min_gutter)
                    if len(segs) > 1:
                        for a, b in segs:
                            stack.append((x0 + a, y0, x0 + b, y1, depth + 1, "h"))
                        split = True
                else:
                    proj = sub.sum(axis=1)          # ink per row
                    eps = self.proj_frac_eps * sub.shape[1]
                    segs = self._gap_segments(proj, eps, self.min_row_gap)
                    if len(segs) > 1:
                        for a, b in segs:
                            stack.append((x0, y0 + a, x1, y0 + b, depth + 1, "v"))
                        split = True
            if split:
                continue
            # No cut on this axis. Try the other axis once before emitting a leaf.
            if axis == "v" and depth < self.max_cut_depth:
                stack.append((x0, y0, x1, y1, depth + 1, "h"))
                continue

            # Both gap-cuts failed. A block wider than one column is a multi-column
            # blob a spanning rule kept the gutter cut from finding — force-split it
            # at the deepest valley in its vertical projection.
            if (x1 - x0) > self.max_block_w and depth < self.max_cut_depth:
                cut = self._valley_cut(uncovered[y0:y1, x0:x1])
                if cut is not None:
                    stack.append((x0, y0, x0 + cut, y1, depth + 1, "h"))
                    stack.append((x0 + cut, y0, x1, y1, depth + 1, "h"))
                    continue

            box = self._tighten(uncovered, x0, y0, x1, y1)
            if box is not None:
                boxes.append(box)
        return boxes

    def _valley_cut(self, sub: np.ndarray) -> int | None:
        """Local-x index of the lowest-ink column in the central span, or None.

        Restricts the search to the middle of the block so the cut lands near a
        real column gutter, not at a sparse edge, and only returns a cut that
        leaves both sides at least ``min_block_w`` wide.
        """
        w = sub.shape[1]
        lo, hi = int(w * 0.2), int(w * 0.8)
        if hi - lo < 1:
            return None
        proj = sub.sum(axis=0)
        cut = lo + int(np.argmin(proj[lo:hi]))
        if cut < self.min_block_w or w - cut < self.min_block_w:
            return None
        return cut

    def _tighten(self, uncovered: np.ndarray, x0: int, y0: int, x1: int,
                 y1: int) -> BBox | None:
        """Shrink a leaf rectangle to the bounding box of its ink, then size-filter."""
        sub = uncovered[y0:y1, x0:x1]
        rows = np.where(sub.any(axis=1))[0]
        cols = np.where(sub.any(axis=0))[0]
        if rows.size == 0 or cols.size == 0:
            return None
        bx0, bx1 = x0 + int(cols[0]), x0 + int(cols[-1]) + 1
        by0, by1 = y0 + int(rows[0]), y0 + int(rows[-1]) + 1
        w, h = bx1 - bx0, by1 - by0
        if w < self.min_block_w or h < self.min_block_h or w * h < self.min_block_area:
            return None
        return BBox(bx0, by0, bx1, by1)

    #: A crop that earlier crops partly used up is sent only if what is left of
    #: its ink is at least this share of the block's uncovered ink, and at least
    #: FRESH_MIN_AREA x the current scale's min_block_area (in ink pixels):
    #: leftover specks aren't worth a read. Untouched blocks are always sent.
    FRESH_FRAC = 0.1
    FRESH_MIN_AREA = 0.25

    def _recognize_blocks(self, page_img, blocks: list[BBox],
                          covered: np.ndarray | None = None,
                          todo: np.ndarray | None = None,
                          ) -> tuple[list[Region], np.ndarray | None, list[BBox]]:
        """Re-OCR each residual block, in order; keep the ones that yield text.

        When *covered* is given, each crop comes from the page with the covered
        area painted white, plus every pixel an earlier block in this call was
        already sent (read or not), so no pixel reaches the recognizer twice.
        A block with too little of *todo*'s ink left to send (FRESH_FRAC,
        FRESH_MIN_AREA) is skipped. Returns the regions read with text, the mask
        of pixels those crops showed (None without *covered*; only those count
        as read), and the blocks whose read failed (empty, timeout, error).

        A residual block is a whole region (a column strip), so it is OCR'd with
        ``recognize_region`` when the recognizer offers it (line recognizers such
        as Tesseract) and with ``recognize`` otherwise (region-level VLMs like
        GLM-OCR).  This lets the pass improve line- and region-level engines alike.
        """
        region_ocr = getattr(self.recognizer, "recognize_region", None)
        hidden = got = arr = None
        if covered is not None:
            arr = np.array(page_img.convert("RGB"))
            hidden = covered.copy()
            arr[hidden] = 255
            got = np.zeros_like(covered)
        out: list[Region] = []
        failed: list[BBox] = []
        min_fresh = self.FRESH_MIN_AREA * self.min_block_area
        for b in blocks:
            x0, y0, x1, y1 = b.to_tuple()
            if hidden is not None:
                fresh = ~hidden[y0:y1, x0:x1]
                if todo is not None:
                    mine = todo[y0:y1, x0:x1]
                    total, left = int(mine.sum()), int((mine & fresh).sum())
                    # The floor is for what earlier crops left over; a block nothing
                    # has touched passed the gates on its own and is always read.
                    if left == 0 or (left < total and (left < min_fresh or left < self.FRESH_FRAC * total)):
                        continue
                crop = Image.fromarray(arr[y0:y1, x0:x1].copy())
            else:
                crop = page_img.crop((x0, y0, x1, y1))
            region = Region(bbox=b, image=crop, label=self.label)
            r = region_ocr(region) if callable(region_ocr) else self.recognizer.recognize(region)
            if r.error:
                why = r.error
                if self.fallback is not None:
                    r = self.fallback.recognize(Region(bbox=b, image=crop, label=self.label))
                if r.status != "ok" and not (r.text or "").strip():
                    from newspaper_ocr.recognizers.server import ServerFailing
                    raise ServerFailing(why)               # print found and not read: not a finished page
            ok = bool((r.text or "").strip()) and r.status not in ("timeout", "error")
            if hidden is not None:
                if ok:
                    got[y0:y1, x0:x1] |= fresh
                hidden[y0:y1, x0:x1] = True
                arr[y0:y1, x0:x1] = 255
            if ok:
                r.engine = "residual"
                out.append(r)
            else:
                failed.append(b)
        return out, got, failed

    # -- merge + re-sort --------------------------------------------------------
    @staticmethod
    def _rebuild(layout: PageLayout, regions: list[Region]) -> PageLayout:
        for i, r in enumerate(regions):
            r.id = f"r{i}"
        return PageLayout(image=layout.image, regions=regions,
                          width=layout.width, height=layout.height,
                          lines_detected=layout.lines_detected,
                          ordered=layout.ordered)
