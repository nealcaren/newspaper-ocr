from __future__ import annotations

import math
import threading
from dataclasses import dataclass

from PIL import Image

from newspaper_ocr.labels import NOISE, labels_with, role
from newspaper_ocr.detectors.base import Detector
from newspaper_ocr.models import BBox, PageLayout, Region

#: Published DocLayout-YOLO checkpoints, keyed by a short variant name.
#: Each entry is (hub repo, filename, native inference size).  The 1280 model
#: is a newer (Jan 2025) checkpoint trained at higher resolution; it is the
#: default here because newspaper pages are large and dense, and the extra
#: resolution recovers small regions (bylines, captions) the 1024 model misses.
VARIANTS: dict[str, tuple[str, str, int]] = {
    "docstructbench-1024": (
        "juliozhao/DocLayout-YOLO-DocStructBench",
        "doclayout_yolo_docstructbench_imgsz1024.pt",
        1024,
    ),
    "docstructbench-1280": (
        "juliozhao/DocLayout-YOLO-DocStructBench-imgsz1280-2501",
        "doclayout_yolo_docstructbench_imgsz1280_2501.pt",
        1280,
    ),
}
DEFAULT_VARIANT = "docstructbench-1280"


#: Serializes the torch.load override in :func:`_load_yolov10` so two concurrent
#: detector constructions can't race on saving/restoring the global.
_LOAD_LOCK = threading.Lock()


def _load_yolov10(yolov10_cls, model_path: str):
    """Load a DocLayout-YOLO checkpoint across PyTorch versions.

    PyTorch 2.6 flipped ``torch.load``'s default to ``weights_only=True``, which
    refuses to unpickle the ``YOLOv10DetectionModel`` object these checkpoints
    contain. doclayout-yolo's loader doesn't override that, so loading fails on
    modern torch. The checkpoints come from the official DocLayout-YOLO Hub
    repos, so we load them in full-pickle mode.

    ``torch.load`` is process-global, so the override is held under a lock and
    restored immediately, keeping concurrent detector constructions from racing
    on it. (Enumerating every checkpoint class for ``safe_globals`` instead would
    be brittle across doclayout-yolo versions.)
    """
    try:
        import torch
    except ImportError:
        return yolov10_cls(model_path)

    with _LOAD_LOCK:
        original_load = torch.load

        def _full_load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return original_load(*args, **kwargs)

        torch.load = _full_load
        try:
            return yolov10_cls(model_path)
        finally:
            torch.load = original_load


class DocLayoutYoloDetector(Detector):
    """DocLayout-YOLO region detector (Zhao et al., arXiv:2410.12628).

    A YOLOv10-based document layout model. Region-only: it predicts bounding
    boxes (title, plain text, figure, table, ...) but no text lines, so pages go
    to region-level OCR the same way :class:`PaddleXDetector` does.

    **Tiled inference** (``tiled=True``, or ``"auto"`` for pages whose long
    side is over ``AUTO_TILE_FACTOR * imgsz``; issue #45).  A broadsheet scan is
    shrunk 4-6x to fit ``imgsz``, and small isolated blocks (a poem stanza, a
    signature line, a dense market column) then come out at low confidence or
    not at all.  Tiled mode keeps the full-page pass and adds a pass over
    overlapping tiles (``tile_grid``, default sized so a tile is at most
    ``AUTO_TILE_FACTOR * imgsz``; ``tile_overlap`` of a tile shared with each
    neighbour).  Tile boxes cut at a seam are stitched (:func:`stitch`), and
    the full page's boxes are kept, with tile boxes added only where the
    full-page boxes the layout processor would read leave a hole
    (:func:`reconcile`).  ``tile_split=True`` also replaces a coarse full-page
    text box with the tile boxes that split it.

    Requires: ``pip install "newspaper-ocr[doclayout]"`` (the ``doclayout-yolo``
    package). The checkpoint is downloaded from the Hugging Face Hub and cached.
    """

    def __init__(
        self,
        variant: str = DEFAULT_VARIANT,
        model_repo: str | None = None,
        model_filename: str | None = None,
        imgsz: int | None = None,
        conf: float = 0.2,
        device: str | None = None,
        tiled: bool | str = "auto",
        tile_overlap: float = 0.15,
        tile_grid: tuple[int, int] | None = None,
        tile_split: bool = False,
        **kwargs,
    ):
        # model_dir / skip_lines are passed by Pipeline for every detector; this
        # backend is region-only so skip_lines is a no-op and accepted via kwargs.
        if variant not in VARIANTS:
            raise ValueError(
                f"Unknown variant {variant!r}. Available: {sorted(VARIANTS)}"
            )
        default_repo, default_filename, default_imgsz = VARIANTS[variant]
        model_repo = model_repo or default_repo
        model_filename = model_filename or default_filename
        imgsz = imgsz or default_imgsz

        try:
            from doclayout_yolo import YOLOv10
        except ImportError:
            raise ImportError(
                "doclayout-yolo is not installed. Install with:\n"
                '  pip install "newspaper-ocr[doclayout]"\n'
                "  or: pip install doclayout-yolo"
            )
        from huggingface_hub import hf_hub_download

        self.imgsz = imgsz
        self.conf = conf
        if device is None:
            try:
                import torch

                device = "cuda:0" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device = "cpu"
        self.device = device

        model_path = hf_hub_download(repo_id=model_repo, filename=model_filename)
        self.model = _load_yolov10(YOLOv10, model_path)

        self.tiled = tiled
        self.tile_overlap = tile_overlap
        self.tile_grid = tile_grid
        self.tile_split = tile_split

    def _predict(self, image: Image.Image, tile: tuple[int, int, int, int]) -> list[Box]:
        """Raw boxes for *tile* of *image*, in page coordinates, clamped to it."""
        tx0, ty0, tx1, ty1 = tile
        crop = image if tile == (0, 0, *image.size) else image.crop(tile)
        # Pass the PIL image, not a numpy array: doclayout-yolo/ultralytics reads
        # ndarrays as BGR (the cv2 convention) but PIL images as RGB, so handing
        # it an RGB ndarray would silently swap the R and B channels.
        results = self.model.predict(
            crop.convert("RGB"),
            imgsz=self.imgsz,
            conf=self.conf,
            device=self.device,
            verbose=False,
        )
        boxes: list[Box] = []
        for result in results:
            names = getattr(result, "names", {})
            for box in result.boxes:
                x0, y0, x1, y1 = (int(v) for v in box.xyxy[0].tolist())
                x0, y0 = max(tx0, tx0 + x0), max(ty0, ty0 + y0)
                x1, y1 = min(tx1, tx0 + x1), min(ty1, ty0 + y1)
                if x1 <= x0 or y1 <= y0:
                    continue
                cls_id = int(box.cls[0])
                label = str(names.get(cls_id, cls_id)).replace(" ", "_")
                boxes.append(Box(x0, y0, x1, y1, label, float(box.conf[0]), tile))
        return boxes

    def _use_tiles(self, w: int, h: int) -> bool:
        tiled = getattr(self, "tiled", False)
        if tiled == "auto":
            return max(w, h) > AUTO_TILE_FACTOR * self.imgsz
        return bool(tiled)

    def detect(self, image: Image.Image) -> PageLayout:
        w, h = image.size
        boxes = self._predict(image, (0, 0, w, h))
        if self._use_tiles(w, h):
            tiles = tile_rects(w, h, self.imgsz, self.tile_overlap, self.tile_grid)
            if len(tiles) > 1:
                fine = [b for t in tiles for b in self._predict(image, t)]
                boxes = reconcile(boxes, stitch(fine, w, h), split=self.tile_split,
                                  page_w=w)

        regions = [
            Region(
                bbox=BBox(b.x0, b.y0, b.x1, b.y1),
                image=image.crop((b.x0, b.y0, b.x1, b.y1)),
                label=b.label,
                lines=[],
                confidence=b.conf,
                source=b.source,
            )
            for b in boxes
        ]
        # Region-only detector: no lines, so leave lines_detected False and let
        # every region through to region-level OCR.
        return PageLayout(
            image=image, regions=regions, width=w, height=h, lines_detected=False
        )


# --- tiled inference (issue #45) ---------------------------------------------

#: ``tiled="auto"`` tiles a page whose long side exceeds this many ``imgsz``.
AUTO_TILE_FACTOR = 2.5
#: Confidence the layout processor accepts a box at (LayoutProcessor default);
#: full-page boxes below it don't stop a tile box from being added.
ACCEPT_CONF = 0.5
#: A tile box is added when full-page boxes cover less than this share of it.
ADD_MAX_COVER = 0.3
#: Tile boxes replace a rescued low-confidence box when they cover this much.
REPLACE_MIN_COVER = 0.9
#: Text labels a coarse full-page box may be split into tile boxes for.
_SPLITTABLE = frozenset({"plain_text", "text"})
#: Tile boxes narrower than this share of the page (and 4x taller than wide)
#: are slivers, not added.
SLIVER_FRAC = 0.03


@dataclass
class Box:
    """A raw detection in page coordinates (*tile* is the rect it came from)."""

    x0: int
    y0: int
    x1: int
    y1: int
    label: str
    conf: float
    tile: tuple[int, int, int, int] | None = None
    source: str = ""

    @property
    def area(self) -> int:
        return max(0, self.x1 - self.x0) * max(0, self.y1 - self.y0)


def _inter(a: Box, b: Box) -> int:
    return (max(0, min(a.x1, b.x1) - max(a.x0, b.x0))
            * max(0, min(a.y1, b.y1) - max(a.y0, b.y0)))


def tile_rects(w: int, h: int, imgsz: int, overlap: float = 0.15,
               grid: tuple[int, int] | None = None) -> list[tuple[int, int, int, int]]:
    """Overlapping tiles covering a ``w`` x ``h`` page, row by row.

    Without *grid* (cols, rows), each axis gets enough tiles that a tile is at
    most ``AUTO_TILE_FACTOR * imgsz`` before overlap (a 5800 x 4800 broadsheet
    at imgsz 1280 gets 2 x 2).  Neighbouring tiles share *overlap* of a tile.
    """
    if grid is None:
        grid = tuple(max(1, math.ceil(d / (AUTO_TILE_FACTOR * imgsz))) for d in (w, h))
    cols, rows = grid

    def spans(dim: int, n: int) -> list[tuple[int, int]]:
        if n <= 1:
            return [(0, dim)]
        size = dim / (n - (n - 1) * overlap)
        step = size * (1 - overlap)
        return [(round(i * step), min(dim, round(i * step + size))) for i in range(n)]

    return [(x0, y0, x1, y1) for y0, y1 in spans(h, rows) for x0, x1 in spans(w, cols)]


def _cut_sides(b: Box, w: int, h: int, tol: int) -> tuple[bool, bool, bool, bool]:
    """Which of its tile's interior edges (left, top, right, bottom) *b* touches."""
    tx0, ty0, tx1, ty1 = b.tile
    return (tx0 > 0 and b.x0 <= tx0 + tol, ty0 > 0 and b.y0 <= ty0 + tol,
            tx1 < w and b.x1 >= tx1 - tol, ty1 < h and b.y1 >= ty1 - tol)


def _same_block(a: Box, b: Box, w: int, h: int, tol: int) -> bool:
    """Are *a* and *b* (from different tiles) two views of one block?

    Either a duplicate inside the tiles' overlap (they mostly coincide), or one
    block cut at a seam: same label, one box runs into its tile's edge, the
    other carries on past that edge, and they line up across the seam.
    """
    inter = _inter(a, b)
    if inter <= 0:
        return False
    if inter > 0.5 * min(a.area, b.area):
        return True
    if a.label != b.label:
        return False
    for p, q in ((a, b), (b, a)):
        left, top, right, bottom = _cut_sides(p, w, h, tol)
        ov_y = min(p.y1, q.y1) - max(p.y0, q.y0)
        ov_x = min(p.x1, q.x1) - max(p.x0, q.x0)
        line_y = ov_y > 0.5 * min(p.y1 - p.y0, q.y1 - q.y0)
        line_x = ov_x > 0.5 * min(p.x1 - p.x0, q.x1 - q.x0)
        if line_y and ((right and q.x1 > p.x1 + tol) or (left and q.x0 < p.x0 - tol)):
            return True
        if line_x and ((bottom and q.y1 > p.y1 + tol) or (top and q.y0 < p.y0 - tol)):
            return True
    return False


def stitch(boxes: list[Box], w: int, h: int, tol: int | None = None) -> list[Box]:
    """Merge the boxes of overlapping tiles into one set of page boxes.

    Boxes from different tiles that show the same block (see
    :func:`_same_block`) and have the same role (a text piece doesn't join an
    ``abandon`` piece) are grouped, transitively so a block cut by both seams
    rejoins from four pieces, and each group becomes the union of its boxes,
    with the label and confidence of its most confident member.  A group never
    holds two boxes from the same tile, even through a chain of other tiles'
    boxes, so distinct blocks a tile separated stay separate.
    """
    if tol is None:
        tol = max(4, round(0.004 * max(w, h)))
    parent = list(range(len(boxes)))
    tiles = {i: {b.tile} for i, b in enumerate(boxes)}   # tiles in each group

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(boxes):
        for j in range(i + 1, len(boxes)):
            b = boxes[j]
            ri, rj = find(i), find(j)
            if (ri != rj and not tiles[ri] & tiles[rj] and role(a.label) == role(b.label)
                    and _same_block(a, b, w, h, tol)):
                parent[rj] = ri
                tiles[ri] |= tiles.pop(rj)
    groups: dict[int, list[Box]] = {}
    for i, b in enumerate(boxes):
        groups.setdefault(find(i), []).append(b)
    out = []
    for members in groups.values():
        best = max(members, key=lambda b: b.conf)
        out.append(Box(min(b.x0 for b in members), min(b.y0 for b in members),
                       max(b.x1 for b in members), max(b.y1 for b in members),
                       best.label, best.conf, None))
    out.sort(key=lambda b: (b.y0, b.x0))
    return out


def _covered(b: Box, others: list[Box]) -> float:
    """Share of *b*'s area under the union of *others*."""
    if b.area == 0:
        return 1.0
    xs = sorted({b.x0, b.x1, *(min(max(o.x0, b.x0), b.x1) for o in others),
                 *(min(max(o.x1, b.x0), b.x1) for o in others)})
    covered = 0
    for xa, xb in zip(xs, xs[1:]):
        spans = sorted((max(o.y0, b.y0), min(o.y1, b.y1)) for o in others
                       if o.x0 <= xa and o.x1 >= xb and min(o.y1, b.y1) > max(o.y0, b.y0))
        run_lo = run_hi = None
        for lo, hi in spans:
            if run_hi is None or lo > run_hi:
                if run_hi is not None:
                    covered += (xb - xa) * (run_hi - run_lo)
                run_lo, run_hi = lo, hi
            else:
                run_hi = max(run_hi, hi)
        if run_hi is not None:
            covered += (xb - xa) * (run_hi - run_lo)
    return covered / b.area


#: Labels the detector marks as discardable; tiles don't add them.
_NOISE = labels_with(NOISE)


def reconcile(full: list[Box], fine: list[Box], split: bool = False,
              page_w: int | None = None) -> list[Box]:
    """Combine the full-page boxes with the stitched tile boxes.

    The full page keeps every box (its spanning banners, multi-column heads and
    figures, and its low-confidence boxes for the layout processor's rescue).
    A tile box is added, tagged ``source="tile"``, where the full-page boxes
    the layout processor would read (see :func:`_survivors`) cover less than
    :data:`ADD_MAX_COVER` of it (this mirrors the layout processor's defaults,
    so with ``layout_processing=False`` a tile box can duplicate a
    low-confidence full-page box): a block the full pass missed or only saw at
    low confidence.  A low-confidence box that would only get in by rescue
    gives way to confident tile boxes covering :data:`REPLACE_MIN_COVER` of it.
    Tile boxes go in most confident first, each counting as cover for the
    rest, and tall slivers at the page edge (:func:`_sliver`) are skipped.

    With *split*, a coarse full-page text box is also replaced by the tile
    boxes inside it when there are at least two of them and together they
    cover most of it (the tiles separated blocks the full pass fused).
    """
    accepted = _survivors(full)
    out = list(full)
    if split:
        kept = []
        for f in out:
            kids = [t for t in fine if t.conf >= ACCEPT_CONF and t.label not in _NOISE
                    and _inter(t, f) >= 0.8 * t.area and t.area < 0.9 * f.area]
            if (f.conf >= ACCEPT_CONF and f.label in _SPLITTABLE and len(kids) >= 2
                    and _covered(f, kids) >= 0.85):
                for t in kids:
                    t.source = "tile"
                    kept.append(t)
            else:
                kept.append(f)
        # A tile box can sit inside two fused boxes' overlap; keep one copy.
        seen, out = set(), []
        for b in kept:
            if id(b) not in seen:
                seen.add(id(b))
                out.append(b)
        accepted = _survivors(out)
    have = {id(b) for b in out}
    # A low-confidence full-page box that only gets in by rescue gives way to
    # confident tile boxes that cover it (it often cuts a line in half at its
    # edge).  It stays in the list; the tile boxes over it stop its rescue.
    for f in [b for b in accepted if b.conf < ACCEPT_CONF]:
        kids = [t for t in fine if id(t) not in have and t.conf >= ACCEPT_CONF
                and _inter(t, f) >= 0.5 * t.area and not _sliver(t, page_w)
                and t.label not in _NOISE]
        if kids and _covered(f, kids) >= REPLACE_MIN_COVER:
            accepted.remove(f)
            for t in kids:
                t.source = "tile"
                out.append(t)
                accepted.append(t)
                have.add(id(t))
    # Most confident first, and each added box counts as cover for the rest, so
    # two labels on one block (text and abandon) don't both get in.
    for t in sorted(fine, key=lambda b: -b.conf):
        # Boxes the detector itself marks as discardable (abandon) were most
        # of what tiles added that read as junk.
        if id(t) in have or _sliver(t, page_w) or t.label in _NOISE:
            continue
        if _covered(t, accepted) < ADD_MAX_COVER:
            t.source = "tile"
            out.append(t)
            if t.conf >= ACCEPT_CONF:
                accepted.append(t)
    return out


def _sliver(b: Box, page_w: int | None) -> bool:
    """A tall strip a few letters wide at the left or right edge of the page:
    the cut-off edge of the facing page, which a tile sees at a scale the full
    page doesn't.  A narrow block elsewhere on the page is kept."""
    if page_w is None:
        return False
    w, h = b.x1 - b.x0, b.y1 - b.y0
    near_edge = b.x0 < 2 * SLIVER_FRAC * page_w or b.x1 > page_w * (1 - 2 * SLIVER_FRAC)
    return w < SLIVER_FRAC * page_w and h > 4 * w and near_edge


def _survivors(full: list[Box]) -> list[Box]:
    """The full-page boxes the layout processor would read.

    Its confidence filter, low-confidence rescue and dedup, run on the full
    page alone: a low-confidence box that nothing overlaps is rescued and read,
    so it counts as cover (adding tile boxes over it would block its rescue and
    lose the lines between them), while one overlapped by accepted boxes is
    dropped, so a tile box under it is still added.
    """
    from newspaper_ocr.layout_processor import LayoutProcessor

    lp = LayoutProcessor(confidence_thresh=ACCEPT_CONF)
    regions = [Region(bbox=BBox(b.x0, b.y0, b.x1, b.y1), image=None, label=b.label,
                      confidence=b.conf) for b in full]
    by_id = {id(r): b for r, b in zip(regions, full)}
    kept = lp._filter(regions)
    kept = lp._rescue_low_confidence(kept, regions)
    kept = lp._deduplicate(kept)
    return [by_id[id(r)] for r in kept]
