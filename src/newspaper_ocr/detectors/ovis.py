from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from PIL import Image

from newspaper_ocr import _ovis
from newspaper_ocr.detectors.base import Detector
from newspaper_ocr.models import BBox, PageLayout, Region


class OvisOcr3Detector(Detector):
    """OvisOCR3 page parsing: layout, reading order and text in one call.

    OvisOCR3's structured prompt returns a page's blocks in reading order, each
    with its text, so the layout is ``ordered`` and every text region arrives
    already read (``engine="ovis"``).  Pair it with
    :class:`~newspaper_ocr.recognizers.ovis.OvisOcr3Recognizer`, which keeps
    that text and reads only what comes without it: hole-fill boxes, pictures,
    and the pipeline's short-read re-reads::

        Pipeline(detector="ovis", recognizer="ovis")

    **Dense pages.**  The model sees at most 2880 x 2880 pixels and writes at
    most ``max_tokens`` of JSON.  A page whose single read runs to
    ``dense_tokens`` or more, or is cut off, is read again as vertical bands:
    enough bands that none needs downscaling, each cut in a column gutter
    (:func:`~newspaper_ocr._ovis.band_cuts`).  Each band is read with
    ``band_overlap`` of the page width beyond its cuts, and a block is kept by
    the band whose core holds the block's centre, which drops the slivers of
    neighbouring columns a band also sees.  Bands are read left to right.  A
    band that is itself cut off is split once more.  On NewsBench only the two
    ~10,000-word broadsheets trigger this; reading every page in bands costs
    accuracy on ordinary pages (stories spanning a cut).

    Labels are OvisOCR3 categories (``text``, ``paragraph_title``, ``image``,
    ``vision_footnote``, ...; see :mod:`newspaper_ocr.labels`).  Picture blocks
    get no text (``Pipeline(read_pictures=True)`` reads them).

    On NewsBench (19 pages) ``detector="ovis", recognizer="ovis"`` scores 0.988
    overall, level with DocLayout-YOLO + GLM-OCR (0.987).  A DocLayout hole-fill
    detector adds little: OvisOCR3 seldom skips whole blocks.

    Needs only an OpenAI-compatible OvisOCR3 server (``OVIS_SERVER_URL``); see
    :mod:`newspaper_ocr._ovis`.
    """

    #: Levels a still-cut-off band may be split further.
    MAX_SPLIT_DEPTH = 2

    def __init__(self, server_url: str | None = None, model: str = _ovis.DEFAULT_MODEL,
                 max_tokens: int = 32768, dense_tokens: int | None = 20000,
                 band_overlap: float = 0.04, timeout: float = 1800.0,
                 client: _ovis.OvisClient | None = None, **kwargs):
        # model_dir / skip_lines are passed by Pipeline for every detector.
        self.client = client or _ovis.OvisClient(server_url, model, timeout)
        self.model = getattr(self.client, "model", model)   # plain attribute: part of cache keys
        self.max_tokens = max_tokens
        self.dense_tokens = dense_tokens
        self.band_overlap = band_overlap
        #: Bands the most recent page was read in (1 = one call).
        self.last_bands = 1
        #: Whether some read of the most recent page stayed cut off after splitting.
        self.last_incomplete = False

    def detect(self, image: Image.Image) -> PageLayout:
        w, h = image.size
        regions, whole, dense = self._read(image, (0, 0, w, h))
        self.last_bands, self.last_incomplete = 1, False
        # dense is False when dense_tokens is None; a cut-off reply is always split.
        if dense or not whole:
            ov = round(self.band_overlap * w)
            cuts = _ovis.band_cuts(image, overlap=ov)
            if len(cuts) == 2 and not whole:      # small but cut off: split it anyway
                cuts = _ovis.band_cuts(image, k=2)
            if len(cuts) > 2:
                regions = self._bands(image, cuts, ov)
                self.last_bands = len(cuts) - 1
            elif not whole:
                self._mark_incomplete(regions)
        elif not whole:
            self._mark_incomplete(regions)
        return PageLayout(image=image, regions=regions, width=w, height=h,
                          lines_detected=False, ordered=True)

    def _mark_incomplete(self, regions: list[Region]) -> None:
        """A read stayed cut off: flag its last block (where the text stops)."""
        self.last_incomplete = True
        if regions:
            regions[-1].status = "chunked_partial"

    def _read(self, image: Image.Image, tile: tuple[int, int, int, int],
              core: tuple[int, int] | None = None) -> tuple[list[Region], bool, bool]:
        """Blocks of *tile* in page coordinates; whether the read was whole (not cut
        off); whether it was dense (``dense_tokens`` or more).  With *core*, keep
        only blocks centred in that x-range."""
        x0, y0, x1, y1 = tile
        crop = image if tile == (0, 0, *image.size) else image.crop(tile)
        reply = self.client.chat(crop, _ovis.STRUCTURED_PROMPT, self.max_tokens)
        blocks, whole = _ovis.parse_blocks(reply.text)
        regions = []
        for b in blocks:
            bx0, by0, bx1, by1 = _ovis.to_pixels(b["bbox"], x0, y0, x1 - x0, y1 - y0)
            if bx1 <= bx0 or by1 <= by0:
                continue
            if core is not None and not core[0] <= (bx0 + bx1) / 2 < core[1]:
                continue
            label = str(b.get("category") or "text")
            text = "" if label in _ovis.PICTURE_CATEGORIES else str(b.get("content") or "")
            regions.append(Region(bbox=BBox(bx0, by0, bx1, by1), image=image.crop((bx0, by0, bx1, by1)),
                                  label=label, text=text, confidence=1.0,
                                  engine="ovis" if text.strip() else ""))
        dense = self.dense_tokens is not None and reply.completion_tokens >= self.dense_tokens
        return regions, whole and not reply.truncated, dense

    def _bands(self, image: Image.Image, cuts: list[int], ov: int) -> list[Region]:
        w, h = image.size

        def band(c0: int, c1: int, depth: int = 0) -> list[tuple[int, int, list[Region]]]:
            """Pieces of the band [c0, c1), left to right: (core start, core end,
            every block the band read, slivers of neighbours included)."""
            tile = (max(0, c0 - ov), 0, min(w, c1 + ov), h)
            regions, whole, _ = self._read(image, tile)
            if whole:
                return [(c0, c1, regions)]
            if depth < self.MAX_SPLIT_DEPTH and c1 - c0 > w / 16:
                sub = _ovis.band_cuts(image.crop((c0, 0, c1, h)), k=2)
                mid = c0 + sub[1]
                return band(c0, mid, depth + 1) + band(mid, c1, depth + 1)
            self._mark_incomplete(regions)
            return [(c0, c1, regions)]

        with ThreadPoolExecutor(len(cuts) - 1) as pool:
            parts = list(pool.map(lambda j: band(cuts[j], cuts[j + 1]), range(len(cuts) - 1)))
        pieces = [p for part in parts for p in part]

        def reread(box: BBox) -> str | None:
            try:
                reply = self.client.chat(image.crop(box.to_tuple()), _ovis.PLAIN_OCR_PROMPT, 8192)
            except Exception:
                return None
            return None if reply.truncated or not reply.text.strip() else reply.text.strip()

        cut_off = self.last_incomplete           # a band read stayed cut off
        out = _settle_seams(image, pieces, ov, reread)
        self.last_incomplete = cut_off or any(r.status == "chunked_partial" for r in out)
        return out


def _settle_seams(image: Image.Image, pieces: list[tuple[int, int, list[Region]]],
                  ov: int, reread) -> list[Region]:
    """Decide what each band keeps, and read blocks at the cuts once, whole.

    Neighbouring bands both see the strip around their cut, so a block there is
    predicted by both: as two copies, as two halves of a wider block, or as
    halves of a table -- and telling those apart from the predictions is
    guesswork.  So it isn't attempted.  Predictions from neighbouring bands
    that both cross the cut (by half the overlap, or a quarter of their width)
    and cover the same stretch of the page -- most of the shorter
    one's height, and horizontally the strip both bands see (or 30% of a
    narrower block) -- form one group (groups chain across cuts), and each
    group is read again whole, from the
    crop of its combined box, with the plain-OCR prompt.  That read replaces
    the group.  If it fails, the group keeps its fullest read, flagged
    ``chunked_partial``.  Empty-text predictions take no part; pictures aren't
    grouped; a prediction lying wholly outside its band's core (a sliver of the
    neighbour's column) is dropped first.

    Every other prediction is kept by the band whose core holds its centre.  The
    result is in band order, a group at the place of its first member.
    """
    groupable = lambda r: r.label not in _ovis.PICTURE_CATEGORIES
    # Empty reads take no part; nor do predictions lying wholly outside their
    # band's core -- slivers of the neighbour's territory, which it sees whole.
    regions = [[r for r in rs if (not groupable(r) or (r.text or "").strip())
                and r.bbox.x1 > c0 and r.bbox.x0 < c1] for c0, c1, rs in pieces]
    parent: dict[int, int] = {}

    def find(i: int) -> int:
        while parent.setdefault(i, i) != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for k in range(1, len(pieces)):
        cut = pieces[k][0]
        for l in regions[k - 1]:
            # Only blocks that cross the cut: past it by half the overlap, or a
            # quarter of their width (a small block).  A column's box that just
            # bleeds into the gutter doesn't, and grouping it with the next
            # column's block would read two columns as one.
            if not groupable(l) or l.bbox.x1 - cut < min(ov / 2, 0.25 * l.bbox.width):
                continue
            for r in regions[k]:
                if not groupable(r) or cut - r.bbox.x0 < min(ov / 2, 0.25 * r.bbox.width):
                    continue
                ix = min(l.bbox.x1, r.bbox.x1) - max(l.bbox.x0, r.bbox.x0)
                iy = min(l.bbox.y1, r.bbox.y1) - max(l.bbox.y0, r.bbox.y0)
                # Same stretch of the page: most of the shorter one's height, and
                # across the strip both bands see (or most of a narrow block).
                if (iy >= 0.5 * min(l.bbox.height, r.bbox.height)
                        and ix >= min(ov, 0.3 * min(l.bbox.width, r.bbox.width)) and ix > 0):
                    parent[find(id(r))] = find(id(l))

    groups: dict[int, list[Region]] = {}
    for rs in regions:
        for r in rs:
            if id(r) in parent:
                groups.setdefault(find(id(r)), []).append(r)
    out: list[Region] = []
    done: set[int] = set()
    for (c0, c1, _), rs in zip(pieces, regions):
        for r in rs:
            if id(r) not in parent:
                if c0 <= (r.bbox.x0 + r.bbox.x1) / 2 < c1:
                    out.append(r)
                continue
            root = find(id(r))
            if root in done:
                continue
            done.add(root)
            members = groups[root]
            box = BBox(min(m.bbox.x0 for m in members), min(m.bbox.y0 for m in members),
                       max(m.bbox.x1 for m in members), max(m.bbox.y1 for m in members))
            text = reread(box)
            fullest = max(members, key=lambda m: len(m.text.split()))
            merged = Region(bbox=box, image=image.crop(box.to_tuple()), label=fullest.label,
                            text=text if text is not None else fullest.text, confidence=1.0,
                            engine="ovis")
            # A clean whole read clears everything; otherwise flag it.
            merged.status = "ok" if text is not None else "chunked_partial"
            out.append(merged)
    return out
