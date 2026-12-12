from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from PIL import Image

from newspaper_ocr import _ovis
from newspaper_ocr.detectors.base import Detector
from newspaper_ocr.labels import role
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
        pieces = _own(image, [p for part in parts for p in part], ov)

        def reread(box: BBox) -> str | None:
            try:
                reply = self.client.chat(image.crop(box.to_tuple()), _ovis.PLAIN_OCR_PROMPT, 8192)
            except Exception:
                return None
            return None if reply.truncated or not reply.text.strip() else reply.text.strip()

        cut_off = self.last_incomplete           # a band read stayed cut off
        out = _join_spanning(image, pieces, ov, reread)
        self.last_incomplete = cut_off or any(r.status == "chunked_partial" for r in out)
        return out


def _area(b: BBox) -> int:
    return max(0, b.width) * max(0, b.height)


def _own(image: Image.Image, pieces: list[tuple[int, int, list[Region]]],
         ov: int) -> list[tuple[int, int, list[Region]]]:
    """Decide which band keeps each block.

    Neighbouring bands both see the overlap around their cut, so a block there
    can be predicted twice, with slightly different boxes -- and the two
    centres can each fall in the *other* band's core.  Such pairs (heavy
    overlap near the cut) are settled first: the copy that doesn't run off its
    band's image wins, then the one centred in its own core, then the left one.
    Two reads of the same text (word containment of 80% or more) are one
    block: the fuller read is kept.  A pair that both run off their images,
    each reaching past the other by a quarter of their joint width, with
    different text, are halves of one wider block: both are kept, for
    :func:`_join_spanning` to merge.
    Every other block is kept by the band whose core holds its centre, which
    drops the slivers of neighbouring columns a band also sees.
    """
    w = image.size[0]
    tol = max(4, ov // 4)
    keep: set[int] = set()
    drop: set[int] = set()
    for (a0, a1, left), (b0, b1, right) in zip(pieces, pieces[1:]):
        cut = b0
        edge_l, edge_r = min(w, a1 + ov), max(0, b0 - ov)     # the two images' inner edges
        for l in left:
            if id(l) in drop or l.bbox.x1 < cut - ov:
                continue
            for r in right:
                if id(r) in drop or r.bbox.x0 > cut + ov:
                    continue
                ix = min(l.bbox.x1, r.bbox.x1) - max(l.bbox.x0, r.bbox.x0)
                iy = min(l.bbox.y1, r.bbox.y1) - max(l.bbox.y0, r.bbox.y0)
                if ix <= 0 or iy <= 0 or ix * iy < 0.6 * min(_area(l.bbox), _area(r.bbox)):
                    continue
                l_cut, r_cut = l.bbox.x1 >= edge_l - tol, r.bbox.x0 <= edge_r + tol
                union = max(l.bbox.x1, r.bbox.x1) - min(l.bbox.x0, r.bbox.x0)
                reach = 0.25 * union
                if (l_cut and r_cut and r.bbox.x0 - l.bbox.x0 > reach
                        and r.bbox.x1 - l.bbox.x1 > reach and not _same_text(l.text, r.text)):
                    # Both run off their images and each reaches well past the
                    # other (a quarter of their joint width), with different
                    # text: two halves of one wider block, not two reads of one
                    # block.  Keep both for _join_spanning to merge.
                    keep.update((id(l), id(r)))
                    continue
                if _same_text(l.text, r.text) and l.text.strip() and r.text.strip():
                    # Two reads of one block: keep the fuller read.
                    win = l if len(l.text.split()) >= len(r.text.split()) else r
                elif l_cut != r_cut:
                    win = r if l_cut else l
                else:
                    l_home = a0 <= (l.bbox.x0 + l.bbox.x1) / 2 < a1
                    r_home = b0 <= (r.bbox.x0 + r.bbox.x1) / 2 < b1
                    win = r if (r_home and not l_home) else l
                lose = r if win is l else l
                keep.add(id(win))
                drop.add(id(lose))
    out = []
    for c0, c1, regions in pieces:
        out.append((c0, c1, [r for r in regions if id(r) not in drop and
                             (id(r) in keep or c0 <= (r.bbox.x0 + r.bbox.x1) / 2 < c1)]))
    return out


def _same_text(a: str, b: str) -> bool:
    """Whether the shorter of two reads is (80%+ of its words) inside the longer."""
    key = lambda t: [w for w in ("".join(c for c in x.lower() if c.isalnum()) for x in t.split()) if w]
    wa, wb = key(a), key(b)
    if not wa or not wb:
        return False
    short, long_ = (wa, wb) if len(wa) <= len(wb) else (wb, wa)
    from collections import Counter
    inside = sum((Counter(short) & Counter(long_)).values())
    return inside >= 0.8 * len(short)


def _join_spanning(image: Image.Image, pieces: list[tuple[int, int, list[Region]]],
                   ov: int, reread=None) -> list[Region]:
    """Merge a block cut by a band edge that both bands read.

    A block wider than the overlap (a headline across columns) runs off the edge
    of the image each neighbouring band sees, so each band reads part of it, and
    both parts can be centred in their own band.  Two such parts -- the left one
    reaching its image's right edge, the right one its image's left edge, sharing
    most of their height -- become one block with the union box.  A short block
    (a headline: one line, a dozen words) gets the left text then the right
    minus the words both read; a longer one, whose lines interleave across the
    seam, is read again whole with *reread*; if that fails the join is kept,
    flagged ``chunked_partial``.  A
    column that merely ends at the gutter stops at the cut, short of the image
    edge, and is left alone.
    """
    w = image.size[0]
    tol = max(4, ov // 4)
    out: list[Region] = []
    prev: list[Region] = []
    own: dict[int, str] = {}              # merged block -> status of its parts' reads
    for i, (c0, c1, regions) in enumerate(pieces):
        if i == 0:
            out.extend(regions)
            prev = regions
            continue
        edge_l = min(w, c0 + ov)          # right edge of the image the left piece saw
        edge_r = max(0, c0 - ov)          # left edge of the image this piece saw
        this: list[Region] = []           # this piece's regions as they stand in `out`
        for r in regions:
            match = None
            if r.bbox.x0 <= edge_r + tol and r.label not in _ovis.PICTURE_CATEGORIES:
                for l in prev:
                    shared = min(l.bbox.y1, r.bbox.y1) - max(l.bbox.y0, r.bbox.y0)
                    if (l.bbox.x1 >= edge_l - tol and l.label not in _ovis.PICTURE_CATEGORIES
                            and role(l.label) == role(r.label)
                            and shared > 0.5 * min(l.bbox.height, r.bbox.height)):
                        match = l
                        break
            if match is None:
                out.append(r)
                this.append(r)
                continue
            b = BBox(min(match.bbox.x0, r.bbox.x0), min(match.bbox.y0, r.bbox.y0),
                     max(match.bbox.x1, r.bbox.x1), max(match.bbox.y1, r.bbox.y1))
            short = all("\n" not in t.strip() and len(t.split()) <= 12 for t in (match.text, r.text))
            text = None if short or reread is None else reread(b)
            match.bbox, match.image = b, image.crop(b.to_tuple())
            match.text = text if text is not None else _concat_overlap(match.text, r.text)
            # Status from the parts' own reads (a band cut off), not from seams.
            base = own.get(id(match), match.status)
            if r.status != "ok":
                base = r.status
            own[id(match)] = base
            if text is None and not short:
                # The whole-block re-read failed: the joined text has the left
                # lines then the right lines -- flag it for the recovery ladder.
                match.status = "chunked_partial"
            else:
                # Joined cleanly (or re-read whole, which covers any earlier
                # seam): back to what the parts' reads said.
                match.status = base
            # The merged block now reaches this piece's right edge too, so a block
            # spanning a third piece joins it, not the absorbed part.
            this.append(match)
        prev = this
    return out


def _concat_overlap(a: str, b: str) -> str:
    """*a* then *b*, minus the longest run of words ending *a* that starts *b*."""
    aw, bw = a.split(), b.split()
    key = lambda w: "".join(ch for ch in w.lower() if ch.isalnum())
    for n in range(min(len(aw), len(bw)), 0, -1):
        if [key(w) for w in aw[-n:]] == [key(w) for w in bw[:n]]:
            return " ".join(aw + bw[n:])
    if b.strip() and key(b) in key(a):
        return a
    return f"{a} {b}".strip()
