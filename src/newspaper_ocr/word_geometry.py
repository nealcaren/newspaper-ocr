"""Word positions for region-level reads, from a text detector's words.

Region-level recognizers (GLM-OCR, MinerU, other VLMs) return a region's text
but not where each word is printed.  ALTO, hOCR, searchable PDFs and hit
highlighting need a box per word.  This pass keeps the recognizer's text and
finds each word's box:

1. **docTR** detects every word on the page and reads it (``db_resnet50`` +
   ``crnn_vgg16_bn``, on overlapping 1024-px tiles; GPU when available).  Its
   reads are rough, but they say which box is which.
2. Per region, the detected words are grouped into printed lines.  A word of
   ours that reads the same as a detected word (3+ letters, in order) takes its
   box (``anchor``).  The words between two anchors are aligned to the detected
   words between them by width and by how much each read looks like the word
   (``gap``); a slip can't run past the next anchor.  Two or three words may
   share a detected box, and one word may take two (a word broken at a line
   end, kept as a hyphenated pair where the detector saw the hyphen or its
   reads of the two parts spell the word).  A gap word whose box is too short
   for it takes the unclaimed detected fragments beside it on its line.
3. Words left over go on their printed line, next to their placed neighbours
   (``interp``); in a region with no detected words, in rows (``block``).

On 21 DigitalNC pages (1855-1949) checked against the existing ABBYY ALTO, 99%
of the words both read the same land in ABBYY's box for them; about 98% of
words of six or more letters are on the right line.

:func:`census_repair` uses the same detected words as a census of the page's
text: a region the recognizer read short (two columns in one box) is split at
its gutters and re-read, and detected words outside every region (display type
in ads) are read as new regions.

Needs ``pip install "newspaper-ocr[words]"`` (python-doctr, wordfreq).
"""
from __future__ import annotations

import heapq
import math
import re
import statistics
from collections import defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
from PIL import Image

from newspaper_ocr.labels import PICTURE_LABELS
from newspaper_ocr.models import BBox, Line, PageLayout, Region, Word

import itertools

_census_ids = itertools.count()


def census_id() -> str:
    """A temporary id for a region the census adds (the pipeline renumbers ids after)."""
    return f"~census{next(_census_ids)}"


#: Word.confidence by placement source.
CONFIDENCE = {"anchor": 1.0, "gap": 0.8, "interp": 0.5, "block": 0.2}
#: Tile size and overlap for detection (docTR's detector works at 1024 px).
TILE, OVERLAP = 1024, 160

_norm = re.compile(r"[^a-z0-9]")


def norm(t: str) -> str:
    return _norm.sub("", t.lower())


@dataclass
class DetWord:
    """A word the detector found, in page pixels, with its rough read."""
    x0: float
    y0: float
    x1: float
    y1: float
    score: float
    text: str
    line: int = -1

    @property
    def box(self) -> list[float]:
        return [self.x0, self.y0, self.x1, self.y1]


# --- detection ----------------------------------------------------------------

class DoctrWords:
    """docTR word detection + reading over a page, on overlapping tiles.

    ``device`` is ``"auto"`` (CUDA when available), ``"cuda"`` or ``"cpu"``.
    ``det_arch`` and ``reco_arch`` are each a docTR architecture name (its
    pretrained weights), a local directory holding a model in docTR's Hub
    format (``config.json`` with ``arch``, ``task`` and, for recognition,
    ``vocab`` and ``input_shape``, beside ``pytorch_model.bin``), a Hugging Face
    repo in that format (``"hf:user/repo"``, optionally ``@revision``), or a
    docTR model object.  The model loads on first use.

    ``scope`` is ``"page"`` (overlapping tiles over the whole page) or
    ``"regions"`` (each layout region read on its own crop; see :meth:`__call__`).
    On the 38 E15 Chronicling America pages, region crops put 92.5% of held-out
    words in their true box against 89.6% for page tiles, at 4.6 against 4.1 s
    per page (L40S).

    ``det_params`` overrides the detector's post-processing (docTR's defaults
    when left out): ``bin_thresh`` (probability-map threshold), ``box_thresh``
    (a box's minimum mean score), ``unclip_ratio`` (DBNet's box expansion) and
    ``opening`` (the size of the square morphological opening applied to the
    binary map; 1 turns it off).  Small newsprint type can lose its thin
    shrunk core to docTR's 3x3 opening.

    For speed: ``batch_size`` (detection tiles per batch), ``reco_batch_size``
    (word crops per recognition batch) and ``amp`` (bf16 autocast for
    detection on CUDA).  After each call ``timings`` holds the seconds spent in
    detection (model and post-processing), in recognition and in total (model
    loading, on the first call, apart as ``load``), and within those
    ``det_prep``/``det_post`` (detection preprocessing and its CPU
    post-processing) and ``reco_prep``, plus the number of tiles and words.
    With ``scope="regions"`` the region crops are packed into shared tiles
    (``PACK_GUTTER`` px of white between them) instead of one tile each;
    ``pack=False`` turns that off; the pipeline logs it with the placement time at
    debug level.
    """

    DET_PARAMS = ("bin_thresh", "box_thresh", "unclip_ratio", "opening")
    #: Pixels of page around a region's crop with ``scope="regions"``.
    REGION_PAD = 6
    #: White pixels between region crops packed into one tile (``pack=True``).
    PACK_GUTTER = 24

    def __init__(self, device: str = "auto", det_arch="db_resnet50",
                 reco_arch="crnn_vgg16_bn", batch_size: int = 16, det_params: dict | None = None,
                 scope: str = "page", reco_batch_size: int = 512, amp: bool = False, pack: bool | None = None,
                 gpu_prep: bool | str = "auto", post_threads: int = 1, reco_amp: bool | str = "auto"):
        if scope not in ("page", "regions"):
            raise ValueError(f'scope must be "page" or "regions"; got {scope!r}')
        self.scope = scope
        if isinstance(reco_batch_size, bool) or not isinstance(reco_batch_size, int) or reco_batch_size < 1:
            raise ValueError(f"reco_batch_size must be a positive int; got {reco_batch_size!r}")
        # packing is on by default for region crops: on E15 it left placement unchanged (anchors 66.5%,
        # hold-out 95.15% vs 95.12%) and cut an L40S page from 6.6 to 4.5 s (87 -> 18 tiles)
        self.reco_batch_size, self.amp = reco_batch_size, bool(amp)
        if isinstance(post_threads, bool) or not isinstance(post_threads, int) or post_threads < 1:
            raise ValueError(f"post_threads must be a positive int; got {post_threads!r}")
        if gpu_prep not in (False, True, "batched", "auto"):
            raise ValueError(f'gpu_prep must be False, True, "batched" or "auto"; got {gpu_prep!r}')
        if reco_amp not in (False, True, "auto"):
            raise ValueError(f'reco_amp must be False, True or "auto"; got {reco_amp!r}')
        self.gpu_prep, self.post_threads, self.reco_amp = gpu_prep, post_threads, reco_amp
        self.pack = (scope == "regions") if pack is None else bool(pack)
        import threading
        self._tl = threading.local()                         # timings, per thread: pages can run in parallel
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError(f"batch_size must be a positive int; got {batch_size!r}")
        self.device, self.det_arch, self.reco_arch = device, det_arch, reco_arch
        self.batch_size = batch_size
        self.det_params = dict(det_params or {})
        bad = set(self.det_params) - set(self.DET_PARAMS)
        if bad:
            raise ValueError(f"unknown det_params {sorted(bad)}; expected some of {list(self.DET_PARAMS)}")
        for k, v in self.det_params.items():
            if k == "opening":
                ok = isinstance(v, int) and not isinstance(v, bool) and v >= 1
            else:
                ok = (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                      and (0 <= v <= 1 if k.endswith("thresh") else v > 0))
            if not ok:
                raise ValueError(f"det_params {k}={v!r}: opening is an int >= 1, the thresholds are in [0, 1] "
                                 "and unclip_ratio is > 0")
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                import torch
                from doctr.models import ocr_predictor
            except ImportError as e:  # pragma: no cover - depends on the extra
                raise ImportError('word geometry needs docTR: pip install "newspaper-ocr[words]"') from e
            if has_wordfreq():                # its first lookup loads the word lists (1.5 s on a cluster's
                _zipf("the")                  # file system): here with the models, not in a page's placement
            det_model = load_doctr_model(self.det_arch, "detection")
            import copy
            if not isinstance(self.det_arch, (str, Path)) and (self.det_params or self.post_threads > 1 or
                                                               isinstance(getattr(det_model, "postprocessor", None), _Proxy)):
                det_model = copy.copy(det_model)                # a model passed in is left as it was,
                pp0 = getattr(det_model, "postprocessor", None)   # its post-processor included (docTR sets it up)
                while isinstance(pp0, _Proxy):
                    pp0 = pp0._inner
                if pp0 is not None:
                    det_model.postprocessor = copy.copy(pp0)
            # "auto": on CUDA, word crops resized together on the GPU and recognition in bf16; on E15 that
            # left placement as it was (anchors 66.5%, hold-out 95.11% vs 95.15%) and cut an L40S page from
            # 3.2 to 2.0 s.  On the CPU, docTR's own preprocessing and fp32.
            cuda = self.device == "cuda" or (self.device == "auto" and torch.cuda.is_available())
            gpu_prep = ("batched" if cuda else False) if self.gpu_prep == "auto" else self.gpu_prep
            reco_amp = cuda if self.reco_amp == "auto" else self.reco_amp
            reco_model = load_doctr_model(self.reco_arch, "recognition")
            if reco_amp and not isinstance(self.reco_arch, (str, Path)):
                reco_model = copy.copy(reco_model)
            model = ocr_predictor(det_model,
                                  reco_model, pretrained=True,
                                  assume_straight_pages=True, det_bs=self.batch_size, reco_bs=self.reco_batch_size)
            det = model.det_predictor.model
            while isinstance(det.postprocessor, _Proxy):      # a model object another DoctrWords wrapped before
                det.postprocessor = det.postprocessor._inner
            pp = det.postprocessor
            if self.det_params:                               # a copy: the model's own post-processor is left alone
                import copy
                pp = det.postprocessor = copy.copy(pp)
            for k, v in self.det_params.items():
                if k == "opening":
                    pp._opening_kernel = np.ones((v, v), dtype=np.uint8)
                elif not hasattr(pp, k):
                    raise ValueError(f"the {type(pp).__name__} post-processor has no {k}")
                else:
                    setattr(pp, k, float(v))
            if cuda:
                model = model.cuda()
            if gpu_prep:                                      # tiles and word crops prepared on the model's device
                device = torch.device("cuda" if cuda else "cpu")
                _prep_on_device(model.det_predictor.pre_processor, device, "detection")
                _prep_on_device(model.reco_predictor.pre_processor, device, "recognition",
                                exact=gpu_prep != "batched")
            if self.post_threads > 1 and getattr(det, "postprocessor", None) is not None:
                det.postprocessor = _ThreadedPost(det.postprocessor, self.post_threads)
            reco = getattr(model.reco_predictor, "model", None)
            if reco_amp and getattr(reco, "postprocessor", None) is not None:
                reco.postprocessor = _FloatLogits(reco.postprocessor)   # docTR decodes logits with numpy: no bf16
            # time detection and recognition separately; bf16 autocast for detection with amp, for recognition
            # with reco_amp
            self._timed(model.det_predictor, "detection", amp=self.amp and cuda, cuda=cuda)
            self._timed(model.reco_predictor, "recognition", amp=reco_amp and cuda, cuda=cuda)
            # inside those: preprocessing (resize, normalise, batch) and detection post-processing (on the CPU)
            for pred, name in ((model.det_predictor, "det_prep"), (model.reco_predictor, "reco_prep")):
                if getattr(pred, "pre_processor", None) is not None:
                    _time_calls(pred.pre_processor, self, name)    # docTR's PreProcessor overrides __call__
            # post-processing, only on a detector this instance built (a model object passed in is left alone:
            # it may be shared, and it is pickled with det_arch)
            if isinstance(self.det_arch, (str, Path)) and getattr(det, "postprocessor", None) is not None:
                det.postprocessor = _TimedCall(det.postprocessor, self, "det_post")
            self._model = model
        return self._model

    @property
    def timings(self) -> dict:
        """Seconds and counts for this thread's last call (see the class docstring)."""
        if not hasattr(self._tl, "t"):
            self._tl.t = {}
        return self._tl.t

    def __getstate__(self):
        state = dict(self.__dict__, _model=None)             # the model reloads on first use
        state.pop("_tl", None)
        return state

    def __setstate__(self, state):
        import threading
        # options added since an instance may have been pickled
        self.__dict__.update(dict(scope="page", det_params={}, reco_batch_size=512, amp=False, pack=False,
                                  gpu_prep=False, post_threads=1, reco_amp=False), **state)
        self._tl = threading.local()

    def _timed(self, predictor, name: str, amp: bool, cuda: bool):
        """Wrap *predictor*'s forward to add its seconds to ``timings[name]`` (and run it under bf16 autocast)."""
        import time
        import torch
        fwd = predictor.forward

        def forward(*args, **kwargs):
            if cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                out = fwd(*args, **kwargs)
            if cuda:
                torch.cuda.synchronize()
            t = self.timings
            t[name] = t.get(name, 0.0) + time.perf_counter() - t0
            return out

        predictor.forward = forward

    def __call__(self, image: Image.Image, regions=None, outside: bool = False) -> list[DetWord]:
        import time
        loaded = self._model is not None
        t0 = time.perf_counter()
        self._load()
        self._tl.t = {} if loaded else {"load": time.perf_counter() - t0}
        t0 = time.perf_counter()
        words = self._call(image, regions, outside)
        self._tl.t.update(total=time.perf_counter() - t0, words=len(words))
        return words

    def _call(self, image, regions, outside):
        """Detected words on *image*, in its pixels.

        With ``scope="regions"`` and *regions* (boxes ``(x0, y0, x1, y1)``), each
        region is cropped (with ``REGION_PAD`` px around it, tiled inside it when
        it is large) and only the words centred in it are kept: no tile seam
        cuts a word in a column, and the detector doesn't see the neighbouring
        columns.  *outside* adds the page-tile words centred outside every region
        (what the text census looks for).  Otherwise the page is read in tiles.
        """
        model = self._load()
        arr = np.asarray(image.convert("RGB"))
        H, W = arr.shape[:2]
        if self.scope == "page" or regions is None:
            return dedup(self._detect(model, arr, [(0, 0, W, H)])[0])
        P = self.REGION_PAD
        rects = [(max(0, int(x0) - P), max(0, int(y0) - P), min(W, int(math.ceil(x1)) + P),
                  min(H, int(math.ceil(y1)) + P)) for x0, y0, x1, y1 in regions]
        detect = self._detect_packed if self.pack else self._detect
        found, where = detect(model, arr, rects, min_side=4)      # a crop of any size is padded to TILE
        words = dedup([w for w, k in zip(found, where) if _centred_in(w, regions[k])])
        if outside:
            # page-tile words outside every region, unless they repeat a region's own word (one cut at its edge)
            page, _ = self._detect(model, arr, [(0, 0, W, H)])
            words += [w for w in dedup(page) if not any(_centred_in(w, rb) for rb in regions)
                      and not any(_overlap(w, r) > 0.6 * min(_area(w), _area(r)) for r in words)]
        return words

    def _pieces(self, rects, min_side):
        """Each rectangle cut into TILE-px pieces (OVERLAP apart): (rect index, x0, y0, x1, y1)."""
        step = TILE - OVERLAP
        for k, (x0, y0, x1, y1) in enumerate(rects):
            for y in range(y0, max(y0 + 1, y1 - OVERLAP), step):
                for x in range(x0, max(x0 + 1, x1 - OVERLAP), step):
                    px1, py1 = min(x + TILE, x1), min(y + TILE, y1)
                    if px1 - x >= min_side and py1 - y >= min_side:
                        yield k, x, y, px1, py1

    def _detect(self, model, arr, rects, min_side: int = 32):
        """Words in the rectangles *rects* of *arr*, each read in TILE-px tiles (OVERLAP apart, padded white,
        made a batch at a time), and the index of the rectangle each came from."""

        def tiles():
            for k, x, y, x1, y1 in self._pieces(rects, min_side):
                pad = np.full((TILE, TILE, 3), 255, np.uint8)
                pad[:y1 - y, :x1 - x] = arr[y:y1, x:x1]
                yield pad, [(k, x, y, x1, y1, 0, 0)], False

        return self._run(model, tiles())

    def _detect_packed(self, model, arr, rects, min_side: int = 4):
        """As :meth:`_detect`, but the pieces of all rectangles are packed into shared tiles (shelves, tallest
        first, PACK_GUTTER px of white between them), so a page of small regions takes a few tiles, not one
        each.  A word is kept for the piece its centre falls in, clipped to it."""
        pieces = list(self._pieces(rects, min_side))
        G = self.PACK_GUTTER
        layouts, cur, cx, sy, sh = [], None, 0, 0, 0
        for i in sorted(range(len(pieces)), key=lambda i: -(pieces[i][4] - pieces[i][2])):
            _, x0, y0, x1, y1 = pieces[i]
            w, h = x1 - x0, y1 - y0
            if cur is not None and cx + w > TILE:             # next shelf
                sy, cx, sh = sy + sh + G, 0, 0
            if cur is None or sy + h > TILE:                  # next tile
                cur, cx, sy, sh = [], 0, 0, 0
                layouts.append(cur)
            cur.append((*pieces[i], cx, sy))
            cx, sh = cx + w + G, max(sh, h)

        def tiles():
            for lay in layouts:
                pad = np.full((TILE, TILE, 3), 255, np.uint8)
                for k, x0, y0, x1, y1, tx, ty in lay:
                    pad[ty:ty + y1 - y0, tx:tx + x1 - x0] = arr[y0:y1, x0:x1]
                yield pad, lay, True

        return self._run(model, tiles())

    def _run(self, model, tiles):
        """Run *tiles* ((TILE x TILE image, placed pieces, packed?)) through *model* a batch at a time.  A piece is
        (rect index, x0, y0, x1, y1 on the page, tx, ty in the tile); a word goes to the piece its centre is in
        (clipped to it) and is moved to page pixels."""
        words, where = [], []

        def run(batch):
            doc = model([t for t, _, _ in batch])
            for (_, lay, packed), page in zip(batch, doc.pages):
                for blk in page.blocks:
                    for ln in blk.lines:
                        for w in ln.words:
                            (a, b), (c, d) = w.geometry
                            # plain floats: placement is pure Python, and numpy scalars (or a tensor's) are slower
                            bx0, by0, bx1, by1 = (float(v) * TILE for v in (a, b, c, d))
                            if not packed:                    # a tile of one piece: as the page tiles always were
                                k, x0, y0, x1, y1, tx, ty = lay[0]
                            else:
                                cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
                                hit = [p for p in lay if p[5] <= cx < p[5] + p[3] - p[1] and p[6] <= cy < p[6] + p[4] - p[2]]
                                if not hit:
                                    continue                  # in a gutter
                                k, x0, y0, x1, y1, tx, ty = hit[0]
                                pw, ph = x1 - x0, y1 - y0
                                bx0, bx1 = max(bx0, tx), min(bx1, tx + pw)
                                by0, by1 = max(by0, ty), min(by1, ty + ph)
                            words.append(DetWord(x0 - tx + bx0, y0 - ty + by0, x0 - tx + bx1, y0 - ty + by1,
                                                 float(w.confidence), w.value))
                            where.append(k)

        batch, bs = [], self.batch_size                # once: another thread may change it meanwhile
        for item in tiles:
            self.timings["tiles"] = self.timings.get("tiles", 0) + 1
            batch.append(item)
            if len(batch) >= bs:
                run(batch)
                batch = []
        if batch:
            run(batch)
        return words, where


def _time_calls(obj, owner, name: str):
    """Make *obj* (an nn.Module made for this predictor, e.g. docTR's PreProcessor, which overrides __call__)
    add the seconds of its calls to *owner*.timings[name], by giving it a timing subclass of its own class."""
    import time
    base = type(obj)

    class Timed(base):
        def __call__(self, *args, **kwargs):
            t0 = time.perf_counter()
            out = base.__call__(self, *args, **kwargs)
            t = owner.timings
            t[name] = t.get(name, 0.0) + time.perf_counter() - t0
            return out

    Timed.__name__ = Timed.__qualname__ = base.__name__
    try:
        obj.__class__ = Timed
    except TypeError:                                         # not a class that allows it: left untimed
        pass


class _Proxy:
    """A wrapper around a docTR post-processor: calls go through ``__call__``; every other attribute (and
    pickling or copying) is the wrapped object's."""

    def __init__(self, inner, **extra):
        object.__setattr__(self, "_inner", inner)
        for k, v in extra.items():
            object.__setattr__(self, k, v)

    def __call__(self, *args, **kwargs):
        return self._inner(*args, **kwargs)

    def __getattr__(self, k):
        if k.startswith("__") or k in ("_inner", "_owner", "_name", "_pool"):
            raise AttributeError(k)                            # half-built (copy, unpickle): no recursion
        return getattr(self._inner, k)

    def __setattr__(self, k, v):
        setattr(self._inner, k, v)

    def __reduce__(self):
        return (_unwrapped, (self._inner,))                  # pickled or copied as the post-processor itself


class _ThreadedPost(_Proxy):
    """Detection post-processing (contours and box scores, on the CPU; OpenCV releases the GIL) of a batch's
    probability maps, one tile per thread.  The boxes are exactly the unthreaded ones."""

    def __init__(self, inner, threads):
        from concurrent.futures import ThreadPoolExecutor
        super().__init__(inner, _pool=ThreadPoolExecutor(max_workers=threads))

    def __call__(self, proba_map):
        if len(proba_map) < 2:
            return self._inner(proba_map)
        return list(self._pool.map(lambda i: self._inner(proba_map[i:i + 1])[0], range(len(proba_map))))


class _FloatLogits(_Proxy):
    """Recognition post-processing on float32 logits (bf16 under autocast; docTR decodes them with numpy)."""

    def __call__(self, logits, *args, **kwargs):
        return self._inner(logits.float(), *args, **kwargs)


def _prep_on_device(pre, device, kind: str, exact: bool = True):
    """Give docTR's PreProcessor *pre* a subclass of its class that prepares inputs on *device* (see
    :func:`_detection_batches` and :func:`_recognition_batches`); anything else goes the usual way."""
    base = type(pre)
    prep = _detection_batches if kind == "detection" else (
        lambda p, x, d: _recognition_batches(p, x, d, exact=exact))

    class OnDevice(base):
        def __call__(self, x, *args, **kwargs):
            if (isinstance(x, (list, tuple)) and x and not args and not kwargs
                    and all(isinstance(a, np.ndarray) and a.ndim == 3 and a.dtype == np.uint8 for a in x)):
                out = prep(self, x, device)
                if out is not None:
                    return out
            return base.__call__(self, x, *args, **kwargs)

    OnDevice.__name__ = OnDevice.__qualname__ = base.__name__
    pre.__class__ = OnDevice


def _normalise(pre, t):
    import torch
    m = torch.as_tensor(pre.normalize.mean, dtype=t.dtype, device=t.device).view(1, -1, 1, 1)
    s = torch.as_tensor(pre.normalize.std, dtype=t.dtype, device=t.device).view(1, -1, 1, 1)
    return (t - m) / s


def _detection_batches(pre, tiles, device):
    """Tiles already at the model's size (DoctrWords pads them to TILE): moved as uint8, then /255 and
    normalised on the device, batched as docTR batches them.  None (the usual path) for any other size."""
    import torch
    if getattr(pre.resize, "return_padding_mask", False) or any(t.shape[:2] != tuple(pre.resize.size) for t in tiles):
        return None
    x = torch.from_numpy(np.stack(tiles)).to(device).permute(0, 3, 1, 2).float().div(255)
    return list(_normalise(pre, x).split(pre.batch_size))


def _recognition_batches(pre, crops, device, exact: bool = True):
    """Word crops resized as docTR's recognition preprocessing does (aspect ratio kept, fitted into the
    model's H x W, zero padding right and bottom), on *device*: the crops of a batch go up as one padded
    tensor.  *exact*: each is resized as docTR resizes it (bilinear, antialiased, rounded to uint8 levels),
    one small resize per crop; otherwise all are resampled at once with roi_align (bilinear, averaging over
    each output pixel's footprint when shrinking), faster but not numerically docTR's (about 1% of reads
    differ, both ways)."""
    import torch
    from torchvision.ops import roi_align
    if getattr(pre.resize, "return_padding_mask", False) or getattr(pre.resize, "symmetric_pad", False) \
            or not getattr(pre.resize, "preserve_aspect_ratio", False):
        return None
    H, W = pre.resize.size
    out = []
    bs = pre.batch_size                                # once: another thread may change it meanwhile
    for k in range(0, len(crops), bs):
        chunk = crops[k:k + bs]
        hs = np.array([c.shape[0] for c in chunk])
        ws = np.array([c.shape[1] for c in chunk])
        if (hs < 1).any() or (ws < 1).any():
            return None
        buf = np.zeros((len(chunk), hs.max() + 1, ws.max() + 1, 3), np.uint8)
        for i, c in enumerate(chunk):
            h, w = c.shape[:2]
            buf[i, :h, :w] = c
            buf[i, h, :w] = c[-1]                             # the edge repeated, so sampling at it isn't darkened
            buf[i, :h + 1, w] = buf[i, :h + 1, w - 1]
        t = torch.from_numpy(buf).to(device).permute(0, 3, 1, 2).float()
        ratio, target = hs / ws, H / W
        th = np.where(ratio < target, np.maximum((W * ratio).astype(int), 1), H)
        tw = np.where(ratio > target, np.maximum((H / ratio).astype(int), 1), W)
        if exact:
            # docTR's own resize (bilinear, antialiased, rounded back to uint8) of each crop, on the device
            import torch.nn.functional as F
            r = torch.zeros((len(chunk), 3, H, W), device=device)
            for i in range(len(chunk)):
                c = t[i:i + 1, :, :hs[i], :ws[i]]
                if (th[i], tw[i]) != (hs[i], ws[i]):
                    c = F.interpolate(c, size=(int(th[i]), int(tw[i])), mode="bilinear", align_corners=False,
                                      antialias=True).round_().clamp_(0, 255)
                r[i, :, :th[i], :tw[i]] = c[0]
            out.append(_normalise(pre, r.div(255)))
            continue
        # the box on the crop whose H x W sampling grid puts the crop's th x tw in the top-left corner
        n = len(chunk)
        rois = torch.tensor(np.stack([np.arange(n), np.zeros(n), np.zeros(n), ws * W / tw, hs * H / th], 1),
                            dtype=torch.float32, device=device)
        r = roi_align(t, rois, (H, W), spatial_scale=1.0, sampling_ratio=-1, aligned=True)
        keep = ((torch.arange(H, device=device).view(1, H, 1) < torch.as_tensor(th, device=device).view(-1, 1, 1))
                & (torch.arange(W, device=device).view(1, 1, W) < torch.as_tensor(tw, device=device).view(-1, 1, 1)))
        out.append(_normalise(pre, (r * keep.unsqueeze(1)).div(255)))
    return out


class _TimedCall(_Proxy):
    """A post-processor whose calls add their seconds to its owner's ``timings[name]``."""

    def __init__(self, inner, owner, name):
        super().__init__(inner, _owner=owner, _name=name)

    def __call__(self, *args, **kwargs):
        import time
        t0 = time.perf_counter()
        out = self._inner(*args, **kwargs)
        t = self._owner.timings
        t[self._name] = t.get(self._name, 0.0) + time.perf_counter() - t0
        return out



def _unwrapped(inner):
    return inner


def _area(w: DetWord) -> float:
    return max(0.0, w.x1 - w.x0) * max(0.0, w.y1 - w.y0)


def _overlap(a: DetWord, b: DetWord) -> float:
    return max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0)) * max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0))


def _centred_in(w: DetWord, rb, tol: float = 3) -> bool:
    """*w*'s centre is in the box *rb* (with region_words' tolerance)."""
    return rb[0] - tol <= (w.x0 + w.x1) / 2 <= rb[2] + tol and rb[1] - tol <= (w.y0 + w.y1) / 2 <= rb[3] + tol


def load_doctr_model(spec, task: str):
    """A docTR model for *task* (``"detection"`` or ``"recognition"``) from *spec*
    (see :class:`DoctrWords`).  An architecture name or a model object is
    returned as is, for ``ocr_predictor`` to build or use; ``"hf:user/repo"``
    (optionally ``@revision``) is downloaded from Hugging Face; anything else is
    a local directory, which must exist."""
    if not isinstance(spec, (str, Path)):
        return spec
    if isinstance(spec, str) and spec.startswith("hf:"):
        repo, at, rev = spec[3:].partition("@")
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or (at and not rev):
            raise ValueError(f"a Hugging Face docTR model is hf:user/repo or hf:user/repo@revision; got {spec}")
        from huggingface_hub import snapshot_download
        path = Path(snapshot_download(repo, revision=rev or None,
                                      allow_patterns=["config.json", "pytorch_model.bin"]))
    elif isinstance(spec, str) and not re.search(r"[/\\:~.]", spec) and not (Path(spec) / "config.json").is_file():
        return spec                                           # an architecture name
    else:
        path = Path(spec).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"no docTR model at {spec} (a Hugging Face repo is hf:user/repo)")
    if not (path / "config.json").is_file() or not (path / "pytorch_model.bin").is_file():
        raise ValueError(f"a docTR model is a directory with config.json and pytorch_model.bin; got {spec}")
    import json
    cfg = json.loads((path / "config.json").read_text())
    if cfg.get("task") != task:
        raise ValueError(f"{spec} is a docTR {cfg.get('task')} model, not {task}")
    from doctr import models
    arch = cfg["arch"]
    if task == "detection":
        model = models.detection.__dict__[arch](pretrained=False, pretrained_backbone=False)
    else:
        # the decoding length of the attention recognizers (CRNN and VIPTR have none)
        extra = {"max_length": cfg["max_length"]} if "max_length" in cfg and arch.startswith(
            ("parseq", "vitstr", "master", "sar")) else {}
        model = models.recognition.__dict__[arch](pretrained=False, pretrained_backbone=False,
                                                  input_shape=cfg["input_shape"], vocab=cfg["vocab"], **extra)
    model.cfg = {**model.cfg, **{k: v for k, v in cfg.items() if k not in ("arch", "task")}}
    model.from_pretrained(str(path / "pytorch_model.bin"))  # strict: weights of another shape raise
    if task == "detection" and arch.startswith("fast"):
        from doctr.models.detection.fast import reparameterize
        model = reparameterize(model)                         # fuse the training branches, as docTR's zoo does
    return model


def dedup(words: list[DetWord], share: float = 0.6) -> list[DetWord]:
    """Drop a box that overlaps a larger kept box by more than *share* of its area
    (the same word found in two overlapping tiles)."""
    words = sorted(words, key=lambda b: -(b.x1 - b.x0) * (b.y1 - b.y0))
    kept, grid, G = [], defaultdict(list), 64
    for b in words:
        cells = [(gx, gy) for gx in range(int(b.x0) // G, int(b.x1) // G + 1)
                 for gy in range(int(b.y0) // G, int(b.y1) // G + 1)]
        area = max(1.0, (b.x1 - b.x0) * (b.y1 - b.y0))
        if any(max(0, min(b.x1, c.x1) - max(b.x0, c.x0)) * max(0, min(b.y1, c.y1) - max(b.y0, c.y0)) > share * area
               for cell in cells for c in grid[cell]):
            continue
        kept.append(b)
        for cell in cells:
            grid[cell].append(b)
    return kept


def lines_of(words: list[DetWord]) -> list[list[DetWord]]:
    """Group detected words into printed lines (vertical overlap with the line's
    running centre), top to bottom, each left to right."""
    lines = []
    for b in sorted(words, key=lambda b: (b.y0 + b.y1) / 2):
        cy, h = (b.y0 + b.y1) / 2, b.y1 - b.y0
        for ln in lines:
            if abs(cy - ln["cy"]) < 0.5 * max(h, ln["h"]):
                ln["b"].append(b)
                n = len(ln["b"])
                ln["cy"] += (cy - ln["cy"]) / n
                ln["h"] += (h - ln["h"]) / n
                break
        else:
            lines.append({"cy": cy, "h": h, "b": [b]})
    lines.sort(key=lambda ln: ln["cy"])
    return [sorted(ln["b"], key=lambda b: b.x0) for ln in lines]


# --- placement ----------------------------------------------------------------

def _unlike(a: str, b: str) -> float:
    if not a or not b:
        return 0.5
    if a == b:
        return 0.0
    return 1.0 - SequenceMatcher(None, a, b, autojunk=False).ratio()


def _unlike_floor(a: str, b: str) -> float:
    """The least :func:`_unlike` can be: difflib's ratio is ``2 * matches / (len(a) + len(b))`` and matches
    are at most the shorter length (its ``real_quick_ratio``), computed the same way so the bound holds in
    floating point too."""
    if not a or not b:
        return 0.5
    return 1.0 - 2.0 * min(len(a), len(b)) / (len(a) + len(b))


def align(tokens: list[str], seq: list[DetWord], second: dict | None = None,
          owner: dict | None = None) -> dict[int, list[float]]:
    """Align *tokens* to detected words *seq* (reading order) by dynamic programming.

    Moves: one word to one box; 2-3 words to one box (the detector didn't split
    them; the box is divided by length); one word to two boxes (split, or broken
    across a line end, which is cheap); a box with no word (a speck); a word with
    no box.  The cost of a pairing is how far the box's width is from the word's
    length at this region's width per character, plus how unlike the box's read
    is.  Returns {token index: box}; *second* gets {token index: index of the
    second box} for words split over two, and *owner* {token index: [indices in
    *seq* of the boxes it took]} (a box shared by 2-3 words is in each one's list).
    """
    n, m = len(tokens), len(seq)
    if not n or not m:
        return {}
    L = [max(1, len(t)) for t in tokens]
    Wd = [b.x1 - b.x0 for b in seq]
    cw = sum(Wd) / max(1, sum(L) + 0.5 * n)
    R = [norm(b.text) for b in seq]
    T = [norm(t) for t in tokens]
    size = lambda w, chars: abs(math.log(max(w, 1) / max(1.0, chars * cw)))
    INF = float("inf")
    D = np.full((n + 1, m + 1), INF)
    D[0, 0] = 0.0
    back = {}
    for i in range(n + 1):
        for j in range(m + 1):
            d = D[i, j]
            if d == INF:
                continue

            def go(ii, jj, c, op):
                if ii <= n and jj <= m and d + c < D[ii, jj]:
                    D[ii, jj] = d + c
                    back[ii, jj] = (i, j, op)

            def go_read(ii, jj, pre, a, b, post, op):
                # pre + 1.5 * unlike + post, but skip difflib when even the best it could
                # say can't beat the path already there (the floor never exceeds it, so
                # the result is exactly the same)
                if ii > n or jj > m:
                    return
                if D[ii, jj] < INF and d + (pre + 1.5 * _unlike_floor(a, b) + post) >= D[ii, jj]:
                    return
                go(ii, jj, pre + 1.5 * _unlike(a, b) + post, op)
            if i < n and j < m:
                go_read(i + 1, j + 1, 0.5 * size(Wd[j], L[i]), T[i], R[j], 0.0, 1)
            for k in (2, 3):
                if i + k <= n and j < m:
                    go_read(i + k, j + 1, 0.5 * size(Wd[j], sum(L[i:i + k]) + k - 1),
                            "".join(T[i:i + k]), R[j], 0.6 * (k - 1), k)
            if i < n and j + 1 < m:
                across = seq[j + 1].line != seq[j].line
                go_read(i + 1, j + 2, 0.5 * size(Wd[j] + Wd[j + 1], L[i]), T[i], R[j] + R[j + 1],
                        0.3 if across else 1.2, "split")
            if j < m:
                go(i, j + 1, 2.5, "skip_box")
            if i < n:
                go(i + 1, j, 3.0, "skip_word")
    out, i, j = {}, n, m
    while (i, j) != (0, 0):
        pi, pj, op = back[i, j]
        b = seq[pj] if pj < m else None
        if op == 1:
            out[pi] = b.box
            if owner is not None:
                owner[pi] = [pj]
        elif op in (2, 3):
            tot = sum(L[pi:pi + op]) + op - 1
            x = b.x0
            for q in range(op):
                w = (b.x1 - b.x0) * L[pi + q] / tot
                out[pi + q] = [x, b.y0, x + w, b.y1]
                if owner is not None:
                    owner[pi + q] = [pj]
                x += w + (b.x1 - b.x0) / tot
        elif op == "split":
            out[pi] = b.box
            if second is not None:
                second[pi] = pj + 1
            if owner is not None:
                owner[pi] = [pj, pj + 1]
        i, j = pi, pj
    return out


#: Words a line-end join never produces as its second half ("state- and county-wide").
_NOT_A_SECOND_HALF = frozenset({"and", "or", "nor", "to", "the", "a", "an", "of", "in", "on", "for", "by",
                                "with", "at", "as", "but", "from"})


def _zipf(w: str) -> float:
    """wordfreq's Zipf frequency.  Word geometry's dictionary checks need wordfreq;
    without it this raises rather than quietly skipping them."""
    try:
        from wordfreq import zipf_frequency
    except ImportError as e:
        raise ImportError('word geometry needs wordfreq: pip install "newspaper-ocr[words]"') from e
    return zipf_frequency(w, "en")


def has_wordfreq() -> bool:
    try:
        import wordfreq  # noqa: F401
    except ImportError:
        return False
    return True


def is_split(a: str, b: str) -> bool:
    """``'suc' 'cessful'`` -> True: joined, a common word, and one half clearly
    rarer than the whole (``'is' 'offered'`` -> False).  False without wordfreq."""
    a, b = re.sub(r"[^A-Za-z]", "", a).lower(), re.sub(r"[^A-Za-z]", "", b).lower()
    if not (a and b):
        return False
    whole = _zipf(a + b)
    return whole >= 3.0 and min(_zipf(a), _zipf(b)) <= whole - 1.0


def real_words(text: str) -> bool:
    """3+ tokens, at least half of them dictionary words (needs wordfreq; True without it)."""
    toks = [t for t in (re.sub(r"[^A-Za-z]", "", t).lower() for t in text.split()) if t]
    if len(toks) < 3:
        return False
    return sum(_zipf(t) >= 2.5 for t in toks) >= 0.5 * len(toks)


def place_region(tokens: list[str], seq: list[DetWord], rbox, cw: float) -> list[dict]:
    """Where each of *tokens* (one region's words, in reading order) is printed.

    *seq* is the detected words in the region in reading order, with ``line`` set
    (see :func:`lines_of`).  Returns per token ``{box, line, src, part2, read}``;
    ``part2`` is ``(box, line)`` for a word that took two boxes, ``read`` the
    detector's read of its (first) box; ``det`` lists the indices in *seq* of the
    detected boxes it took.
    """
    a = [norm(t) for t in tokens]
    d = [norm(b.text) for b in seq]
    anchors = [(blk.a + k, blk.b + k) for blk in SequenceMatcher(None, a, d, autojunk=False).get_matching_blocks()
               for k in range(blk.size) if len(a[blk.a + k]) >= 3]
    P: list[dict | None] = [None] * len(tokens)
    for ti, bi in anchors:
        P[ti] = dict(box=seq[bi].box, line=seq[bi].line, src="anchor", part2=None, read=seq[bi].text, read2="",
                     det=[bi])
    edges = [(-1, -1)] + anchors + [(len(tokens), len(seq))]
    for (t0, b0), (t1, b1) in zip(edges, edges[1:]):
        if t1 - t0 <= 1:
            continue
        sub, sec, own = seq[b0 + 1:b1], {}, {}
        for k, box in align(tokens[t0 + 1:t1], sub, second=sec, owner=own).items():
            took = sub[own[k][0]] if own.get(k) else None
            line = took.line if took else min(sub, key=lambda b: abs((b.y0 + b.y1) / 2 - (box[1] + box[3]) / 2)).line
            p2 = (sub[sec[k]].box, sub[sec[k]].line) if k in sec else None
            P[t0 + 1 + k] = dict(box=list(box), line=line, src="gap", part2=p2, read=took.text if took else "",
                                 read2=sub[sec[k]].text if k in sec else "",
                                 det=[b0 + 1 + j for j in own.get(k, [])])
    # A word that took two boxes: one word on one line (both boxes), or a hyphenated pair where the word has
    # 4+ letters and the detector saw the hyphen, or its reads of the two parts spell the word ('cer' 'tain':
    # the detector often misses a line-end hyphen) and the text doesn't put a line break next to this word
    # ('Caro-' 'lina': region_words joins those two tokens instead, so neither is split on its own).
    for k, (t, p) in enumerate(zip(tokens, P)):
        if p is not None and p["part2"]:
            b2, l2 = p["part2"]
            if l2 == p["line"]:
                b = p["box"]
                p["box"] = [min(b[0], b2[0]), min(b[1], b2[1]), max(b[2], b2[2]), max(b[3], b2[3])]
                p["part2"] = None
            elif len(re.sub(r"[^A-Za-z]", "", t)) < 4 or not (
                    p["read"].rstrip().endswith("-")
                    or (not t.endswith("-") and not _text_join_before(k, tokens, P)
                        and _spells(t, p["read"], p.get("read2", "")))):
                p["part2"] = None
                p["det"] = p["det"][:1]
    _place_leftovers(tokens, P, seq, rbox, cw)
    _absorb_fragments(tokens, P, seq, cw)
    return P


def _text_join_before(k: int, tokens: list[str], P: list) -> bool:
    """The text may join token *k* to the one before over a line end ('Caro-' 'lina'): that one ends in a
    letter and a hyphen and is placed on a detected box on another line."""
    if not k or not re.search(r"[A-Za-z]-$", tokens[k - 1]):
        return False
    q = P[k - 1]
    return q is not None and q["src"] in ("anchor", "gap") and q["line"] != P[k]["line"]


def _spells(t: str, r1: str, r2: str) -> bool:
    """The detector's reads of two parts, joined, are (nearly) the word, and clearly more so than either part
    alone: 'cer' + 'tain' for 'certain'; not 'ARCHITECTS,' + the next line's 'A', nor 'certa' + 'a'."""
    a, b, w = norm(r1), norm(r2), norm(t)
    if not (a and b and w):
        return False
    u = _unlike(w, a + b)
    return u <= 0.25 and u + 0.1 <= min(_unlike(w, a), _unlike(w, b))


def _absorb_fragments(tokens, P, seq, cw):
    """Widen a gap word's box that is too short for it over the unclaimed detected boxes next to it on its line.

    The detector often breaks one printed word into fragments ('author' 'ized', or specks around a smudged
    word); the alignment takes one or two and leaves the rest unclaimed.  A gap word whose box is under 70% of
    its expected width (its length at the page's width per character) takes the free detected boxes beside it,
    in reading order on its printed line, while it is under 85% and the result stays within 115%.  The nearest
    fragment is taken first, on either side and across all such words, so a fragment goes to the word it is
    closest to.  A fragment is taken only if it lies wholly beyond the edge it extends (the box grows on that
    side only) within one character of it, it is no other word's
    (shares of a box divided between words included), the word is at that end of a shared box, the neighbour
    on that side has a box of its own (an unboxed neighbour's space is left to it), and the wider box covers
    no more of any other word's box than before.  Boxes grow sideways only (the word's own top and bottom).
    """
    short = {}
    for k, (t, p) in enumerate(zip(tokens, P)):
        if p["src"] == "gap" and not p["part2"] and p.get("det"):
            want = len(norm(t)) * cw
            if want > 0 and p["box"][2] - p["box"][0] < 0.7 * want:
                short[k] = want
    if not short:
        return
    used, owners = set(), defaultdict(list)
    for k, p in enumerate(P):
        for i in p.get("det", ()):
            used.add(i)
            owners[i].append(k)
    band = max(1.0, 4 * cw)                                 # vertical bands: boxes grow sideways only
    near: dict = defaultdict(list)                          # band -> [(word, part-2 box or None: its live box)]

    def bands(y0: float, y1: float) -> range:
        return range(int(y0 // band), int(y1 // band) + 1)

    for k, p in enumerate(P):
        for bb in bands(p["box"][1], p["box"][3]):
            near[bb].append((k, None))
        if p["part2"]:
            b2 = p["part2"][0]
            for bb in bands(b2[1], b2[3]):
                near[bb].append((k, b2))
    heap: list = []

    def push(k: int, step: int):
        p = P[k]
        edge = max(p["det"]) if step == 1 else min(p["det"])
        if any((o > k) if step == 1 else (o < k) for o in owners[edge]):
            return                                            # not this end of a shared box
        q = P[k + step] if 0 <= k + step < len(P) else None
        if q is not None and q["src"] not in ("anchor", "gap") and q["line"] == p["line"]:
            return                                            # that side's space belongs to an unboxed neighbour
        i = edge + step
        if not 0 <= i < len(seq) or i in used or seq[i].line != seq[edge].line:
            return
        b, box = seq[i], p["box"]
        if (step == 1 and b.x0 < box[2] - 1) or (step == -1 and b.x1 > box[0] + 1):
            return                                            # not wholly beyond this edge
        gap = b.x0 - box[2] if step == 1 else box[0] - b.x1
        if gap <= cw:
            heapq.heappush(heap, (max(gap, 0.0), k, step, i))

    def covers_another(k: int, x0: float, x1: float, y0: float, y1: float) -> bool:
        for bb in bands(y0, y1):
            for j, b2 in near.get(bb, ()):
                o = b2 if b2 is not None else P[j]["box"]
                if (j != k or b2 is not None) and min(x1, o[2]) > max(x0, o[0]) and min(y1, o[3]) > max(y0, o[1]):
                    return True
        return False

    for k in short:
        push(k, 1)
        push(k, -1)
    while heap:
        _, k, step, i = heapq.heappop(heap)
        p, b = P[k], seq[i]
        box = p["box"]
        if i in used or box[2] - box[0] >= 0.85 * short[k]:
            continue
        new = [box[0], box[1], max(box[2], b.x1), box[3]] if step == 1 else [min(box[0], b.x0), box[1], box[2], box[3]]
        if new[2] - new[0] > 1.15 * short[k]:
            continue
        sx0, sx1 = (box[2], new[2]) if step == 1 else (new[0], box[0])     # the strip the box grows by
        if covers_another(k, sx0, sx1, new[1], new[3]):
            continue
        p["box"] = new
        p["det"] = sorted(p["det"] + [i])
        used.add(i)
        owners[i].append(k)
        push(k, step)


def _place_leftovers(tokens, P, seq, rbox, cw):
    ext = {}
    for b in seq:
        e = ext.setdefault(b.line, [b.x0, b.y0, b.x1, b.y1])
        e[0], e[1], e[2], e[3] = min(e[0], b.x0), min(e[1], b.y0), max(e[2], b.x1), max(e[3], b.y1)

    def lay(run, spans, ids, src):
        widths = [max(1, len(tokens[k])) for k in run]
        room = [max(0.0, x1 - x0) for x0, x1, _, _ in spans]
        total_room, total, acc, cuts = sum(room) or 1.0, sum(widths), 0.0, []
        for w in widths:
            mid = (acc + w / 2) / total * total_room
            j, edge = 0, room[0]
            while j < len(spans) - 1 and mid > edge:
                j += 1
                edge += room[j]
            cuts.append(j)
            acc += w
        for j, (x0, x1, y0, y1) in enumerate(spans):
            ks = [k for k, c in zip(run, cuts) if c == j]
            if not ks:
                continue
            ws = [max(1, len(tokens[k])) for k in ks]
            if (x1 - x0) < 0.5 * cw * sum(ws):        # no room: each takes the span's whole box
                for k in ks:
                    P[k] = dict(box=[x0, y0, max(x1, x0 + 1), y1], line=ids[j], src=src, part2=None, read="",
                               read2="", det=[])
                continue
            scale = (x1 - x0) / (sum(ws) + 0.5 * (len(ks) + 1))
            x = x0 + 0.5 * scale
            for k, w in zip(ks, ws):
                P[k] = dict(box=[x, y0, x + w * scale, y1], line=ids[j], src=src, part2=None, read="", read2="",
                           det=[])
                x += (w + 0.5) * scale

    i = 0
    while i < len(tokens):
        if P[i] is not None:
            i += 1
            continue
        j = i
        while j < len(tokens) and P[j] is None:
            j += 1
        run = list(range(i, j))
        prev = P[i - 1] if i else None
        if prev and prev["part2"]:                   # after a word broken over a line end: after its 2nd part
            prev = dict(prev, box=list(prev["part2"][0]), line=prev["part2"][1])
        nxt = P[j] if j < len(tokens) else None
        spans, ids = [], []
        if prev and nxt and prev["line"] == nxt["line"] and nxt["box"][0] > prev["box"][2]:
            spans, ids = [(prev["box"][2], nxt["box"][0], prev["box"][1], prev["box"][3])], [prev["line"]]
        else:
            if prev and prev["line"] in ext:
                e = ext[prev["line"]]
                spans.append((prev["box"][2], e[2], e[1], e[3]))
                ids.append(prev["line"])
            if nxt and nxt["line"] in ext:
                e = ext[nxt["line"]]
                spans.append((e[0], nxt["box"][0], e[1], e[3]))
                ids.append(nxt["line"])
        if spans:
            lay(run, spans, ids, "interp")
        else:                                        # nothing placed in the region: rows sized to it
            chars = sum(max(1, len(tokens[k])) + 1 for k in run)
            rows = max(1, min(len(run), round(chars * cw / max(1.0, rbox[2] - rbox[0]))))
            rh = (rbox[3] - rbox[1]) / rows
            per = -(-len(run) // rows)
            for r in range(rows):
                part = run[r * per:(r + 1) * per]
                if part:
                    y0 = rbox[1] + r * rh
                    lay(part, [(rbox[0], rbox[2], y0, y0 + rh)], [f"b{r}"], "block")
        i = j


def _split_word(t: str, w1: float, w2: float, first_read: str = "") -> tuple[str, str, str]:
    """The two printed parts of a word broken over a line end, and the whole word: the token as transcribed
    (period spellings such as 'to-day' and 'co-operate' keep their hyphen).

    Cut after as many letters/digits of *t* as the detector read in the first part ('"certain' read 'cer' ->
    '"cer' 'tain'; 'certain,' read 'cert...' -> 'cert' 'ain,'), punctuation before a hyphen staying with the
    first part ('U.S.-based' -> 'U.S.' 'based') and the hyphen at the cut not repeated in the second; else at a
    hyphen in the word; else by the boxes' widths.  Both parts keep at least one letter or digit.
    """
    al = [i for i, c in enumerate(t) if c.isalnum()]
    n = sum(c.isalnum() for c in first_read)
    if 1 <= n < len(al):
        cut = al[n - 1] + 1
        p1, p2 = t[:cut], t[cut:]
        lead = re.match(r"[^\w-]*(?=-)", p2).group(0) if re.match(r"[^\w-]*-", p2) else ""
        p1, p2 = p1 + lead, p2[len(lead):]                    # 'U.S.-based': the period stays with 'U.S.'
        if p2.startswith("-") and any(c.isalnum() for c in p2):
            p2 = p2[1:]                                       # the hyphen printed at the break
        return p1, p2, t
    if "-" in t[1:-1]:
        cut = t.index("-", 1)
        if any(c.isalnum() for c in t[:cut]) and any(c.isalnum() for c in t[cut + 1:]):
            return t[:cut], t[cut + 1:], t
    if len(al) < 2:
        return t, "", t
    n = min(len(al) - 1, max(1, round(len(al) * w1 / (w1 + w2))))
    cut = al[n - 1] + 1
    return t[:cut], t[cut:], t


def _bbox(b) -> BBox:
    x0, y0 = int(round(b[0])), int(round(b[1]))
    return BBox(x0, y0, max(x0 + 1, int(round(b[2]))), max(y0 + 1, int(round(b[3]))))


def region_words(text: str, rbox, detected: list[DetWord], cw: float) -> list[Line]:
    """One region's text as printed lines of :class:`Word` (see :func:`place_region`).

    Words keep the text's order within each line.  Two tokens become one
    hyphenated word only across a printed line end: the first is the last word
    placed on its line and the second starts the next, and either the text kept
    the hyphen (``'Caro-' 'lina'``) or the detector saw it and the joined word
    is a dictionary word (``'suc' 'cessful'``).
    """
    tokens = text.split()
    if not tokens:
        return []
    inside = [b for b in detected
              if rbox[0] - 3 <= (b.x0 + b.x1) / 2 <= rbox[2] + 3 and rbox[1] - 3 <= (b.y0 + b.y1) / 2 <= rbox[3] + 3]
    seq = []
    for li, ln in enumerate(lines_of(inside)):
        for b in ln:
            seq.append(DetWord(b.x0, b.y0, b.x1, b.y1, b.score, b.text, li))
    P = place_region(tokens, seq, rbox, cw)
    last_on_line = {}
    for k, p in enumerate(P):
        last_on_line[p["line"]] = k

    def joinable(k: int) -> bool:
        p, q, a, b = P[k], P[k + 1], tokens[k], tokens[k + 1]
        if p["part2"] or q["part2"] or q["line"] == p["line"] or last_on_line.get(p["line"]) != k:
            return False
        if p["src"] not in ("anchor", "gap") or q["src"] not in ("anchor", "gap"):
            return False                                      # a line end needs detected lines
        upper = a.rstrip("-").isupper() and b.isupper()       # 'CARO-' 'LINA'
        if not (re.match(r"[a-z]", b) or upper):
            return False
        z = _zipf(re.sub(r"[^A-Za-z]", "", a + b).lower())
        if z < 3.0:                                           # only into a dictionary word:
            return False                                      # 'with-in', not 'state-local'
        if re.search(r"[A-Za-z]-$", a):                       # the text kept the printed hyphen
            return True
        return a[-1:].isalpha() and p["read"].endswith("-") and is_split(a, b)

    joins = {k for k in range(len(tokens) - 1) if joinable(k)}
    joins -= {k + 1 for k in joins}                           # a token is in at most one pair
    lines: dict = defaultdict(list)
    first: dict = {}
    for k, (t, p) in enumerate(zip(tokens, P)):
        conf = CONFIDENCE[p["src"]]
        b1 = p["box"]
        if k in joins or k - 1 in joins:
            a_, b_ = (t, tokens[k + 1]) if k in joins else (tokens[k - 1], t)
            whole = re.sub(r"[^\w]+$", "", a_.rstrip("-") + b_)
            part = t.rstrip("-") if k in joins else t
            lines[p["line"]].append(Word(_bbox(b1), part, conf, p["src"], 1 if k in joins else 2, whole))
            first.setdefault(p["line"], k)
        elif p["part2"]:
            b2, l2 = p["part2"]
            t1, t2, whole = _split_word(t, b1[2] - b1[0], b2[2] - b2[0], p["read"])
            whole = re.sub(r"[^\w]+$", "", whole)
            lines[p["line"]].append(Word(_bbox(b1), t1, conf, p["src"], 1, whole))
            lines[l2].append(Word(_bbox(b2), t2, conf, p["src"], 2, whole))
            first.setdefault(p["line"], k)
            first.setdefault(l2, k + 0.5)
        else:
            lines[p["line"]].append(Word(_bbox(b1), t, conf, p["src"]))
            first.setdefault(p["line"], k)
    out = []
    for key in sorted(lines, key=lambda key: first[key]):
        ws = lines[key]                                       # text order, not x order
        lb = BBox(min(w.bbox.x0 for w in ws), min(w.bbox.y0 for w in ws),
                  max(w.bbox.x1 for w in ws), max(w.bbox.y1 for w in ws))
        out.append(Line(bbox=lb, image=None, text=" ".join(w.text for w in ws),
                        confidence=min(w.confidence for w in ws), words=ws))
    return out


def char_width(detected: list[DetWord], default: float = 10.0) -> float:
    widths = [(b.x1 - b.x0) / len(b.text) for b in detected if len(b.text) >= 3]
    return statistics.median(widths) if widths else default


def add_word_geometry(layout: PageLayout, detected: list[DetWord]) -> PageLayout:
    """Give every region with text printed lines of :class:`Word` boxes.

    Regions whose lines already carry words (a line recognizer with its own
    word boxes) are left alone.  ``region.text`` is not changed.
    """
    cw = char_width(detected)
    for r in layout.regions:
        if not (r.text or "").strip() or any(ln.words for ln in r.lines):
            continue
        rb = (r.bbox.x0, r.bbox.y0, r.bbox.x1, r.bbox.y1)
        r.lines = region_words(r.text, rb, detected, cw)
    layout.lines_detected = True
    return layout


# --- census repair ------------------------------------------------------------

def _inside(b: DetWord, rb) -> bool:
    return rb[0] - 3 <= (b.x0 + b.x1) / 2 <= rb[2] + 3 and rb[1] - 3 <= (b.y0 + b.y1) / 2 <= rb[3] + 3


def _wordy(tokens: list[str]) -> bool:
    z = [_zipf(re.sub(r"[^A-Za-z]", "", t).lower()) for t in tokens]
    return bool(z) and sum(v >= 2.5 for v in z) >= 0.5 * len(z)


def census_repair(layout: PageLayout, detected: list[DetWord], recognizer, image: Image.Image,
                  short: float = 0.7, min_detected: int = 40, clean=None,
                  record: list | None = None, inside: bool = True,
                  inside_min_words: int = 8, inside_options: dict | None = None,
                  inside_record: list | None = None) -> tuple[PageLayout, dict]:
    """Recover text the layout lost, using the detected words as a census.

    1. A text region whose read has under *short* of the detected words inside
       it (and at least *min_detected* of them) is split at the vertical gaps
       between those words and each column re-read (two columns in one box).
       The columns replace the region only if every read succeeded, and their
       cleaned text adds 15%+ words and passes :func:`replacement_ok` against
       the region's text and the detected words.
    2. Detected words outside every region with text are grouped into blocks
       (near each other on a line, or on adjacent lines) and each block read;
       kept when the detector's own read and the recognizer's agree, are mostly
       dictionary words, and aren't already in a region next to the block
       (display type in ads, strips the layout missed).  Needs wordfreq.
    3. With *inside*: text a region's read skipped (a side panel of an ad, a
       price column, the tail of a list).  The region's words are placed on
       the detected words inside it, and the detected words none of them
       claimed (or covers by interpolation) are grouped into blocks.  A block
       of *inside_min_words*+ words that reads as text (60%+ of its lettered
       words in the dictionary, at least 6) and isn't in the text of the region
       or a region overlapping it is cropped and read.  Words inside an
       overlapping region (a nested headline) are that region's.  The read
       becomes a new region just after the region when it isn't text those
       regions have either, 90% of its tokens are words the detector saw in the
       block (each counted once), it covers half the block, and nothing in it
       repeats.  A read of 85%+ dictionary words (15+ points above the
       detector's reads of the block) needs only 30% of its tokens seen and
       45% of the block covered: small type the detector garbles, like a
       price list.  *inside_options* sets the thresholds (``support``,
       ``cover``, ``min_dict``, ``dict_share``, ``clean_read``,
       ``clean_support``, ``clean_cover``); *inside_record* gets one dict per region
       skipped for too few detected or unclaimed words and per block
       considered, naming the test that stopped it.

    *clean* (text -> text, "" to drop) is applied to every read before it is
    judged: the caller's markup, refusal and script cleanup.  Each accepted
    split is appended to *record* as ``(original, replacements, detected
    reads)`` so the caller can judge it again after the page-wide cleanup.
    Returns the layout and counts.
    """
    W, H = image.size
    rgb = image.convert("RGB")
    stats: dict = defaultdict(int)
    clean = clean or (lambda t: t)

    def read(b) -> tuple[str, Region]:
        b = (max(0, int(b[0])), max(0, int(b[1])), min(W, int(b[2])), min(H, int(b[3])))
        got = recognizer.recognize(Region(bbox=BBox(*b), image=rgb.crop(b), label="text"))
        text = clean((got.text or "").strip()) if got.status == "ok" else ""
        return (text or "").strip(), got

    out = []
    for r in layout.regions:
        rb = (r.bbox.x0, r.bbox.y0, r.bbox.x1, r.bbox.y1)
        text = (r.text or "").strip()
        det = [b for b in detected if _inside(b, rb)]
        n = len(text.split())
        if text and r.label not in PICTURE_LABELS and len(det) >= min_detected and n < short * len(det):
            parts = _split_columns(rb, det)
            if parts:
                reads = [(pb, *read(pb)) for pb in parts]
                got = sum(len(t.split()) for _, t, _ in reads)
                each = all(got_r.status == "ok" and len(t.split()) >= 0.25 * sum(1 for b in det if pb[0] <= (b.x0 + b.x1) / 2 < pb[2])
                           for pb, t, got_r in reads)
                if (each and got >= 1.15 * n
                        and replacement_ok(text, [t for _, t, _ in reads], [b.text for b in det])):
                    stats["split regions"] += 1
                    stats["words added"] += got - n
                    reps = [Region(bbox=got_r.bbox, image=got_r.image, label=r.label, text=t, source="census",
                                   id=census_id()) for pb, t, got_r in reads]
                    out.extend(reps)
                    if record is not None:
                        record.append((r, reps, [b.text for b in det]))
                    continue
        out.append(r)
    kept = [x for x in out if (x.text or "").strip()]
    kept_boxes = [(x.bbox.x0, x.bbox.y0, x.bbox.x1, x.bbox.y1) for x in kept]
    loose = [b for b in detected if len(re.sub(r"[^A-Za-z0-9]", "", b.text)) >= 2
             and not any(_inside(b, k) for k in kept_boxes)]
    if loose:
        for g in _blocks(loose):
            ts = [b.text for b in g]
            if (len(g) < 2 and len(re.sub(r"[^A-Za-z]", "", ts[0])) < 6) or not _wordy(ts):
                continue
            h = statistics.median([b.y1 - b.y0 for b in g])
            gb = (min(b.x0 for b in g) - h / 2, min(b.y0 for b in g) - h / 3,
                  max(b.x1 for b in g) + h / 2, max(b.y1 for b in g) + h / 3)
            t, got_r = read(gb)
            if not (t and _wordy(t.split()) and len(t) <= 3 * sum(len(x) for x in ts) + 20
                    and SequenceMatcher(None, norm(" ".join(ts)), norm(t), autojunk=False).ratio() >= 0.5):
                continue
            # the crop's padding can take in a neighbour's text: skip a read that region already has
            near = [x for x in kept if x.bbox.x0 - 3 * h < gb[2] and x.bbox.x1 + 3 * h > gb[0]
                    and x.bbox.y0 - 3 * h < gb[3] and x.bbox.y1 + 3 * h > gb[1]]
            if any(_kept_share(t, x.text or "") >= 0.8 for x in near):
                continue
            stats["blocks added"] += 1
            stats["words added"] += len(t.split())
            out.append(Region(bbox=got_r.bbox, image=got_r.image, label="text", text=t, source="census",
                              id=census_id()))
    if inside and has_wordfreq():                               # its "reads as text" test needs the dictionary
        out = _census_inside(out, detected, read, stats, inside_min_words, record=inside_record,
                             **(inside_options or {}))
    layout.regions = out
    return layout, dict(stats)


def _dictionary_share(tokens: list[str]) -> tuple[int, float]:
    """How many of *tokens* are dictionary words (zipf >= 2.5), and their share of the tokens with 2+ letters
    (numbers and single letters don't count either way: a price list is words and figures)."""
    words = [re.sub(r"[^A-Za-z]", "", t).lower() for t in tokens]
    words = [w for w in words if len(w) >= 2]
    n = sum(_zipf(w) >= 2.5 for w in words)
    return n, (n / len(words) if words else 0.0)


def _drop_repeated_lines(text: str, min_tokens: int = 3, alike: float = 0.85) -> tuple[str, int]:
    """*text* without lines that repeat an earlier one (3+ tokens, 85%+ alike: a read that stutters, "market
    at 28@26." twice with a line between), and how many were dropped."""
    kept, seen, dropped = [], [], 0
    for ln in (text or "").split("\n"):
        key = " ".join(token_key(t) for t in ln.split() if token_key(t))
        if len(key.split()) >= min_tokens and any(
                SequenceMatcher(None, key, k, autojunk=False).ratio() >= alike for k in seen):
            dropped += 1
            continue
        if len(key.split()) >= min_tokens:
            seen.append(key)
        kept.append(ln)
    return "\n".join(kept), dropped


def _census_inside(regions: list[Region], detected: list[DetWord], read, stats, min_words: int,
                   support: float = 0.9, cover: float = 0.5, min_dict: int = 6, dict_share: float = 0.6,
                   clean_read: float = 0.85, clean_support: float = 0.3, clean_cover: float = 0.45,
                   record: list | None = None) -> list[Region]:
    """Step 3 of :func:`census_repair`: blocks of detected words inside a region that its read left out.

    *record*, when given, gets one dict per region skipped for having too few detected or unclaimed words, and
    one per block considered in the other regions, saying which test stopped it (``stage``) and the numbers
    behind it, so a missed panel can be traced.  Regions with no unclaimed words leave no entry."""
    def note(**kw):
        if record is not None:
            record.append(kw)

    def count(key, n=1):                                      # diagnostic counters only when tracing
        if record is not None:
            stats[key] += n

    cw = char_width(detected)
    texts = [(x, (x.bbox.x0, x.bbox.y0, x.bbox.x1, x.bbox.y1)) for x in regions
             if (x.text or "").strip() and x.label not in PICTURE_LABELS]
    out = []
    for r in regions:
        out.append(r)
        text = (r.text or "").strip()
        if not text or r.label in PICTURE_LABELS or r.source == "census":
            continue
        rb = (r.bbox.x0, r.bbox.y0, r.bbox.x1, r.bbox.y1)
        where = dict(region=r.id, label=r.label, region_bbox=[round(v) for v in rb])
        # regions overlapping this one (a headline nested in an article, a neighbour's edge): their words
        # aren't this region's to miss, and their text counts as already read
        others = [(x, xb) for x, xb in texts if x is not r
                  and min(rb[2], xb[2]) > max(rb[0], xb[0]) and min(rb[3], xb[3]) > max(rb[1], xb[1])]
        inside = [b for b in detected if _inside(b, rb) and not any(_inside(b, xb) for _, xb in others)]
        if len(inside) < min_words:
            if inside:
                count("inside detected words in small regions", len(inside))
                note(**where, stage="few detected words", detected=len(inside), sample=[b.text for b in inside[:20]])
            continue
        seq = [DetWord(b.x0, b.y0, b.x1, b.y1, b.score, b.text, li)
               for li, ln in enumerate(lines_of(inside)) for b in ln]
        P = place_region(text.split(), seq, rb, cw)
        claimed = {i for p in P for i in p.get("det", ())}
        laid = [p["box"] for p in P if p["src"] in ("interp", "block")]
        free = [b for i, b in enumerate(seq) if i not in claimed
                and len(re.sub(r"[^A-Za-z0-9]", "", b.text)) >= 2
                and not any(q[0] <= (b.x0 + b.x1) / 2 <= q[2] and q[1] <= (b.y0 + b.y1) / 2 <= q[3] for q in laid)]
        if not free:
            continue
        count("inside unclaimed words", len(free))
        if len(free) < min_words:
            count("inside unclaimed in small regions", len(free))
            note(**where, stage="few unclaimed words", words=len(free), detected=len(inside),
                 sample=[b.text for b in free[:20]])
            continue
        have = {token_key(t) for x in [r] + [x for x, _ in others] for t in (x.text or "").split()} - {""}
        for g in _blocks(free):
            ts = [b.text for b in g]
            box = [round(min(b.x0 for b in g)), round(min(b.y0 for b in g)),
                   round(max(b.x1 for b in g)), round(max(b.y1 for b in g))]
            blk = dict(**where, bbox=box, words=len(g), sample=ts[:30])
            if len(g) < min_words:
                count("inside words in small blocks", len(g))
                note(**blk, stage="small block")
                continue
            n_dict, share = _dictionary_share(ts)
            blk.update(dictionary_words=n_dict, dictionary_share=round(share, 3))
            if n_dict < min_dict or share < dict_share:
                count("inside blocks not text", 1)
                note(**blk, stage="not text")
                continue
            keys = [token_key(t) for t in ts if token_key(t)]
            in_text = sum(detected_like(k, have) for k in keys) / max(1, len(keys))
            blk.update(already_share=round(in_text, 3))
            if keys and in_text >= 0.5:
                stats["inside blocks already read"] += 1         # in the text: placement missed it, not the read
                note(**blk, stage="already read")
                continue
            h = statistics.median([b.y1 - b.y0 for b in g])
            gb = (max(rb[0], min(b.x0 for b in g) - h / 2), max(rb[1], min(b.y0 for b in g) - h / 3),
                  min(rb[2], max(b.x1 for b in g) + h / 2), min(rb[3], max(b.y1 for b in g) + h / 3))
            t, got_r = read(gb)
            stats["inside blocks read"] += 1
            t, dropped = _drop_repeated_lines(t)
            if dropped:
                stats["inside read lines dropped as repeats"] += dropped
            nt = _tokens(t)
            blk.update(read=t, read_status=got_r.status, crop=[round(v) for v in gb])
            if not (t and nt and got_r.status == "ok"):
                stats["inside reads refused"] += 1
                note(**blk, stage="read failed or empty")
                continue
            read_dict = _dictionary_share(t.split())[1]
            blk.update(read_dictionary_share=round(read_dict, 3))
            if read_dict < 0.5 or len(t) > 3 * sum(len(x) for x in ts) + 20:
                stats["inside reads refused"] += 1
                note(**blk, stage="read not text or too long")
                continue
            # not text this region (or one overlapping it) already has, compared as loosely as the block was
            read_in_text = sum(detected_like(w, have) for w in nt) / len(nt)
            blk.update(read_already_share=round(read_in_text, 3))
            if read_in_text >= 0.5:
                stats["inside reads already read"] += 1
                note(**blk, stage="read already read")
                continue
            # replacement_ok's test for added text, counting each detected word once: 90% of the read's tokens
            # are words the detector saw in the block, the read covers half the block, and nothing repeats
            from collections import Counter
            pool = Counter(token_key(x) for x in ts if token_key(x))
            rest, matched = [], 0
            for w in nt:                                      # exact matches first, so a near one can't take theirs
                if pool[w] > 0:
                    pool[w] -= 1
                    matched += 1
                else:
                    rest.append(w)
            for w in rest:                                    # then one edit away, for 5+ characters
                k = next((k for k, c in pool.items() if c > 0 and len(w) >= 5 and abs(len(k) - len(w)) <= 1
                          and _one_edit(w, k)), None)
                if k is not None:
                    pool[k] -= 1
                    matched += 1
            rep = _repeated_share(nt, 3)
            blk.update(support_share=round(matched / len(nt), 3), cover_share=round(matched / max(1, len(keys)), 3),
                       repeated_share=round(rep, 3))
            ok = matched >= support * len(nt) and matched >= cover * len(keys)
            # a clean read of words the detector garbled (a price list in small type): the read is mostly
            # dictionary words, clearly more than the detector's reads are, so a third of it matching them
            # is enough
            clean = (not ok and read_dict >= clean_read and read_dict >= share + 0.15
                     and matched >= clean_support * len(nt) and matched >= clean_cover * len(keys))
            if not (ok or clean) or rep > 0.1:
                stats["inside reads refused"] += 1
                note(**blk, stage="read not supported by the detector")
                continue
            stats["inside blocks added"] += 1
            stats["words added"] += len(t.split())
            if clean:
                stats["inside blocks added on a clean read"] += 1
            note(**blk, stage="added on a clean read" if clean else "added")
            out.append(Region(bbox=got_r.bbox, image=got_r.image, label=r.label, text=t, source="census",
                              id=census_id()))
    return out

_EDGE = " \t.,;:!?\"'()[]{}<>«»“”‘’—–-*_/\\|"


def token_key(t: str) -> str:
    """How census compares words: case-folded, surrounding punctuation off, Unicode
    letters kept ('北京'); a number keeps what's inside and a currency sign, so
    '$1.00', '$100' and '1,000' all differ."""
    t = t.strip(_EDGE).lower()
    if any(c.isdigit() for c in t):
        return t
    return re.sub(r"[^\w]", "", t)


def _tokens(text: str) -> list[str]:
    """Every word, number and short word (see token_key), so a changed 'to' or '123' counts."""
    return [w for w in (token_key(x) for x in text.split()) if w]


def _kept_share(old: str, new: str) -> float:
    """Share of *old*'s tokens that *new* still has; 0 when *old* has none."""
    from collections import Counter
    o = Counter(_tokens(old))
    if not o:
        return 0.0
    n = Counter(_tokens(new))   # same keys as old
    return sum(min(c, n[w]) for w, c in o.items()) / sum(o.values())


def _repeated_share(tokens: list[str], k: int = 6) -> float:
    """Share of the token k-grams that occur more than once (a passage read twice)."""
    from collections import Counter
    grams = [tuple(tokens[i:i + k]) for i in range(len(tokens) - k + 1)]
    if not grams:
        return 0.0
    c = Counter(grams)
    return sum(1 for g in grams if c[g] > 1) / len(grams)


def _one_edit(a: str, b: str) -> bool:
    """At most one insertion, deletion or substitution apart."""
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) > len(b):
        a, b = b, a
    i = j = edits = 0
    while i < len(a) and j < len(b):
        if a[i] != b[j]:
            edits += 1
            if edits > 1:
                return False
            if len(a) == len(b):
                i += 1
        else:
            i += 1
        j += 1
    return edits + (len(b) - j) <= 1


def detected_like(word: str, reads: set[str]) -> bool:
    """A word the detector also saw: the same, or for 5+ characters one edit away."""
    if word in reads:
        return True
    return len(word) >= 5 and any(_one_edit(word, r) for r in reads if abs(len(r) - len(word)) <= 1)


def replacement_ok(old: str, new_parts: list[str], detected_reads: list[str],
                   keep: float = 0.8, support: float = 0.9) -> bool:
    """Whether reads *new_parts* may replace a region whose text is *old*.

    Tokens are every normalized word, number and short word.  The reads must
    keep *keep* of the old tokens (with none to check, no); must not repeat a
    passage more than *old* does (a column read twice, or the same passage
    from two columns); and every token they add counts against detection: at
    least *support* of the added tokens must be ones the detector saw (the
    same, or for 5+ characters one edit away; so a few invented words in an
    otherwise real column sink it).  Run it on the text that survives the final
    cleanup.
    """
    from collections import Counter
    new = " ".join(p for p in new_parts if p)
    if _kept_share(old, new) < keep:
        return False
    nt = _tokens(new)
    if _repeated_share(nt) > _repeated_share(_tokens(old)) + 0.05:
        return False
    added = Counter(nt) - Counter(_tokens(old))
    n_added = sum(added.values())
    if n_added:
        reads = {token_key(r) for r in detected_reads if token_key(r)}
        ok = sum(c for w, c in added.items() if detected_like(w, reads))
        if ok < support * n_added:
            return False
    return True


def _split_columns(rb, det: list[DetWord]) -> list[tuple] | None:
    h = statistics.median([b.y1 - b.y0 for b in det])
    x0 = int(rb[0])
    cover = np.zeros(int(rb[2] - rb[0]) + 2, bool)
    for b in det:
        cover[max(0, int(b.x0) - x0):max(0, int(b.x1) - x0)] = True
    cuts, x = [], 0
    while x < len(cover):
        if cover[x]:
            x += 1
            continue
        x2 = x
        while x2 < len(cover) and not cover[x2]:
            x2 += 1
        if x > 0 and x2 < len(cover) and x2 - x >= 0.6 * h:
            cuts.append(rb[0] + (x + x2) / 2)
        x = x2
    edges = [rb[0]] + cuts + [rb[2]]
    cols = [[b for b in det if a <= (b.x0 + b.x1) / 2 < c] for a, c in zip(edges, edges[1:])]
    if len(cols) < 2 or any(len(c) < 15 for c in cols):
        return None
    return [(a, rb[1], c, rb[3]) for a, c in zip(edges, edges[1:])]


def _blocks(words: list[DetWord]) -> list[list[DetWord]]:
    """Words joined when near: horizontal gap under 3 heights, vertical gap under one."""
    parent = list(range(len(words)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    order = sorted(range(len(words)), key=lambda i: words[i].y0)
    for oi, i in enumerate(order):
        a = words[i]
        for j in order[oi + 1:]:
            b = words[j]
            hh = max(a.y1 - a.y0, b.y1 - b.y0)
            if b.y0 - a.y1 >= hh:
                break
            gx = max(0, max(a.x0, b.x0) - min(a.x1, b.x1))
            gy = max(0, max(a.y0, b.y0) - min(a.y1, b.y1))
            if gx < 3 * hh and gy < hh:
                parent[find(i)] = find(j)
    groups = defaultdict(list)
    for i, b in enumerate(words):
        groups[find(i)].append(b)
    return list(groups.values())
