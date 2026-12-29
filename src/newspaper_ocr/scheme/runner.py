"""Run the scheme over many pages on a GPU server: ``newspaper-ocr scheme PAGES... --outdir OUT`` (or :func:`run`).

The OCR model runs in its own server (``vllm serve``, the command :meth:`Profile.vllm_command
<newspaper_ocr.scheme.profile.Profile.vllm_command>` prints), which batches requests continuously; this side keeps a
few hundred requests in flight across many pages so the GPU never waits on one page's CPU work:

1. **Layout and crops** (CPU, *workers* processes): AS YOLO with boxes kept, American Stories articles, one grey crop
   per region with the article's own headlines masked (:mod:`.articles`).
2. **Reading** (the server): each page's crops are sent as soon as it is laid out, up to *pages_in_flight* pages at
   once, so the server's queue stays full (:mod:`.reader`); docTR work runs in its own threads meanwhile.
3. **Duplicates**: with ``duplicates="loc"``, text read twice through overlapping boxes is removed against the LoC
   ALTO beside the image (``<stem>.xml``), where there is one (:mod:`.duplicates`).
4. **Files** (:mod:`.outputs`): ``<stem>.json`` (site page JSON, written last: a page is done when it exists),
   ``<stem>.words.json`` (viewer word boxes) and ``<stem>.alto.xml`` (pixel ALTO), at the image's path below
   *input_root* under *outdir*; docTR word positions on the GPU.

**Placements.**  All in one job (as above, for small runs and tests), or split as production ran it: layout on CPU
jobs writing crop shards (:func:`write_crops`, ``newspaper-ocr scheme --layout-only --crops-out SHARD.parquet``),
and GPU jobs reading and finishing from them (``run(crops=[...])``, ``--from-crops SHARD.parquet ...``), so a GPU
job needs only a few CPUs.  The GPU side still opens each page image (for docTR and the page size): the shard keeps
its path, and its path below the layout's *input_root*, which ``--input-root`` on the GPU side rebases.

``skip_existing`` leaves pages whose ``.json`` exists; ``shard=(i, n)`` takes every n-th page; *log_path* gets one
JSON line per page.  If the server fails (over 5% of a batch's requests), the run stops without writing that batch.
"""
from __future__ import annotations

import json
import os
import threading
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from newspaper_ocr.scheme import articles as A
from newspaper_ocr.scheme.profile import Profile

_DETECTOR = None
_MEASURE = None


#: Rough memory per process (GB), for the --layout-only guard: a layout worker (AS YOLO), a measurement worker
#: (docTR on the CPU).
LAYOUT_WORKER_GB, MEASURE_WORKER_GB = 1.6, 3.0         # as-reocr: 15 layout + 2 measure workers peaked at 30.7 GB
_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


#: Side of the square window of a region docTR detection measures (page px, not resized).
MEASURE_WINDOW = 1024


def _measure_boxes(articles, k: int):
    """The *k* largest article regions (body type; an ad or a display block reads larger type: on Dangerous Press
    the largest region alone put a quarter of pages 15 px too high), or the largest ads when a page has no article."""
    def largest(labels):
        return sorted((g for a in articles for g in a if g.label in labels),
                      key=lambda g: -(g.bbox.x1 - g.bbox.x0) * (g.bbox.y1 - g.bbox.y0))[:k]
    regs = largest({"article"}) or largest({"cartoon_or_advertisement"})
    return [(g.bbox.x0, g.bbox.y0, g.bbox.x1, g.bbox.y1) for g in regs]


def _median_height(found):
    import statistics
    hs = [d.y1 - d.y0 for d in found if len(d.text) >= 3]
    return float(statistics.median(hs)) if hs else None


def _box_height(sizes):
    """The median height of detected word boxes at least 1.5 times as wide as tall (words of ~3+ characters:
    detection alone has no text to count)."""
    import statistics
    hs = [h for w, h in sizes if h > 0 and w >= 1.5 * h]
    return float(statistics.median(hs)) if hs else None


def _detected_sizes(detector, image, boxes, size: int = MEASURE_WINDOW):
    """(width, height) in page px of the words docTR detection finds in a window of up to *size* px square at the
    top left of each box, pasted on white so its coordinates are in the window's px."""
    import numpy as np
    from PIL import Image
    out = []
    for b in boxes:
        x0, y0 = int(b[0]), int(b[1])
        crop = image.crop((x0, y0, min(int(b[2]), x0 + size), min(int(b[3]), y0 + size)))
        canvas = Image.new("RGB", (size, size), "white")
        canvas.paste(crop, (0, 0))
        found = detector([np.asarray(canvas)])[0]
        words = found["words"] if isinstance(found, dict) else found
        for w in words:
            out.append(((w[2] - w[0]) * size, (w[3] - w[1]) * size))
    return out


def measure_height(image, articles, measurer, k: int = 3):
    """A page's text height for ``scale="auto"``: the median height of the word boxes (1.5x as wide as tall)
    docTR detection finds in windows of its *k* largest article regions (pooled), or None when it finds none.
    *measurer* is a docTR detection predictor, or a word detector (``words(image, regions=...)``: its words of 3+
    characters)."""
    boxes = _measure_boxes(articles, k)
    if not boxes:
        return None
    if _is_words(measurer):
        return _median_height(measurer(image, regions=boxes, outside=False))
    return _box_height(_detected_sizes(measurer, image, boxes))


def _is_words(m) -> bool:
    """A word detector (called with regions=), not a docTR detection predictor."""
    import inspect
    try:
        return "regions" in inspect.signature(m.__call__).parameters
    except (TypeError, ValueError):
        return False


def _new_measurer(profile: Profile):
    """docTR's detection model alone (the profile's det_arch), for measuring text height on the CPU."""
    from doctr.models import detection_predictor
    from newspaper_ocr.word_geometry import load_doctr_model
    model = load_doctr_model(profile.det_arch, "detection")
    return detection_predictor(arch=model, pretrained=True, assume_straight_pages=True)


def _issue_key(source, rel=None):
    """The folder a page is in (its issue, in Chronicling America and Dangerous Press layouts), or None for a page
    with no folder of its own (measured by itself)."""
    parent = str(Path(rel if rel is not None else str(source)).parent)
    return None if parent in ("", ".") else parent


def _limit_threads(n: int):
    """Hold this process to *n* threads.  A spawned worker has imported numpy and torch (through newspaper_ocr)
    before its initializer runs, so the environment variables alone come too late: the loaded pools are set
    directly too."""
    for v in _THREAD_VARS:
        os.environ[v] = str(n)
    try:
        import torch
        torch.set_num_threads(n)
    except Exception:  # noqa: BLE001
        pass
    try:
        import cv2
        cv2.setNumThreads(n)
    except Exception:  # noqa: BLE001
        pass
    try:
        from threadpoolctl import threadpool_limits        # numpy's BLAS
        threadpool_limits(n)
    except Exception:  # noqa: BLE001
        pass


def _init_layout():
    """A layout worker: one thread for everything (several workers share the job's CPUs)."""
    _limit_threads(1)


def _init_measure(profile: Profile, threads: int = 1):
    """A measurement worker: its thread count set before torch loads, and its docTR model loaded once."""
    global _MEASURE
    _limit_threads(threads)
    _MEASURE = ((profile.det_arch,), _new_measurer(profile))


def _measure_task(source, boxes, profile: Profile):
    """A page's text height (NaN: measured, no words) in a measurement worker."""
    m = _MEASURE[1] if isinstance(_MEASURE, tuple) else _MEASURE
    img = load_page(source, profile)
    if _is_words(m):
        h = _median_height(m(img, regions=boxes, outside=False)) if boxes else None
    else:
        h = _box_height(_detected_sizes(m, img, boxes)) if boxes else None
    return float("nan") if h is None else h


@dataclass(frozen=True)
class PageRef:
    """A page image held in memory (a row of a Hugging Face image dataset): its path in the dataset (``rel``,
    which names its outputs and is its ``page_path``) and its bytes."""
    rel: str
    data: bytes = field(repr=False)

    @property
    def name(self) -> str:
        return self.rel.rsplit("/", 1)[-1]

    def __str__(self) -> str:
        return self.rel


def parquet_rels(paths, column: str = "image") -> list[str]:
    """The ``rel`` (``<column>.path``) of every page in parquet image shards (only that field is read)."""
    import pyarrow.parquet as pq
    out = []
    for p in paths:
        out += [r["path"] for r in pq.read_table(p, columns=[f"{column}.path"]).to_pylist()]
    return out


def parquet_pages(paths, wanted=None, column: str = "image"):
    """PageRefs from parquet image shards (``<column>`` a struct of ``bytes`` and ``path``), streamed in small
    batches; only those whose path is in *wanted* (all with None)."""
    import pyarrow.parquet as pq
    for p in paths:
        for batch in pq.ParquetFile(p).iter_batches(batch_size=8, columns=[column]):
            for r in batch.column(0).to_pylist():
                if r and (wanted is None or r["path"] in wanted):
                    yield PageRef(r["path"], r["bytes"])
_SUMMARY = threading.Lock()


@dataclass
class Prepared:
    """A page after layout: its articles (regions without their images) and crops."""
    source: Path
    size: tuple
    articles: list
    crops: list
    seconds: float
    error: str | None = None
    scale: int | None = None          # the page's crop enlargement
    words: list | None = None         # its detected words, when they were needed before reading (scale "auto")
    times: dict = field(default_factory=dict)   # stage timings for the log (monotonic marks, then seconds)
    rel: str | None = None            # its path below the layout's input root (pages from crop shards)
    text_height: float | None = None  # median height of its words (3+ characters), measured at layout ("auto")


def _measure_here(p, profile: Profile, per_issue: dict):
    """Measure a page's text height in this process (``workers=0``), with a cached CPU docTR model (or one set
    as ``runner._MEASURE``)."""
    global _MEASURE
    if p.error or profile.scale != "auto":
        return p
    issue = _issue_key(p.source, p.rel) if profile.measure_per == "issue" else None
    if issue is not None and issue in per_issue:
        p.text_height = per_issue[issue]
        return p
    key = (profile.det_arch,)
    cached = _MEASURE                                      # read once: another call may replace it meanwhile
    try:
        if cached is not None and not isinstance(cached, tuple):
            m = cached
        elif cached is not None and cached[0] == key:
            m = cached[1]
        else:
            m = _new_measurer(profile)
            _MEASURE = (key, m)
        boxes = _measure_boxes(p.articles, profile.measure_regions)
        h = None
        if boxes:
            img = load_page(p.source, profile)
            h = (_median_height(m(img, regions=boxes, outside=False)) if _is_words(m)
                 else _box_height(_detected_sizes(m, img, boxes)))
        p.text_height = float("nan") if h is None else h
        if issue is not None and boxes:
            per_issue[issue] = p.text_height
            while len(per_issue) > 256:
                per_issue.pop(next(iter(per_issue)))
    except Exception:  # noqa: BLE001 - unknown height: the GPU side measures the page before reading instead
        p.text_height = None
    return p


def prepare(source, profile: Profile, detector=None) -> Prepared:
    """Layout, articles and crops for one page (in a worker process: the detector is loaded once per process)."""
    global _DETECTOR
    from PIL import Image
    t0 = time.monotonic()
    try:
        if detector is None:
            if _DETECTOR is None:
                from newspaper_ocr.detectors.as_yolo import AsYoloDetector
                # on the CPU: the GPU is the OCR server's and docTR's (as-reocr's layout jobs ran on CPUs)
                _DETECTOR = AsYoloDetector(skip_lines=True, providers=["CPUExecutionProvider"])
            detector = _DETECTOR
        img = load_page(source, profile)
        rel = source.rel if isinstance(source, PageRef) else None
        regions = A.layout(img, detector, span_headlines=profile.span_headlines)
        for g in regions:                                  # not sent back between processes
            g.image = None
        arts = A.group_as(regions, ads=profile.ads, reach=profile.reach, span_headlines=profile.span_headlines)
        crops = A.crops(img, arts, pad=profile.pad, mask=profile.mask, pad_frac=profile.pad_frac,
                        mask_neighbours=profile.mask_neighbours, span_headlines=profile.span_headlines,
                        reach=profile.reach, mask_nested=profile.mask_nested)
        src = source if isinstance(source, PageRef) else Path(source)
        return Prepared(src, img.size, arts, crops, time.monotonic() - t0, rel=rel)
    except Exception as e:  # noqa: BLE001 - one bad page must not end the run
        src = source if isinstance(source, PageRef) else Path(source)
        return Prepared(src, (0, 0), [], [], time.monotonic() - t0, f"{type(e).__name__}: {e}",
                        rel=source.rel if isinstance(source, PageRef) else None)


def load_page(source, profile: Profile):
    """A page image in RGB: a JPEG 2000 at the profile's ``jp2_reduce`` (LoC's JP2s at reduce 1, ~3,850 px tall, are
    the size as-reocr read the 1865-1890 pages at); other images as they are.  Every output is in this image's px."""
    import io
    from PIL import Image
    with Image.open(io.BytesIO(source.data) if isinstance(source, PageRef) else source) as im:
        if im.format == "JPEG2000" and profile.jp2_reduce:
            im.reduce = profile.jp2_reduce
        return im.convert("RGB")


class _OomRetry:
    """A word detector that, when the GPU runs out of memory, frees its cache, halves docTR's batch sizes (detection
    tiles and word crops; they stay halved in this process) and tries again, up to 3 times, instead of failing the
    page.  A per-process memory cap that is tight for a big page's batch then costs speed, not pages.

    The sizes are changed only while no other call is using the detector (docTR reads them batch by batch, so a
    change under another thread's page could cut it short); a retry that can't get the detector to itself within
    30 s goes ahead with the sizes as they are."""

    def __init__(self, words):
        self.words = words
        self._setup()

    def _setup(self):
        import threading
        self._cv = threading.Condition()
        self._active = 0

    def __getstate__(self):
        return {"words": self.words}

    def __setstate__(self, state):
        self.words = state["words"]
        self._setup()

    def __getattr__(self, name):                           # _load, timings... from the detector
        if name in ("words", "_cv", "_active"):
            raise AttributeError(name)
        return getattr(self.words, name)

    def __call__(self, image, regions=None, outside=False):
        for attempt in range(4):
            with self._cv:                                 # counted only while inside the detector
                self._active += 1
            try:
                return self.words(image, regions=regions, outside=outside)
            except Exception as e:  # noqa: BLE001
                if "out of memory" not in str(e).lower() or attempt == 3:
                    raise
            finally:
                with self._cv:
                    self._active -= 1
                    self._cv.notify_all()
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
            with self._cv:                                 # new calls wait while this holds the lock
                if self._cv.wait_for(lambda: self._active == 0, timeout=30):
                    self._halve()

    def _halve(self):
        if getattr(self.words, "batch_size", 1) > 1:              # tiles per detection run
            self.words.batch_size = max(1, self.words.batch_size // 2)
        model = getattr(self.words, "_model", None)
        for pred in (getattr(model, "det_predictor", None), getattr(model, "reco_predictor", None)):
            pre = getattr(pred, "pre_processor", None)
            if pre is not None and getattr(pre, "batch_size", 1) > 1:
                pre.batch_size = max(1, pre.batch_size // 2)


def _shards_without_crops(paths) -> bool:
    """Whether any of the crop shards stores only regions."""
    import pyarrow.parquet as pq
    return any((pq.ParquetFile(p).schema_arrow.metadata or {}).get(b"crops") == b"no" for p in paths)


def _cut_if_needed(p, profile: Profile):
    return _cut_crops(p, profile) if p.times.pop("_cut", False) else p


def _cut_crops(p, profile: Profile):
    """A page from a regions-only shard with its crops cut from its image (in a worker process)."""
    from newspaper_ocr.scheme.articles import crops as cut
    t0 = time.monotonic()
    try:
        c = cut(load_page(p.source, profile), p.articles, pad=profile.pad, mask=profile.mask, pad_frac=profile.pad_frac,
                mask_neighbours=profile.mask_neighbours, span_headlines=profile.span_headlines, reach=profile.reach,
                mask_nested=profile.mask_nested)
        for x in c:
            x.region = None
        p.crops = c
    except Exception as e:  # noqa: BLE001
        p.error = f"{type(e).__name__}: {e}"
    p.seconds += time.monotonic() - t0
    return p


#: Profile settings that shape the crops: a shard is read only with the same values.
LAYOUT_SETTINGS = ("jp2_reduce", "ads", "mask", "reach", "pad", "pad_frac", "mask_neighbours",
                   "span_headlines", "mask_nested")
#: What a layout setting added later meant for shards written before it existed.
LAYOUT_BEFORE = {"pad_frac": None, "mask_neighbours": False, "span_headlines": False, "mask_nested": False}
#: Profile settings behind a measured text height: heights measured otherwise are measured again.
MEASURE_SETTINGS = ("measure_regions", "measure_per", "measure_method", "det_arch")


def _page_rel(source, input_root) -> str:
    if isinstance(source, PageRef):
        return source.rel
    return (Path(source).resolve().relative_to(Path(input_root).resolve()).as_posix() if input_root is not None
            else Path(source).name)


def write_crops(sources, dest, profile: Profile, *, input_root=None, shard=None, workers: int = 4,
                detector=None, on_page=None, max_error_share: float = 0.02, parquet=None,
                crop_images: bool = True, measure_workers: int = 2, stats: dict | None = None) -> Counter:
    """Layout, articles and crops of *sources* (the CPU half) into one parquet shard *dest*, one row per page:
    ``source`` (its path), ``rel`` (below *input_root*), ``width``, ``height``, ``layout_s``, ``error``,
    ``regions`` (JSON: per article, [label, x0, y0, x1, y1] per region) and ``crops`` (article, box, kind, jpeg).
    Written to a temporary file and renamed when complete; an existing *dest* is left alone; with more than
    *max_error_share* of its pages failed it isn't written (RuntimeError), so a rerun tries again.  Output names are
    checked over all of *sources* before sharding.  With ``crop_images=False`` only the regions are stored (under
    1 KB a page against ~1.5 MB of crops) and the GPU side cuts the crops from the page image.  With *parquet* (image shards, see :func:`run`) the pages come from
    those files instead, streamed (*shard* picks among them), and each row carries its page image.  Returns page
    counts."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from newspaper_ocr.batch import shard_inputs
    dest = Path(dest)
    counts = Counter()
    if dest.exists():
        counts["skipped"] += 1
        return counts
    if parquet is not None:
        parquet = [Path(x) for x in parquet]
        clash = _clashes([_rel_stem(r, ".") for r in parquet_rels(parquet)])
        if clash:
            raise ValueError(f"{len(clash)} pages' output files would overwrite another's (e.g. {clash[0]})")
        sources = parquet_pages([Path(x) for x in shard_inputs([str(x) for x in parquet], shard)])
    else:
        sources = list(sources)
        _check_names(sources, Path("."), input_root)      # over every page: the GPU side names files by these
        sources = [s if isinstance(s, PageRef) else Path(s) for s in shard_inputs(sources, shard)]
    crop_t = pa.struct([("article", pa.int32()), ("box", pa.int32()), ("kind", pa.string()), ("jpeg", pa.binary())])
    schema = pa.schema([("source", pa.string()), ("rel", pa.string()), ("width", pa.int32()), ("height", pa.int32()),
                        ("layout_s", pa.float32()), ("error", pa.string()), ("regions", pa.string()),
                        ("crops", pa.list_(crop_t)), ("image", pa.binary()), ("text_height", pa.float64())],
                       metadata={"profile": json.dumps({"name": profile.name, "version": profile.version,
                                                        **{k: getattr(profile, k) for k in LAYOUT_SETTINGS}}),
                                 "crops": "yes" if crop_images else "no",
                                 # how the pages' text heights were measured (scale "auto")
                                 "measure": json.dumps({k: getattr(profile, k) for k in MEASURE_SETTINGS})})
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + f".part{os.getpid()}")
    rows = []
    with pq.ParquetWriter(part, schema) as w:
        for p in _layout_pages(sources, profile, workers, detector, threading.Event(),
                               measure_workers=measure_workers, stats=stats):
            try:
                regions = json.dumps([[[g.label, g.bbox.x0, g.bbox.y0, g.bbox.x1, g.bbox.y1] for g in a]
                                      for a in p.articles])
            except Exception as e:  # noqa: BLE001 - a malformed page is an error row, not the shard's end
                regions, p.error, p.crops = "[]", p.error or f"regions: {type(e).__name__}: {e}", []
            rows.append(dict(source=str(p.source), rel=_page_rel(p.source, input_root), width=p.size[0],
                             height=p.size[1], layout_s=p.seconds, error=p.error, regions=regions,
                             crops=[dict(article=c.article, box=c.box, kind=c.kind, jpeg=c.jpeg) for c in p.crops]
                             if crop_images else [],
                             # a page held in memory travels with its crops: the GPU side has no file to open
                             image=p.source.data if isinstance(p.source, PageRef) else None,
                             text_height=p.text_height))
            counts["error" if p.error else "ok"] += 1
            if on_page:
                on_page(dict(source=str(p.source), status="error" if p.error else "ok", seconds=round(p.seconds, 2),
                             error=p.error))
            if len(rows) >= 16:
                w.write_table(pa.Table.from_pylist(rows, schema=schema))
                rows = []
        if rows:
            w.write_table(pa.Table.from_pylist(rows, schema=schema))
    if counts["error"] > max_error_share * max(1, sum(counts.values())):
        part.unlink(missing_ok=True)
        raise RuntimeError(f"{counts['error']} of {sum(counts.values())} pages failed layout "
                           f"(> {max_error_share:.0%}); {dest} not written")
    os.replace(part, dest)
    return counts


def _shard_pages(paths, profile: Profile, input_root=None):
    """Prepared pages from crop shards (:func:`write_crops`), with their image paths rebased on *input_root* when
    given.  Refuses a shard made with other layout settings."""
    import pyarrow.parquet as pq
    from newspaper_ocr.models import BBox, Region
    from newspaper_ocr.scheme.articles import Crop
    for path in paths:
        pf = pq.ParquetFile(path)
        meta = json.loads((pf.schema_arrow.metadata or {}).get(b"profile", b"{}"))
        needs_cut = (pf.schema_arrow.metadata or {}).get(b"crops") == b"no"
        how = json.loads((pf.schema_arrow.metadata or {}).get(b"measure", b"{}"))
        heights_ok = all(how.get(k) == getattr(profile, k) for k in MEASURE_SETTINGS)
        # a setting newer than the shard: what crops were cut with before it existed (not today's default)
        diff = {k: (meta.get(k, LAYOUT_BEFORE.get(k)), getattr(profile, k)) for k in LAYOUT_SETTINGS
                if meta.get(k, LAYOUT_BEFORE.get(k)) != getattr(profile, k)}
        if diff:
            raise ValueError(f"{path} was laid out with other settings: {diff} (shard, profile)")
        for batch in pf.iter_batches(batch_size=16):
            for r in batch.to_pylist():
                if r.get("image"):
                    src = PageRef(r["rel"], r["image"])
                else:
                    src = Path(input_root) / r["rel"] if input_root is not None else Path(r["source"])
                arts = [[Region(bbox=BBox(*g[1:]), image=None, label=g[0]) for g in a] for a in json.loads(r["regions"])]
                crops = [Crop(c["article"], c["box"], None, c["kind"], c["jpeg"]) for c in r["crops"] or []]
                p = Prepared(src, (r["width"], r["height"]), arts, crops, r["layout_s"] or 0.0, r["error"],
                             rel=r["rel"], text_height=r.get("text_height") if heights_ok else None)
                p.times["_cut"] = needs_cut and not r["error"]
                yield p


def _shard_sources(paths, input_root=None) -> list:
    """(image path, rel) of every page in the crop shards *paths* (only those two columns are read)."""
    import pyarrow.parquet as pq
    out = []
    for path in paths:
        t = pq.read_table(path, columns=["source", "rel"]).to_pylist()
        out += [(Path(input_root) / r["rel"] if input_root is not None else Path(r["source"]), r["rel"]) for r in t]
        # (a page whose image is in the shard is opened from there: this path is then only its name)
    return out


def _rel_stem(rel: str, outdir) -> str:
    """The output path of a page from a crop shard or an image dataset: its path below the layout's input root (or
    in the dataset), without the extension.  A path that would leave *outdir* (absolute, or with ``..``) is refused."""
    from pathlib import PurePosixPath
    pr = PurePosixPath(rel)
    if not rel or pr.is_absolute() or ".." in pr.parts or "\\" in rel or pr.name in ("", ".") or not pr.parts:
        raise ValueError(f"page path {rel!r} would leave the output folder")
    r = Path(rel)
    name = r.name[: len(r.name) - len(r.suffix)]
    stem = Path(outdir) / r.parent / name
    base = Path(outdir).resolve()
    if name in ("", ".", "..") or base not in stem.resolve().parents:     # "..jpg" and the like
        raise ValueError(f"page path {rel!r} would leave the output folder")
    return str(stem)


def _layout_pages(sources, profile, workers, detector, stop, fn=None, measure_workers: int = 2, stats=None):
    """Prepared pages in order: in this process (``workers=0``) or in spawned processes, a bounded window ahead.
    *fn* (default :func:`prepare`) is what is done to each item.  With ``scale="auto"`` (and *fn* left out) each
    page's text height is then measured: in this process, or in *measure_workers* processes of their own, so the
    CPU docTR model's memory (~3 GB) doesn't scale with *workers*.  *stats* (a dict), when given, gets the seconds
    spent waiting for layout and for measurements, and the number of measurements made."""
    stats = stats if stats is not None else {}
    for k in ("wait_layout_s", "wait_measure_s", "measurements"):
        stats.setdefault(k, 0)
    measuring = fn is None and profile.scale == "auto"
    per_issue = {}                                         # issue folder -> its height (or its measurement)
    if workers == 0:
        for s in sources:
            p = fn(s, profile) if fn is not None else prepare(s, profile, detector)
            yield _measure_here(p, profile, per_issue) if measuring else p
        return
    import multiprocessing
    from collections import deque
    from concurrent.futures import TimeoutError as Waiting
    window = max(2 * workers, 8)
    # spawned, not forked: the parent may have CUDA and threads by now
    spawn = multiprocessing.get_context("spawn")
    pool = ProcessPoolExecutor(workers, mp_context=spawn, initializer=_init_layout)
    mpool = (ProcessPoolExecutor(max(1, measure_workers), mp_context=spawn, initializer=_init_measure,
                                 initargs=(profile, 1)) if measuring else None)
    lay, mea, finished = deque(), deque(), False          # pages in layout; pages being measured (in order)

    def wait(fut):                                         # its result, unless the run stopped first
        while True:
            try:
                return True, fut.result(timeout=0.5)
            except Waiting:
                if fut.done():                             # done meanwhile, or the page's own TimeoutError
                    return True, fut.result()
                if stop.is_set():
                    return False, None

    def to_measure():                                      # the oldest laid-out page on to its measurement
        t0 = time.monotonic()
        ok, p = wait(lay[0])
        stats["wait_layout_s"] += time.monotonic() - t0
        if not ok:
            return False
        lay.popleft()
        fut = None
        if measuring and not p.error:
            try:
                issue = _issue_key(p.source, p.rel) if profile.measure_per == "issue" else None
                boxes = _measure_boxes(p.articles, profile.measure_regions)
                prior = per_issue.get(issue) if issue is not None else None
                if prior is not None and prior.done() and prior.exception() is not None:
                    del per_issue[issue]                   # that page's measurement failed: measure this one
                    prior = None
                if prior is not None:
                    fut = prior                            # measured (or being measured) on an earlier page
                elif boxes:
                    fut = mpool.submit(_measure_task, p.source, boxes, profile)
                    stats["measurements"] += 1
                    if issue is not None:
                        per_issue[issue] = fut
                        while len(per_issue) > 256:
                            per_issue.pop(next(iter(per_issue)))
                else:
                    p.text_height = float("nan")
            except Exception:  # noqa: BLE001 - unknown height: the GPU side measures the page before reading
                p.text_height = None
        mea.append((p, fut))
        return True

    def done(item):
        p, f = item
        if f is not None:
            t0 = time.monotonic()
            try:
                ok, h = wait(f)
                if not ok:
                    return None
                p.text_height = h
            except Exception:  # noqa: BLE001 - unknown height: the GPU side measures before reading instead
                p.text_height = None
                for k, v in list(per_issue.items()):       # and the issue's next page measures afresh
                    if v is f:
                        del per_issue[k]
            finally:
                stats["wait_measure_s"] += time.monotonic() - t0
        return p

    try:
        for s in sources:
            lay.append(pool.submit(fn or prepare, s, profile))
            while len(lay) >= window:
                if not to_measure():
                    return
            while mea and (len(mea) >= window or mea[0][1] is None or mea[0][1].done()):
                p = done(mea.popleft())
                if p is None:
                    return
                yield p
        while lay or mea:                                  # the tail, still within the windows
            if lay and len(mea) < window:
                if not to_measure():
                    return
                continue
            p = done(mea.popleft())
            if p is None:
                return
            yield p
        finished = True
    finally:                                               # stopped early: don't wait for the pages still in layout
        pool.shutdown(wait=finished, cancel_futures=True)
        if mpool is not None:
            mpool.shutdown(wait=finished, cancel_futures=True)


def out_stem(source, outdir: Path, input_root: Path | None) -> str:
    """The output path of a page, without extension: its path below *input_root* (or its name) without the image's
    extension (only the last one: page.001.jp2 -> page.001)."""
    if isinstance(source, PageRef):
        return _rel_stem(source.rel, outdir)
    rel = Path(source).resolve().relative_to(Path(input_root).resolve()) if input_root is not None else Path(Path(source).name)
    return str(Path(outdir) / rel.parent / rel.name[: len(rel.name) - len(rel.suffix)])


OUT_SUFFIXES = (".json", ".words.json")


def _clashes(stems, alto_suffix: str = ".alto.xml") -> list:
    """Output files two pages would both write (``page.png`` and ``page.words.png`` both make ``page.words.json``)."""
    made = Counter(st + suf for st in stems for suf in OUT_SUFFIXES + (alto_suffix,))
    return [f for f, n in made.items() if n > 1]


def _check_names(sources, outdir, root, alto_suffix: str = ".alto.xml") -> None:
    """Refuse pages whose files would overwrite each other's, or an input's own ALTO (``--alto-suffix .xml`` with the
    output beside the images would replace LoC's)."""
    stems = [out_stem(s, outdir, root) for s in sources]
    for s, st in zip(sources, stems):
        if not isinstance(s, PageRef):
            mine = Path(st + alto_suffix).resolve()
            if mine.parent == Path(s).resolve().parent and mine.exists() and mine.stem == Path(s).stem:
                raise ValueError(f"{mine} exists beside its page image: writing ALTO there would replace it "
                                 "(another --outdir or --alto-suffix)")
    clash = _clashes(stems, alto_suffix)
    if clash:
        raise ValueError(f"{len(clash)} pages' output files would overwrite another's (e.g. {clash[0]})"
                         + ("; give --input-root" if root is None else ""))


def _out(stem: str, ext: str) -> Path:
    return Path(stem + ext)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _loc_alto(source: Path):
    from newspaper_ocr.ndnp import is_alto
    for x in sorted(source.parent.glob(source.stem + ".*")):
        if x.suffix.lower() == ".xml" and x.stem == source.stem and is_alto(x):
            return x
    return None


@dataclass
class Summary:
    counts: Counter = field(default_factory=Counter)
    seconds: float = 0.0
    regions: int = 0
    dup_tokens: int = 0

    @property
    def errors(self) -> int:
        return self.counts["error"]


def run(sources, outdir, profile: Profile, url: str = "http://localhost:8000/v1", *, input_root=None,
        skip_existing: bool = False, log_path=None, shard: tuple[int, int] | None = None, pages_in_flight: int = 64,
        workers: int = 4, words="auto", reader=None, detector=None, on_page=None, image_source: str = "",
        gpu_threads: int = 2, pages_per_batch: int | None = None, finish_workers: int = 0,
        doctr_workers: int = 0, detect_workers: int = 1, finish_queue: int = 128,
        doctr_gpu_fraction: float | None = None, crops=None, parquet=None,
        alto_suffix: str = ".alto.xml", measure_workers: int = 2) -> Summary:
    """Run *profile* over the page images *sources* (see the module docstring).

    *words* is the word detector (``"auto"``: :class:`~newspaper_ocr.word_geometry.DoctrWords` with the profile's
    models; None: no word positions).  *reader* defaults to a :class:`~.reader.ServerReader` at *url* with the
    profile's settings.  With ``workers=0`` layout runs in this process (with *detector*, if given).
    *image_source* is prefixed to each page's path for the site JSON's ``image_source`` (e.g. ``hf://user/repo/``).

    Pages stream: up to *pages_in_flight* pages are between layout and written files at once; a page's crops are
    sent the moment its layout (and, with ``scale="auto"``, its word detection) is done, and the page is finished
    when its own crops are back, so the server's queue stays full.  docTR work (word detection for the scale, word
    placement and the files) runs in *gpu_threads* threads, the scale's first.  The run stops (raising
    :class:`~.reader.ServerFailing`) when over the reader's ``max_error_share`` of the last 500 regions' reads failed
    (from 20 on); a page none of whose reads succeeded gets no files.
    Log records come in the order pages finish, with each stage's seconds (``layout_s``, ``detect_wait_s``,
    ``detect_s``, ``read_wait_s``, ``read_s``, ``finish_wait_s``, ``finish_s``) and the requests in flight when its
    reads came back.  With *finish_workers*, word placement and the files run in that many processes (word detection
    stays on this process's GPU, over all the page's regions), so their Python work doesn't hold up sending requests.
    With *doctr_workers*, docTR runs in that many processes, each with its own model (capped at
    *doctr_gpu_fraction* of the GPU's memory): each finishes pages whole (word detection, placement, files), and with
    ``scale="auto"`` *detect_workers* more processes detect pages' words before reading.  A page holds one of
    *pages_in_flight* slots while it is read, and then one of *finish_queue* while it waits to be finished, so pages
    waiting for docTR don't stop new pages being read.  (*pages_per_batch* is the old name of *pages_in_flight*.)

    *parquet* reads pages from Hugging Face image shards instead of files (a struct column ``image`` of ``bytes`` and
    ``path``; the path names the outputs and is the ``page_path``); *shard* then picks among the files.
    *alto_suffix* names the ALTO files (``.xml`` for the Dangerous Press site).
    """
    import itertools
    import queue
    from collections import deque
    from newspaper_ocr.batch import shard_inputs
    from newspaper_ocr.scheme.reader import ServerFailing, ServerReader
    if pages_per_batch is not None:
        pages_in_flight = 2 * pages_per_batch
    t_start = time.monotonic()
    outdir = Path(outdir)
    root = Path(input_root) if input_root is not None else None
    mine = None                                            # crop-shard or parquet pages: [(image path or None, rel)]
    if parquet is not None:                                # pages held in parquet image shards
        parquet = [Path(x) for x in parquet]
        clash = _clashes([_rel_stem(r, outdir) for r in parquet_rels(parquet)], alto_suffix)
        if clash:
            raise ValueError(f"{len(clash)} pages' output files would overwrite another's (e.g. {clash[0]})")
        parquet = [Path(x) for x in shard_inputs([str(x) for x in parquet], shard)]
        mine = [(None, r) for r in parquet_rels(parquet)]
        sources = [r for _, r in mine]
    elif crops is not None:                                  # pages laid out already, in crop shards
        crops = list(crops)
        every = _shard_sources([Path(c) for c in crops], root)
        clash = _clashes([_rel_stem(rel, outdir) for _, rel in every], alto_suffix)   # every shard, before sharding
        if clash:
            raise ValueError(f"{len(clash)} pages' output files would overwrite another's (e.g. {clash[0]})")
        crops = [Path(c) for c in shard_inputs([str(c) for c in crops], shard)]
        mine = _shard_sources(crops, root)
        sources = [src for src, _ in mine]
        for src, rel in mine:                              # never over a page image's own ALTO
            out = Path(_rel_stem(rel, outdir) + alto_suffix).resolve()
            if out.exists() and out.parent == src.resolve().parent and out.stem == src.stem:
                raise ValueError(f"{out} exists beside its page image: writing ALTO there would replace it")
    else:
        sources = list(sources)
        _check_names(sources, outdir, root, alto_suffix)   # over every page, not just this shard's
        sources = [Path(s) for s in shard_inputs(sources, shard)]
    if profile.duplicates == "detected" and words is None:
        raise ValueError('duplicates="detected" needs the word detector (not --no-words)')
    auto = profile.scale == "auto"
    if auto and words is None:
        raise ValueError('scale="auto" needs the word detector (not --no-words)')
    summary = Summary()
    if skip_existing and mine is not None:                 # shard pages: by their rel (their output names)
        left = [(src, rel) for src, rel in mine if not _out(_rel_stem(rel, outdir), ".json").exists()]
        summary.counts["skipped"] += len(mine) - len(left)
        mine, sources = left, [src if src is not None else rel for src, rel in left]
    elif skip_existing:
        todo = [s for s in sources if not _out(out_stem(s, outdir, root), ".json").exists()]
        summary.counts["skipped"] += len(sources) - len(todo)
        sources = todo
    if reader is None:
        reader = ServerReader(url, model=profile.model, prompt=profile.prompt, scale=1 if auto else profile.scale,
                              band=profile.band,
                              overlap=profile.overlap, small=profile.small, small_overlap=profile.small_overlap,
                              concurrency=profile.concurrency)
    if words == "auto":
        from newspaper_ocr.word_geometry import DoctrWords
        words = DoctrWords(det_arch=profile.det_arch, reco_arch=profile.reco_arch, scope=profile.word_scope)
    if finish_workers and doctr_workers:
        raise ValueError("finish_workers and doctr_workers are alternatives: give one")
    if words is not None and not isinstance(words, _OomRetry):
        words = _OomRetry(words)
    if sources and words is not None and hasattr(words, "_load") and not doctr_workers:
        words._load()                                      # loaded once, before several threads use it
    if log_path:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "a", encoding="utf-8") if log_path else None
    lock = threading.Lock()
    closed = [False]

    def record(rec):
        with lock:
            if closed[0]:                                  # a page finishing after the run stopped
                return
            summary.counts[rec["status"]] += 1
            if log:
                log.write(json.dumps(rec) + "\n")
                log.flush()
        if on_page:
            on_page(rec)

    todo = {rel for _, rel in mine} if mine is not None else None

    def prepared_pages():
        if parquet is not None:
            if todo:
                yield from _layout_pages(parquet_pages(parquet, todo), profile, workers, detector, stop,
                                         measure_workers=measure_workers)
            return
        if crops is not None:                              # skip_existing applies to shard pages too
            if not todo:
                return
            pending = (p for p in _shard_pages(crops, profile, root) if p.rel in todo)
            if _shards_without_crops(crops):               # regions-only shards: crops cut in workers
                yield from _layout_pages(pending, profile, workers, None, stop, fn=_cut_if_needed)
            else:
                yield from pending
            return
        yield from _layout_pages(sources, profile, workers, detector, stop, measure_workers=measure_workers)

    slots = threading.Semaphore(pages_in_flight)           # pages being read (or waiting to be)
    finishing = threading.Semaphore(finish_queue)          # pages read, waiting for or in finishing
    cond = threading.Condition()
    in_flight = [0]
    stop, failure = threading.Event(), []
    recent = deque(maxlen=500)                             # the last regions' reads: failed or not
    tasks = queue.PriorityQueue()                          # docTR work: (priority, n, kind, page, reads)
    order = itertools.count()
    ex = ThreadPoolExecutor(max(1, reader.concurrency))    # the requests
    pages = ThreadPoolExecutor(pages_in_flight)            # a thread per page waiting on its reads

    def release_read(p):
        if not p.times.get("_read_released"):
            p.times["_read_released"] = True
            slots.release()

    def leave(p):
        """The page is done, whatever happened: its slots back, once."""
        release_read(p)
        if p.times.get("_finishing") and not p.times.get("_finish_released"):
            p.times["_finish_released"] = True
            finishing.release()
        with cond:
            in_flight[0] -= 1
            cond.notify_all()

    def to_finishing(p) -> bool:
        """Move a read page from a reading slot to a finishing one (waits while finishing is full); False when
        the run stopped meanwhile."""
        while not finishing.acquire(timeout=0.5):
            if stop.is_set():
                return False
        p.times["_finishing"] = True
        release_read(p)
        return True

    def fatal(e):
        failure.append(e)
        stop.set()

    def read_page(p):
        handed = False                                     # passed on to a gpu thread, which then leaves for it
        try:
            p.times["read_start"] = time.monotonic()
            try:
                reads = reader.read_all([c.jpeg for c in p.crops], ex, [p.scale] * len(p.crops) if auto else None,
                                        max_error_share=1.0)
                p.times["read_end"] = time.monotonic()
                p.times["requests_in_flight"] = getattr(reader, "in_flight", None)
            except Exception as e:  # noqa: BLE001
                record(dict(source=str(p.source), status="error", stage="read", error=f"{type(e).__name__}: {e}"))
                return
            with lock:                                     # region by region: a crossing isn't averaged away
                for r in reads:
                    recent.append(r.failed)
                    if len(recent) >= 20 and sum(recent) > reader.max_error_share * len(recent):
                        fatal(ServerFailing(f"{sum(recent)} of the last {len(recent)} regions' reads failed "
                                            f"(> {reader.max_error_share:.0%})"))
                        return
            if reads and all(r.failed for r in reads):     # nothing read: no files (a rerun reads it again)
                record(dict(source=str(p.source), status="error", stage="read", error="every read failed"))
                return
            if not to_finishing(p):
                return
            if doctr_pool is not None:                     # docTR, placement and files in a docTR process
                for c in p.crops:
                    c.jpeg = b""
                p.times["finish_queued"] = time.monotonic()
                fut = doctr_pool.submit(_finish_with_words, p, reads, profile, outdir, root, image_source,
                                        alto_suffix)
                fut.add_done_callback(lambda f, p=p: _done_remote(f, p))
            else:
                tasks.put((1, next(order), "finish", p, reads))
            handed = True
        except BaseException as e:  # noqa: BLE001 - a broken log or callback: stop, don't hang
            fatal(e)
        finally:
            if not handed:
                leave(p)

    import multiprocessing
    spawn = multiprocessing.get_context("spawn")
    finish_pool = ProcessPoolExecutor(finish_workers, mp_context=spawn) if finish_workers else None
    doctr_pool = detect_pool = None
    if doctr_workers:
        doctr_pool = ProcessPoolExecutor(doctr_workers, mp_context=spawn, initializer=_init_words,
                                         initargs=(words, profile, doctr_gpu_fraction))
        if auto:
            detect_pool = ProcessPoolExecutor(max(1, detect_workers), mp_context=spawn, initializer=_init_words,
                                              initargs=(words, profile, doctr_gpu_fraction))

    def _detected(f, p):
        """A page's words from a detect process: its scale, then its reading."""
        handed = False
        try:
            if stop.is_set():
                return
            try:
                p.words = f.result()
                p.scale = profile.scale_for([d.y1 - d.y0 for d in p.words if len(d.text) >= 3])
            except Exception as e:  # noqa: BLE001 - one bad page must not end the run
                record(dict(source=str(p.source), status="error", stage="words", error=f"{type(e).__name__}: {e}"))
                return
            p.times["detect_end"] = time.monotonic()
            pages.submit(read_page, p)
            handed = True
        except BaseException as e:  # noqa: BLE001
            fatal(e)
        finally:
            if not handed:
                leave(p)

    def take(rec):
        """A finished page's record: its counts to the summary, then the log."""
        with _SUMMARY:
            summary.regions += rec.pop("_regions", 0)
            summary.dup_tokens += rec.get("dup_tokens", 0) if rec["status"] == "ok" else 0
        record(rec)

    def _done_remote(f, p):
        try:
            if not f.cancelled():
                take(f.result())
        except BaseException as e:  # noqa: BLE001
            fatal(e)
        finally:
            leave(p)

    def gpu_worker():
        while True:
            _, _, kind, p, reads = tasks.get()
            if kind == "quit":
                return
            handed = False
            try:
                if stop.is_set():
                    continue
                if kind == "scale":
                    p.times["detect_start"] = time.monotonic()
                    try:                                   # the page's words, before reading: their height sets it
                        boxes = [(g.bbox.x0, g.bbox.y0, g.bbox.x1, g.bbox.y1) for a in p.articles for g in a]
                        p.words = words(load_page(p.source, profile), regions=boxes, outside=False) if boxes else []
                        p.scale = profile.scale_for([d.y1 - d.y0 for d in p.words if len(d.text) >= 3])
                    except Exception as e:  # noqa: BLE001 - one bad page must not end the run
                        record(dict(source=str(p.source), status="error", stage="words",
                                    error=f"{type(e).__name__}: {e}"))
                        continue
                    p.times["detect_end"] = time.monotonic()
                    pages.submit(read_page, p)
                    handed = True
                elif finish_pool is not None:              # placement and files in another process (no GIL here)
                    p.times["finish_start"] = time.monotonic()
                    if words is not None and p.words is None:
                        try:
                            boxes = [(g.bbox.x0, g.bbox.y0, g.bbox.x1, g.bbox.y1) for a in p.articles for g in a]
                            p.words = (words(load_page(p.source, profile), regions=boxes, outside=False)
                                       if boxes else [])
                        except Exception as e:  # noqa: BLE001 - one bad page must not end the run
                            take(dict(source=str(p.source), status="error", stage="outputs",
                                      error=f"{type(e).__name__}: {e}", **_stage_times(p.times, p.seconds,
                                                                                      time.monotonic())))
                            continue
                    for c in p.crops:
                        c.jpeg = b""                       # read already: not sent to the process
                    fut = finish_pool.submit(_finish_page, p, reads, profile, outdir, root, None, image_source,
                                             alto_suffix)
                    fut.add_done_callback(lambda f, p=p: _done_remote(f, p))
                    handed = True
                else:
                    p.times["finish_start"] = time.monotonic()
                    take(_finish_page(p, reads, profile, outdir, root, words, image_source, alto_suffix))
            except BaseException as e:  # noqa: BLE001 - this thread must keep going, and the run must not hang
                fatal(e)
            finally:
                if not handed:
                    leave(p)

    gpus = [threading.Thread(target=gpu_worker, daemon=True) for _ in range(max(1, gpu_threads))]
    for t in gpus:
        t.start()
    gen = prepared_pages()

    def shut(wait: bool):
        for _ in gpus:
            tasks.put((9, next(order), "quit", None, None))
        if wait:
            for t in gpus:
                t.join()
        for pool in (finish_pool, doctr_pool, detect_pool):
            if pool is not None:
                pool.shutdown(wait=wait, cancel_futures=not wait)
        pages.shutdown(wait=wait, cancel_futures=not wait)
        ex.shutdown(wait=wait, cancel_futures=not wait)
        with lock:
            closed[0] = True
            if log:
                log.close()

    try:
        for p in gen:
            while not slots.acquire(timeout=0.5):
                if stop.is_set():
                    break
            if stop.is_set():
                break
            with cond:
                in_flight[0] += 1
            p.times["in"] = time.monotonic()
            if p.error:
                record(dict(source=str(p.source), status="error", stage="layout", error=p.error,
                            seconds=round(p.seconds, 2)))
                leave(p)
            elif auto and p.text_height is not None:      # measured at layout: no docTR pass before reading
                h = p.text_height
                p.scale = profile.scale_for([] if h != h else [h])     # NaN: measured, no words found
                pages.submit(read_page, p)
            elif auto and detect_pool is not None:        # (crop shards from before heights were measured)
                p.times["detect_start"] = time.monotonic()
                boxes = [(g.bbox.x0, g.bbox.y0, g.bbox.x1, g.bbox.y1) for a in p.articles for g in a]
                fut = detect_pool.submit(_detect_words, p.source, boxes, profile)
                fut.add_done_callback(lambda f, p=p: _detected(f, p))
            elif auto:
                tasks.put((0, next(order), "scale", p, None))
            else:
                p.scale = profile.scale
                pages.submit(read_page, p)
        with cond:
            while in_flight[0] and not stop.is_set():
                cond.wait(0.5)
        if failure:
            raise failure[0]
    except BaseException:
        # a dead server (ServerFailing) or an interrupt: stop now, without waiting for queued reads or layout
        # (requests already sent finish in their threads, within the reader's timeout)
        stop.set()
        gen.close()
        shut(wait=False)
        raise
    shut(wait=True)
    summary.seconds = time.monotonic() - t_start
    return summary


_WORDS = None


def _init_words(words, profile: Profile, fraction):
    """A docTR process: its own word detector (*words*, or the profile's DoctrWords for "auto"), loaded once."""
    global _WORDS
    if fraction:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.set_per_process_memory_fraction(fraction)
        except ImportError:
            pass
    if words == "auto":
        from newspaper_ocr.word_geometry import DoctrWords
        words = DoctrWords(det_arch=profile.det_arch, reco_arch=profile.reco_arch, scope=profile.word_scope)
    _WORDS = words if words is None or isinstance(words, _OomRetry) else _OomRetry(words)
    if _WORDS is not None and hasattr(_WORDS, "_load"):
        _WORDS._load()


def _detect_words(source, boxes, profile: Profile):
    """A page's detected words inside *boxes* (in a docTR process)."""
    return _WORDS(load_page(source, profile), regions=boxes, outside=False) if boxes else []


def _finish_with_words(p, reads, profile, outdir, root, image_source="", alto_suffix=".alto.xml"):
    """A read page finished whole in a docTR process: its words (over all its regions, unless detected already),
    then :func:`_finish_page`."""
    p.times["finish_start"] = time.monotonic()
    if _WORDS is not None and p.words is None:
        try:
            boxes = [(g.bbox.x0, g.bbox.y0, g.bbox.x1, g.bbox.y1) for a in p.articles for g in a]
            p.words = _WORDS(load_page(p.source, profile), regions=boxes, outside=False) if boxes else []
        except Exception as e:  # noqa: BLE001
            return dict(source=str(p.source), status="error", stage="outputs", error=f"{type(e).__name__}: {e}",
                        **_stage_times(p.times, p.seconds, time.monotonic()))
    return _finish_page(p, reads, profile, outdir, root, None, image_source, alto_suffix)


def _finish_page(p, mine, profile, outdir, root, words, image_source="", alto_suffix=".alto.xml"):
    """A read page: duplicates, word positions and files; returns its log record (``_regions``: for the summary).
    Runs in a gpu thread, or in a process (then *words* is None and the page's words come detected, in p.words)."""
    from newspaper_ocr.scheme.duplicates import alto_census, remove_duplicates
    from newspaper_ocr.scheme.outputs import page_outputs
    auto = profile.scale == "auto"
    t0 = time.monotonic()
    stem = _rel_stem(p.rel, outdir) if p.rel is not None else out_stem(p.source, outdir, root)
    p.times.setdefault("finish_start", t0)
    try:
        by_key = {(c.article, c.box): r for c, r in zip(p.crops, mine)}
        dup = 0
        img = load_page(p.source, profile)
        page_words = words
        if p.words is None and words is not None and profile.duplicates == "detected":
            # the census needs every region's words: found once here and reused for placement
            boxes = [(g.bbox.x0, g.bbox.y0, g.bbox.x1, g.bbox.y1) for a in p.articles for g in a]
            p.words = words(img, regions=boxes, outside=False) if boxes else []
        if p.words is not None:                        # found already: the regions' words, reused
            def page_words(image, regions=None, outside=False, _w=p.words):
                # inside a region as DoctrWords keeps a word for it (3 px of tolerance)
                return [d for d in _w if any(r[0] - 3 <= (d.x0 + d.x1) / 2 <= r[2] + 3
                                             and r[1] - 3 <= (d.y0 + d.y1) / 2 <= r[3] + 3 for r in regions or [])]
        if profile.markup == "plain":                  # GLM's markdown and LaTeX to plain text, as the page command
            from newspaper_ocr.markup import to_plain
            for r in by_key.values():
                new = to_plain(r.text or "", strict=True).strip()
                if new != (r.text or "").strip():
                    r.raw_text = getattr(r, "raw_text", None) or r.text
                    r.fixes = list(getattr(r, "fixes", None) or []) + ["plain"]
                    r.text = new
        if profile.foreign_scripts != "none":          # the page command's foreign-script policy
            from newspaper_ocr.scheme.fixes import foreign_fixes
            for kk, (new, fix) in foreign_fixes({kk: r.text for kk, r in by_key.items()},
                                                profile.foreign_scripts).items():
                r = by_key[kk]
                r.raw_text = getattr(r, "raw_text", None) or r.text
                r.fixes = list(getattr(r, "fixes", None) or []) + [fix]
                r.text = new
        census = None
        if (profile.duplicates == "loc" and not isinstance(p.source, PageRef)
                and (alto := _loc_alto(p.source)) is not None):
            census = alto_census(alto.read_bytes(), *p.size)
        elif profile.duplicates == "detected" and page_words is not None:
            from newspaper_ocr.scheme.duplicates import detected_census
            boxes = [(g.bbox.x0, g.bbox.y0, g.bbox.x1, g.bbox.y1) for a in p.articles for g in a]
            census = detected_census(page_words(img, regions=boxes, outside=False))
        if census:
            texts, found = remove_duplicates(p.articles, {kk: r.text for kk, r in by_key.items()}, census)
            removed = Counter()
            for x in found["runs"]:
                removed[x["key"]] += x["tokens"]
            for kk, r in by_key.items():
                if texts[kk] != r.text:                     # the raw read survives; the fix is named
                    r.raw_text = getattr(r, "raw_text", None) or r.text
                    r.fixes = list(getattr(r, "fixes", None) or []) + [f"duplicates:n={removed[kk]}"]
                r.text = texts[kk]
            dup = sum(x["tokens"] for x in found["runs"])
        if profile.trim_spill:                         # a heading's spill of the line below it
            from newspaper_ocr.scheme.fixes import find_spills, trim_tail
            keys = [(ai, bi) for ai, art in enumerate(p.articles) for bi in range(len(art))]
            regs = [dict(label=g.label, bbox=(g.bbox.x0, g.bbox.y0, g.bbox.x1, g.bbox.y1),
                         text=(getattr(by_key.get(k), "text", "") or "").strip())
                    for k, g in zip(keys, (g for art in p.articles for g in art))]
            for i, k in find_spills(regs).items():
                r = by_key[keys[i]]
                r.raw_text = getattr(r, "raw_text", None) or regs[i]["text"]   # the raw read survives (the first)
                r.fixes = list(getattr(r, "fixes", None) or []) + [f"spill_trim:k={k}"]
                r.text = trim_tail(regs[i]["text"], k)
        rel = Path(stem).relative_to(outdir).as_posix()
        page_path = (p.rel if p.rel is not None else p.source.name if root is None
                     else Path(p.source).resolve().relative_to(root.resolve()).as_posix())
        out = page_outputs(img, p.articles, by_key, page_words,
                           article_ids=[f"{rel}/a{i}" for i in range(len(p.articles))],
                           page_path=page_path, image_source=image_source + page_path if image_source else "",
                           pipeline=dict(profile.pipeline(), **({"crop_scale": p.scale} if auto else {})),
                           file_name=p.source.name,
                           alto_settings=profile.alto_settings(p.scale), describe=profile.blank_descriptions,
                           messages=profile.messages)
        _out(stem, ".json").unlink(missing_ok=True)     # the page isn't done until its new files all are
        _write(_out(stem, ".words.json"), json.dumps(out["words"], ensure_ascii=False, separators=(",", ":")))
        _write(_out(stem, alto_suffix), out["alto"])
        _write(_out(stem, ".json"), json.dumps(out["json"], ensure_ascii=False))
        regs = out["json"]["regions"]
        flags = Counter(f for r in regs for f in r.get("flags", []))
        rec = dict(source=str(p.source), output=str(_out(stem, ".json")), status="ok",
                   seconds=round(p.seconds + time.monotonic() - t0, 2), regions=len(regs),
                   articles=len(p.articles), words=sum(out["sources"].values()), dup_tokens=dup, scale=p.scale,
                   errors=sum(r["status"] == "error" for r in regs),
                   implausible=sum(r["status"] == "implausible" for r in regs), flags=dict(flags), _regions=len(regs))
    except Exception as e:  # noqa: BLE001
        return dict(source=str(p.source), status="error", stage="outputs", error=f"{type(e).__name__}: {e}",
                    traceback="".join(traceback.format_exception(type(e), e, e.__traceback__))[-2000:],
                    **_stage_times(p.times, p.seconds, time.monotonic()))
    rec.update(_stage_times(p.times, p.seconds, time.monotonic()))
    return rec


def _stage_times(t: dict, layout_s: float, end: float) -> dict:
    """Seconds in each stage, from a page's monotonic marks (absent stages left out)."""
    out = dict(layout_s=round(layout_s, 2))
    gap = lambda a, b: round(t[b] - t[a], 2) if a in t and b in t else None
    ready = "detect_end" if "detect_end" in t else "in"
    for k, v in dict(detect_wait_s=gap("in", "detect_start"), detect_s=gap("detect_start", "detect_end"),
                     read_wait_s=gap(ready, "read_start"), read_s=gap("read_start", "read_end"),
                     finish_wait_s=gap("read_end", "finish_start")).items():
        if v is not None:
            out[k] = v
    if "finish_start" in t:
        out["finish_s"] = round(end - t["finish_start"], 2)
    if t.get("requests_in_flight") is not None:
        out["requests_in_flight"] = t["requests_in_flight"]
    return out
