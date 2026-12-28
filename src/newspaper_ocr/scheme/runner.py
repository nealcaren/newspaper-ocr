"""Run the scheme over many pages on a GPU server: ``newspaper-ocr scheme PAGES... --outdir OUT`` (or :func:`run`).

The OCR model runs in its own server (``vllm serve``, the command :meth:`Profile.vllm_command
<newspaper_ocr.scheme.profile.Profile.vllm_command>` prints), which batches requests continuously; this side keeps a
few hundred requests in flight across many pages so the GPU never waits on one page's CPU work:

1. **Layout and crops** (CPU, *workers* processes): AS YOLO with boxes kept, American Stories articles, one grey crop
   per region with the article's own headlines masked (:mod:`.articles`).
2. **Reading** (the server): the crops of *pages_per_batch* pages at once (:mod:`.reader`), while the previous batch's
   files are written.
3. **Duplicates**: with ``duplicates="loc"``, text read twice through overlapping boxes is removed against the LoC
   ALTO beside the image (``<stem>.xml``), where there is one (:mod:`.duplicates`).
4. **Files** (:mod:`.outputs`): ``<stem>.json`` (site page JSON, written last: a page is done when it exists),
   ``<stem>.words.json`` (viewer word boxes) and ``<stem>.alto.xml`` (pixel ALTO), at the image's path below
   *input_root* under *outdir*; docTR word positions on the GPU.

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
        regions = A.layout(img, detector)
        for g in regions:                                  # not sent back between processes
            g.image = None
        arts = A.group_as(regions, ads=profile.ads, reach=profile.reach)
        crops = A.crops(img, arts, pad=profile.pad, mask=profile.mask)
        for c in crops:
            c.region = None
        return Prepared(Path(source), img.size, arts, crops, time.monotonic() - t0)
    except Exception as e:  # noqa: BLE001 - one bad page must not end the run
        return Prepared(Path(source), (0, 0), [], [], time.monotonic() - t0, f"{type(e).__name__}: {e}")


def load_page(source, profile: Profile):
    """A page image in RGB: a JPEG 2000 at the profile's ``jp2_reduce`` (LoC's JP2s at reduce 1, ~3,850 px tall, are
    the size as-reocr read the 1865-1890 pages at); other images as they are.  Every output is in this image's px."""
    from PIL import Image
    with Image.open(source) as im:
        if im.format == "JPEG2000" and profile.jp2_reduce:
            im.reduce = profile.jp2_reduce
        return im.convert("RGB")


def out_stem(source: Path, outdir: Path, input_root: Path | None) -> str:
    """The output path of a page, without extension: its path below *input_root* (or its name) without the image's
    extension (only the last one: page.001.jp2 -> page.001)."""
    rel = Path(source).resolve().relative_to(Path(input_root).resolve()) if input_root is not None else Path(Path(source).name)
    return str(Path(outdir) / rel.parent / rel.name[: len(rel.name) - len(rel.suffix)])


def _check_names(sources, outdir, root) -> None:
    """Refuse pages whose files would overwrite each other's: the same name (in the same folder below *root*), or one
    page's stem plus ``.words``/``.alto`` being another's (``page.png`` and ``page.words.png``)."""
    stems = Counter(out_stem(s, outdir, root) for s in sources)
    clash = [st for st, n in stems.items() if n > 1]
    clash += [st for st in stems if st + ".words" in stems or st + ".alto" in stems]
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
        skip_existing: bool = False, log_path=None, shard: tuple[int, int] | None = None, pages_per_batch: int = 32,
        workers: int = 4, words="auto", reader=None, detector=None, on_page=None, image_source: str = "") -> Summary:
    """Run *profile* over the page images *sources* (see the module docstring).

    *words* is the word detector (``"auto"``: :class:`~newspaper_ocr.word_geometry.DoctrWords` with the profile's
    models; None: no word positions).  *reader* defaults to a :class:`~.reader.ServerReader` at *url* with the
    profile's settings.  With ``workers=0`` layout runs in this process (with *detector*, if given).
    *image_source* is prefixed to each page's path for the site JSON's ``image_source`` (e.g. ``hf://user/repo/``).
    """
    from newspaper_ocr.batch import shard_inputs
    from newspaper_ocr.scheme.reader import ServerReader
    t_start = time.monotonic()
    outdir = Path(outdir)
    root = Path(input_root) if input_root is not None else None
    sources = list(sources)
    _check_names(sources, outdir, root)                    # over every page, not just this shard's
    sources = [Path(s) for s in shard_inputs(sources, shard)]
    if profile.duplicates == "detected" and words is None:
        raise ValueError('duplicates="detected" needs the word detector (not --no-words)')
    auto = profile.scale == "auto"
    if auto and words is None:
        raise ValueError('scale="auto" needs the word detector (not --no-words)')
    summary = Summary()
    if skip_existing:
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
    if log_path:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "a", encoding="utf-8") if log_path else None
    lock = threading.Lock()

    def record(rec):
        with lock:
            summary.counts[rec["status"]] += 1
            if log:
                log.write(json.dumps(rec) + "\n")
                log.flush()
        if on_page:
            on_page(rec)

    def prepared_pages():
        if workers == 0:
            for s in sources:
                yield prepare(s, profile, detector)
            return
        # a bounded window of pages in layout: finished pages hold their crops until they're read
        from collections import deque
        window = max(2 * pages_per_batch, 2 * workers)
        pool = ProcessPoolExecutor(workers)
        futs, finished = deque(), False
        try:
            for s in sources:
                futs.append(pool.submit(prepare, s, profile))
                if len(futs) >= window:
                    yield futs.popleft().result()
            while futs:
                yield futs.popleft().result()
            finished = True
        finally:                                           # stopped early: don't wait for the pages still in layout
            pool.shutdown(wait=finished, cancel_futures=True)

    def batches():
        cur = []
        for p in prepared_pages():
            if p.error:
                record(dict(source=str(p.source), status="error", stage="layout", error=p.error,
                            seconds=round(p.seconds, 2)))
                continue
            cur.append(p)
            if len(cur) >= pages_per_batch:
                yield cur
                cur = []
        if cur:
            yield cur

    ex, one = ThreadPoolExecutor(max(1, reader.concurrency)), ThreadPoolExecutor(1)
    gen = batches()
    try:
        pending = None                                     # (batch, future of its reads)
        for batch in gen:
            kept = []
            for p in batch:
                if not auto:
                    p.scale = profile.scale
                    kept.append(p)
                    continue
                try:                                       # the page's words, before reading: their height sets it
                    boxes = [(g.bbox.x0, g.bbox.y0, g.bbox.x1, g.bbox.y1) for a in p.articles for g in a]
                    p.words = words(load_page(p.source, profile), regions=boxes, outside=False) if boxes else []
                    p.scale = profile.scale_for([d.y1 - d.y0 for d in p.words if len(d.text) >= 3])
                    kept.append(p)
                except Exception as e:  # noqa: BLE001 - one bad page must not end the run
                    record(dict(source=str(p.source), status="error", stage="words", error=f"{type(e).__name__}: {e}"))
            batch = kept
            if not batch:
                continue
            crops = [c.jpeg for p in batch for c in p.crops]
            fut = (one.submit(reader.read_all, crops, ex, [p.scale for p in batch for _ in p.crops]) if auto
                   else one.submit(reader.read_all, crops, ex))
            if pending is not None:
                _finish(*pending, profile, outdir, root, words, record, summary, image_source)
            pending = (batch, fut)
        if pending is not None:
            _finish(*pending, profile, outdir, root, words, record, summary, image_source)
    except BaseException:
        # a dead server (ServerFailing) or an interrupt: stop now, without waiting for queued reads or layout
        # (requests already sent finish in their threads, within the reader's timeout)
        one.shutdown(wait=False, cancel_futures=True)
        ex.shutdown(wait=False, cancel_futures=True)
        gen.close()
        if log:
            log.close()
        raise
    one.shutdown()
    ex.shutdown()
    if log:
        log.close()
    summary.seconds = time.monotonic() - t_start
    return summary


def _finish(batch, fut, profile, outdir, root, words, record, summary, image_source=""):
    auto = profile.scale == "auto"
    """A read batch's pages: duplicates, word positions and files (the batch's reads raise if the server failed)."""
    from PIL import Image
    from newspaper_ocr.scheme.duplicates import alto_census, remove_duplicates
    from newspaper_ocr.scheme.outputs import page_outputs
    reads = fut.result()
    k = 0
    for p in batch:
        t0 = time.monotonic()
        mine = reads[k:k + len(p.crops)]
        k += len(p.crops)
        stem = out_stem(p.source, outdir, root)
        try:
            by_key = {(c.article, c.box): r for c, r in zip(p.crops, mine)}
            dup = 0
            img = load_page(p.source, profile)
            page_words = words
            if p.words is not None:                        # found before reading: the regions' words, reused
                def page_words(image, regions=None, outside=False, _w=p.words):
                    # inside a region as DoctrWords keeps a word for it (3 px of tolerance)
                    return [d for d in _w if any(r[0] - 3 <= (d.x0 + d.x1) / 2 <= r[2] + 3
                                                 and r[1] - 3 <= (d.y0 + d.y1) / 2 <= r[3] + 3 for r in regions or [])]
            census = None
            if profile.duplicates == "loc" and (alto := _loc_alto(p.source)) is not None:
                census = alto_census(alto.read_bytes(), *p.size)
            elif profile.duplicates == "detected" and words is not None:
                from newspaper_ocr.scheme.duplicates import detected_census
                boxes = [(g.bbox.x0, g.bbox.y0, g.bbox.x1, g.bbox.y1) for a in p.articles for g in a]
                census = detected_census(page_words(img, regions=boxes, outside=False))
            if census:
                texts, found = remove_duplicates(p.articles, {kk: r.text for kk, r in by_key.items()}, census)
                for kk, r in by_key.items():
                    r.text = texts[kk]
                dup = sum(x["tokens"] for x in found["runs"])
            rel = Path(stem).relative_to(outdir).as_posix()
            page_path = p.source.name if root is None else Path(p.source).resolve().relative_to(root.resolve()).as_posix()
            out = page_outputs(img, p.articles, by_key, page_words,
                               article_ids=[f"{rel}/a{i}" for i in range(len(p.articles))],
                               page_path=page_path, image_source=image_source + page_path if image_source else "",
                               pipeline=dict(profile.pipeline(), **({"crop_scale": p.scale} if auto else {})),
                               file_name=p.source.name,
                               alto_settings=profile.alto_settings(p.scale))
            _out(stem, ".json").unlink(missing_ok=True)     # the page isn't done until its new files all are
            _write(_out(stem, ".words.json"), json.dumps(out["words"], ensure_ascii=False, separators=(",", ":")))
            _write(_out(stem, ".alto.xml"), out["alto"])
            _write(_out(stem, ".json"), json.dumps(out["json"], ensure_ascii=False))
            regs = out["json"]["regions"]
            summary.regions += len(regs)
            summary.dup_tokens += dup
            flags = Counter(f for r in regs for f in r.get("flags", []))
            record(dict(source=str(p.source), output=str(_out(stem, ".json")), status="ok",
                        seconds=round(p.seconds + time.monotonic() - t0, 2), regions=len(regs),
                        articles=len(p.articles), words=sum(out["sources"].values()), dup_tokens=dup, scale=p.scale,
                        errors=sum(r["status"] == "error" for r in regs),
                        implausible=sum(r["status"] == "implausible" for r in regs), flags=dict(flags)))
        except Exception as e:  # noqa: BLE001
            record(dict(source=str(p.source), status="error", stage="outputs", error=f"{type(e).__name__}: {e}",
                        traceback="".join(traceback.format_exception(type(e), e, e.__traceback__))[-2000:]))
