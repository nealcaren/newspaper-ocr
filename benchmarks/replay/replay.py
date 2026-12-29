"""Record real pages once on a GPU, then replay them anywhere to see whether a change to the code changes their files.

Live reads differ a little from run to run (vLLM batches requests), so two runs can't be compared byte for byte.
Here everything the scheme gets from a model is saved: the layout, the reads and docTR's words.  A replay needs no
GPU, server, page images or downloads, and must write exactly the files that were saved with the recording.

    # on the GPU node, with the profile's server up
    python replay.py record e15/*.jp2 --input-root e15 --out rec/e15 --server http://localhost:8000/v1
    python replay.py record --from-parquet dp.parquet --scale 2 --duplicates off --out rec/dp47 --server ...
    # anywhere, on the code under test (PYTHONPATH=<checkout>/src)
    python replay.py check rec/e15 rec/dp47

``check`` writes the pages three ways and compares each with the recording, leaving out the time, the versions and the
settings: ``default`` (the profile), ``all_rules`` (with trim_spill and blank_descriptions on) and ``fixed`` (the
default files after ``fix_tree`` with every rule on).  It exits 1 and lists the files that differ.  It covers what
happens after reading; ``check --requests`` also replays the server's raw replies through the reader (bands, strips,
loops).  That needs ``full.parquet``, and the Pillow version of the recording, whose JPEGs the replies are kept by.

A recording is a folder: ``meta.json``, ``pages.parquet`` (layouts, with a key for each crop), ``reads.json.gz``,
``words.json.gz``, ``alto/`` (the LoC ALTO beside the images, if any), ``expected/``, and for ``--requests``
``replies.json.gz`` and ``full.parquet`` (the crops, ~1.5 MB a page: leave it out when sharing the rest).
"""
from __future__ import annotations

import argparse
import dataclasses
import gzip
import hashlib
import inspect
import json
import re
import shutil
import sys
import tempfile
import threading
from pathlib import Path

VARIANTS = {"default": {}, "all_rules": {"trim_spill": True, "blank_descriptions": True}}
FIX_RULES = ("trim", "describe", "foreign", "markup", "messages")


def _save(path: Path, data) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)


def _load(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def _sha(*parts: bytes) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(hashlib.sha256(p).digest())
    return h.hexdigest()[:24]


def _words_key(image, regions) -> str:
    return _sha(json.dumps([list(image.size), [[float(v) for v in r] for r in regions or []]]).encode())


class NotRecorded(KeyError):
    """The code under test asked a model for something the recording doesn't have."""


class Words:
    """docTR's words: from *detector*, saved as they come, or from the *saved* ones."""

    def __init__(self, saved: dict, detector=None):
        self.saved, self.detector = saved, detector

    def _load(self):
        if hasattr(self.detector, "_load"):
            self.detector._load()

    def __call__(self, image, regions=None, outside=False):
        from newspaper_ocr.word_geometry import DetWord
        k = _words_key(image, regions)
        if k not in self.saved:
            if self.detector is None:
                raise NotRecorded("words were asked for in other regions than when recorded")
            self.saved[k] = [dataclasses.asdict(w) for w in self.detector(image, regions=regions, outside=outside)]
        return [DetWord(**w) for w in self.saved[k]]


def recorded_replies(reader, replies: dict, live: bool):
    """*reader* with each request's reply kept in *replies*, by what was sent; without *live* only those are given.
    A request sent twice gets one reply, so the recording has one answer for it."""
    post, lock = reader._post, threading.Lock()

    def _post(body):
        k = _sha(json.dumps(body, sort_keys=True).encode())
        if k not in replies:
            if not live:
                raise NotRecorded("the reader sent a request that wasn't recorded")
            c = post(body)["choices"][0]
            with lock:
                replies.setdefault(k, [c["message"]["content"], c.get("finish_reason")])
        text, finish = replies[k]
        return {"choices": [{"message": {"content": text}, "finish_reason": finish}]}
    reader._post = _post
    return reader


class Reads:
    """Each page's reads: from *reader*, saved as they come, or the *saved* ones, by the keys in ``pages.parquet``."""
    max_error_share = 1.0

    def __init__(self, saved: dict, reader=None):
        self.saved, self.reader = saved, reader
        self.concurrency = reader.concurrency if reader is not None else 4

    def read_all(self, crops, executor=None, scales=None, max_error_share=None):
        from newspaper_ocr.scheme.reader import Read
        if not crops:
            return []
        if self.reader is None:
            k = crops[0].decode().split(":")[0]
        else:
            k = _sha(*crops)
            if k not in self.saved:
                self.saved[k] = [[r.text, r.flags] for r in self.reader.read_all(crops, executor, scales,
                                                                               max_error_share=max_error_share)]
        return [Read(t, list(f)) for t, f in self.saved[k]]


def _slim(full: Path, dest: Path) -> dict:
    """*full* without its images: each crop's JPEG replaced by the key of its read.  {rel: page size}."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    pf, sizes = pq.ParquetFile(full), {}
    with pq.ParquetWriter(dest, pf.schema_arrow) as w:
        for batch in pf.iter_batches(batch_size=16):
            rows = batch.to_pylist()
            for r in rows:
                sizes[r["rel"]] = [r["width"], r["height"]]
                crops = r["crops"] or []
                k = _sha(*(c["jpeg"] for c in crops))
                for i, c in enumerate(crops):
                    c["jpeg"] = f"{k}:{i}".encode()
                r.update(image=None, source=r["rel"])
            w.write_table(pa.Table.from_pylist(rows, schema=pf.schema_arrow))
    return sizes


def _masked(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    if path.name.endswith(".alto.xml"):
        for tag in ("softwareVersion", "processingStepSettings", "processingDateTime"):
            text = re.sub(rf"<{tag}>[^<]*</{tag}>", f"<{tag}>-</{tag}>", text)
    elif not path.name.endswith(".words.json"):
        doc = json.loads(text)
        doc.update(processed_at="-", pipeline="-")
        text = json.dumps(doc, ensure_ascii=False, indent=1)
    return text


def _write_all(shard: Path, outdir: Path, settings: dict, reader, words, input_root=None) -> list[str]:
    """The pages written each way under *outdir*, masked for comparison.  Returns the pages that failed (they get no
    files) and why."""
    failed = []
    from newspaper_ocr.scheme import fixes, runner
    from newspaper_ocr.scheme import profile as P
    for name, extra in VARIANTS.items():
        s = runner.run([], outdir / name, P.get("newsprint-2026", **settings, **extra), crops=[shard], reader=reader,
                       words=words, workers=0, input_root=input_root, log_path=outdir / f"{name}.log")
        log = outdir / f"{name}.log"
        if s.errors:
            failed += [f"{name}: {r['source']}: {r['error']}" for r in map(json.loads, log.read_text().splitlines())
                       if r["status"] == "error"]
        log.unlink(missing_ok=True)
    (outdir / "default").mkdir(exist_ok=True)                  # no page was written
    shutil.copytree(outdir / "default", outdir / "fixed")
    known = inspect.signature(fixes.fix_tree).parameters
    fixes.fix_tree(outdir / "fixed", **{r: True for r in FIX_RULES if r in known})
    for f in outdir.rglob("*"):
        if f.is_file():
            f.write_text(_masked(f), encoding="utf-8")
    return failed


def _live_reader(url, settings):
    from newspaper_ocr.scheme import profile as P
    from newspaper_ocr.scheme.reader import ServerReader
    p = P.get("newsprint-2026", **settings)
    return ServerReader(url, model=p.model, prompt=p.prompt, scale=1 if p.scale == "auto" else p.scale, band=p.band,
                        overlap=p.overlap, small=p.small, small_overlap=p.small_overlap, concurrency=p.concurrency)


def record(out, pages=(), *, parquet=None, input_root=None, url="http://localhost:8000/v1", settings=None, workers=4,
           detector=None, reader=None, words=None) -> dict:
    """Record *pages* (or the pages of *parquet* shards) into the new folder *out*; its ``meta.json``."""
    import PIL
    from newspaper_ocr.scheme import profile as P
    from newspaper_ocr.scheme import runner
    out, settings = Path(out), dict(settings or {})
    prof = P.get("newsprint-2026", **settings)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} isn't empty: record into a new folder")
    out.mkdir(parents=True, exist_ok=True)
    pages = [Path(p) for p in pages]
    counts = runner.write_crops(pages, out / "full.parquet", prof, input_root=input_root, workers=workers,
                                detector=detector, parquet=parquet, max_error_share=0)
    sizes = _slim(out / "full.parquet", out / "pages.parquet")
    (out / "alto").mkdir()
    for p in pages:
        alto = runner._loc_alto(p)
        if alto is not None:
            to = (out / "alto" / runner._page_rel(p, input_root)).with_suffix(".xml")
            to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(alto, to)
    if words is None:
        from newspaper_ocr.word_geometry import DoctrWords
        words = DoctrWords(det_arch=prof.det_arch, reco_arch=prof.reco_arch, scope=prof.word_scope)
    replies, reads, found = {}, {}, {}
    live = recorded_replies(reader or _live_reader(url, settings), replies, live=True)
    bad = _write_all(out / "full.parquet", out / "expected", settings, Reads(reads, live), Words(found, words), input_root)
    if bad:
        raise RuntimeError(f"{len(bad)} pages failed, so {out} is no recording; the first: {bad[0]}")
    _save(out / "replies.json.gz", replies)
    _save(out / "reads.json.gz", reads)
    _save(out / "words.json.gz", found)
    failed = sum(any(str(f).startswith("error") for f in fl) for page in reads.values() for _, fl in page)
    meta = dict(settings=settings, profile_version=prof.version, sizes=sizes, pages=counts["ok"],
                regions=sum(map(len, reads.values())), failed_reads=failed, pillow=PIL.__version__)
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def check(rec, requests: bool = False, keep=None) -> list[str]:
    """The files that differ from the recording *rec* when its pages are written by this code ([]: none).  *keep*: a
    new folder to leave the new files in."""
    from PIL import Image
    from newspaper_ocr.scheme import runner
    rec = Path(rec)
    meta = json.loads((rec / "meta.json").read_text(encoding="utf-8"))
    sizes = meta["sizes"]
    with tempfile.TemporaryDirectory() as tmp:
        new = Path(keep) if keep else Path(tmp) / "new"
        root = (rec / "alto").resolve()

        def blank(source, profile):                        # only the size is used: the words are recorded
            rel = source.rel if isinstance(source, runner.PageRef) else Path(source).resolve().relative_to(root).as_posix()
            return Image.new("RGB", tuple(sizes[rel]), "white")
        if requests:
            replies = _load(rec / "replies.json.gz")
            reader = Reads({}, recorded_replies(_live_reader("http://recorded", meta["settings"]), replies, live=False))
        else:
            reader = Reads(_load(rec / "reads.json.gz"))
        load_page, runner.load_page = runner.load_page, blank
        try:
            failed = _write_all(rec / ("full.parquet" if requests else "pages.parquet"), new, meta["settings"], reader,
                                Words(_load(rec / "words.json.gz")), root)
        finally:
            runner.load_page = load_page
        for f in failed[:5]:                               # e.g. words asked for in regions that had none before
            print("  page failed: " + f)
        old = {f.relative_to(rec / "expected").as_posix(): f for f in (rec / "expected").rglob("*") if f.is_file()}
        got = {f.relative_to(new).as_posix(): f for f in new.rglob("*") if f.is_file()}
        return sorted(k for k in old.keys() | got.keys()
                      if k not in old or k not in got or old[k].read_bytes() != got[k].read_bytes())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("pages", nargs="*")
    r.add_argument("--from-parquet", nargs="+", default=None)
    r.add_argument("--input-root", default=None)
    r.add_argument("--out", required=True)
    r.add_argument("--server", default="http://localhost:8000/v1")
    r.add_argument("--scale", type=int, default=1)
    r.add_argument("--duplicates", choices=("loc", "off"), default="loc")
    r.add_argument("--workers", type=int, default=4)
    c = sub.add_parser("check")
    c.add_argument("recordings", nargs="+")
    c.add_argument("--requests", action="store_true")
    c.add_argument("--keep", default=None, help="leave the new files here (one recording)")
    a = ap.parse_args(argv)
    if a.cmd == "record":
        if bool(a.pages) == bool(a.from_parquet):
            ap.error("give page images or --from-parquet")
        meta = record(a.out, a.pages, parquet=a.from_parquet, input_root=a.input_root, url=a.server,
                      settings=dict(scale=a.scale, duplicates=a.duplicates), workers=a.workers)
        print(f"{a.out}: {meta['pages']} pages, {meta['regions']} regions, {meta['failed_reads']} failed reads")
        a.recordings, a.requests, a.keep = [a.out], False, None
    elif a.keep and len(a.recordings) > 1:
        ap.error("--keep takes one recording")
    bad = 0
    for rec in a.recordings:
        diff = check(rec, a.requests, a.keep)
        print(f"{rec}: " + (f"{len(diff)} files differ" if diff else "every file is the same"))
        for f in diff[:40]:
            print("  " + f)
        bad += bool(diff)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
