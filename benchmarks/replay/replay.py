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
settings: ``default`` (the profile), ``all_rules`` (every rule on) and ``fixed`` (read with trim_spill and messages
off, then ``fix_tree`` with every rule on).  It exits 1 and lists the files that differ; after a change of
output that was meant, ``check --update`` makes the new files the expected ones, with no GPU.  It covers what
happens after reading; ``check --requests`` also replays the server's raw replies through the reader (bands, strips,
loops).  That needs ``full.parquet``, and the Pillow version of the recording, whose JPEGs the replies are kept by.

A recording is a folder: ``meta.json``, ``pages.parquet`` (layouts, with a key for each crop), ``reads.json.gz``,
``words.json.gz`` and ``calls.json.gz`` (the regions they were asked for),
``alto/`` (the LoC ALTO beside the images, if any), ``expected/``, and for ``--requests``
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

#: How the pages are written; "fixed" is then put through ``fix_tree``, so its run leaves those rules' work to it.
VARIANTS = {"default": {}, "all_rules": {"trim_spill": True, "messages": True, "blank_descriptions": True},
            "fixed": {"trim_spill": False, "messages": False}}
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
    """docTR's words: from *detector*, saved as they come, or from the *saved* ones.  *calls* has what was asked for:
    {key: [page size, regions]}.  A page asked for again without some of its regions (a rule now blanks them) gets
    the words saved for the rest of them."""

    def __init__(self, saved: dict, calls: dict, detector=None):
        self.saved, self.calls, self.detector = saved, calls, detector

    def _within(self, image, regions):
        size, want = list(image.size), {tuple(map(float, r)) for r in regions or []}
        for k, (at, had) in self.calls.items():
            if at == size and want <= {tuple(map(float, r)) for r in had}:
                return [w for w in self.saved[k] if any(
                    r[0] - 3 <= (w["x0"] + w["x1"]) / 2 <= r[2] + 3 and r[1] - 3 <= (w["y0"] + w["y1"]) / 2 <= r[3] + 3
                    for r in want)]                        # inside a region as DoctrWords keeps a word for it
        raise NotRecorded("words were asked for in regions that had no text when recorded")

    def _load(self):
        if hasattr(self.detector, "_load"):
            self.detector._load()

    def __call__(self, image, regions=None, outside=False):
        from newspaper_ocr.word_geometry import DetWord
        k = _words_key(image, regions)
        if k not in self.saved:
            if self.detector is None:
                return [DetWord(**w) for w in self._within(image, regions)]
            self.calls[k] = [list(image.size), [[float(v) for v in r] for r in regions or []]]
            self.saved[k] = [dataclasses.asdict(w) for w in self.detector(image, regions=regions, outside=outside)]
        return [DetWord(**w) for w in self.saved[k]]


def recorded_replies(reader, replies: dict, live: bool):
    """*reader* with each request's reply kept in *replies*, by what was sent; without *live* only those are given.
    A request sent twice gets one reply, so the recording has one answer for it."""
    post, lock = reader._post, threading.Lock()
    reader.missed = []                                     # the reader takes any error for a failed request

    def _post(body):
        k = _sha(json.dumps(body, sort_keys=True).encode())
        if replies.get(k) is None:                         # None: it failed when recorded, so it fails again
            if not live:
                if k not in replies:
                    with lock:
                        reader.missed.append(k)
                raise NotRecorded("the reader sent a request that wasn't recorded")
            with lock:
                replies.setdefault(k, None)
            c = post(body)["choices"][0]
            with lock:
                replies[k] = replies[k] or [c["message"]["content"], c.get("finish_reason")]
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


def _calls(rec: Path, saved: dict) -> dict:
    """What *rec*'s words were asked for, from its first expected files, for a recording made before
    ``calls.json.gz``: the regions with text when words were placed."""
    from PIL import Image
    out = {}
    for name in VARIANTS:
        for f in (rec / "expected" / name).rglob("*.json"):
            if f.name.endswith(".words.json"):
                continue
            doc = json.loads(f.read_text(encoding="utf-8"))
            regions = [r["bbox"] for r in doc["regions"] if r["text"] or r["status"] in ("described", "message")]
            k = _words_key(Image.new("1", (doc["width"], doc["height"])), regions)
            if k in saved:
                out[k] = [[doc["width"], doc["height"]], regions]
    return out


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
    known = {f.name for f in dataclasses.fields(P.Profile)}
    for name, extra in VARIANTS.items():
        extra = {k: v for k, v in extra.items() if k in known}
        s = runner.run([], outdir / name, P.get("newsprint-2026", **settings, **extra), crops=[shard], reader=reader,
                       words=words, workers=0, input_root=input_root, log_path=outdir / f"{name}.log")
        log = outdir / f"{name}.log"
        if s.errors:
            failed += [f"{name}: {r['source']}: {r['error']}" for r in map(json.loads, log.read_text().splitlines())
                       if r["status"] == "error"]
        log.unlink(missing_ok=True)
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
    replies, reads, found, calls = {}, {}, {}, {}
    live = recorded_replies(reader or _live_reader(url, settings), replies, live=True)
    bad = _write_all(out / "full.parquet", out / "expected", settings, Reads(reads, live), Words(found, calls, words),
                     input_root)
    if bad:
        raise RuntimeError(f"{len(bad)} pages failed, so {out} is no recording; the first: {bad[0]}")
    _save(out / "replies.json.gz", replies)
    _save(out / "reads.json.gz", reads)
    _save(out / "words.json.gz", found)
    _save(out / "calls.json.gz", calls)
    failed = sum(any(str(f).startswith("error") for f in fl) for page in reads.values() for _, fl in page)
    meta = dict(settings=settings, profile_version=prof.version, sizes=sizes, pages=counts["ok"],
                regions=sum(map(len, reads.values())), failed_reads=failed, pillow=PIL.__version__)
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def check(rec, requests: bool = False, keep=None, update: bool = False) -> list[str]:
    """The files that differ from the recording *rec* when its pages are written by this code ([]: none).  *keep*: a
    new folder to leave the new files in.  *update* makes the new files the expected ones, after a change of output
    that was meant (the model's side of the recording stays as it is, so no GPU is needed)."""
    from PIL import Image
    from newspaper_ocr.scheme import runner
    rec = Path(rec)
    meta = json.loads((rec / "meta.json").read_text(encoding="utf-8"))
    sizes = meta["sizes"]
    saved = _load(rec / "words.json.gz")
    if not (rec / "calls.json.gz").exists():
        _save(rec / "calls.json.gz", _calls(rec, saved))
    calls = _load(rec / "calls.json.gz")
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
                                Words(saved, calls), root)
        finally:
            runner.load_page = load_page
        for f in failed[:5]:                               # e.g. words asked for in regions that had none before
            print("  page failed: " + f)
        old = {f.relative_to(rec / "expected").as_posix(): f for f in (rec / "expected").rglob("*") if f.is_file()}
        got = {f.relative_to(new).as_posix(): f for f in new.rglob("*") if f.is_file()}
        diff = sorted(k for k in old.keys() | got.keys()
                      if k not in old or k not in got or old[k].read_bytes() != got[k].read_bytes())
        missed = len(set(getattr(reader.reader, "missed", ())))
        if missed:                                         # a failed read can still give the same files
            diff.append(f"({missed} requests that weren't recorded)")
            failed.append(diff[-1])
        if update and failed:
            raise RuntimeError(f"{len(failed)} pages or requests failed, so the expected files are left as they were")
        if update and diff:
            shutil.copytree(new, rec / "expected.new")
            shutil.rmtree(rec / "expected")
            (rec / "expected.new").rename(rec / "expected")
        return diff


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
    c.add_argument("--update", action="store_true", help="make this code's files the expected ones")
    a = ap.parse_args(argv)
    if a.cmd == "record":
        if bool(a.pages) == bool(a.from_parquet):
            ap.error("give page images or --from-parquet")
        meta = record(a.out, a.pages, parquet=a.from_parquet, input_root=a.input_root, url=a.server,
                      settings=dict(scale=a.scale, duplicates=a.duplicates), workers=a.workers)
        print(f"{a.out}: {meta['pages']} pages, {meta['regions']} regions, {meta['failed_reads']} failed reads")
        a.recordings, a.requests, a.keep, a.update = [a.out], False, None, False
    elif a.keep and len(a.recordings) > 1:
        ap.error("--keep takes one recording")
    bad = 0
    for rec in a.recordings:
        diff = check(rec, a.requests, a.keep, a.update)
        print(f"{rec}: " + (f"{len(diff)} files differ" + (" (now the expected ones)" if a.update else "")
                               if diff else "every file is the same"))
        for f in diff[:40]:
            print("  " + f)
        bad += bool(diff) and not a.update
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
