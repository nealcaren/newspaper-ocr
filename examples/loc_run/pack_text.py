#!/usr/bin/env python3
"""Finished pages -> one compressed file per shard, and back.

    python pack_text.py pack QUEUE SITE PACKED [--manifest NAME.manifest.parquet ...] [--jobs 8] [--remove]
    python pack_text.py unpack PACKED/NAME.parquet SITE

`pack` takes the shards the queue has marked done and not yet packed, checks every page again with newspaper-ocr's own
`verify`, and writes PACKED/<shard>.parquet: a row a page, with its three files byte for byte (`site` the page JSON,
`words`, `alto`) and, with --manifest, what prepare_images.py knew of the page (key, lccn, date, batch, ...).  It is
read back and compared with the files before it gets its name.  A shard with a bad page isn't packed, and the exit code
is 1.

Nothing is deleted without --remove, which then deletes a packed shard's page files, each only if it is still byte for
byte what was packed.  `unpack` writes the files again (for `reread`, `fix` or `verify`) and never overwrites one that
differs.
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

FILES = ("site", "words", "alto")
ROWS = 100
#: The manifest's columns that are about the input file, not the page.
INPUT_ONLY = {"file", "row", "error", "status", "shard", "place", "page_path"}


def page_files(site: Path, rel: str) -> dict[str, Path]:
    from newspaper_ocr.verify import _alto, _stem
    stem = site / _stem(rel)
    found = _alto(stem)
    return dict(site=stem.with_name(stem.name + ".json"), words=stem.with_name(stem.name + ".words.json"),
                alto=found[0] if found else stem.with_name(stem.name + ".alto.xml"))


def rows_of(path: Path, columns=None):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=16, columns=columns):
        yield from batch.to_pylist()


def same(packed: Path, site: Path, pages: list[str]) -> list[dict[str, Path]] | None:
    """The pages' files, if *packed* has just these pages and each file's own bytes; else None."""
    out = []
    try:
        for r in rows_of(packed, ["page_path", "alto_name", *FILES]):
            if len(out) >= len(pages) or r["page_path"] != pages[len(out)]:
                return None
            files = page_files(site, r["page_path"])
            if files["alto"].name != r["alto_name"] or any(files[k].read_bytes() != r[k] for k in FILES):
                return None
            out.append(files)
    except (OSError, pa.ArrowInvalid, KeyError):
        return None
    return out if len(out) == len(pages) else None


def pack(name: str, pages: list[str], site: Path, out: Path, known: dict, schema: list, remove: bool) -> tuple[str, str]:
    """(shard, what became of it); raises nothing for a shard that isn't sound."""
    from newspaper_ocr.verify import _stem, check_page
    dest = out / f"{name}.parquet"
    if not dest.exists():
        bad = [(p, w) for p in pages if (w := check_page(site, _stem(p), p)["problems"])]
        if bad:
            return name, f"NOT PACKED: {len(bad)} pages have problems, e.g. {bad[0][0]}: {bad[0][1][0]}"
        fields = pa.schema([("page_path", pa.string()), *schema, ("alto_name", pa.string()),
                            *((k, pa.binary()) for k in FILES)])
        tmp = out / f".{name}.{os.getpid()}.tmp"
        try:
            with pq.ParquetWriter(tmp, fields, compression="zstd", compression_level=12, data_page_size=32 << 20,
                                  use_dictionary=[f.name for f in fields if f.name not in FILES],
                                  write_page_checksum=True) as w:
                for i in range(0, len(pages), ROWS):
                    rows = []
                    for p in pages[i:i + ROWS]:
                        files = page_files(site, p)
                        rows.append(dict(known.get(p, {}), page_path=p, alto_name=files["alto"].name,
                                         **{k: f.read_bytes() for k, f in files.items()}))
                    w.write_table(pa.Table.from_pylist(rows, schema=fields))
            if same(tmp, site, pages) is None:
                return name, "NOT PACKED: what was written isn't what was read"
            os.replace(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)
        how = f"packed {len(pages)} pages, {dest.stat().st_size / 1e6:.0f} MB"
    else:
        how = "already packed"
    if remove:
        left = [p for p in pages if any(f.exists() for f in page_files(site, p).values())]
        if left:
            files = same(dest, site, pages) if len(left) == len(pages) else same_left(dest, site, set(left))
            if files is None:
                return name, how + "; NOT REMOVED: the files aren't what was packed"
            for f in (f for fs in files for f in fs.values()):
                f.unlink(missing_ok=True)
            for d in sorted({f.parent for fs in files for f in fs.values()}, key=lambda d: -len(d.parts)):
                while d != site and site in d.parents:
                    try:
                        d.rmdir()                          # only an empty one goes
                    except OSError:
                        break
                    d = d.parent
            how += f"; {len(left)} pages' files removed"
    return name, how


def same_left(packed: Path, site: Path, left: set[str]) -> list[dict[str, Path]] | None:
    """After a removal that was cut short: the files still there, if each is what was packed."""
    out = []
    for r in rows_of(packed, ["page_path", "alto_name", *FILES]):
        if r["page_path"] in left:
            files = {k: f for k, f in page_files(site, r["page_path"]).items() if f.exists()}
            if any(f.read_bytes() != r[k] for k, f in files.items()):
                return None
            left = left - {r["page_path"]}
            out.append(files)
    return None if left else out


def unpack(packed: Path, site: Path) -> int:
    from newspaper_ocr.verify import _stem
    n = 0
    for r in rows_of(packed, ["page_path", "alto_name", *FILES]):
        stem = site / _stem(r["page_path"])
        stem.parent.mkdir(parents=True, exist_ok=True)
        # the page JSON last: with it there, a page counts as done
        for k, name in (("words", stem.name + ".words.json"), ("alto", r["alto_name"]), ("site", stem.name + ".json")):
            f = stem.with_name(name)
            if f.exists():
                if f.read_bytes() != r[k]:
                    sys.exit(f"{f} is there and differs: nothing more was written")
                continue
            tmp = f.with_name(f".{f.name}.{os.getpid()}.tmp")
            tmp.write_bytes(r[k])
            os.replace(tmp, f)
        n += 1
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="do", required=True)
    p = sub.add_parser("pack")
    p.add_argument("queue", type=Path)
    p.add_argument("site", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--manifest", type=Path, action="append", default=[])
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--remove", action="store_true", help="delete the page files of packed shards")
    u = sub.add_parser("unpack")
    u.add_argument("packed", type=Path)
    u.add_argument("site", type=Path)
    a = ap.parse_args(argv)
    if a.do == "unpack":
        print(f"{unpack(a.packed, a.site):,} pages unpacked")
        return 0
    from newspaper_ocr.workqueue import Queue
    q = Queue(a.queue)
    done = sorted(n for n in q.shards if (a.queue / "read" / "done" / n).exists())
    known, fields = {}, {}
    for m in a.manifest:
        t = pq.read_table(m, filters=[("status", "=", "kept")])
        t = t.select([c for c in t.column_names if c == "page_path" or c not in INPUT_ONLY])
        fields.update({f.name: f.type for f in t.schema if f.name != "page_path"})
        for r in t.to_pylist():
            known[r.pop("page_path")] = r
    a.out.mkdir(parents=True, exist_ok=True)
    bad = 0
    with ProcessPoolExecutor(a.jobs, mp_context=get_context("spawn")) as ex:
        jobs = []
        for n in done:
            pages = q.pages(n)
            lost = [p for p in pages if known and p not in known]
            if lost:
                sys.exit(f"{len(lost)} pages of {n} aren't in the manifest (e.g. {lost[0]})")
            jobs.append(ex.submit(pack, n, pages, a.site, a.out, {p: known[p] for p in pages if p in known},
                                  list(fields.items()), a.remove))
        for j in jobs:
            name, how = j.result()
            bad += "NOT " in how
            print(name, how, flush=True)
    print(f"{len(done)} of {len(q.shards)} shards are done; {bad} need a look")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
