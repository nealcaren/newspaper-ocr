#!/usr/bin/env python3
"""Finished pages -> one compressed file per shard, and back.

    python pack_text.py pack QUEUE SITE PACKED [--manifest NAME.manifest.parquet ...] [--jobs 8] [--remove]
    python pack_text.py check PACKED/NAME.parquet ...
    python pack_text.py unpack PACKED/NAME.parquet SITE

`pack` takes the shards the queue has marked done, checks every page again with newspaper-ocr's own `verify`, and writes
PACKED/<shard>.parquet: a row a page, with its three files byte for byte (`site` the page JSON, `words`, `alto`), their
sha256, and, with --manifest, what prepare_images.py knew of the page (key, lccn, date, batch, ...).  Beside it
goes <shard>.parquet.sha256, which `sha256sum -c` reads too; keep the two together.  The pack is read
back and checked before it gets its name, and again whenever it is met later.  A shard with a bad page isn't packed.  The
exit code is 1 if any shard needs a look.

Nothing is deleted without --remove, which deletes the page files of a packed shard: only when the pack holds all of the
shard's pages and every file still there is byte for byte what it holds.  Let nothing else (`fix`, `reread`, a worker)
write to those pages meanwhile, and run `verify --expected` before, not after: it looks for the files.  `unpack` writes
them again and never overwrites one that differs.
"""
import argparse
import hashlib
import os
import socket
import sys
import uuid
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

FILES = ("site", "words", "alto")
ROWS = 100
#: The manifest's columns that are about the input file, not the page (its sha256 is the image's).
INPUT_ONLY = {"file", "row", "error", "status", "shard", "place", "page_path"}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def paths(site: Path, rel: str, alto_name: str) -> dict[str, Path]:
    from newspaper_ocr.verify import _stem
    stem = site / _stem(rel)
    return dict(site=stem.with_name(stem.name + ".json"), words=stem.with_name(stem.name + ".words.json"),
                alto=stem.with_name(alto_name))


def file_sha(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def note(path: Path) -> Path:
    """Where a pack's own sha256 is kept, as `sha256sum -c` reads it."""
    return path.with_name(path.name + ".sha256")


def read_pack(path: Path, want: str | None = None):
    """Its rows, once the whole file has the sha256 it was written with (*want*, or what its note says); ValueError if
    not, or at the first page whose files don't have theirs."""
    try:
        if file_sha(path) != (want or note(path).read_text().split()[0]):
            raise ValueError(f"{path} is damaged, or isn't the file its .sha256 is about")
        f, n = pq.ParquetFile(path, pre_buffer=False, page_checksum_verification=True), 0
        for batch in f.iter_batches(batch_size=16):
            for r in batch.to_pylist():
                if any(r[k] is None or sha(r[k]) != r[f"{k}_sha256"] for k in FILES):
                    raise ValueError(f"{path}: the files of {r['page_path']} are damaged")
                n += 1
                yield r
        if n != f.metadata.num_rows:                       # pyarrow stops without an error at some damage
            raise ValueError(f"{path}: {n} of its {f.metadata.num_rows} pages can be read")
    except (OSError, pa.ArrowException, KeyError, IndexError) as e:
        raise ValueError(f"{path} can't be read: {type(e).__name__}: {e}") from e


def contents(path: Path, pages: list[str], want: str | None = None) -> dict[str, dict]:
    """{page: its ALTO's name and the sha256 of its files}, once all of *path* has been read and holds just *pages*."""
    rows = [{k: v for k, v in r.items() if k not in FILES} for r in read_pack(path, want)]
    if [r["page_path"] for r in rows] != pages:
        raise ValueError(f"{path} holds other pages than the shard's")
    return {r["page_path"]: r for r in rows}


def write_pack(dest: Path, pages: list[str], site: Path, known: dict, schema: list) -> None:
    """ValueError when a page isn't sound or what was written isn't what was read."""
    from newspaper_ocr.verify import _alto, _stem, check_page
    bad = [(p, w) for p in pages if (w := check_page(site, _stem(p), p)["problems"])]
    if bad:
        raise ValueError(f"{len(bad)} pages have problems, e.g. {bad[0][0]}: {bad[0][1][0]}")
    fields = pa.schema([("page_path", pa.string()), *schema, ("alto_name", pa.string()),
                        *((f"{k}_sha256", pa.string()) for k in FILES), *((k, pa.binary()) for k in FILES)])
    tmp, shas = dest.with_name(f".{dest.name}.{uuid.uuid4().hex}.tmp"), {}
    try:
        with pq.ParquetWriter(tmp, fields, compression="zstd", compression_level=12, data_page_size=32 << 20,
                              use_dictionary=[f.name for f in fields if f.name not in FILES],
                              write_page_checksum=True) as w:
            for i in range(0, len(pages), ROWS):
                rows = []
                for p in pages[i:i + ROWS]:
                    name = _alto(site / _stem(p))[0].name
                    data = {k: f.read_bytes() for k, f in paths(site, p, name).items()}
                    shas[p] = {f"{k}_sha256": sha(d) for k, d in data.items()}
                    rows.append(dict(known.get(p, {}), page_path=p, alto_name=name, **data, **shas[p]))
                w.write_table(pa.Table.from_pylist(rows, schema=fields))
        with open(tmp, "rb") as f:
            os.fsync(f.fileno())
        whole = file_sha(tmp)
        if any(r[k] != shas[p][k] for p, r in contents(tmp, pages, whole).items() for k in shas[p]):
            raise ValueError("what was written isn't what was read")
        with open(note(dest), "w") as f:                   # first: a pack without its note is refused
            f.write(f"{whole}  {dest.name}\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dest)
        d = os.open(dest.parent, os.O_RDONLY)              # its name, too, before anything is deleted
        try:
            os.fsync(d)
        finally:
            os.close(d)
    finally:
        tmp.unlink(missing_ok=True)


def remove(pages: list[str], site: Path, held: dict[str, dict]) -> int:
    """Delete the files of *pages* still there, all of them or, if any isn't what the pack holds, none."""
    seen = lambda f: (lambda s: (s.st_ino, s.st_size, s.st_mtime_ns))(f.stat())
    there = []
    for p in pages:
        for k, f in paths(site, p, held[p]["alto_name"]).items():
            if f.exists():
                at = seen(f)
                if sha(f.read_bytes()) != held[p][f"{k}_sha256"]:
                    raise ValueError(f"{f} isn't what was packed")
                there.append((f, at))
    for f, at in there:
        if seen(f) != at:
            raise ValueError(f"{f} changed meanwhile")
        f.unlink()
    for d in sorted({f.parent for f, _ in there}, key=lambda d: -len(d.parts)):
        while site in d.parents:
            try:
                d.rmdir()                                  # only an empty one goes
            except OSError:
                break
            d = d.parent
    return len(there)


def pack(name: str, pages: list[str], site: Path, out: Path, known: dict, schema: list, clear: bool) -> tuple[str, str]:
    """(shard, what became of it), with "NOT" in it where someone should look."""
    dest, lock, how = out / f"{name}.parquet", out / f".{name}.lock", ""
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return name, f"NOT DONE: another packer has it (if none is running, delete {lock})"
    try:
        os.write(fd, f"{socket.gethostname()} {os.getpid()}\n".encode())
        os.close(fd)
        for left in [*out.glob(f".{dest.name}.*.tmp")]:    # of a packer that was killed: this one has the lock
            left.unlink()
        new = not dest.exists()
        if new:
            write_pack(dest, pages, site, known, schema)
        how = f"{'packed' if new else 'already packed'}, {len(pages)} pages, {dest.stat().st_size / 1e6:.0f} MB"
        if clear or not new:
            held = contents(dest, pages)
            if any(held[p].get(k) != v for p, r in known.items() for k, v in r.items()):
                raise ValueError("the pack doesn't have what the manifest says of its pages: move it away to pack it again")
        if clear:
            how += f"; {remove(pages, site, held)} files removed"
        return name, how
    except (ValueError, OSError) as e:
        return name, (how + "; " if how else "") + f"NOT DONE: {e}"
    finally:
        lock.unlink(missing_ok=True)


def unpack(packed: Path, site: Path) -> int:
    """Every row is checked, and every file already there compared, before anything is written."""
    for r in read_pack(packed):
        for k, f in paths(site, r["page_path"], r["alto_name"]).items():
            if f.exists() and sha(f.read_bytes()) != r[f"{k}_sha256"]:
                raise ValueError(f"{f} is there and differs: nothing was written")
    n = 0
    for r in read_pack(packed):
        files = paths(site, r["page_path"], r["alto_name"])
        files["site"].parent.mkdir(parents=True, exist_ok=True)
        for k in ("words", "alto", "site"):                # the page JSON last: with it there, a page counts as done
            if not files[k].exists():
                tmp = files[k].with_name(f".{files[k].name}.{uuid.uuid4().hex}.tmp")
                tmp.write_bytes(r[k])
                os.replace(tmp, files[k])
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
    c = sub.add_parser("check")
    c.add_argument("packed", type=Path, nargs="+")
    u = sub.add_parser("unpack")
    u.add_argument("packed", type=Path)
    u.add_argument("site", type=Path)
    a = ap.parse_args(argv)
    bad = 0
    if a.do != "pack":
        for f in a.packed if a.do == "check" else [a.packed]:
            try:
                n = unpack(f, a.site) if a.do == "unpack" else sum(1 for _ in read_pack(f))
                print(f"{f}: {n:,} pages {'unpacked' if a.do == 'unpack' else 'sound'}")
            except ValueError as e:
                print(e, file=sys.stderr)
                bad += 1
        return 1 if bad else 0
    from newspaper_ocr.workqueue import Queue
    q = Queue(a.queue)
    done = sorted(n for n in q.shards if (a.queue / "read" / "done" / n).exists())
    known, fields = {}, {}
    for m in a.manifest:
        t = pq.read_table(m, filters=[("status", "=", "kept")])
        t = t.select([c for c in t.column_names if c == "page_path" or c not in INPUT_ONLY])
        t = t.rename_columns(["image_sha256" if c == "sha256" else c for c in t.column_names])
        fields.update({f.name: f.type for f in t.schema if f.name != "page_path"})
        for r in t.to_pylist():
            known[r.pop("page_path")] = r
    pages = {n: q.pages(n) for n in done}
    for n, ps in pages.items():
        lost = [p for p in ps if known and p not in known]
        if lost or len(ps) != q.shards[n]:
            sys.exit(f"{n}: {len(lost)} pages aren't in the manifest (e.g. {lost[0]})" if lost else
                     f"{n}: the queue lists {len(ps)} pages, not {q.shards[n]}")
    a.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.jobs, mp_context=get_context("spawn")) as ex:
        jobs = [ex.submit(pack, n, ps, a.site, a.out, {p: known[p] for p in ps if p in known}, list(fields.items()),
                          a.remove) for n, ps in pages.items()]
        for j in jobs:
            name, how = j.result()
            bad += "NOT DONE" in how
            print(name, how, flush=True)
    print(f"{len(done)} of {len(q.shards)} shards are done; {bad} need a look")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
