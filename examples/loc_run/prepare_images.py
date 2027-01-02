#!/usr/bin/env python3
"""Downloaded page images -> shards newspaper-ocr's queue can take: each page once, 1,000 to 2,000 pages a shard.

    python prepare_images.py SRC OUT --name south-1880 --year 1880 --region south --jobs 16 [--plan]
    newspaper-ocr queue init QUEUE $(printf -- '--from-parquet %s ' OUT/south-1880-*.parquet) -- --unsure 1.0

SRC holds the files as on Hugging Face: [data/]year=1880/state=Texas/<batch>-<number>.parquet.  Nothing in SRC is
changed.  OUT gets the shards and NAME.manifest.parquet, one row for every row of the input, kept or not:

* A page (its `key`: paper, reel, issue, frame) that is there more than once is kept from the newest version of its
  batch (ver02 over ver01), then the largest image; the others say `repeat`.
* An image that can't be decoded is left out and says `unreadable`: the queue would fail its whole shard for it.  If
  another copy of the page is readable, that one is kept.

A page's image path becomes lccn/date/key.jpg (it was key.jpg), so the text doesn't land in one folder of 100,000 files
and the date checks of `verify` find the issue's date.  Nothing else in a row changes.

A row whose image path isn't its key stops the run, as does an input file or folder that can't be read: nothing is left
out without a word.  --expected checks that the input is complete.

Each shard is read back and its images compared with the input's before it gets its name.  Run again, it goes on where it
stopped.  NAME.done is written last: before that, the shards aren't all there, so don't make a queue of them.
"""
import argparse
import hashlib
import io
import json
import os
import re
import socket
import struct
import sys
import urllib.parse
import uuid
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

#: The 16 states of the American Stories build script, and D.C.
SOUTH = {"alabama", "arkansas", "florida", "georgia", "kentucky", "louisiana", "maryland", "mississippi", "missouri",
         "north carolina", "oklahoma", "south carolina", "tennessee", "texas", "virginia", "west virginia",
         "district of columbia"}
ROWS = 64                                                  # a row group: ~150 MB of images


def parts(path: Path) -> dict:
    """{"year": "1880", "state": "Texas"} from a file's folders."""
    return {k: urllib.parse.unquote(v) for k, v in (p.split("=", 1) for p in path.parts if "=" in p)}


def is_south(state: str) -> bool:
    return " ".join(re.sub(r"[_,.]", " ", state).lower().split()) in SOUTH


def page_path(r: dict, path: str | None) -> str | None:
    """lccn/date/key.jpg; None where a row doesn't name its page well enough for that."""
    ext = Path(path or "").suffix
    ok = re.fullmatch(r"[\w-]+", r.get("lccn") or "") and re.fullmatch(r"\d{4}-\d\d-\d\d", str(r.get("date"))) \
        and re.fullmatch(r"[\w-]+", r.get("key") or "") and ext and path == r["key"] + ext
    return f"{r['lccn']}/{r['date']}/{r['key']}{ext}" if ok else None


def version(batch: str) -> tuple[str, int]:
    m = re.fullmatch(r"(.*)_ver(\d+)", batch or "")
    return (m[1], int(m[2])) if m else (batch or "", 0)


def unique(path: Path) -> Path:
    return path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")


def settle(tmp: Path, dest: Path) -> None:
    """Give a finished file its name, once it is on disk."""
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, dest)


def opened(path: Path) -> pq.ParquetFile:
    return pq.ParquetFile(path, pre_buffer=False, page_checksum_verification=True)      # pre_buffer holds all of it in memory


def input_files(src: Path) -> list[str]:
    """Every Parquet file below *src*; a folder that can't be listed is an error."""
    def stop(e):
        raise e
    found = [(Path(d) / n).relative_to(src).as_posix() for d, _, names in os.walk(src, onerror=stop) for n in names]
    odd = [f for f in found if "=" in f.rsplit("/", 1)[-1]]
    if odd:                                                # os.walk takes a folder it can't look at for a file
        raise OSError(f"{odd[0]} should be a folder")
    return sorted(f for f in found if f.endswith(".parquet") and not f.rsplit("/", 1)[-1].startswith("."))


def read_rows(path: Path):
    for batch in opened(path).iter_batches(batch_size=16):
        yield from batch.to_pylist()


def check(src: str, rel: str, saved: str) -> list[dict] | str:
    """One record per row of an input file: everything but the image, and whether that can be read.  Kept in the
    folder *saved*, so a run that was stopped needn't look again.  A file that can't be read gives its error."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    path = Path(src) / rel
    st = path.stat()
    made_of = f"{rel} {st.st_size} {st.st_mtime_ns}"
    keep = Path(saved) / f"{hashlib.sha256(rel.encode()).hexdigest()[:24]}.json"
    try:
        n = pq.ParquetFile(path).metadata.num_rows
        try:
            old = json.loads(keep.read_text(encoding="utf-8"))
            if old["made_of"] == made_of and len(old["rows"]) == n:
                return old["rows"]
        except (OSError, ValueError, KeyError, TypeError):
            pass
        where = {k: v for k, v in parts(Path(rel)).items() if k in ("year", "state")}
        out = []
        for at, r in enumerate(read_rows(path)):
            im, why = r.pop("image") or {}, ""
            data = im.get("bytes") or b""
            try:
                with Image.open(io.BytesIO(data)) as i:
                    i.load()
            except (OSError, ValueError, SyntaxError, EOFError, IndexError, struct.error) as e:
                if "memory" in str(e).lower():             # the machine's fault, not the image's
                    raise MemoryError(str(e)) from e
                why = f"{type(e).__name__}: {e}"[:200]
            out.append(dict(r, **where, page_path=page_path(r, im.get("path")), file=rel, row=at,
                            image_bytes=len(data), sha256=hashlib.sha256(data).hexdigest(), error=why))
    except (OSError, pa.ArrowException) as e:
        return f"{rel}: {type(e).__name__}: {e}"[:300]
    if len(out) != n:
        return f"{rel}: {len(out)} rows, not {n}"
    tmp = unique(keep)
    tmp.write_text(json.dumps(dict(made_of=made_of, rows=out)), encoding="utf-8")
    settle(tmp, keep)
    return out


def plan(rows: list[dict], name: str, per: int, elsewhere: set = frozenset()) -> None:
    """Gives each row `status` (kept, repeat, unreadable, elsewhere), and the kept ones `shard` and `place`."""
    pages = defaultdict(list)
    for r in rows:
        if not r["page_path"]:
            sys.exit(f"{r['file']} row {r['row']} has no usable key, lccn, date or image path, or its path isn't its key")
        pages[r["key"]].append(r)
    kept = []
    for rs in pages.values():
        # readable, newest batch, largest image; then the same one every time
        rs.sort(key=lambda r: (bool(r["error"]), -version(r["batch"])[1], -(r["width"] or 0) * (r["height"] or 0),
                               r["file"], r["row"]))
        for i, r in enumerate(rs):
            r["status"] = "unreadable" if r["error"] else "repeat" if i else "kept"
            r["shard"], r["place"] = None, None
            if r["key"] in elsewhere:
                r["status"] = "elsewhere"
        if rs[0]["status"] == "kept":
            kept.append(rs[0])
    if not kept:
        sys.exit("no page is left to read")
    path = defaultdict(list)
    for r in kept:
        path[r["page_path"].rsplit(".", 1)[0]].append(r["key"])
    twice = [k for k in path.values() if len(k) > 1]
    if twice:
        sys.exit(f"{len(twice)} image paths are shared by different pages (e.g. {twice[0]}): their text would overwrite")
    kept.sort(key=lambda r: (r["file"], r["row"]))
    n = max(1, round(len(kept) / per))
    for i, r in enumerate(kept):
        s = i * n // len(kept)
        r["shard"], r["place"] = f"{name}-{s + 1:04d}", i


def whole(path: Path, want: list[dict]) -> bool:
    """Whether a written shard has just these pages, in order, with the input's images."""
    at = 0
    try:
        for r in read_rows(path):
            if at >= len(want) or r["image"]["path"] != want[at]["page_path"] \
                    or any(r[k] != want[at][k] for k in r if k != "image") \
                    or hashlib.sha256(r["image"]["bytes"]).hexdigest() != want[at]["sha256"]:
                return False
            at += 1
    except (OSError, pa.ArrowException, KeyError, TypeError):
        return False
    return at == len(want)


def write(src: str, out: str, name: str, want: list[dict]) -> str:
    """One shard; "there" when it is already, whole."""
    dest = Path(out) / f"{name}.parquet"
    if dest.exists():
        if whole(dest, want):
            return "there"
        raise RuntimeError(f"{dest} is there but isn't what this plan would write: move it away")
    take = defaultdict(set)
    for r in want:
        take[r["file"]].add(r["row"])
    tmp = unique(dest)
    writer, held, n_held, schema = None, [], 0, None
    try:
        path = {(r["file"], r["row"]): r["page_path"] for r in want}
        for rel in sorted(take):
            f, at = opened(Path(src) / rel), 0
            schema = schema or f.schema_arrow
            for batch in f.iter_batches(batch_size=16):
                rows = [i for i in range(batch.num_rows) if at + i in take[rel]]
                paths = [path[rel, at + i] for i in rows]
                at += batch.num_rows
                if not rows:
                    continue
                t = pa.Table.from_batches([batch]).take(rows).select(schema.names).cast(schema)
                im = t.column("image").combine_chunks()
                im = im.chunk(0) if isinstance(im, pa.ChunkedArray) else im
                im = pa.StructArray.from_arrays([pa.array(paths) if k.name == "path" else im.field(k.name) for k in im.type],
                                                fields=list(im.type))
                t = t.set_column(t.schema.get_field_index("image"), schema.field("image"), im)
                writer = writer or pq.ParquetWriter(tmp, schema, compression="none", write_page_checksum=True)
                held.append(t)
                n_held += t.num_rows
                if n_held >= ROWS:
                    writer.write_table(pa.concat_tables(held), row_group_size=n_held)
                    held, n_held = [], 0
        if held:
            writer.write_table(pa.concat_tables(held), row_group_size=n_held)
        writer.close()
        if not whole(tmp, want):
            raise RuntimeError(f"{name}: what was written isn't what was read")
        settle(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    return "written"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--name", required=True, help="what the shards are called: NAME-0001.parquet")
    ap.add_argument("--year", action="append", help="only these years (repeat; default: all)")
    ap.add_argument("--region", choices=["south", "other"], help="only the Southern states, or only the others")
    ap.add_argument("--pages", type=int, default=1500, help="pages a shard, about (1500)")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--not-in", type=Path, action="append", default=[],
                    help="another finished run's manifest (repeat): leave out the pages it kept")
    ap.add_argument("--without", action="append", default=[], help="go on without this input file (repeat; its path below SRC)")
    ap.add_argument("--expected", type=Path, help="a list of input files (paths below SRC): stop if one is missing")
    ap.add_argument("--plan", action="store_true", help="check the images and write the manifest, but no shards")
    a = ap.parse_args(argv)
    if not re.fullmatch(r"[\w-]+", a.name) or a.pages < 1:
        ap.error("--name takes letters, digits, - and _; --pages 1 or more")
    everything = input_files(a.src)
    if a.expected:
        missing = {ln.strip() for ln in a.expected.read_text(encoding="utf-8").splitlines() if ln.strip()} - set(everything) - set(a.without)
        if missing:
            sys.exit(f"{len(missing)} expected input files aren't there, e.g. {min(missing)}")
    files = []
    for f in everything:
        of = parts(Path(f))
        if f in a.without:
            continue
        if (not a.year or of.get("year") in a.year) and (not a.region or is_south(of.get("state", "")) == (a.region == "south")):
            files.append(f)
    if not files:
        sys.exit("no input files match")
    a.out.mkdir(parents=True, exist_ok=True)
    lock = a.out / f".{a.name}.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        sys.exit(f"another run is making {a.name} (if none is, delete {lock})")
    try:
        os.write(fd, f"{socket.gethostname()} {os.getpid()}\n".encode())
        os.close(fd)
        prepare(a, files)
    finally:
        lock.unlink(missing_ok=True)


def prepare(a, files: list[str]) -> None:
    manifest, saved, done = (a.out / f"{a.name}.{x}" for x in ("manifest.parquet", "checked", "done"))
    saved.mkdir(exist_ok=True)
    for left in [*a.out.glob(f".{a.name}-????.parquet.*.tmp"), *a.out.glob(f".{manifest.name}.*.tmp"), *saved.glob(".*.tmp")]:
        left.unlink()                                      # of a run that was killed: this one has the lock
    elsewhere = set()
    for m in a.not_in:
        if not m.with_name(m.name.removesuffix(".manifest.parquet") + ".done").exists():
            sys.exit(f"the run that made {m} isn't finished")
        elsewhere.update(pq.read_table(m, columns=["key"], filters=[("status", "=", "kept")]).column(0).to_pylist())
    with ProcessPoolExecutor(a.jobs, mp_context=get_context("spawn")) as ex:
        found = list(ex.map(check, [str(a.src)] * len(files), files, [str(saved)] * len(files)))
        broken = [x for x in found if isinstance(x, str)]
        if broken:
            sys.exit("these input files can't be read: fetch them again, or leave them out with --without\n"
                     + "\n".join(broken))
        kinds = {str(pq.read_schema(a.src / f).remove_metadata()): f for f in files}
        if len(kinds) > 1:
            sys.exit("the input files don't all have the same columns: " + ", ".join(sorted(kinds.values())))
        rows = [r for rs in found for r in rs]
        plan(rows, a.name, a.pages, elsewhere)
        if manifest.exists():
            if pq.read_table(manifest).to_pylist() != rows:
                sys.exit(f"{manifest} isn't what these files and settings give: use another --name or folder, or move "
                         f"it, its shards and {done.name} away")
        else:
            done.unlink(missing_ok=True)                   # of an older manifest, moved away since
            tmp = unique(manifest)
            pq.write_table(pa.Table.from_pylist(rows), tmp, compression="zstd")
            settle(tmp, manifest)
        n = defaultdict(int)
        shards = defaultdict(list)
        for r in rows:
            n[r["status"]] += 1
            if r["shard"]:
                shards[r["shard"]].append(r)
        gone = len({r["key"] for r in rows} - {r["key"] for r in rows if r["status"] in ("kept", "elsewhere")})
        print(f"{len(rows):,} rows in {len(files):,} files: {n['kept']:,} pages kept in {len(shards)} shards; left out "
              f"{n['repeat']:,} repeats, {n['elsewhere']:,} rows kept by another run and {n['unreadable']:,} unreadable "
              f"images ({gone:,} pages have no readable one)", flush=True)
        if a.plan:
            return
        todo = {s: ex.submit(write, str(a.src), str(a.out), s, sorted(rs, key=lambda r: r["place"]))
                for s, rs in sorted(shards.items())}
        bad = 0
        for s, f in todo.items():
            try:
                how = f.result()
            except Exception as e:  # noqa: BLE001 - the other shards can still be written
                how, bad = f"FAILED: {type(e).__name__}: {e}", bad + 1
            print(s, len(shards[s]), "pages", how, flush=True)
    if bad:
        sys.exit(f"{bad} of {len(shards)} shards weren't written: run it again")
    tmp = unique(done)
    tmp.write_text(json.dumps(dict(shards={s: len(rs) for s, rs in sorted(shards.items())}, pages=n["kept"])) + "\n")
    settle(tmp, done)


if __name__ == "__main__":
    main()
