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

Each shard is read back and its images compared with the input's before it gets its name.  Run again, it goes on where it
stopped.
"""
import argparse
import hashlib
import io
import os
import re
import sys
import urllib.parse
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
        and re.fullmatch(r"[\w-]+", r.get("key") or "") and ext
    return f"{r['lccn']}/{r['date']}/{r['key']}{ext}" if ok else None


def version(batch: str) -> tuple[str, int]:
    m = re.fullmatch(r"(.*)_ver(\d+)", batch or "")
    return (m[1], int(m[2])) if m else (batch or "", 0)


def check(src: str, rel: str) -> list[dict]:
    """One record per row of an input file: everything but the image, and whether that can be read."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    out, n = [], 0
    where = {k: v for k, v in parts(Path(rel)).items() if k in ("year", "state")}
    for batch in pq.ParquetFile(Path(src) / rel).iter_batches(batch_size=16):
        for r in batch.to_pylist():
            im, data, why = r.pop("image") or {}, None, ""
            data = im.get("bytes")
            try:
                with Image.open(io.BytesIO(data or b"")) as i:
                    i.load()
            except Exception as e:  # noqa: BLE001 - whatever a broken image raises
                why = f"{type(e).__name__}: {e}"[:200]
            out.append(dict(r, **where, page_path=page_path(r, im.get("path")), file=rel, row=n, image_bytes=len(data or b""),
                            sha256=hashlib.sha256(data or b"").hexdigest(), error=why))
            n += 1
    return out


def plan(rows: list[dict], name: str, per: int) -> None:
    """Gives each row `status` (kept, repeat, unreadable), and the kept ones `shard` and `place`."""
    pages = defaultdict(list)
    for r in rows:
        if not r["page_path"]:
            sys.exit(f"{r['file']} row {r['row']} has no usable key, lccn, date or image path")
        pages[r["key"]].append(r)
    kept = []
    for rs in pages.values():
        # readable, newest batch, largest image; then the same one every time
        rs.sort(key=lambda r: (bool(r["error"]), -version(r["batch"])[1], -(r["width"] or 0) * (r["height"] or 0),
                               r["file"], r["row"]))
        for i, r in enumerate(rs):
            r["status"] = "unreadable" if r["error"] else "repeat" if i else "kept"
            r["shard"], r["place"] = None, None
        if not rs[0]["error"]:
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
        for batch in pq.ParquetFile(path).iter_batches(batch_size=16, columns=["key", "image"]):
            for r in batch.to_pylist():
                if at >= len(want) or r["key"] != want[at]["key"] or r["image"]["path"] != want[at]["page_path"] \
                        or hashlib.sha256(r["image"]["bytes"]).hexdigest() != want[at]["sha256"]:
                    return False
                at += 1
    except (OSError, pa.ArrowInvalid, KeyError, TypeError):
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
    tmp = dest.with_name(f".{name}.{os.getpid()}.tmp")
    writer, held, n_held, schema = None, [], 0, None
    try:
        path = {(r["file"], r["row"]): r["page_path"] for r in want}
        for rel in sorted(take):
            f, at = pq.ParquetFile(Path(src) / rel), 0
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
        os.replace(tmp, dest)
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
    ap.add_argument("--plan", action="store_true", help="check the images and write the manifest, but no shards")
    a = ap.parse_args(argv)
    if not re.fullmatch(r"[\w-]+", a.name) or a.pages < 1:
        ap.error("--name takes letters, digits, - and _; --pages 1 or more")
    files = []
    for p in sorted(a.src.rglob("*.parquet")):
        of = parts(p.relative_to(a.src))
        if (not a.year or of.get("year") in a.year) and (not a.region or is_south(of.get("state", "")) == (a.region == "south")):
            files.append((p.relative_to(a.src).as_posix(), p.stat().st_size))
    if not files:
        sys.exit("no input files match")
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = a.out / f"{a.name}.manifest.parquet"
    made_of = repr((files, a.pages))
    with ProcessPoolExecutor(a.jobs, mp_context=get_context("spawn")) as ex:
        if manifest.exists():
            t = pq.read_table(manifest)
            if (t.schema.metadata or {}).get(b"made_of") != made_of.encode():
                sys.exit(f"{manifest} was made from other files or another --pages: use another --name or folder")
            rows = t.to_pylist()
        else:
            rows = [r for rs in ex.map(check, [str(a.src)] * len(files), [f for f, _ in files]) for r in rs]
            plan(rows, a.name, a.pages)
            tmp = manifest.with_name(f".{manifest.name}.{os.getpid()}")
            t = pa.Table.from_pylist(rows)
            pq.write_table(t.replace_schema_metadata({"made_of": made_of}), tmp, compression="zstd")
            os.replace(tmp, manifest)
        n = defaultdict(int)
        shards = defaultdict(list)
        for r in rows:
            n[r["status"]] += 1
            if r["shard"]:
                shards[r["shard"]].append(r)
        print(f"{len(rows):,} rows in {len(files):,} files: {n['kept']:,} pages kept, {n['repeat']:,} repeats and "
              f"{n['unreadable']:,} unreadable images left out; {len(shards)} shards", flush=True)
        if a.plan:
            return
        todo = {s: ex.submit(write, str(a.src), str(a.out), s, sorted(rs, key=lambda r: r["place"]))
                for s, rs in sorted(shards.items())}
        for s, f in todo.items():
            print(s, len(shards[s]), "pages", f.result(), flush=True)


if __name__ == "__main__":
    main()
