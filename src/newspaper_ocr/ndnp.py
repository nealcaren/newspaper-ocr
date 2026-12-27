"""Replace the OCR of an NDNP batch, page for page, keeping everything else.

Chronicling America and the Open ONI sites built on it load newspapers as NDNP
batches::

    batch_xx_name_ver01/            a BagIt bag (bagit.txt, manifest-md5.txt, ...)
      data/batch.xml                the batch's issues
      data/<lccn>/<reel>/<issue>/   one issue: <issue>.xml (METS), and per page
          0001.jp2  0001.xml        page image and its ALTO
          0001.pdf                  page PDF

:func:`run_reocr` writes a new ALTO file for every page image that has one, at
the same relative path under *outdir*:

* The new file takes the old one's ``PHYSICAL_IMG_NR``, ``fileName`` and text
  language, so it replaces the old file one for one.
* It has the old file's page size: its scale comes from the old ``Page``
  WIDTH and HEIGHT and the image (``inch1200 / pixels`` across and down; for
  ``mm10`` files, written as ``inch1200``, the mean dpi).  A page whose image and
  old ALTO disagree in shape by more than 1% is skipped, not written with every
  word in the wrong place.
* By default the old file's dictionary words that the new OCR has nothing near
  are kept (:func:`newspaper_ocr.alto_merge.fill_from_existing`), so no word
  that was searchable before stops being searchable.

The issue METS files name the ALTO files but hold no checksums, so they stay
valid.  The bag's manifests do hold checksums: :func:`finish_batch` copies the
rest of the batch into *outdir* (hard links where it can) and brings the bag's
manifests and ``Payload-Oxum`` up to date, so *outdir* is a complete batch that
can be validated and loaded in the old one's place.

    newspaper-ocr-ndnp batch_xx_name_ver01 --outdir new/batch_xx_name_ver01 \\
        --backend glm-ocr --finish
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
import traceback
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from newspaper_ocr.batch import BatchSummary

#: How far (as a fraction) the horizontal and vertical scale may differ before a
#: page's image is taken not to match its ALTO.
SCALE_TOLERANCE = 0.01

_UNIT_PER_INCH = {"inch1200": 1200.0, "mm10": 254.0}
_LANGUAGE = re.compile(r"[A-Za-z]{1,8}(-[A-Za-z0-9]{1,8})*")


class PageMismatch(ValueError):
    """The page image and its old ALTO file describe pages of different shapes."""


@dataclass(frozen=True)
class OldAlto:
    """What a replacement must keep from the ALTO file it replaces."""

    unit: str
    width: float | None
    height: float | None
    physical_img_nr: int | None
    file_name: str
    language: str
    words: int


@dataclass(frozen=True)
class BatchPage:
    image: Path
    alto: Path
    rel: Path  # the ALTO file's path below the batch root


def _tag(e) -> str:
    return e.tag.split("}")[-1]


def is_alto(path: Path) -> bool:
    """Whether *path* looks like an ALTO file (from its first few KB)."""
    try:
        with open(path, "rb") as f:
            head = f.read(4096)
    except OSError:
        return False
    return re.search(rb"<(?:\w+:)?alto[\s>]", head) is not None


def read_alto(data: bytes | str) -> OldAlto:
    """The facts :func:`reocr_page` keeps from an existing one-page ALTO file."""
    root = ET.fromstring(data.encode() if isinstance(data, str) else data)
    if _tag(root) != "alto":
        raise ValueError("not an ALTO file")
    pages = [e for e in root.iter() if _tag(e) == "Page"]
    if len(pages) != 1:
        raise ValueError(f"expected one Page in the ALTO file; found {len(pages)}")
    page = pages[0]
    unit = next((e.text.strip() for e in root.iter() if _tag(e) == "MeasurementUnit" and e.text), "pixel")

    def number(name):
        try:
            v = float(page.get(name))
        except (TypeError, ValueError):
            return None
        return v if v > 0 and v == v and v != float("inf") else None

    try:
        nr = int(page.get("PHYSICAL_IMG_NR"))
    except (TypeError, ValueError):
        nr = None
    file_name = next((e.text or "" for e in root.iter() if _tag(e) == "fileName"), "")
    langs = Counter(e.get("language") for e in root.iter()
                    if _tag(e) == "TextBlock" and e.get("language") and _LANGUAGE.fullmatch(e.get("language")))
    words = sum(1 for e in root.iter() if _tag(e) == "String")
    return OldAlto(unit=unit, width=number("WIDTH"), height=number("HEIGHT"), physical_img_nr=nr,
                   file_name=file_name.strip(), language=langs.most_common(1)[0][0] if langs else "eng",
                   words=words)


def page_scale(image_size: tuple[int, int], old: OldAlto) -> tuple[str, float | None]:
    """The units and dpi to write a page at so it measures the same as *old*.

    Returns ``("inch1200", dpi)`` for ``inch1200`` and ``mm10`` files (NDNP's
    unit is written either way) and ``("pixel", None)`` for pixel files.  Raises
    :class:`PageMismatch` when the image's shape doesn't match the old page's,
    and ``ValueError`` when the old file gives no page size.
    """
    if old.width is None or old.height is None:
        raise ValueError("the old ALTO file gives no Page WIDTH and HEIGHT")
    w, h = image_size
    if old.unit == "pixel":
        sx, sy = w / old.width, h / old.height
        if max(abs(sx - 1), abs(sy - 1)) > SCALE_TOLERANCE:
            raise PageMismatch(f"image is {w}x{h} px; its ALTO page is {old.width:g}x{old.height:g} px")
        return "pixel", None
    per_inch = _UNIT_PER_INCH.get(old.unit)
    if per_inch is None:
        raise ValueError(f"unknown ALTO MeasurementUnit {old.unit!r}")
    dx, dy = w * per_inch / old.width, h * per_inch / old.height
    if abs(dx - dy) > SCALE_TOLERANCE * max(dx, dy):
        raise PageMismatch(f"image {w}x{h} px gives {dx:.1f} dpi across and {dy:.1f} dpi down "
                           f"against its ALTO page ({old.width:g}x{old.height:g} {old.unit})")
    return "inch1200", (dx + dy) / 2


def _physical_img_nr(old: OldAlto, page: BatchPage) -> int:
    if old.physical_img_nr is not None:
        return old.physical_img_nr
    if page.image.stem.isdigit():                 # 0008.jp2 -> 8, NDNP's reel sequence number
        return int(page.image.stem)
    raise ValueError("the old ALTO file has no PHYSICAL_IMG_NR and the image name is not a number")


def find_pages(batch: str | Path) -> tuple[list[BatchPage], list[Path]]:
    """Every ``.jp2`` below *batch* that has an ALTO file beside it (same stem,
    ``.xml``), in path order; and the images that have none."""
    batch = Path(batch)
    pages, without = [], []
    for image in sorted((p for p in batch.rglob("*") if p.suffix.lower() == ".jp2" and p.is_file()),
                        key=lambda p: p.relative_to(batch).as_posix()):
        alto = next((a for a in (image.with_suffix(".xml"), image.with_suffix(".XML")) if a.is_file()), None)
        if alto is not None and is_alto(alto):
            pages.append(BatchPage(image, alto, alto.relative_to(batch)))
        else:
            without.append(image)
    return pages, without


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def reocr_page(pipe, page: BatchPage, output: Path, *, merge: bool = True,
               fallback_dpi: float | None = None) -> dict:
    """OCR one page and write its replacement ALTO to *output*; returns stats."""
    from PIL import Image

    from newspaper_ocr.formatters.alto import AltoFormatter

    old_bytes = page.alto.read_bytes()
    old = read_alto(old_bytes)
    with Image.open(page.image) as im:
        im.load()
        image = im.convert("RGB") if im.mode != "RGB" else im.copy()
    try:
        units, dpi = page_scale(image.size, old)
        dpi_source = "alto"
    except PageMismatch:
        raise
    except ValueError:
        if fallback_dpi is None:
            raise
        units, dpi, dpi_source = "inch1200", float(fallback_dpi), "option"
    # Same unit as the old file: write its exact page size (ABBYY's isn't always pixels x 4).
    page_size = (old.width, old.height) if dpi_source == "alto" and old.unit == units else None
    formatter = AltoFormatter(units=units, dpi=dpi or 300, file_name=old.file_name or page.image.name,
                              physical_img_nr=_physical_img_nr(old, page), language=old.language,
                              page_size=page_size)
    layout = pipe.analyze(image)
    xml = formatter.format(layout)
    words = xml.count("<String ")
    merged = 0
    if merge:
        from newspaper_ocr.alto_merge import fill_from_existing

        xml, merged = fill_from_existing(xml, old_bytes.decode("utf-8"))
    _write_atomic(output, xml.encode("utf-8"))
    return {"units": units, "dpi": None if dpi is None else round(dpi, 1), "dpi_source": dpi_source,
            "words": words, "merged": merged, "old_words": old.words}


def _check_dirs(batch: Path, outdir: Path) -> None:
    b, o = batch.resolve(), outdir.resolve()
    if b == o or b in o.parents or o in b.parents:
        raise ValueError("--outdir must be outside the batch (and the batch outside --outdir)")


def run_reocr(pipe, batch: str | Path, outdir: str | Path, *, merge: bool = True,
              skip_existing: bool = False, shard: tuple[int, int] | None = None,
              log_path: str | Path | None = None, fallback_dpi: float | None = None,
              on_page=None) -> BatchSummary:
    """Write a replacement ALTO file under *outdir* for each page of *batch*.

    Like :func:`newspaper_ocr.batch.run_batch`: each file is written atomically,
    a failing page is logged and skipped, and *shard* ``(i, n)`` takes every
    n-th page starting at i.  Images without an ALTO file are logged as skipped.
    """
    from newspaper_ocr.batch import shard_inputs

    batch, outdir = Path(batch), Path(outdir)
    _check_dirs(batch, outdir)
    pages, without = find_pages(batch)
    pages = shard_inputs(pages, shard)
    if shard is None:
        without_records = [{"source": str(p), "output": None, "status": "skipped", "seconds": 0.0,
                            "reason": "no ALTO file beside the image"} for p in without]
    else:
        without_records = []
    summary = BatchSummary()
    start = time.monotonic()
    log = None
    if log_path:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        log = open(log_path, "a", encoding="utf-8")
    try:
        for record in _records(pipe, pages, outdir, merge, skip_existing, fallback_dpi, without_records):
            summary.counts[record["status"]] += 1
            if log:
                log.write(json.dumps(record) + "\n")
                log.flush()
            if on_page:
                on_page(record)
    finally:
        if log:
            log.close()
    summary.seconds = time.monotonic() - start
    return summary


def _records(pipe, pages, outdir, merge, skip_existing, fallback_dpi, without_records) -> Iterator[dict]:
    yield from without_records
    for page in pages:
        output = outdir / page.rel
        record = {"source": str(page.image), "output": str(output)}
        if skip_existing and output.exists():
            yield {**record, "status": "skipped", "seconds": 0.0, "reason": "output exists"}
            continue
        t0 = time.monotonic()
        try:
            stats = reocr_page(pipe, page, output, merge=merge, fallback_dpi=fallback_dpi)
        except Exception as exc:  # one bad page must not end the run
            yield {**record, "status": "error", "seconds": round(time.monotonic() - t0, 2),
                   "error": f"{type(exc).__name__}: {exc}",
                   "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-2000:]}
            continue
        yield {**record, "status": "ok", "seconds": round(time.monotonic() - t0, 2), **stats}


# --- completing the output batch -------------------------------------------------------------

@dataclass
class FinishSummary:
    """What :func:`finish_batch` did."""

    copied: int = 0             # files brought over from the batch
    kept_old_ocr: list[Path] = field(default_factory=list)   # page ALTO files copied, not replaced
    replaced: int = 0           # page ALTO files that are new
    manifests: list[str] = field(default_factory=list)       # bag files rewritten


def finish_batch(batch: str | Path, outdir: str | Path, *, hardlinks: bool = True) -> FinishSummary:
    """Make *outdir* a complete copy of *batch* with the new ALTO files in it.

    Every file of *batch* that *outdir* doesn't have is copied (hard-linked
    when *hardlinks* and the two are on one filesystem: nothing here writes to
    a file in place, so the batch's own files are never changed).  A page whose
    new ALTO file is missing (it failed or was skipped) gets the old one.  If
    *batch* is a BagIt bag, the checksums of the replaced ALTO files, the
    tag manifests and ``Payload-Oxum`` are brought up to date.
    """
    batch, outdir = Path(batch), Path(outdir)
    _check_dirs(batch, outdir)
    pages, _ = find_pages(batch)
    page_alto = {p.rel.as_posix() for p in pages}
    summary = FinishSummary()
    for stale in outdir.rglob("*.tmp*"):         # left by a run that was killed mid-write
        if stale.is_file() and re.fullmatch(r".+\.tmp\d+", stale.name):
            stale.unlink()
    for src in sorted(p for p in batch.rglob("*") if p.is_file()):
        rel = src.relative_to(batch)
        dst = outdir / rel
        if dst.exists():
            if rel.as_posix() in page_alto:
                summary.replaced += 1
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        _link_or_copy(src, dst, hardlinks)
        summary.copied += 1
        if rel.as_posix() in page_alto:
            summary.kept_old_ocr.append(rel)
    if (batch / "bagit.txt").is_file():
        summary.manifests = update_bag(outdir, sorted(page_alto))
    return summary


def _link_or_copy(src: Path, dst: Path, hardlinks: bool) -> None:
    if hardlinks:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def _hash(path: Path, alg: str) -> str:
    h = hashlib.new(alg)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _manifest(path: Path) -> list[tuple[str, str]]:
    """``(checksum, path)`` lines of a BagIt manifest, in file order."""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, _, name = line.partition(" ")
            out.append((digest, name.lstrip(" *")))
    return out


def _write_manifest(path: Path, entries: list[tuple[str, str]]) -> None:
    _write_atomic(path, "".join(f"{d}  {n}\n" for d, n in entries).encode("utf-8"))


def update_bag(root: str | Path, changed: list[str]) -> list[str]:
    """Bring a BagIt bag's checksums up to date after *changed* payload files
    (paths below the payload directory ``data/`` or the bag root) were replaced.

    Rewrites the ``manifest-<alg>.txt`` lines of those files, ``Payload-Oxum``
    in ``bag-info.txt`` and every ``tagmanifest-<alg>.txt``.  Returns the names
    of the files it rewrote.
    """
    root = Path(root)
    rewritten = []
    wanted = set(changed)
    for mpath in sorted(root.glob("manifest-*.txt")):
        alg = mpath.stem.split("-", 1)[1]
        entries = _manifest(mpath)
        new = []
        for digest, name in entries:
            rel = name[len("data/"):] if name.startswith("data/") else name
            if (rel in wanted or name in wanted) and (root / name).is_file():
                digest = _hash(root / name, alg)
            new.append((digest, name))
        if new != entries:
            _write_manifest(mpath, new)
            rewritten.append(mpath.name)
    info = root / "bag-info.txt"
    manifests = sorted(root.glob("manifest-*.txt"))
    if info.is_file() and manifests:
        names = [n for _, n in _manifest(manifests[0])]
        octets = sum((root / n).stat().st_size for n in names if (root / n).is_file())
        text = info.read_text(encoding="utf-8")
        updated, n = re.subn(r"(?m)^Payload-Oxum:.*$", f"Payload-Oxum: {octets}.{len(names)}", text)
        if n and updated != text:
            _write_atomic(info, updated.encode("utf-8"))
            rewritten.append(info.name)
    for tpath in sorted(root.glob("tagmanifest-*.txt")):
        alg = tpath.stem.split("-", 1)[1]
        entries = _manifest(tpath)
        new = [(_hash(root / n, alg) if (root / n).is_file() else d, n) for d, n in entries]
        if new != entries:
            _write_manifest(tpath, new)
            rewritten.append(tpath.name)
    return rewritten


def verify_bag(root: str | Path) -> list[str]:
    """Problems with a bag: files whose checksum doesn't match its manifests,
    missing files, and a wrong ``Payload-Oxum``.  Empty when it is valid."""
    root = Path(root)
    problems = []
    for mpath in sorted(root.glob("manifest-*.txt")) + sorted(root.glob("tagmanifest-*.txt")):
        alg = mpath.stem.split("-", 1)[1]
        for digest, name in _manifest(mpath):
            path = root / name
            if not path.is_file():
                problems.append(f"{mpath.name}: {name} is missing")
            elif _hash(path, alg) != digest.lower():
                problems.append(f"{mpath.name}: {name} does not match its checksum")
    info, manifests = root / "bag-info.txt", sorted(root.glob("manifest-*.txt"))
    if info.is_file() and manifests:
        m = re.search(r"(?m)^Payload-Oxum:\s*(\d+)\.(\d+)", info.read_text(encoding="utf-8"))
        if m:
            names = [n for _, n in _manifest(manifests[0])]
            octets = sum((root / n).stat().st_size for n in names if (root / n).is_file())
            if (int(m.group(1)), int(m.group(2))) != (octets, len(names)):
                problems.append(f"bag-info.txt: Payload-Oxum is {m.group(1)}.{m.group(2)}; "
                                f"the payload is {octets}.{len(names)}")
    return problems
