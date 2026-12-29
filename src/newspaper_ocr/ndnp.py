"""Re-OCR an NDNP batch: new ALTO for every page, in place of the old, ready to reload.

``newspaper-ocr ndnp BATCH_DIR --outdir NEW_BATCH_DIR`` (or :func:`reocr_batch`).  For each page image
(``*.jp2``) with a sibling ALTO file (``<stem>.xml``):

1. The old ALTO gives the page's ``sourceImageInformation/fileName``, ``Page/@PHYSICAL_IMG_NR``,
   ``MeasurementUnit``, page size and ``TextBlock/@language``.
2. The resolution comes from the image and the old page size (``inch1200``: ``image px * 1200 / WIDTH``
   across and down), so the new file's ``Page`` has the old ``WIDTH`` and ``HEIGHT`` exactly and highlights
   land where Open ONI scales them.  A page whose two resolutions differ by more than 1% (the image isn't
   the one the old ALTO describes) is skipped, not written with shifted boxes.
3. The page is read by the pipeline (with word geometry) and written as NDNP ALTO with those values.
4. :func:`~newspaper_ocr.alto_merge.fill_from_existing` adds the old file's dictionary words that have
   nothing of ours nearby, so no searchable word is lost (``merge=False`` to skip).
5. The file goes to the same relative path under the output folder.

Pages without an old ALTO are skipped and logged (``no_alto``).  Everything else in the batch is left alone
unless ``copy_rest``: then the output is a complete batch, and the files that record the ALTO files'
fixity are brought up to date: the BagIt manifests (with ``tagmanifest`` and ``Payload-Oxum``) and, in the
issue METS that carry PREMIS (the validated ``*_1.xml``), each replaced file's digest, size and creating
application.  Open ONI checks none of these when loading; ``bagit validate`` and LC's validator do.

The per-page PDFs keep the old OCR as their hidden text (Open ONI only serves them for download); Open ONI
builds a page's text and word coordinates from the ALTO alone, so no ``ocr.txt`` or ``ocr.xml`` is needed.
To reload a batch Open ONI already has, ``purge_batch`` it, then ``load_batch``.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import time
import traceback
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

#: How far the across and down resolutions may differ before a page is skipped.
DPI_TOLERANCE = 0.01


class BadAlto(ValueError):
    """The old ALTO file can't be read for what its replacement must keep."""


class SizeMismatch(ValueError):
    """The page image isn't the one the old ALTO describes."""


class UnsupportedUnits(ValueError):
    """The old ALTO measures in a unit the replacement can't write (``mm10``)."""


@dataclass
class OldAlto:
    """What a replacement must keep from the ALTO file it replaces."""
    file_name: str
    physical_img_nr: int
    unit: str
    width: float | None             # None when the old Page gives no size
    height: float | None
    language: str = "eng"


def _tag(e) -> str:
    return e.tag.split("}")[-1]


def is_alto(path: Path) -> bool:
    """Whether *path* is an ALTO file (its root element is ``alto``)."""
    return _root_is(path, "alto")


def read_old_alto(path: Path) -> OldAlto:
    """The values a replacement keeps from the ALTO file at *path*."""
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, LookupError, ValueError) as e:
        raise BadAlto(f"{path}: {e}") from e
    if _tag(root).lower() != "alto":
        raise BadAlto(f"{path} is not ALTO")
    els = list(root.iter())
    pages = [e for e in els if _tag(e) == "Page"]
    if len(pages) != 1:
        raise BadAlto(f"{path} has {len(pages)} pages; NDNP ALTO has one")
    page = pages[0]
    unit = next((e.text.strip() for e in els if _tag(e) == "MeasurementUnit" and e.text), "pixel")
    name = next((e.text.strip() for e in els if _tag(e) == "fileName" and e.text), "")
    langs = Counter(e.get("language") or e.get("LANG") for e in els if _tag(e) == "TextBlock")
    langs.pop(None, None)
    try:
        nr = int(page.get("PHYSICAL_IMG_NR", "1"))
    except ValueError as e:
        raise BadAlto(f"{path}: PHYSICAL_IMG_NR must be an integer") from e
    if page.get("WIDTH") is None and page.get("HEIGHT") is None:
        w = h = None
    else:
        try:
            w, h = float(page.get("WIDTH")), float(page.get("HEIGHT"))
        except (TypeError, ValueError) as e:
            raise BadAlto(f"{path}: Page needs both WIDTH and HEIGHT as numbers") from e
        if not (w > 0 and h > 0 and math.isfinite(w) and math.isfinite(h)):
            raise BadAlto(f"{path}: Page WIDTH and HEIGHT must be positive")
    return OldAlto(name, nr, unit, w, h, langs.most_common(1)[0][0] if langs else "eng")


def page_dpi(image_size: tuple[int, int], old: OldAlto, tolerance: float = DPI_TOLERANCE,
             fallback: float | None = None):
    """The (across, down) resolution that maps the image onto the old ALTO's page (``inch1200``), or None
    for ``pixel`` files.  Raises SizeMismatch when the image doesn't fit the old page.  *fallback* is the
    resolution for an old page with no size (without it, such a page is BadAlto)."""
    iw, ih = image_size
    if old.unit not in ("inch1200", "pixel"):
        raise UnsupportedUnits(f"measurement unit {old.unit!r} (inch1200 and pixel are supported)")
    if old.width is None:
        if old.unit == "pixel":
            return None
        if fallback is None:
            raise BadAlto("the old Page gives no WIDTH or HEIGHT; give the scans' resolution (--dpi)")
        return float(fallback), float(fallback)
    if old.unit == "inch1200":
        dx, dy = iw * 1200 / old.width, ih * 1200 / old.height
        if abs(dx - dy) > tolerance * max(dx, dy):
            raise SizeMismatch(f"image {iw}x{ih} doesn't fit the old page {old.width:g}x{old.height:g} "
                             f"({dx:.1f} vs {dy:.1f} dpi)")
        return dx, dy
    if (iw, ih) != (old.width, old.height):          # pixel: the new Page is the image, so it must be the old one
        raise SizeMismatch(f"image {iw}x{ih} isn't the old page's {old.width:g}x{old.height:g} pixels")
    return None


def find_pages(batch_dir: Path, extensions=(".jp2",)) -> list[tuple[Path, Path | None]]:
    """Every page image under *batch_dir*, with its sibling ALTO file (None when there is none)."""
    out = []
    for img in sorted(p for p in Path(batch_dir).rglob("*") if p.suffix.lower() in extensions and p.is_file()):
        # the name as it is on disk (on a case-insensitive filesystem 0001.xml would also open 0001.XML)
        alto = next((x for x in sorted(img.parent.glob(img.stem + ".*"))
                     if x.suffix.lower() == ".xml" and x.stem == img.stem and x.is_file() and is_alto(x)), None)
        out.append((img, alto))
    return out


def reocr_page(pipe, image: Path, alto: Path, out: Path, merge: bool = True, dpi: float | None = None) -> dict:
    """Read *image*, write its replacement for *alto* to *out*, and return the page's numbers."""
    from PIL import Image
    from newspaper_ocr.formatters.alto import AltoFormatter
    old = read_old_alto(alto)
    with Image.open(image) as im:
        size = im.size
    res = page_dpi(size, old, fallback=dpi)
    layout = pipe.analyze(image)
    profile = getattr(pipe, "profile", None)             # a named profile's: recorded in the file
    fmt = AltoFormatter(settings=profile.alto_settings() if profile else "", units=old.unit, dpi=res or 300, file_name=old.file_name or image.name,
                        physical_img_nr=old.physical_img_nr, language=old.language)
    xml = fmt.format(layout)
    words = xml.count("<String ")
    merged = 0
    merge_note = None
    if merge and old.width is None:
        merge_note = "skipped: the old page has no size"
    elif merge and old.language.lower() not in ("eng", "en"):
        merge_note = f"skipped: the dictionary is English, the page is {old.language}"
    elif merge:                                          # the merge maps the old page onto ours by its size
        from newspaper_ocr.alto_merge import fill_from_existing
        xml, merged = fill_from_existing(xml, alto.read_text(encoding="utf-8"))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + f".tmp{os.getpid()}")
    tmp.write_text(xml, encoding="utf-8")
    os.replace(tmp, out)
    rec = dict(words=words, merged=merged, dpi=[round(d, 2) for d in res] if res else None,
               unit=old.unit, physical_img_nr=old.physical_img_nr)
    if unread := sum(r.status in ("error", "timeout") for r in layout.regions):
        rec["unread"] = unread                           # regions whose read failed: not in the file
    if merge_note:
        rec["merge"] = merge_note
    return rec


#: Every ALTO file this module writes says so; only those count as replaced (a rerun can tell them from old
#: files copied in for pages that failed).
MARKER = "<softwareName>newspaper-ocr</softwareName>"


def is_ours(path: Path, source: Path | None = None) -> bool:
    """Whether the ALTO file at *path* was written by newspaper-ocr (its ``Description`` says so) and, with
    *source*, isn't just a copy of that old file (a batch re-OCR'd before)."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            head = ""
            while "</Description>" not in head and len(head) < (1 << 20):
                chunk = f.read(65536)
                if not chunk:
                    break
                head += chunk
    except OSError:
        return False
    if MARKER not in head.split("</Description>")[0]:
        return False
    if source is not None and source.is_file() and source.stat().st_size == path.stat().st_size:
        return source.read_bytes() != path.read_bytes()
    return True


@dataclass
class Summary:
    counts: Counter = field(default_factory=Counter)
    words: int = 0
    merged: int = 0
    replaced: list = field(default_factory=list)          # new ALTO files written or kept, relative to the output
    seconds: float = 0.0
    notes: list = field(default_factory=list)

    @property
    def errors(self) -> int:
        return self.counts["error"]


def _inside(a: Path, b: Path) -> bool:
    """Whether *a* is *b* or below it (the same folder under another name too: ``DIE`` is ``die`` on a Mac)."""
    a, b = a.resolve(), b.resolve()
    return any(p == b or (p.exists() and b.exists() and os.path.samefile(p, b)) for p in (a, *a.parents))


def check_outdir(batch_dir, outdir) -> None:
    """ValueError when the new batch would be written into the old one, or around it."""
    if _inside(Path(outdir), Path(batch_dir)) or _inside(Path(batch_dir), Path(outdir)):
        raise ValueError("write the new batch to a folder outside the old one (--outdir)")


def reocr_batch(pipe, batch_dir, outdir, merge: bool = True, skip_existing: bool = False,
                log_path=None, shard: tuple[int, int] | None = None, copy_rest: bool = False,
                on_page=None, files=None, dpi: float | None = None) -> Summary:
    """Re-OCR every page of the NDNP batch in *batch_dir* into *outdir* (see the module docstring).

    *pipe* is a :class:`~newspaper_ocr.pipeline.Pipeline`, normally with word geometry on; its own
    formatter isn't used.  Each page is written atomically, a failing page is logged and skipped (a profile's
    server that is down stops the run: :class:`~newspaper_ocr.recognizers.server.ServerFailing`), and with
    *skip_existing* a page whose new ALTO (one newspaper-ocr wrote) exists is left alone.  *files* limits the
    run to those page images; *dpi* is used only for an old ALTO that gives no page size.  *log_path* gets one
    JSON line per page (status, seconds, words written, words merged from the old file, resolution used).
    """
    from newspaper_ocr.batch import shard_inputs
    from newspaper_ocr.recognizers.server import ServerFailing
    t0 = time.monotonic()
    batch_dir, outdir = Path(batch_dir), Path(outdir)
    check_outdir(batch_dir, outdir)
    summary = Summary()
    every = find_pages(batch_dir)
    pages = every
    if files is not None:
        wanted = {Path(f).resolve() for f in files}
        pages = [p for p in pages if p[0].resolve() in wanted]
    pages = shard_inputs(pages, shard)
    log = None
    if log_path:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        log = open(log_path, "a", encoding="utf-8")
    stop = None                                          # raised once the page is logged
    try:
        for image, alto in pages:
            rel = (alto or image.with_suffix(".xml")).relative_to(batch_dir)
            out = outdir / rel
            rec = dict(source=str(image), output=str(out), status="ok", seconds=0.0)
            t1 = time.monotonic()
            if alto is None:
                rec["status"] = "no_alto"
            elif skip_existing and is_ours(out, alto):
                rec["status"] = "skipped"
            else:
                try:
                    rec.update(reocr_page(pipe, image, alto, out, merge=merge, dpi=dpi))
                    summary.words += rec["words"]
                    summary.merged += rec["merged"]
                except UnsupportedUnits as e:
                    rec.update(status="unsupported_units", error=str(e))
                except SizeMismatch as e:
                    rec.update(status="size_mismatch", error=str(e))
                except BadAlto as e:
                    rec.update(status="bad_alto", error=str(e))
                except Exception as e:  # one bad page must not end the run
                    if isinstance(e, ServerFailing):     # but a server that is down would fail them all
                        stop = e
                    rec.update(status="error", error=f"{type(e).__name__}: {e}",
                               traceback="".join(traceback.format_exception(type(e), e, e.__traceback__))[-2000:])
            rec["seconds"] = round(time.monotonic() - t1, 2)
            summary.counts[rec["status"]] += 1
            if log:
                log.write(json.dumps(rec) + "\n")
                log.flush()
            if on_page:
                on_page(rec)
            if stop is not None:
                raise stop
    finally:
        if log:
            log.close()
    # the new ALTO files the output holds now (this run's and earlier runs'), whatever this run did
    summary.replaced = [a.relative_to(batch_dir) for _, a in every
                        if a is not None and is_ours(outdir / a.relative_to(batch_dir), a)]
    if copy_rest:
        if shard is not None or files is not None:
            summary.notes.append("copy_rest skipped: run it once over the whole batch, not per shard or file list")
        else:
            copy_batch_rest(batch_dir, outdir, summary.replaced)
            changed = list(summary.replaced) + update_premis(outdir, summary.replaced)
            bag = update_bag(outdir, changed)
            if bag is not None:
                summary.notes += bag or ["updated the BagIt manifests, tagmanifests and Payload-Oxum"]
    elif (batch_dir / "bagit.txt").exists() or any(batch_dir.rglob("*_1.xml")):
        summary.notes.append("the batch's BagIt manifests and METS PREMIS still describe the old ALTO "
                             "(use --copy-rest to write a complete batch with them updated)")
    if any(batch_dir.rglob("*.pdf")):
        summary.notes.append("the per-page PDFs keep the old OCR as their hidden text")
    summary.seconds = time.monotonic() - t0
    return summary


def copy_batch_rest(batch_dir: Path, outdir: Path, replaced) -> int:
    """Make *outdir* the rest of the batch: every file of *batch_dir* except the *replaced* ALTO files (ours,
    kept).  Small metadata (XML, text and bag files) is copied fresh every time, so METS and manifests start
    from the source before they are updated; large files (images, PDFs) are copied when missing or changed."""
    done = {Path(p) for p in replaced}
    n = 0
    for p in sorted(Path(batch_dir).rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(batch_dir)
        if rel in done:
            continue
        dest = outdir / rel
        small = p.suffix.lower() in (".xml", ".txt") or p.parent == Path(batch_dir)
        if (not small and dest.exists() and dest.stat().st_size == p.stat().st_size
                and dest.stat().st_mtime >= p.stat().st_mtime):
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
        n += 1
    return n


_HASHES = {"md5": "md5", "sha1": "sha1", "sha-1": "sha1", "sha256": "sha256", "sha-256": "sha256",
           "sha512": "sha512", "sha-512": "sha512"}


def _digest(path: Path, alg: str) -> str:
    h = hashlib.new(_HASHES[alg.lower()])
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read(path: Path) -> str:
    with open(path, encoding="utf-8", newline="") as f:
        return f.read()


def _write(path: Path, text: str) -> None:
    """Write *text* with the line endings the file had (a manifest written on Windows stays CRLF)."""
    old = _read(path) if path.exists() else ""
    if "\r\n" in old:
        text = text.replace("\r\n", "\n").replace("\n", "\r\n")
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def _href_path(href: str, base: Path) -> Path:
    """The file a METS ``FLocat`` href names, relative to the METS file's folder *base*."""
    h = href.strip().replace("\\", "/")
    p = Path(re.sub(r"^file:(//)?", "", h))
    return (p if p.is_absolute() else base / p).resolve()


def update_premis(root: Path, replaced, application: str = "newspaper-ocr") -> list[Path]:
    """In each METS file under *root* that has PREMIS for a replaced ALTO file (the validated ``*_1.xml``),
    set that file's digest (each fixity entry by its own algorithm), size and creating application to the new
    file's.  The METS is read with an XML parser to find which ``techMD`` describes which file; only those
    values are rewritten, and the rest of the file is left byte for byte.  Returns the METS files changed,
    relative to *root*."""
    replaced = {Path(p) for p in replaced}
    # by casefolded path: a METS may spell a name differently from the disk (0001.xml for 0001.XML)
    targets = {str((root / p).resolve()).casefold(): root / p for p in replaced}
    folders = set()
    for p in replaced:                                   # each replaced file's folder and those above it
        folders.update(q for q in Path(p).parents)
    changed = []
    for folder in sorted(folders):
        for mets in sorted(x for x in (root / folder).iterdir() if x.suffix.lower() == ".xml" and x.is_file()):
            if Path(folder) / mets.name in replaced or not _root_is(mets, "mets"):
                continue
            try:
                tree = ET.parse(mets).getroot()
            except (ET.ParseError, LookupError, ValueError):
                continue
            ids = {}                                              # techMD ID -> the replaced file it describes
            for f in tree.iter():
                if _tag(f) != "file" or not f.get("ADMID"):
                    continue
                for loc in f:
                    if _tag(loc) != "FLocat":
                        continue
                    href = next((v for k, v in loc.attrib.items() if k.split("}")[-1] == "href"), None)
                    target = targets.get(str(_href_path(href, mets.parent)).casefold()) if href else None
                    if target is not None:
                        for adm in f.get("ADMID").split():
                            ids[adm] = target
            if not ids:
                continue
            text = new = _read(mets)
            for adm, target in ids.items():
                # not a self-closing techMD: that one would run on to the next one's end
                block = re.search(r'<(\w+:)?techMD\b[^>]*\bID\s*=\s*["\']%s["\'][^>]*(?<!/)>.*?</(\w+:)?techMD>'
                                  % re.escape(adm), new, re.S)
                if not block:
                    continue
                b = block.group(0)

                def fix(m, target=target):                 # an algorithm and the digest after it (PREMIS order)
                    alg = m.group(2)
                    if alg.lower() not in _HASHES:
                        return m.group(0)
                    return f"{m.group(1)}{_digest(target, alg)}{m.group(3)}"
                b = re.sub(r'(messageDigestAlgorithm>\s*([^<\s]+)\s*</[^>]+>\s*<(?:\w+:)?messageDigest>)\s*'
                           r'[0-9A-Fa-f]+\s*(<)', fix, b)
                # opening tags only: the closing tag ends the same way
                b = re.sub(r'(<(?:\w+:)?size>)\s*\d+\s*(<)', r'\g<1>%d\g<2>' % target.stat().st_size, b)
                b = re.sub(r'(<(?:\w+:)?creatingApplicationName>)[^<]*(<)', r'\g<1>%s\g<2>' % application, b)
                new = new[:block.start()] + b + new[block.end():]
            if new != text:
                with open(mets, "w", encoding="utf-8", newline="") as f:
                    f.write(new)
                changed.append(mets.relative_to(root))
    return changed


def _root_is(path: Path, name: str) -> bool:
    """Whether the XML file at *path* has a root element called *name* (reads only its start)."""
    try:
        for _, e in ET.iterparse(path, events=("start",)):
            return _tag(e).lower() == name
    except (ET.ParseError, OSError, LookupError, ValueError):     # encodings Python or expat can't read
        return False
    return False


def _manifest_key(path: str) -> str:
    return re.sub(r"^\./", "", path.strip().replace("\\", "/"))


def update_bag(root: Path, changed) -> list[str] | None:
    """Bring a BagIt bag at *root* up to date after *changed* payload files (relative to *root*) were
    rewritten: their lines in every ``manifest-<alg>.txt``, ``Payload-Oxum`` in ``bag-info.txt``, then every
    ``tagmanifest-<alg>.txt``.  None when *root* isn't a bag; otherwise a list of problems (empty when the bag
    is consistent again)."""
    root = Path(root)
    if not (root / "bagit.txt").exists():
        return None
    problems = []
    # by casefolded path: a manifest may spell a name differently from the disk (0001.xml for 0001.XML)
    changed = {_manifest_key(Path(p).as_posix()).casefold(): _manifest_key(Path(p).as_posix()) for p in changed}

    def rehash(man: Path, keep, disk=lambda k: k) -> None:
        alg = man.stem.split("-", 1)[1]
        if alg.lower() not in _HASHES:
            problems.append(f"{man.name}: algorithm {alg} not supported; its entries weren't updated")
            return
        lines = []
        for ln in _read(man).splitlines():
            m = re.match(r"(\S+)(\s+\*?)(.+)$", ln)
            if m and keep(_manifest_key(m.group(3))):
                ln = f"{_digest(root / disk(_manifest_key(m.group(3))), alg)}{m.group(2)}{m.group(3)}"
            lines.append(ln)
        _write(man, "\n".join(lines) + "\n")

    for man in sorted(root.glob("manifest-*.txt")):
        rehash(man, lambda k: k.casefold() in changed, lambda k: changed[k.casefold()])
    info = root / "bag-info.txt"
    if info.exists():
        files = [p for p in (root / "data").rglob("*") if p.is_file()]
        oxum = f"{sum(p.stat().st_size for p in files)}.{len(files)}"
        text = _read(info)
        if "Payload-Oxum" in text:
            _write(info, re.sub(r"Payload-Oxum:[ \t]*[0-9.]+", f"Payload-Oxum: {oxum}", text))
    for tman in sorted(root.glob("tagmanifest-*.txt")):
        rehash(tman, lambda k: (root / k).is_file())
    return problems
