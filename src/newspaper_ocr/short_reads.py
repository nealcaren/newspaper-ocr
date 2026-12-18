"""Find region reads that came back short, and re-read them (issue #54).

A VLM sometimes reads a box it was given only partly: a garbled line or two
from a paragraph, the right edge of each line, a few words from a tall strip.
Nothing downstream notices, since the box is covered and its read isn't empty
or looping.  On the 19 NewsBench pages this was where almost all of MinerU's
missed text was (97% of it sat inside boxes MinerU read short).

A short read is sparse for its box: few words for its area next to the
page's other text boxes.  That picks a few candidate boxes per page (about 3
on NewsBench, catching all 9 short boxes), and Tesseract, which is fast and
reads every word it sees, then reads each candidate crop as evidence: a box
holding many confident Tesseract words but few words in the recognizer's read
was read short.  (Tesseract on the whole page instead is slow on a broadsheet
and its page segmentation fails on scans with a black surround.)  Re-reading the same crop with
the same model returns the same text, but small changes to the crop don't:
a white margin, a little page context, a 2x upscale, or reading it in bands
each recovered most of a short box on some of the pages, and none on all of
them.  So every variant is read, and the one that agrees best with
Tesseract's words is kept, if it's clearly better than the original.  The
words still come from the recognizer; Tesseract only flags and judges.
"""

from __future__ import annotations

import csv
import io
import os
import re
import statistics
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from PIL import Image, ImageOps

from newspaper_ocr import chunking
from newspaper_ocr.labels import BODY, CAPTION, TITLE, role
from newspaper_ocr.models import BBox, PageLayout, Region

#: A Tesseract word counts as evidence at this confidence or above.
TESS_CONF = 60
#: A box needs this many confident Tesseract words to be judged at all.
MIN_WORDS = 20
#: Flag a box whose read has under this share of Tesseract's word count; a
#: box is a candidate when its words per pixel are under this share of the
#: page median.
MAX_RATIO = 0.7
#: Read boxes (10+ words) needed for a page median of words per pixel.
MIN_BASELINE = 3
#: Without a median, at most this many leaf boxes (largest first) are checked.
MAX_UNBASED = 12
#: A re-read replaces the original when its recall of Tesseract's words is at
#: least this much higher.
MIN_GAIN = 0.15
#: White margin (px) and page context (px) for the re-read variants.
PAD = 48
CONTEXT = 24
#: The re-read variants, in the order :func:`_variants` builds them.
VARIANTS = ("pad", "context", "upscale", "bands")

_EVIDENCE = re.compile(r"[A-Za-z]{2,}[.,;:]?")
_WORD = re.compile(r"[a-z]{2,}")
_ROLES = {BODY, TITLE, CAPTION}


def tesseract_words(image: Image.Image, lang: str = "eng",
                    timeout: int = 120) -> Counter | None:
    """Confident words in Tesseract's read of a crop (``--psm 6``, a block
    of text); None if Tesseract isn't available or fails."""
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        image.convert("L").save(f.name)
        try:
            # One thread per call: the crops are read in a thread pool, and
            # Tesseract 4 otherwise starts an OpenMP thread per core in each
            # call, which with several page workers on one node made the check
            # ~5x slower and pushed pages past a 600-s timeout.
            out = subprocess.run(
                ["tesseract", f.name, "stdout", "--psm", "6", "-l", lang, "tsv"],
                capture_output=True, text=True, timeout=timeout, check=True,
                env={**os.environ, "OMP_THREAD_LIMIT": "1"}).stdout
        except (FileNotFoundError, subprocess.SubprocessError):
            return None
        finally:
            Path(f.name).unlink(missing_ok=True)
    words = Counter()
    for row in csv.DictReader(io.StringIO(out), delimiter="\t", quoting=csv.QUOTE_NONE):
        try:
            conf = float(row["conf"])
        except (KeyError, TypeError, ValueError):
            continue
        text = (row.get("text") or "").strip()
        if conf >= TESS_CONF and _EVIDENCE.fullmatch(text):
            words[text.strip(".,;:").lower()] += 1
    return words


def _tokens(text: str) -> Counter:
    return Counter(_WORD.findall((text or "").lower()))


def _inside(a: BBox, b: BBox, slack: int = 5) -> bool:
    return (a.x0 >= b.x0 - slack and a.y0 >= b.y0 - slack
            and a.x1 <= b.x1 + slack and a.y1 <= b.y1 + slack)


def _area(b: BBox) -> int:
    return max(0, b.width) * max(0, b.height)


def _recall(text: str, ref: Counter) -> float:
    return sum((_tokens(text) & ref).values()) / max(1, sum(ref.values()))


def candidates(regions: list[Region]) -> list[Region]:
    """Text boxes whose read is sparse for their size: words per pixel under
    :data:`MAX_RATIO` of the page median, in a box big enough to hold
    :data:`MIN_WORDS` words at that median.

    Only leaf boxes count: a box with other regions inside it (a list whose
    items were read as their own regions) isn't a candidate, so re-reading it
    can't duplicate their text.  On a page with too few read boxes for a
    median (:data:`MIN_BASELINE`), the largest leaf text boxes (at most
    :data:`MAX_UNBASED`) are candidates and the Tesseract evidence alone
    decides.  (A page where every box was read
    equally short has no sparse box and isn't caught.)
    """
    text = [r for r in regions if role(r.label) in _ROLES and r.image is not None
            and _area(r.bbox)
            and not any(q is not r and _inside(q.bbox, r.bbox) for q in regions)]
    dens = [n / _area(r.bbox) for r in text if (n := sum(_tokens(r.text).values())) >= 10]
    if len(dens) < MIN_BASELINE:
        return sorted(text, key=lambda r: -_area(r.bbox))[:MAX_UNBASED]
    median = statistics.median(dens)
    return [r for r in text if _area(r.bbox) * median >= MIN_WORDS
            and sum(_tokens(r.text).values()) < MAX_RATIO * median * _area(r.bbox)]


def find_short(regions: list[Region],
               evidence: Callable[[Image.Image], Counter | None] = tesseract_words,
               workers: int = 4) -> list[tuple[Region, Counter]]:
    """Candidate regions (:func:`candidates`) whose read has under
    :data:`MAX_RATIO` of the confident words *evidence* finds in the crop,
    with those words."""
    cands = candidates(regions)
    if not cands:
        return []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        refs = list(pool.map(lambda r: evidence(r.image), cands))
    out = []
    for r, ref in zip(cands, refs):
        if ref is None or sum(ref.values()) < MIN_WORDS:
            continue
        if sum(_tokens(r.text).values()) < MAX_RATIO * sum(ref.values()):
            out.append((r, ref))
    return out


def _variants(region: Region, page: Image.Image) -> list[tuple[str, list[Image.Image]]]:
    """Crops to re-read *region* from; each is one image or a list of bands."""
    crop = region.image.convert("RGB")
    b = region.bbox
    w, h = crop.size
    ctx = page.crop((max(0, b.x0 - CONTEXT), max(0, b.y0 - CONTEXT),
                     min(page.width, b.x1 + CONTEXT), min(page.height, b.y1 + CONTEXT)))
    band_h = max(400, int(1.5 * w))
    if h <= 1.2 * band_h:
        band_h = max(200, h // 2 + 20)
    bands = [crop.crop((0, y0, w, y1))
             for y0, y1 in chunking.chunk_spans(h, band_h, int(0.1 * band_h))]
    out = [
        ("pad", [ImageOps.expand(crop, border=PAD, fill="white")]),
        ("context", [ctx.convert("RGB")]),
        ("upscale", [crop.resize((2 * w, 2 * h), Image.LANCZOS)]),
        ("bands", bands),
    ]
    # Residual and gap crops have other regions painted out; page context
    # would bring their text back in.
    if region.engine == "residual" or region.source == "gap":
        out = [v for v in out if v[0] != "context"]
    return out


def repair(layout: PageLayout, recognizer,
           evidence: Callable[[Image.Image], Counter | None] = tesseract_words) -> PageLayout:
    """Re-read the regions of *layout* that *evidence* shows were read short.

    The best clean re-read (by recall of the box's Tesseract words) replaces
    the read when it gains at least :data:`MIN_GAIN`; the original is kept in
    ``text_primary``.  All variants of all flagged boxes go to the recognizer
    in one batch when it reads a page's regions together.
    """
    flagged = find_short(layout.regions, evidence)
    if not flagged:
        return layout
    jobs, reads = [], []
    for r, ref in flagged:
        for name, images in _variants(r, layout.image):
            for img in images:
                jobs.append((id(r), name))
                # Body boxes are read as plain text: a recognizer may skip a
                # label like MinerU's "list".
                label = "text" if role(r.label) == BODY else r.label
                reads.append(Region(bbox=BBox(0, 0, *img.size), image=img, label=label))
    batch = getattr(recognizer, "recognize_regions", None)
    if batch is not None:
        reads = batch(layout.image, reads)
    else:
        reads = [recognizer.recognize(q) for q in reads]
    texts: dict[tuple[int, str], list[str]] = {}
    clean: dict[tuple[int, str], bool] = {}
    for key, q in zip(jobs, reads):
        texts.setdefault(key, []).append(q.text or "")
        clean[key] = clean.get(key, True) and q.status == "ok"
    for r, ref in flagged:
        base = _recall(r.text, ref)
        best, best_recall = None, base
        for name in VARIANTS:
            key = (id(r), name)
            if key not in texts or not clean[key]:
                continue
            parts = [t for t in texts[key] if t.strip()]
            # The same overlap merge as the pipeline's chunked re-read.
            text = chunking.merge_chunk_texts(parts) if len(parts) > 1 else "".join(parts)
            rc = _recall(text, ref)
            if rc > best_recall:
                best, best_recall = text, rc
        if best is not None and best_recall >= base + MIN_GAIN:
            r.text_primary = r.text_primary or r.text
            r.text = best
            r.status = "ok"         # only clean re-reads are taken
    return layout
