"""Word boxes for region-level reads: the recognizer's text on Tesseract's geometry.

Region-level recognizers (VLMs: OvisOCR3, GLM-OCR, MinerU) return a region's
text but no positions.  Searchable PDFs, ALTO and hit highlighting need a box
per word.  This pass keeps the recognizer's text — it is far more accurate
than Tesseract's — and finds where each of its words is printed:

1. **Tesseract words** on the region's crop (``--psm 6``: one block of text,
   so Tesseract's fragile page segmentation is skipped).  The region's words
   are aligned to them in order; a word that matches takes Tesseract's box
   (``exact``, ``fuzzy``, or ``hyphen`` for one word printed in two parts
   across a line end).  Matches out of top-to-bottom order are dropped.
2. **Printed lines** from the region's ink (row profile, split at minima when
   two lines touch), with the word gaps on each line (column profile).  Words
   between two matches are laid on the printed lines between them by
   character count; on a line whose gap count fits, each word takes one ink
   run (``snapped``), otherwise cuts snap to the nearest gap (``estimated``).
3. **Region boxes that miss their text.**  A layout model's box can stop short
   of the column edge or be misplaced outright.  Each region's sides are first
   widened to the nearest gutter if Tesseract then matches more of its words.
   A region whose box is still unusable (few words match) is relocated: its
   words are searched for in a whole-page Tesseract read, and the box of the
   largest run of matches replaces it.
4. Nothing to anchor to: words are laid out in rows inside the region
   (``block``).

Each word records how it was placed in ``Word.source`` and a matching
``confidence``.  On NewsBench pages 92-98% of words take Tesseract's own box;
on dense broadsheets about 80%, the rest on their printed line.

Needs the ``tesseract`` binary.
"""
from __future__ import annotations

import bisect
import csv
import math
import re
import shutil
import statistics
import subprocess
import tempfile
import os
import warnings
from difflib import SequenceMatcher

import numpy as np
from PIL import Image

from newspaper_ocr.labels import PICTURE_LABELS
from newspaper_ocr.markup import to_plain
from newspaper_ocr.models import BBox, Line, PageLayout, Word

#: Word.confidence by placement source.
CONFIDENCE = {"exact": 1.0, "fuzzy": 0.85, "hyphen": 0.9, "snapped": 0.7,
              "estimated": 0.4, "block": 0.2}
#: Below this share of its words matched, a region's box is considered misplaced.
MIN_MATCH = 0.4
#: A region side may widen by up to this share of its width to reach a gutter.
WIDEN_REACH = 0.35
#: Seconds one Tesseract call may take.
TESSERACT_TIMEOUT = 120

_norm = re.compile(r"[^a-z0-9]")


def norm(t: str) -> str:
    return _norm.sub("", t.lower())


# --- Tesseract ----------------------------------------------------------------

def tesseract_boxes(image: Image.Image, box: tuple[int, int, int, int] | None = None,
                    psm: int = 6, key=None) -> list[dict]:
    """Tesseract's words in *box* of *image* (page coordinates), in its reading
    order; each ``{t, raw, box, line, ord}``."""
    x0, y0 = (box[0], box[1]) if box else (0, 0)
    crop = image.crop(box) if box else image
    if crop.size[0] < 10 or crop.size[1] < 10:
        return []
    fd, name = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    try:
        crop.save(name)
        proc = subprocess.run(["tesseract", name, "stdout", "--psm", str(psm), "tsv"],
                              capture_output=True, text=True, timeout=TESSERACT_TIMEOUT)
    except subprocess.TimeoutExpired:
        warnings.warn(f"tesseract timed out on a {crop.size} crop; its words get estimated boxes")
        return []
    finally:
        os.unlink(name)
    if proc.returncode != 0:
        warnings.warn(f"tesseract failed ({proc.returncode}): {proc.stderr.strip()[:200]}")
        return []
    out = proc.stdout
    words = []
    for r in csv.DictReader(out.splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE):
        if r.get("level") != "5" or not norm(r.get("text") or ""):
            continue
        x, y, w, h = (int(r[k]) for k in ("left", "top", "width", "height"))
        o = tuple(int(r[k]) for k in ("block_num", "par_num", "line_num", "word_num"))
        words.append({"t": norm(r["text"]), "raw": r["text"],
                      "box": (x0 + x, y0 + y, x0 + x + w, y0 + y + h),
                      "line": (key, *o[:3]), "ord": o})
    words.sort(key=lambda w: w["ord"])
    return words


def match_share(words: list[str], cand: list[dict]) -> float:
    if not words or not cand:
        return 0.0
    sm = SequenceMatcher(None, [norm(w) for w in words], [c["t"] for c in cand], autojunk=False)
    return sum(m.size for m in sm.get_matching_blocks()) / len(words)


# --- ink geometry ---------------------------------------------------------------

def _otsu(a: np.ndarray) -> int:
    h = np.bincount(a.ravel(), minlength=256).astype(float)
    p = h / h.sum()
    w = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (mu[-1] * w - mu) ** 2 / (w * (1 - w))
    return int(np.nanargmax(s))


def ink_lines(gray: np.ndarray, box: tuple[int, int, int, int], lh: float) -> list[dict]:
    """Printed lines in *box* from the row ink profile, each with its word gaps.

    Slivers of a neighbouring column (narrow ink at either edge, across a blank
    run) and column rules are ignored.  Bands taller than ~1.7 lines are split at profile minima.
    """
    x0, y0, x1, y1 = box
    a = gray[y0:y1, x0:x1]
    if a.size == 0 or a.shape[0] < 3 or a.shape[1] < 3 or int(a.max()) - int(a.min()) < 16:
        return []                                         # blank or flat: nothing printed
    ink = a <= _otsu(a)                                     # Otsu: dark class is <= t
    ink[:, ink.mean(0) > 0.5] = False                       # column rules
    colink = ink.sum(0)
    blank = colink <= max(1, 0.003 * ink.shape[0])
    run = max(2, int(0.6 * lh))
    spans, k = [], 0
    while k < len(blank):                                    # ink spans between blank runs
        e = k
        while e < len(blank) and not (blank[e] and blank[e:e + run].all()):
            e += 1
        if e > k:
            spans.append((k, e))
        while e < len(blank) and blank[e]:
            e += 1
        k = e
    # Trim slivers of a neighbouring column: narrow ink spans at either edge,
    # cut off by a blank run.  Interior spans stay -- in a short block (a
    # headline) the word gaps line up into blank runs too.
    # A sliver touches the box edge; only boxes three lines or taller are
    # trimmed, at most one span a side.
    narrow, W = 0.15 * ink.shape[1], ink.shape[1]
    if ink.shape[0] >= 3 * lh:
        if len(spans) > 1 and spans[0][0] <= 2 and spans[0][1] - spans[0][0] < narrow:
            ink[:, :spans[1][0]] = False
            spans.pop(0)
        if len(spans) > 1 and spans[-1][1] >= W - 2 and spans[-1][1] - spans[-1][0] < narrow:
            ink[:, spans[-1][0]:] = False
            spans.pop()
    rows = ink.sum(1)
    on = rows > max(2, 0.01 * ink.shape[1])
    runs, k = [], 0
    while k < len(on):
        if on[k]:
            e = k
            while e < len(on) and on[e]:
                e += 1
            runs.append([k, e])
            k = e
        else:
            k += 1
    merged: list[list[int]] = []
    for r in runs:                                           # bridge dots and accents
        if merged and r[0] - merged[-1][1] < 0.12 * lh:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    lines = []
    for r0, r1 in merged:
        h = r1 - r0
        if h < 0.3 * lh:
            continue
        n = max(1, round(h / (1.15 * lh))) if h > 1.7 * lh else 1
        cuts = [r0]
        for j in range(1, n):                                # touching lines
            c = r0 + round(j * h / n)
            w = max(2, round(0.25 * lh))
            seg = rows[max(r0, c - w):min(r1, c + w)]
            cuts.append(max(r0, c - w) + int(np.argmin(seg)))
        cuts.append(r1)
        for c0, c1 in zip(cuts, cuts[1:]):
            cols = ink[c0:c1].sum(0) > 0
            xs = np.flatnonzero(cols)
            if len(xs) == 0:
                continue
            gaps, g = [], None
            for x in range(xs[0], xs[-1] + 1):
                if not cols[x]:
                    g = x if g is None else g
                elif g is not None:
                    if x - g >= 0.3 * lh:
                        gaps.append((x0 + g, x0 + x))
                    g = None
            lines.append({"y0": y0 + c0, "y1": y0 + c1, "x0": x0 + int(xs[0]),
                          "x1": x0 + int(xs[-1]) + 1, "gaps": gaps})
    return lines


def _runs(line: dict, px0: float, px1: float) -> list[tuple[int, int]]:
    edges = [line["x0"]] + [v for g in line["gaps"] for v in g] + [line["x1"]]
    out = [(edges[i], edges[i + 1]) for i in range(0, len(edges), 2)]
    return [(max(a, round(px0)), min(b, round(px1))) for a, b in out if px0 <= (a + b) / 2 < px1]


def _lay(words: list[str], line: dict, li, px0: float, px1: float) -> list[dict]:
    """Boxes for *words* on one printed line between px0 and px1."""
    runs = _runs(line, px0, px1)
    y0, y1 = line["y0"], line["y1"]
    if runs and len(runs) == len(words):
        return [{"text": w, "source": "snapped", "line": li, "box": (a, y0, b, y1)}
                for w, (a, b) in zip(words, runs)]
    lo = runs[0][0] if runs else px0
    hi = runs[-1][1] if runs else px1
    need = [len(w) + 1 for w in words]
    tot = sum(need)
    mids = [(g0 + g1) / 2 for g0, g1 in line["gaps"] if lo < (g0 + g1) / 2 < hi]
    cuts, acc = [lo], 0
    for n in need[:-1]:
        acc += n
        c = lo + (hi - lo) * acc / tot
        if mids:
            near = min(mids, key=lambda g: abs(g - c))
            if abs(near - c) < 0.5 * (hi - lo) / len(words):
                c = near
        cuts.append(max(cuts[-1], c))
    cuts.append(hi)
    return [{"text": w, "source": "estimated", "line": li,
             "box": (round(cuts[k]), y0, round(max(cuts[k] + 2, cuts[k + 1])), y1)}
            for k, w in enumerate(words)]


def _increasing(keys: list) -> set[int]:
    """Indices of a longest non-decreasing subsequence of *keys*."""
    tails, tidx, prev = [], [], [-1] * len(keys)
    for i, k in enumerate(keys):
        j = bisect.bisect_right(tails, k)
        if j == len(tails):
            tails.append(k)
            tidx.append(i)
        else:
            tails[j] = k
            tidx[j] = i
        prev[i] = tidx[j - 1] if j else -1
    out, i = set(), tidx[-1] if tidx else -1
    while i >= 0:
        out.add(i)
        i = prev[i]
    return out


# --- placing one region ------------------------------------------------------------

def place_words(words: list[str], cand: list[dict], box: tuple[int, int, int, int],
                gray: np.ndarray, lh: float, cw: float) -> list[dict]:
    """Boxes for the region's *words* (in order) given Tesseract's words *cand*."""
    n = len(words)
    res: list[dict | None] = [None] * n
    if cand:
        a, t = [norm(w) for w in words], [c["t"] for c in cand]
        for tag, i1, i2, j1, j2 in SequenceMatcher(None, a, t, autojunk=False).get_opcodes():
            if tag == "equal":
                for k in range(i2 - i1):
                    res[i1 + k] = {"text": words[i1 + k], "source": "exact", "box": cand[j1 + k]["box"]}
            elif tag == "replace":
                j = j1
                for i in range(i1, i2):
                    if j + 1 < j2 and a[i] and a[i] == t[j] + t[j + 1]:
                        res[i] = {"text": words[i], "source": "hyphen", "box": cand[j]["box"],
                                  "part2": cand[j + 1]["box"], "split": len(t[j])}
                        j += 2
                    elif j < j2 and a[i] and SequenceMatcher(None, a[i], t[j]).ratio() >= 0.75:
                        res[i] = {"text": words[i], "source": "fuzzy", "box": cand[j]["box"]}
                        j += 1
    lines = ink_lines(gray, box, lh)
    if not lines:                                    # no printed lines: rows in the box
        x0, y0, x1, y1 = box
        idx = [i for i in range(n) if not res[i]]
        for r in res:
            if r:
                r["line"] = ("t", round(r["box"][1] / max(1.0, lh)))
                if "part2" in r:
                    r["line2"] = ("t", round(r["part2"][1] / max(1.0, lh)))
        if idx:
            per = max(8, int((x1 - x0) / cw))
            nl = max(1, math.ceil(sum(len(words[i]) + 1 for i in idx) / per))
            rh = (y1 - y0) / nl
            per_l = math.ceil(len(idx) / nl)
            for k in range(nl):
                chunk = idx[k * per_l:(k + 1) * per_l]
                fake = {"y0": round(y0 + k * rh), "y1": round(y0 + (k + 0.8) * rh),
                        "x0": x0, "x1": x1, "gaps": []}
                for i, p in zip(chunk, _lay([words[i] for i in chunk], fake, ("b", k), x0, x1)):
                    p["source"] = "block"
                    res[i] = p
        return res  # type: ignore[return-value]

    def line_of(b):
        cy = (b[1] + b[3]) / 2
        k = min(range(len(lines)), key=lambda k: 0 if lines[k]["y0"] <= cy <= lines[k]["y1"]
                else min(abs(cy - lines[k]["y0"]), abs(cy - lines[k]["y1"])))
        return k if lines[k]["y0"] - 0.5 * lh <= cy <= lines[k]["y1"] + 0.5 * lh else None

    anchors = []
    for i, r in enumerate(res):
        if r:
            li = line_of(r["box"])
            if li is None:
                res[i] = None
                continue
            r["line"] = li
            if "part2" in r:
                l2 = line_of(r["part2"])
                if l2 == li:                    # split on one line, not a line-end hyphen
                    b1, b2 = r.pop("part2"), r["box"]
                    r["box"] = (min(b1[0], b2[0]), min(b1[1], b2[1]), max(b1[2], b2[2]), max(b1[3], b2[3]))
                    r["source"] = "exact"
                    r.pop("split", None)
                else:                           # second part's line unknown: keep it a hyphen
                    r["line2"] = l2 if l2 is not None else li
            anchors.append(i)
    keep = _increasing([(res[i]["line"], res[i]["box"][0]) for i in anchors])
    for k, i in enumerate(anchors):
        if k not in keep:
            res[i] = None
    anchors = [i for i in range(n) if res[i]]

    bounds = [-1] + anchors + [n]
    for li_, ri_ in zip(bounds, bounds[1:]):
        if ri_ - li_ <= 1:
            continue
        run = words[li_ + 1:ri_]
        if li_ >= 0:
            L = res[li_]
            ll = L.get("line2", L["line"]) if "part2" in L else L["line"]
            lx = (L["part2"] if "part2" in L else L["box"])[2]
        else:
            ll, lx = 0, None
        if ri_ < n:
            rl, rx = res[ri_]["line"], res[ri_]["box"][0]
        else:
            rl, rx = len(lines) - 1, None
        portions = []
        for k in range(ll, rl + 1):
            px0, px1 = lines[k]["x0"], lines[k]["x1"]
            if k == ll and lx is not None:
                px0 = max(px0, lx)
            if k == rl and rx is not None:
                px1 = min(px1, rx)
            if px1 - px0 > 0.5 * cw:
                portions.append((k, px0, px1))
        if not portions:                             # no room: squeeze beside the anchor
            k = ll if lx is not None else rl
            x = lx if lx is not None else (rx if rx is not None else lines[k]["x0"])
            portions = [(k, x, x + len(" ".join(run)) * cw)]
        cap = [p[2] - p[1] for p in portions]
        tc, need = sum(cap), [len(w) + 1 for w in run]
        tn = sum(need)
        assign: list[list[str]] = [[] for _ in portions]
        acc = 0
        for w, nd in zip(run, need):
            mid = (acc + nd / 2) / tn * tc
            acc += nd
            c, pi = 0.0, 0
            while pi < len(cap) - 1 and c + cap[pi] < mid:
                c += cap[pi]
                pi += 1
            assign[pi].append(w)
        out = []
        for (k, px0, px1), ws in zip(portions, assign):
            if ws:
                out += _lay(ws, lines[k], k, px0, px1)
        res[li_ + 1:ri_] = out
    return res  # type: ignore[return-value]


# --- region boxes ------------------------------------------------------------------

class _Gutters:
    """Share of a box's rows blank in a narrow strip at x (quarter scale)."""

    def __init__(self, gray: np.ndarray):
        ink = (gray[::4, ::4] < 140).astype(np.int32)
        self.sw = max(2, ink.shape[1] // 600)
        self.w = ink.shape[1]
        self.cs = np.pad(np.cumsum(ink, 1), ((0, 0), (1, 0)))

    def blank(self, x: int, y0: int, y1: int) -> float:
        xq = x // 4
        a, b = max(0, xq - self.sw), min(self.w, xq + self.sw)
        r0 = max(0, y0 // 4)
        r1 = max(r0 + 1, y1 // 4)
        return float(((self.cs[r0:r1, b] - self.cs[r0:r1, a]) == 0).mean())


def widen_to_gutters(box, gutters: _Gutters, W: int):
    x0, y0, x1, y1 = box
    reach = max(8, round(WIDEN_REACH * (x1 - x0)))
    nx0 = next((x for x in range(x0, max(0, x0 - reach), -4) if gutters.blank(x, y0, y1) > 0.92), x0)
    nx1 = next((x for x in range(x1, min(W, x1 + reach), 4) if gutters.blank(x, y0, y1) > 0.92), x1)
    return (nx0, y0, nx1, y1)


def relocate(words: list[str], page_words: list[dict], lh: float):
    """Box of the largest run of *words* found (3+ consecutive matches) in a
    whole-page Tesseract read; None when too little matches."""
    if not page_words:
        return None
    sm = SequenceMatcher(None, [norm(w) for w in words], [c["t"] for c in page_words], autojunk=False)
    hits = [page_words[m.b + k]["box"] for m in sm.get_matching_blocks() if m.size >= 3
            for k in range(m.size)]
    need = max(5, 0.25 * len(words))
    if len(hits) < need:
        return None
    hits.sort(key=lambda b: (b[1] + b[3]) / 2)
    clusters, cur = [], [hits[0]]
    for b in hits[1:]:
        if (b[1] + b[3]) / 2 - (cur[-1][1] + cur[-1][3]) / 2 > 4 * lh:
            clusters.append(cur)
            cur = [b]
        else:
            cur.append(b)
    clusters.append(cur)
    best = max(clusters, key=len)
    if len(best) < need:
        return None
    xs0, xs1 = sorted(b[0] for b in best), sorted(b[2] for b in best)
    pad = round(1.3 * lh)          # first/last lines often don't match (small-caps datelines)
    return (xs0[len(xs0) // 20] - 4, min(b[1] for b in best) - pad,
            xs1[-1 - len(xs1) // 20] + 4, max(b[3] for b in best) + pad)


# --- the pass ----------------------------------------------------------------------

def add_word_boxes(layout: PageLayout, page_words: list[dict] | None = None) -> PageLayout:
    """Fill ``region.lines`` with :class:`~newspaper_ocr.models.Word` boxes for
    every region with text; ``region.text`` is not changed.  Regions whose box
    had to move keep the old box in ``region.bbox`` and the new extent in their
    lines' boxes.  *page_words*: a whole-page Tesseract read, made on demand."""
    if shutil.which("tesseract") is None:
        raise RuntimeError("word boxes need the tesseract binary")
    image = layout.image
    W, H = image.size
    gray = np.asarray(image.convert("L"))
    gutters = _Gutters(gray)
    todo = []
    for r in layout.regions:
        words = to_plain(r.text or "").split()      # every token; norm() only for matching
        if words:
            b = r.bbox
            box = (max(0, b.x0), max(0, b.y0), min(W, b.x1), min(H, b.y1))
            todo.append((r, words, box, tesseract_boxes(image, _pad(box, W, H), key=id(r))))
    # Page scale from Tesseract's own words: character width and line height.
    cws, lhs = [], []
    for _, _, _, cand in todo:
        for c in cand:
            if len(c["raw"]) >= 4:
                x0, y0, x1, y1 = c["box"]
                cws.append((x1 - x0) / len(c["raw"]))
                lhs.append(y1 - y0)
    cw = statistics.median(cws) if cws else 12.0
    lh = statistics.median(lhs) if lhs else 30.0

    for r, words, box, cand in todo:
        cand = [c for c in cand if box[0] <= (c["box"][0] + c["box"][2]) / 2 <= box[2]
                and box[1] <= (c["box"][1] + c["box"][3]) / 2 <= box[3]]
        share = match_share(words, cand)
        if r.label not in PICTURE_LABELS:
            wide = widen_to_gutters(box, gutters, W)
            if wide != box:
                wc = tesseract_boxes(image, wide, key=("w", id(r)))
                ws = match_share(words, wc)
                if ws > share + 0.02:
                    box, cand, share = wide, wc, ws
        if share < MIN_MATCH and len(words) >= 5:
            if page_words is None:
                page_words = tesseract_boxes(image, psm=1, key="page")
            moved = relocate(words, page_words, lh)
            if moved:
                moved = (max(0, moved[0]), max(0, moved[1]), min(W, moved[2]), min(H, moved[3]))
                mc = tesseract_boxes(image, moved, key=("m", id(r)))
                if match_share(words, mc) > share:
                    box, cand = moved, mc
        r.lines = _to_lines(_clamp(place_words(words, cand, box, gray, lh, cw), box, W, H))
    return layout


def _clamp(placed: list[dict], box, W: int, H: int) -> list[dict]:
    """Keep every placed box (Tesseract's too: its crop is padded) inside the
    region's box and the page, at least 1 px."""
    def fit(b):
        x0 = min(max(b[0], box[0], 0), min(box[2], W) - 1)
        y0 = min(max(b[1], box[1], 0), min(box[3], H) - 1)
        x1 = max(min(b[2], box[2], W), x0 + 1)
        y1 = max(min(b[3], box[3], H), y0 + 1)
        return (x0, y0, x1, y1)
    for p in placed:
        if p is None:
            continue
        p["box"] = fit(p["box"])
        if "part2" in p:
            p["part2"] = fit(p["part2"])
    return placed


def _pad(box, W, H):
    p = max(4, round(0.004 * W))
    return (max(0, box[0] - p), max(0, box[1] - p), min(W, box[2] + p), min(H, box[3] + p))


def _split_word(word: str, n: int) -> tuple[str, str]:
    """*word* cut after its *n*-th letter or digit (the end of the first printed
    part), so the parts keep the final text's case and punctuation."""
    seen = 0
    for i, ch in enumerate(word):
        if norm(ch):
            seen += 1
            if seen == n:
                cut = i + 1
                # punctuation printed before the line-end hyphen stays with part one
                while cut < len(word) and not norm(word[cut]) and word[cut] != "-":
                    cut += 1
                return word[:cut].rstrip("-"), word[cut:].lstrip("-")
    return word, ""


def _to_lines(placed: list[dict]) -> list[Line]:
    """Group placed words into printed lines, in reading order."""
    groups: list[tuple[object, list[Word]]] = []

    def add(line_id, word: Word):
        if groups and groups[-1][0] == line_id:
            groups[-1][1].append(word)
        else:
            groups.append((line_id, [word]))

    for p in placed:
        if p is None:
            continue
        conf = CONFIDENCE[p["source"]]
        if "part2" in p:
            first, second = _split_word(p["text"], p["split"])
            add(p["line"], Word(BBox(*p["box"]), first + "-", conf, p["source"], 1, p["text"]))
            add(p.get("line2", p["line"]), Word(BBox(*p["part2"]), second, conf, p["source"], 2, p["text"]))
        else:
            add(p["line"], Word(BBox(*p["box"]), p["text"], conf, p["source"]))
    lines = []
    for _, ws in groups:
        b = BBox(min(w.bbox.x0 for w in ws), min(w.bbox.y0 for w in ws),
                 max(w.bbox.x1 for w in ws), max(w.bbox.y1 for w in ws))
        lines.append(Line(bbox=b, image=None, text=" ".join(w.text for w in ws),
                          confidence=min(w.confidence for w in ws), words=ws))
    return lines
