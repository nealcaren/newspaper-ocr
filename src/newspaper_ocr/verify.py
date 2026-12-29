"""Check written trees: is every expected page there, whole and sound?  (``newspaper-ocr verify SITE``.)

For each page the scheme should have written, its site JSON, ``words.json`` and pixel ALTO must all be there and
parse, the JSON's ``page_path`` must be the page's own, the three must give one page size, every word box must lie
inside the page, and the three must have the same words: each region's text, its words in ``words.json`` and its ALTO
``TextBlock``, compared as the fixers do (case and punctuation aside).  Nothing is changed.  From the
checks that Dangerous Press batches were marked done by (as-reocr's ``dpsw_check.py`` and ``dp_handover.py``).

A page whose files are missing because its image can't be decoded is ``unreadable``, not a problem: one bad scan
must not fail a batch.

**Late dates** (a year well past the issue's: ``check-alto``'s ``later_date``) are counted, never a problem: most
are real (bonds, appropriations, schedules).  They tell something when the same pages are read two ways: tight crop
pads made GLM invent dateline years, and only this count showed it (31 against 10 on one Chicago Defender batch).
:func:`compare` puts two trees' counts side by side.
"""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

ALTO = (".xml", ".alto.xml")
_DATE = re.compile(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?!\d)")
#: What :func:`compare` adds up over a tree's pages.
COUNTS = ("regions", "words", "empty", "withheld", "flags", "late_dates")


def _stem(rel: str) -> str:
    """A page's path in the tree without its image's extension (``a/page.001.jp2`` -> ``a/page.001``)."""
    from newspaper_ocr.runner import rel_stem
    return Path(rel_stem(rel, "/tree")).relative_to("/tree").as_posix()


def tree_pages(site) -> list[str]:
    """The pages (paths without extension) that have any of the scheme's files under *site*."""
    out = set()
    for p in Path(site).rglob("*.json"):
        rel = p.relative_to(site).as_posix()
        out.add(rel.removesuffix(".words.json") if rel.endswith(".words.json") else rel.removesuffix(".json"))
    return sorted(out)


def _alto(stem: Path):
    """The page's newspaper-ocr ALTO as (path, text), or None: LoC's own may lie beside it."""
    from newspaper_ocr.fixes import is_our_pixel_alto
    for ext in ALTO:
        p = stem.with_name(stem.name + ext)
        if p.is_file():
            if is_our_pixel_alto(p.read_text(encoding="utf-8", errors="replace")):
                return p, p.read_text(encoding="utf-8")
    return None


def _issue_date(rel: str) -> str | None:
    found = _DATE.findall(rel)
    return found[-1] if found else None


def _holds(region: dict, text: list[str], norm) -> bool:
    """Whether a words.json region has the words of *text*.  A word hyphenated across lines is there as two halves
    that both name the whole word; the text may have it whole or as printed, in halves ("thou- sand")."""
    words, at, k = [w for ln in region["lines"] for w in ln], 0, 0
    while k < len(words):
        w = words[k]
        full = w[6] if len(w) > 6 else None
        pair = full is not None and k + 1 < len(words) and len(words[k + 1]) > 6 and words[k + 1][6] == full
        if pair and norm(w[4]) + norm(words[k + 1][4]) != norm(full):
            return False
        if pair and text[at:at + 1] == [norm(full)]:
            at, k = at + 1, k + 2
        elif pair and text[at:at + 2] == [norm(w[4]), norm(words[k + 1][4])]:
            at, k = at + 2, k + 2
        elif text[at:at + 1] == [norm(w[4] if pair or full is None else full)]:
            at, k = at + 1, k + 1
        else:
            return False
    return at == len(text)


def _same_words(doc: dict, words: dict | None, alto_text: str | None) -> list[str]:
    """Problems: regions whose words aren't the same in the page JSON, words.json and the ALTO."""
    from newspaper_ocr.formatters.alto import xml_text
    from newspaper_ocr.page_checks import parse_alto
    from newspaper_ocr.verdict import norm_word
    bad = []
    one = lambda t: norm_word(xml_text(t))
    norm = lambda toks: [one(t) for t in toks]
    texts = {i: norm(xml_text(r.get("text") or "").split()) for i, r in enumerate(doc["regions"])
             if xml_text(r.get("text") or "").strip()}
    first = lambda ids: f" (region {ids[0]}{', ...' if len(ids) > 1 else ''})"
    if words is not None and any(ln for r in words["regions"] for ln in r["lines"]):   # none: read without docTR
        placed = {r["i"]: r for r in words["regions"]}
        off = [i for i, t in texts.items() if i not in placed or not _holds(placed[i], t, one)]
        if off:
            bad.append(f"words.json has other words than the page for {len(off)} regions" + first(off))
    if alto_text is not None:
        parsed = [b.tokens for b in parse_alto(alto_text) if b.tokens]
        blocks = [norm(t.words[0].full or t.words[0].text for t in toks) for toks in parsed]
        n = sum(len(t.words) == 2 and "".join(norm(w.text for w in t.words)) != one(t.words[0].full)
                for toks in parsed for t in toks if t.words[0].full)
        if n:
            bad.append(f"{n} hyphenated words in the ALTO aren't their two halves")
        if len(blocks) != len(texts):
            bad.append(f"the ALTO has {len(blocks)} blocks with words, the page {len(texts)} regions with text")
        else:
            off = [i for (i, t), b in zip(texts.items(), blocks) if t != b]
            if off:
                bad.append(f"the ALTO has other words than the page for {len(off)} regions" + first(off))
    return bad


def check_page(site, page: str, page_path: str | None = None) -> dict:
    """One page's record: ``page``, ``problems`` (a list, empty when it is sound), and its counts (:data:`COUNTS`)
    with ``late``, the late dates' text.  *page* is its path under *site* without extension; *page_path*, when given,
    is what its JSON must say."""
    from newspaper_ocr.page_checks import suspect_lines
    stem, bad = Path(site) / page, []
    rec = dict(page=page, problems=bad)
    doc = words = alto = None
    for ext in (".json", ".words.json"):
        p = stem.with_name(stem.name + ext)
        if not p.is_file():
            bad.append(f"no {ext}")
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(d, dict) or not isinstance(d.get("regions"), list):
                raise ValueError("no regions")
            if ext == ".words.json":                  # whole: each region's index, and its words' boxes and text
                for r in d["regions"]:
                    int(r["i"])
                    for w in (w for ln in r["lines"] for w in ln):
                        if len(w) < 5 or not isinstance(w[4], str) or not all(
                                isinstance(v, (int, float)) for v in w[:4]):
                            raise ValueError(f"region {r['i']} has a word without its box or text")
            elif not all(isinstance(r, dict) and isinstance(r.get("text") or "", str) for r in d["regions"]):
                raise ValueError("a region isn't one")
            int(d["width"]), int(d["height"])
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            bad.append(f"{ext} doesn't parse: {type(e).__name__}: {e}")
            continue
        if ext == ".json":
            doc = d
        else:
            words = d
    try:
        found = _alto(stem)
        if found is None:
            bad.append("no newspaper-ocr ALTO")
        else:
            alto = ET.fromstring(found[1].encode())
    except (ET.ParseError, UnicodeDecodeError) as e:
        bad.append(f"ALTO doesn't parse: {e}")
    if doc is not None:
        if page_path is not None and doc.get("page_path") != page_path:
            bad.append(f"page_path is {doc.get('page_path')!r}")
        regs = doc["regions"]
        rec.update(regions=len(regs), words=sum(len((r.get("text") or "").split()) for r in regs),
                   empty=sum(not (r.get("text") or "").strip() and r.get("status") == "ok" for r in regs),
                   withheld=sum(r.get("status") != "ok" for r in regs), flags=sum(len(r.get("flags", [])) for r in regs))
    size = (doc["width"], doc["height"]) if doc is not None else None
    if words is not None:
        W, H = words["width"], words["height"]
        if size and (W, H) != size:
            bad.append(f"words.json is {W}x{H}, the page {size[0]}x{size[1]}")
        n = sum(not (0 <= w[0] < w[2] <= W and 0 <= w[1] < w[3] <= H)
                for r in words["regions"] for ln in r["lines"] for w in ln)
        if n:
            bad.append(f"{n} words outside the page in words.json")
        if doc is not None:
            n = sum(any(r["lines"]) and not (0 <= r["i"] < len(doc["regions"])
                                             and (doc["regions"][r["i"]].get("text") or "").strip())
                    for r in words["regions"])
            if n:
                bad.append(f"words.json has words for {n} regions without text")
    if alto is not None:
        els = {}
        for e in alto.iter():
            els.setdefault(e.tag.split("}")[-1], []).append(e)
        pages = els.get("Page", [])
        try:
            W, H = (float(pages[0].get(a)) for a in ("WIDTH", "HEIGHT"))
            if size and (W, H) != size:
                bad.append(f"the ALTO Page is {W:g}x{H:g}, the page {size[0]}x{size[1]}")
            boxes = [[float(s.get(a)) for a in ("HPOS", "VPOS", "WIDTH", "HEIGHT")] for s in els.get("String", [])]
            n = sum(not (x >= 0 and y >= 0 and w > 0 and h > 0 and x + w <= W and y + h <= H) for x, y, w, h in boxes)
            if n:
                bad.append(f"{n} words outside the page in the ALTO")
        except (IndexError, TypeError, ValueError):
            bad.append("the ALTO has a Page or String without its size and place")
        else:
            date = _issue_date(page)
            late = [x["text"] for x in suspect_lines(found[1], date) if x["reason"] == "later_date"] if date else []
            rec.update(late_dates=len(late), late=late)
    if doc is not None:
        bad += _same_words(doc, words, found[1] if alto is not None else None)
    return rec


def _readable(image: Path) -> bool:
    from PIL import Image
    try:
        with Image.open(image) as im:
            im.load()
        return True
    except Exception:  # noqa: BLE001 - whatever a broken image raises
        return False


def verify(site, expected=None, *, images=None, unreadable=(), shard=None, report=None) -> dict:
    """Check the pages *expected* under *site* (image paths relative to the run's input root, as the outputs are
    named; None: the pages found there, so a page with no files at all goes unnoticed).  *unreadable* pages are
    known to have no usable image; with *images* (the input root), a page without files whose image is there but
    can't be decoded is counted as unreadable too.  *report* (a file object) gets one JSON line per page.
    Returns the totals: ``pages``, ``ok``, ``unreadable``, ``problems`` and the sums of :data:`COUNTS`."""
    from newspaper_ocr.batch import shard_inputs
    if not Path(site).is_dir():
        raise ValueError(f"{site} isn't a folder")
    todo = [(_stem(r), r) for r in expected] if expected is not None else [(p, None) for p in tree_pages(site)]
    twice = [s for s, n in Counter(s for s, _ in todo).items() if n > 1]
    if twice:
        raise ValueError(f"{len(twice)} pages are expected twice (e.g. {twice[0]})")
    skip = {_stem(r) for r in unreadable}
    tot = Counter({k: 0 for k in ("pages", "ok", "unreadable", "problems", *COUNTS)})
    for page, rel in shard_inputs(todo, shard):
        tot["pages"] += 1
        rec = check_page(site, page, rel)
        none = {"no .json", "no .words.json", "no newspaper-ocr ALTO"} <= set(rec["problems"])
        if none and (page in skip or images is not None and rel is not None and (Path(images) / rel).is_file()
                     and not _readable(Path(images) / rel)):
            rec = dict(page=page, problems=[], unreadable=True)
            tot["unreadable"] += 1
        else:
            tot["problems" if rec["problems"] else "ok"] += 1
            for k in COUNTS:
                tot[k] += rec.get(k, 0)
        if report:
            report.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return dict(tot)


def compare(site, other, pages=None, shard=None, report=None) -> dict:
    """The same pages in two trees: ``pages`` (in both), ``only_site``, ``only_other``, and per count of
    :data:`COUNTS` its sum in each (``[site, other]``).  *report* gets a JSON line for each page whose late dates
    differ, with both trees' dates.  A page counts only if it is sound in both; the rest are ``unsound``."""
    from newspaper_ocr.batch import shard_inputs
    a, b = set(tree_pages(site)), set(tree_pages(other))
    if pages is not None:
        want = {_stem(r) for r in pages}
        a, b = a & want, b & want
    out = dict(pages=0, only_site=len(a - b), only_other=len(b - a), unsound=0, **{k: [0, 0] for k in COUNTS})
    for page in shard_inputs(sorted(a & b), shard):
        ra, rb = check_page(site, page), check_page(other, page)
        if ra["problems"] or rb["problems"]:
            out["unsound"] += 1
            continue
        out["pages"] += 1
        for k in COUNTS:
            out[k][0] += ra.get(k, 0)
            out[k][1] += rb.get(k, 0)
        if report and ra.get("late") != rb.get("late"):
            report.write(json.dumps(dict(page=page, late=[ra.get("late", []), rb.get("late", [])]),
                                    ensure_ascii=False) + "\n")
    return out
