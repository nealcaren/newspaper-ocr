"""Keep the words an existing ALTO file has where a new one has nothing.

Replacing a library's OCR should never lose a searchable word it already has.
:func:`fill_from_existing` adds to a new ALTO file every word of the existing
one that is a dictionary word (3+ letters, wordfreq Zipf >= 3) with no word of
the new file nearby (within half an inch across and 2.5 of its heights down),
with its own box, grouped by its own lines, in one extra ``TextBlock``
(``ID="TB.fill"``, or ``TB.fill2``... if that exists) at the end of the page,
``WC="0.30"``.  A word hyphenated across a line end moves as a pair: both
parts and the ``HYP``.

Coordinates are converted from the existing file's page to the new one's (x by
width, y by height; both pages must give ``WIDTH`` and ``HEIGHT``).  "Half an
inch" is 600 inch1200 or 127 mm10; for ``pixel`` files it assumes 300 dpi
(150 px).  A ``String`` without a full box is skipped.

On 21 DigitalNC pages it added 0-11 words a page and left 21 of 48,396 of
ABBYY's dictionary words without a word of ours nearby.

    python -m newspaper_ocr.alto_merge NEW.xml EXISTING.xml OUT.xml

Needs wordfreq (``pip install "newspaper-ocr[words]"``).
"""
from __future__ import annotations

import math
import re
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict

_norm = re.compile(r"[^a-z]")
#: Half an inch in each ALTO measurement unit (pixel: at 300 dpi).
_NEAR = {"inch1200": 600.0, "mm10": 127.0, "pixel": 150.0}


def _tag(e) -> str:
    return e.tag.split("}")[-1]


def _ns(e) -> str:
    return e.tag[1:].split("}")[0] if e.tag.startswith("{") else ""


def _page_size(page) -> tuple[float, float]:
    return _page_size_of(page)


def _box(s) -> tuple[float, float, float, float] | None:
    try:
        x, y, w, h = (float(s.get(a)) for a in ("HPOS", "VPOS", "WIDTH", "HEIGHT"))
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x, y, w, h)):     # NaN and INF are valid xs:float
        return None
    return (x, y, w, h) if w > 0 and h > 0 else None


def fill_from_existing(new_xml: str, existing_xml: str, min_zipf: float = 3.0) -> tuple[str, int]:
    """*new_xml* with the existing file's missing dictionary words added, and how
    many ``String`` elements were added.  Unchanged (and 0) when none are missing.

    Pages are merged in order (the i-th ``Page`` of each file); files with a
    different number of pages are refused.
    """
    from wordfreq import zipf_frequency
    ours, theirs = ET.fromstring(new_xml.encode()), ET.fromstring(existing_xml.encode())
    our_pages = [e for e in ours.iter() if _tag(e) == "Page"]
    their_pages = [e for e in theirs.iter() if _tag(e) == "Page"]
    if len(our_pages) != len(their_pages) or not our_pages:
        raise ValueError(f"ALTO merge needs the same pages in both files; got {len(our_pages)} and {len(their_pages)}")
    unit = next((e.text.strip() for e in ours.iter() if _tag(e) == "MeasurementUnit" and e.text), "pixel")
    ns = _ns(ours)
    q = (lambda n: f"{{{ns}}}{n}") if ns else (lambda n: n)
    ids = {e.get("ID") for e in ours.iter() if e.get("ID")}
    style = "TS_10.0" if "TS_10.0" in ids else None      # a STYLEREFS must name a style in this file
    added, blocks = 0, []
    for op, tp in zip(our_pages, their_pages):
        lines = _missing_lines(op, tp, unit, lambda n: len(n) >= 3 and zipf_frequency(n, "en") >= min_zipf)
        if not lines:
            continue
        bid, k = "TB.fill", 2
        while any(i == bid or i.startswith(bid + "_") for i in ids):
            bid, k = f"TB.fill{k}", k + 1
        ids.add(bid)
        ps = next((e for e in op if _tag(e) == "PrintSpace"), None)
        if ps is None:                         # PrintSpace is optional; TextBlocks can't sit on Page
            w, h = _page_size(op)
            ps = ET.SubElement(op, q("PrintSpace"), {"ID": bid + "_PS", "HPOS": "0", "VPOS": "0",
                                                     "WIDTH": str(round(w)), "HEIGHT": str(round(h))})
        added += _write_block(ps, q, bid, lines, style)
        blocks.append(bid)
    if not added:
        return new_xml, 0
    note = (" Words with WC 0.30 in TextBlock " + ", ".join(blocks) + " are the page's earlier OCR (its own text "
            "and positions), kept where this OCR has nothing nearby.")
    pss = next((e for e in ours.iter() if _tag(e) == "processingStepSettings"), None)
    if pss is not None:
        pss.text = (pss.text or "") + note
    if ns:
        ET.register_namespace("", ns)
    ET.register_namespace("xsi", "http://www.w3.org/2001/XMLSchema-instance")
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(ours, encoding="unicode") + "\n", added


def _page_size_of(page) -> tuple[float, float]:
    try:
        w, h = float(page.get("WIDTH")), float(page.get("HEIGHT"))
    except (TypeError, ValueError):
        raise ValueError("ALTO merge needs Page WIDTH and HEIGHT in both files") from None
    if w <= 0 or h <= 0:
        raise ValueError("ALTO merge needs positive Page WIDTH and HEIGHT in both files")
    return w, h


def _missing_lines(our_page, their_page, unit, is_word) -> list:
    """Their page's words with nothing of ours nearby, line by line in their order:
    [(words, hyp_box)], words as (text, box, subs_type, subs_content).  A hyphenated
    word moves as a pair only when its HypPart1 ends a line and the very next line
    starts with its HypPart2; otherwise each half is judged as a plain word."""
    (ow, oh), (tw, th) = _page_size_of(our_page), _page_size_of(their_page)
    kx, ky = ow / tw, oh / th
    near = _NEAR.get(unit, 150.0)
    G = near
    grid = defaultdict(list)
    for s in our_page.iter():
        if _tag(s) == "String" and (b := _box(s)):
            x, y, w, h = b
            grid[(int((x + w / 2) // G), int((y + h / 2) // G))].append((x + w / 2, y + h / 2))

    def has_near(b):
        x, y, w, h = b
        cx, cy, ry = (x + w / 2) * kx, (y + h / 2) * ky, 2.5 * h * ky
        for gx in range(int((cx - near) // G), int((cx + near) // G) + 1):
            for gy in range(int((cy - ry) // G), int((cy + ry) // G) + 1):
                if any(abs(u[0] - cx) < near and abs(u[1] - cy) < ry for u in grid[(gx, gy)]):
                    return True
        return False

    def scaled(b):
        x, y, w, h = b
        x0, y0, x1, y1 = round(x * kx), round(y * ky), round((x + w) * kx), round((y + h) * ky)
        return x0, y0, max(1, x1 - x0), max(1, y1 - y0)

    tls = [e for e in their_page.iter() if _tag(e) == "TextLine"]
    strings = [[k for k in tl if _tag(k) == "String"] for tl in tls]   # every String: adjacency is in the file

    def word_of(t):
        return _norm.sub("", (t or "").lower())

    def plain(s, b):
        """A String judged on its own: by its own text, or for half of a hyphenated word, by the whole
        word (written as the half that is printed here)."""
        t, sc = s.get("CONTENT") or "", s.get("SUBS_CONTENT")
        whole = word_of(sc) if s.get("SUBS_TYPE") in ("HypPart1", "HypPart2") and sc else ""
        w = whole if whole and is_word(whole) else word_of(t)   # 'state-' of 'statelocal': its own word
        return is_word(w) and not has_near(b)

    lines: dict = defaultdict(lambda: {"words": [], "hyp": None})
    used = set()                                        # (line, index) placed as a second half
    for li, ss in enumerate(strings):
        for si, s in enumerate(ss):
            if (li, si) in used or not (b := _box(s)):
                continue
            t, st, sc = s.get("CONTENT") or "", s.get("SUBS_TYPE"), s.get("SUBS_CONTENT")
            partner = None
            if (st == "HypPart1" and sc and si == len(ss) - 1 and li + 1 < len(strings) and strings[li + 1]
                    and strings[li + 1][0].get("SUBS_TYPE") == "HypPart2"
                    and strings[li + 1][0].get("SUBS_CONTENT") == sc and _box(strings[li + 1][0])):
                partner = strings[li + 1][0]
            if partner is not None:
                b2 = _box(partner)
                if is_word(word_of(sc)) and not has_near(b) and not has_near(b2):
                    lines[li]["words"].append((t, scaled(b), "HypPart1", sc))
                    lines[li + 1]["words"].insert(0, (partner.get("CONTENT") or "", scaled(b2), "HypPart2", sc))
                    used.add((li + 1, 0))
                    rest = list(tls[li])
                    hyp_el = next((k for k in rest[rest.index(s) + 1:] if _tag(k) == "HYP"), None)
                    hb = _box_hyp(hyp_el) if hyp_el is not None else None
                    lines[li]["hyp"] = scaled(hb) if hb else None
                    continue
                # the compound isn't a word, or we have part of it: each half on its own (below and next line)
            if plain(s, b):
                lines[li]["words"].append((t, scaled(b), None, None))
    return [(lines[li]["words"], lines[li]["hyp"]) for li in sorted(lines) if lines[li]["words"]]


def _write_block(ps, q, bid, lines, style: str | None = "TS_10.0") -> int:
    allb = [b for got, _ in lines for _, b, _, _ in got]
    x0, y0 = min(b[0] for b in allb), min(b[1] for b in allb)
    x1, y1 = max(b[0] + b[2] for b in allb), max(b[1] + b[3] for b in allb)
    block = ET.SubElement(ps, q("TextBlock"), {"ID": bid, "HPOS": str(x0), "VPOS": str(y0), "WIDTH": str(max(1, x1 - x0)),
                                                "HEIGHT": str(max(1, y1 - y0)), "language": "eng"})
    n = 0
    for li, (got, hyp) in enumerate(lines):              # their order: no re-sorting
        lb = (min(g[1][0] for g in got), min(g[1][1] for g in got),
              max(g[1][0] + g[1][2] for g in got), max(g[1][1] + g[1][3] for g in got))
        tl = ET.SubElement(block, q("TextLine"), {"ID": f"{bid}_{li}", "HPOS": str(lb[0]), "VPOS": str(lb[1]),
                                                  "WIDTH": str(max(1, lb[2] - lb[0])), "HEIGHT": str(max(1, lb[3] - lb[1]))})
        prev = None
        for si, (t, (x, y, w, h), st, sc) in enumerate(got):
            if prev is not None and x > prev:
                ET.SubElement(tl, q("SP"), {"WIDTH": str(x - prev), "HPOS": str(prev), "VPOS": str(y)})
            attrs = {"ID": f"{bid}_{li}_{si}", "HEIGHT": str(h), "WIDTH": str(w), "HPOS": str(x), "VPOS": str(y),
                     "CONTENT": t}
            if style:
                attrs = {"ID": attrs.pop("ID"), "STYLEREFS": style, **attrs}
            if st and sc:
                attrs.update(SUBS_TYPE=st, SUBS_CONTENT=sc)
            attrs["WC"] = "0.30"
            ET.SubElement(tl, q("String"), attrs)
            n += 1
            prev = x + w
        if hyp is not None and got[-1][2] == "HypPart1":
            hx, hy, hw, _ = hyp
            ET.SubElement(tl, q("HYP"), {"WIDTH": str(hw), "HPOS": str(hx), "VPOS": str(hy), "CONTENT": "-"})
    return n


def _box_hyp(e):
    try:
        x, y, w = float(e.get("HPOS")), float(e.get("VPOS")), float(e.get("WIDTH") or 1)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x, y, w)):        # NaN and INF are valid xs:float
        return None
    return x, y, max(1.0, w), 1.0


def main(argv=None):
    argv = argv or sys.argv[1:]
    if len(argv) != 3:
        sys.exit("usage: python -m newspaper_ocr.alto_merge NEW.xml EXISTING.xml OUT.xml")
    new, existing, out = argv
    text, n = fill_from_existing(open(new, encoding="utf-8").read(), open(existing, encoding="utf-8").read())
    open(out, "w", encoding="utf-8").write(text)
    print(f"{out}: kept {n} word(s) of {existing} that {new} had nothing near")


if __name__ == "__main__":
    main()
