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


def _page_size(root) -> tuple[float, float]:
    p = next((e for e in root.iter() if _tag(e) == "Page"), None)
    try:
        w, h = float(p.get("WIDTH")), float(p.get("HEIGHT"))
    except (AttributeError, TypeError, ValueError):
        raise ValueError("ALTO merge needs Page WIDTH and HEIGHT in both files") from None
    if w <= 0 or h <= 0:
        raise ValueError("ALTO merge needs positive Page WIDTH and HEIGHT in both files")
    return w, h


def _box(s) -> tuple[float, float, float, float] | None:
    try:
        x, y, w, h = (float(s.get(a)) for a in ("HPOS", "VPOS", "WIDTH", "HEIGHT"))
    except (TypeError, ValueError):
        return None
    return (x, y, w, h) if w > 0 and h > 0 else None


def fill_from_existing(new_xml: str, existing_xml: str, min_zipf: float = 3.0) -> tuple[str, int]:
    """*new_xml* with the existing file's missing dictionary words added, and how
    many ``String`` elements were added.  Unchanged (and 0) when none are missing."""
    from wordfreq import zipf_frequency
    ours, theirs = ET.fromstring(new_xml.encode()), ET.fromstring(existing_xml.encode())
    (ow, oh), (tw, th) = _page_size(ours), _page_size(theirs)
    kx, ky = ow / tw, oh / th
    unit = next((e.text.strip() for e in ours.iter() if _tag(e) == "MeasurementUnit" and e.text), "pixel")
    near = _NEAR.get(unit, 150.0)
    G = near
    grid = defaultdict(list)
    for s in ours.iter():
        if _tag(s) == "String" and (b := _box(s)):
            x, y, w, h = b
            grid[(int((x + w / 2) // G), int((y + h / 2) // G))].append((x + w / 2, y + h / 2))

    def has_near(cx, cy, h):
        ry = 2.5 * h
        for gx in range(int((cx - near) // G), int((cx + near) // G) + 1):
            for gy in range(int((cy - ry) // G), int((cy + ry) // G) + 1):
                if any(abs(u[0] - cx) < near and abs(u[1] - cy) < ry for u in grid[(gx, gy)]):
                    return True
        return False

    def scaled(b):
        x, y, w, h = b
        x0, y0, x1, y1 = round(x * kx), round(y * ky), round((x + w) * kx), round((y + h) * ky)
        return x0, y0, max(1, x1 - x0), max(1, y1 - y0)

    lines, pending = [], None          # pending: SUBS_CONTENT of a HypPart1 we kept, whose HypPart2 must follow
    for tl in (e for e in theirs.iter() if _tag(e) == "TextLine"):
        kids = list(tl)
        got, hyp = [], None
        for i, s in enumerate(kids):
            if _tag(s) != "String" or not (b := _box(s)):
                continue
            t = s.get("CONTENT") or ""
            st, sc = s.get("SUBS_TYPE"), s.get("SUBS_CONTENT")
            if st == "HypPart2":
                if pending is not None and sc == pending:
                    got.append((t, scaled(b), st, sc))
                pending = None if st == "HypPart2" else pending
                continue
            n = _norm.sub("", (sc if st == "HypPart1" and sc else t).lower())
            if len(n) < 3 or zipf_frequency(n, "en") < min_zipf:
                continue
            x, y, w, h = b
            if has_near((x + w / 2) * kx, (y + h / 2) * ky, h * ky):
                continue
            got.append((t, scaled(b), st if st == "HypPart1" else None, sc if st == "HypPart1" else None))
            if st == "HypPart1":
                pending = sc
                nxt = next((k for k in kids[i + 1:] if _tag(k) == "HYP"), None)
                if nxt is not None and (hb := _box_hyp(nxt)):
                    hx, hy, hw, hh = hb
                    hyp = scaled((hx, hy, hw, hh))
        if got:
            lines.append((got, hyp))
    if not lines:
        return new_xml, 0

    ns = _ns(ours)
    q = (lambda n: f"{{{ns}}}{n}") if ns else (lambda n: n)
    ps = next((e for e in ours.iter() if _tag(e) == "PrintSpace"), None)
    if ps is None:
        ps = next(e for e in ours.iter() if _tag(e) == "Page")
    ids = {e.get("ID") for e in ours.iter() if e.get("ID")}
    bid, n = "TB.fill", 2
    while any(i == bid or i.startswith(bid + "_") for i in ids):
        bid, n = f"TB.fill{n}", n + 1
    allb = [b for got, _ in lines for _, b, _, _ in got]
    x0, y0 = min(b[0] for b in allb), min(b[1] for b in allb)
    x1, y1 = max(b[0] + b[2] for b in allb), max(b[1] + b[3] for b in allb)
    block = ET.SubElement(ps, q("TextBlock"), {"ID": bid, "HPOS": str(x0), "VPOS": str(y0), "WIDTH": str(max(1, x1 - x0)),
                                                "HEIGHT": str(max(1, y1 - y0)), "language": "eng"})
    added = 0
    for li, (got, hyp) in enumerate(lines):
        got.sort(key=lambda g: g[1][0])
        if any(g[2] == "HypPart2" for g in got):          # a HypPart2 opens its line
            got.sort(key=lambda g: g[2] != "HypPart2")
        if any(g[2] == "HypPart1" for g in got):          # a HypPart1 closes its line
            got.sort(key=lambda g: g[2] == "HypPart1")
        lb = (min(g[1][0] for g in got), min(g[1][1] for g in got),
              max(g[1][0] + g[1][2] for g in got), max(g[1][1] + g[1][3] for g in got))
        tl = ET.SubElement(block, q("TextLine"), {"ID": f"{bid}_{li}", "HPOS": str(lb[0]), "VPOS": str(lb[1]),
                                                  "WIDTH": str(max(1, lb[2] - lb[0])), "HEIGHT": str(max(1, lb[3] - lb[1]))})
        prev = None
        for si, (t, (x, y, w, h), st, sc) in enumerate(got):
            if prev is not None and x > prev:
                ET.SubElement(tl, q("SP"), {"WIDTH": str(x - prev), "HPOS": str(prev), "VPOS": str(y)})
            attrs = {"ID": f"{bid}_{li}_{si}", "STYLEREFS": "TS_10.0", "HEIGHT": str(h), "WIDTH": str(w),
                     "HPOS": str(x), "VPOS": str(y), "CONTENT": t}
            if st in ("HypPart1", "HypPart2") and sc:
                attrs.update(SUBS_TYPE=st, SUBS_CONTENT=sc)
            attrs["WC"] = "0.30"
            ET.SubElement(tl, q("String"), attrs)
            added += 1
            prev = x + w
        if hyp is not None and got[-1][2] == "HypPart1":
            hx, hy, hw, _ = hyp
            ET.SubElement(tl, q("HYP"), {"WIDTH": str(hw), "HPOS": str(hx), "VPOS": str(hy), "CONTENT": "-"})
    note = (" Words with WC 0.30 in TextBlock " + bid + " are the page's earlier OCR (its own text and positions), "
            "kept where this OCR has nothing nearby.")
    pss = next((e for e in ours.iter() if _tag(e) == "processingStepSettings"), None)
    if pss is not None:
        pss.text = (pss.text or "") + note
    if ns:
        ET.register_namespace("", ns)
    ET.register_namespace("xsi", "http://www.w3.org/2001/XMLSchema-instance")
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    out = '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(ours, encoding="unicode") + "\n"
    return out, added


def _box_hyp(e):
    try:
        return float(e.get("HPOS")), float(e.get("VPOS")), max(1.0, float(e.get("WIDTH") or 1)), 1.0
    except (TypeError, ValueError):
        return None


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
