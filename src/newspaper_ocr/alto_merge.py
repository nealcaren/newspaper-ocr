"""Keep the words an existing ALTO file has where a new one has nothing.

Replacing a library's OCR should never lose a searchable word it already has.
:func:`fill_from_existing` adds to a new ALTO file every word of the existing
one that is a dictionary word (3+ letters, wordfreq Zipf >= 3) with no word of
the new file nearby (within 150 px across and 2.5 line heights down, at 300
dpi), with its own box, grouped by its own lines, in one extra ``TextBlock``
(``ID="TB.fill"``) at the end of the page, ``WC="0.30"``.  Units are converted
from the existing file's to the new one's by page width.

On 21 DigitalNC pages it added 0-30 words a page (90 in all) and left 20 of
48,396 of ABBYY's dictionary words without a word of ours nearby.

    python -m newspaper_ocr.alto_merge NEW.xml EXISTING.xml OUT.xml

Needs wordfreq (``pip install "newspaper-ocr[words]"``).
"""
from __future__ import annotations

import re
import sys
from collections import defaultdict
from xml.sax.saxutils import quoteattr
import xml.etree.ElementTree as ET

_norm = re.compile(r"[^a-z]")


def _tag(e) -> str:
    return e.tag.split("}")[-1]


def _page_size(root) -> tuple[float, float]:
    p = next(e for e in root.iter() if _tag(e) == "Page")
    return float(p.get("WIDTH")), float(p.get("HEIGHT"))


def fill_from_existing(new_xml: str, existing_xml: str, min_zipf: float = 3.0) -> tuple[str, int]:
    """*new_xml* with the existing file's missing dictionary words added; and how many."""
    from wordfreq import zipf_frequency
    ours, theirs = ET.fromstring(new_xml.encode()), ET.fromstring(existing_xml.encode())
    (ow, _), (tw, _) = _page_size(ours), _page_size(theirs)
    k = ow / tw
    # "nearby" in the new file's units: 150 px at 300 dpi is 600 inch1200
    mu = next((e.text for e in ours.iter() if _tag(e) == "MeasurementUnit"), "pixel")
    near_x = 600 if mu == "inch1200" else 150
    G = near_x
    grid = defaultdict(list)
    for s in ours.iter():
        if _tag(s) == "String":
            x, y, w, h = (float(s.get(a)) for a in ("HPOS", "VPOS", "WIDTH", "HEIGHT"))
            grid[(int((x + w / 2) // G), int((y + h / 2) // G))].append((x + w / 2, y + h / 2))
    lines, added = [], 0
    for tl in (e for e in theirs.iter() if _tag(e) == "TextLine"):
        got = []
        for s in (e for e in tl if _tag(e) == "String"):
            t = s.get("CONTENT") or ""
            n = _norm.sub("", (s.get("SUBS_CONTENT") or t).lower())
            if s.get("SUBS_TYPE") == "HypPart2" or len(n) < 3 or zipf_frequency(n, "en") < min_zipf:
                continue
            x, y, w, h = (float(s.get(a)) * k for a in ("HPOS", "VPOS", "WIDTH", "HEIGHT"))
            cx, cy = x + w / 2, y + h / 2
            near = any(abs(u[0] - cx) < near_x and abs(u[1] - cy) < 2.5 * h
                       for gx in range(int(cx // G) - 1, int(cx // G) + 2)
                       for gy in range(int(cy // G) - 1, int(cy // G) + 2) for u in grid[(gx, gy)])
            if not near:
                got.append((t, x, y, w, h, s.get("SUBS_TYPE"), s.get("SUBS_CONTENT")))
        if got:
            lines.append(got)
            added += len(got)
    if not lines:
        return new_xml, 0
    q = lambda v: str(int(round(v)))
    allb = [(x, y, x + w, y + h) for ln in lines for _, x, y, w, h, *_ in ln]
    bx = (min(b[0] for b in allb), min(b[1] for b in allb), max(b[2] for b in allb), max(b[3] for b in allb))
    block = [f'<TextBlock ID="TB.fill" HPOS="{q(bx[0])}" VPOS="{q(bx[1])}" WIDTH="{q(bx[2] - bx[0])}" '
             f'HEIGHT="{q(bx[3] - bx[1])}" language="eng">']
    for li, ln in enumerate(lines):
        ln.sort(key=lambda g: g[1])
        lb = (min(g[1] for g in ln), min(g[2] for g in ln), max(g[1] + g[3] for g in ln), max(g[2] + g[4] for g in ln))
        block.append(f'<TextLine ID="TB.fill_{li}" HPOS="{q(lb[0])}" VPOS="{q(lb[1])}" WIDTH="{q(lb[2] - lb[0])}" '
                     f'HEIGHT="{q(lb[3] - lb[1])}">')
        prev = None
        for si, (t, x, y, w, h, st, sc) in enumerate(ln):
            if prev is not None and x > prev:
                block.append(f'<SP WIDTH="{q(x - prev)}" HPOS="{q(prev)}" VPOS="{q(y)}"/>')
            # a lone HypPart1 keeps its whole word for readers that use it; its partner isn't added
            sub = f' SUBS_TYPE="HypPart1" SUBS_CONTENT={quoteattr(sc)}' if st == "HypPart1" and sc and si == len(ln) - 1 else ""
            block.append(f'<String ID="TB.fill_{li}_{si}" STYLEREFS="TS_10.0" HEIGHT="{q(h)}" WIDTH="{q(max(w, 1))}" '
                         f'HPOS="{q(x)}" VPOS="{q(y)}" CONTENT={quoteattr(t)}{sub} WC="0.30"/>')
            prev = x + w
        block.append('</TextLine>')
    block.append('</TextBlock>')
    note = (" Words with WC 0.30 in TextBlock TB.fill are the page's earlier OCR (its own text and positions), "
            "kept where this OCR has nothing nearby.")
    out = new_xml.replace("</processingStepSettings>", note + "</processingStepSettings>", 1)
    out = out.replace("</PrintSpace>", "\n".join(block) + "\n</PrintSpace>", 1)
    return out, added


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
