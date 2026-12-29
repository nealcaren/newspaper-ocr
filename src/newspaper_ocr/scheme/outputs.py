"""A read page's files: the site's page JSON, the viewer's word boxes, ALTO, and quality flags (as-reocr's
``gated/dp_outputs.py``).

:func:`page_outputs` takes a page's articles (from :mod:`.articles`), their reads (from :mod:`.reader`) and a word
detector (:class:`~newspaper_ocr.word_geometry.DoctrWords`, CUDA defaults: fast_base inside the regions, reco3,
batched GPU prep, bf16 reader), places the words with :func:`~newspaper_ocr.word_geometry.add_word_geometry`, and
returns:

``json``
    The site's format (dangerouspress-viewer ``src/lib/ocr-text.ts``): ``{page_path, image_source, width, height,
    processed_at, ocr_backend, pipeline, regions: [{bbox, label, text, status, article[, flags]}]}``, regions in
    reading order (articles in order, each article's boxes in order).  ``status`` is ``ok``, ``error`` (the read
    failed) or ``implausible`` (more text than the crop can hold: GLM invented it; the text is left out, kept in
    ``raw_text`` with ``fixes: ["implausible"]``, and the region stays, since indices are links).
``words``
    The viewer's word boxes: ``{width, height, regions: [{i, lines: [[[x0, y0, x1, y1, text, wc, whole?], ...]]}]}``,
    ``i`` an index into ``json``'s regions; ``wc`` 100 anchored on a detected word, 80 fitted between anchors, 50 on
    its line, 20 in its region; ``whole`` the whole word of a line-end hyphen's part.
``alto``
    ALTO for oni-next: pixels, ``Page`` the image's size, one ``TextBlock`` per region with text, ``TextLine`` per
    printed line, ``String`` per word, ``HYP`` and ``SUBS_TYPE``/``SUBS_CONTENT`` on line-end hyphens.

Quality flags, on a region in ``json`` when it has any (none of them changes its text):

- ``repetition``: a band still looped after its strip re-read (cut); ``truncated``: a read hit the token limit;
  ``reread``: a band looped and its strips read cleanly
- ``implausible``: its text was left out (see ``status``)
- ``disagrees``: under 30% of its words are anchored on a detected word that reads the same (8+ words): GLM-OCR and
  docTR read different text there
- ``short``: 20+ detected words inside it and under half as many words in its text
"""
from __future__ import annotations

import time
from collections import Counter

from newspaper_ocr.scheme.reader import implausible

#: wc of a word in the viewer's file, by how its box was found.
WC = {"anchor": 100, "gap": 80, "interp": 50, "block": 20}


def _flags(read) -> list[str]:
    """A read's flags as quality flags: their kinds, once each, in order (``repetition:1`` -> ``repetition``)."""
    out = []
    for f in getattr(read, "flags", []) or []:
        k = f.split(":")[0]
        if k != "error" and k not in out:
            out.append(k)
    return out


def page_outputs(image, articles: list[list], reads: dict, words=None, *, article_ids=None, page_path: str = "",
                 image_source: str = "", pipeline: dict | None = None, file_name: str | None = None,
                 alto: bool = True, alto_settings: str = "", describe: bool = False, messages: bool = False) -> dict:
    """A page's ``json``, ``words`` and ``alto`` (see the module docstring), and ``sources`` (words by how their box
    was found).

    *articles* are lists of regions (page px); *reads* maps (article, box) to a :class:`~.reader.Read` (or anything
    with ``text`` and ``flags``); *words* is a word detector called as ``words(image, regions=[boxes],
    outside=False)``, or None for no word positions.  *article_ids* names the articles (default ``a0``, ``a1``...).
    """
    from newspaper_ocr.formatters.alto import AltoFormatter
    from newspaper_ocr.models import BBox, PageLayout, Region
    from newspaper_ocr.word_geometry import add_word_geometry
    W, H = image.size
    ids = article_ids or [f"a{i}" for i in range(len(articles))]
    regions, lay_regs = [], []
    for ai, art in enumerate(articles):
        for bi, g in enumerate(art):
            r = reads.get((ai, bi))
            t = (getattr(r, "text", "") or "").strip()
            box = [round(g.bbox.x0), round(g.bbox.y0), round(g.bbox.x1), round(g.bbox.y1)]
            # a read missing altogether is a failure too (as-reocr refuses such a page outright)
            failed = r is None or any(str(f).startswith("error") for f in getattr(r, "flags", []) or [])
            status = "error" if failed else "ok"
            flags = _flags(r)
            raw, fixes = getattr(r, "raw_text", None), list(getattr(r, "fixes", None) or [])
            if not failed and "foreign_script" in fixes:
                status = "foreign_script"                # blanked: mostly a foreign script on a Latin page
            if implausible(t, box):                      # blanked, but the raw read survives (as for every fix)
                raw = raw or t
                fixes.append("implausible")
                status, t = "implausible", ""
                flags.append("implausible")
            i = len(regions)
            regions.append(dict(bbox=box, label=g.label, text=t, status=status, article=ids[ai]))
            if flags:
                regions[-1]["flags"] = flags
            if fixes:                                    # changed after reading: the raw read and the rules kept
                regions[-1].update(raw_text=raw or "", fixes=fixes)
            if t:
                lay_regs.append(Region(bbox=BBox(*box), image=None, label=g.label, text=t, confidence=1.0, id=str(i)))
    detected = (words(image, regions=[(r.bbox.x0, r.bbox.y0, r.bbox.x1, r.bbox.y1) for r in lay_regs],
                      outside=False) if words is not None and lay_regs else [])
    lay = PageLayout(image=None, regions=lay_regs, width=W, height=H)
    if words is not None:
        add_word_geometry(lay, detected)
    if describe:                                     # picture descriptions: blanked, out of the words and the ALTO
        from newspaper_ocr.scheme.fixes import is_description
        keep = []
        for r in lay.regions:
            ws = [w for ln in (r.lines or []) for w in ln.words]
            share = (sum(w.source in ("anchor", "gap") for w in ws) / len(ws)   # tokens on a detected box
                     if ws and words is not None else None)
            reg = regions[int(r.id)]
            if is_description(r.text, r.label, share):
                reg.setdefault("raw_text", reg["text"])
                reg["fixes"] = reg.get("fixes", []) + ["described"]
                reg.update(text="", status="described")
            else:
                keep.append(r)
        lay.regions = keep
    src = Counter()
    wregs = []
    for r in lay.regions:
        lines, n, anchored = [], 0, 0
        for ln in r.lines or []:
            ws = []
            for w in ln.words:
                src[w.source] += 1
                n += 1
                anchored += w.source == "anchor"
                x0, y0 = min(W - 1, max(0, round(w.bbox.x0))), min(H - 1, max(0, round(w.bbox.y0)))
                x = [x0, y0, max(x0 + 1, min(W, round(w.bbox.x1))), max(y0 + 1, min(H, round(w.bbox.y1))), w.text,
                     WC.get(w.source, 20)]                     # inside the page
                if w.hyphen in (1, 2) and w.full:
                    x.append(w.full)
                ws.append(x)
            lines.append(ws)
        wregs.append(dict(i=int(r.id), lines=lines))
        reg = regions[int(r.id)]
        b = r.bbox
        inside = sum(1 for d in detected if b.x0 <= (d.x0 + d.x1) / 2 <= b.x1 and b.y0 <= (d.y0 + d.y1) / 2 <= b.y1)
        extra = []
        if words is not None and n >= 8 and anchored < 0.3 * n:
            extra.append("disagrees")
        if words is not None and inside >= 20 and len(r.text.split()) < 0.5 * inside:
            extra.append("short")
        if extra:
            reg["flags"] = reg.get("flags", []) + extra
    doc = dict(page_path=page_path, image_source=image_source, width=W, height=H,
               processed_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), ocr_backend="glm-ocr",
               pipeline=dict(pipeline or {}), regions=regions)
    out = dict(json=doc, words=dict(width=W, height=H, regions=wregs), sources=src)
    if alto or (messages and words is not None):
        name = file_name if file_name is not None else page_path.split("/")[-1]
        out["alto"] = AltoFormatter(units="pixel", file_name=name, settings=alto_settings).format(lay)
    if messages and words is not None:
        # the model's messages ("The image provided is too blurry..."), found as check-alto finds them (it needs
        # the words' confidences: a message docTR read on the page is printed) and taken out of all three files
        # by scheme-fix's own code; the raw read is kept
        from newspaper_ocr.scheme.fixes import fix_page
        out["json"], out["words"], out["alto"], _ = fix_page(out["json"], out["words"], out["alto"], trim=False,
                                                             messages=True)
    if not alto:
        out.pop("alto", None)
    return out
