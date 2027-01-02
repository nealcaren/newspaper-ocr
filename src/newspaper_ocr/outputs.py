"""A read page's files: the site's page JSON, the viewer's word boxes, ALTO, and quality flags (as-reocr's
``gated/dp_outputs.py``).

:func:`page_outputs` takes a page's articles (from :mod:`.crops`), their reads (from :mod:`.recognizers.server`) and a
word detector (:class:`~newspaper_ocr.word_geometry.DoctrWords`, CUDA defaults: fast_base inside the regions, reco3,
batched GPU prep, bf16 reader), places the words with :func:`~newspaper_ocr.word_geometry.add_word_geometry`, and
returns:

``json``
    The site's format (dangerouspress-viewer ``src/lib/ocr-text.ts``): ``{page_path, image_source, width, height,
    processed_at, ocr_backend, pipeline, regions: [{bbox, label, text, status, article[, flags]}]}``, regions in
    reading order (articles in order, each article's boxes in order).  ``status`` is ``ok``, ``error`` (the read
    failed), ``foreign_script``, ``described``, ``message`` or ``repeat`` (blanked: see :mod:`.verdict` and
    :mod:`.fixes`) or ``implausible`` (more text than the crop can hold: GLM invented it; the text is left out, kept in
    ``raw_text`` with ``fixes: ["implausible"]``, and the region stays, since indices are links).  With *check_labels*
    an article or ad also has ``ad_score`` (0 article, 1 ad), and ``model_label`` where its label was changed.
``words``
    The viewer's word boxes: ``{width, height, regions: [{i, lines: [[[x0, y0, x1, y1, text, wc, whole?], ...]]}]}``,
    ``i`` an index into ``json``'s regions; ``wc`` 100 anchored on a detected word, 80 fitted between anchors, 50 on
    its line, 20 in its region; ``whole`` the whole word of a line-end hyphen's part.
``alto``
    ALTO for oni-next: pixels, ``Page`` the image's size, one ``TextBlock`` per region with text, ``TextLine`` per
    printed line, ``String`` per word, ``HYP`` and ``SUBS_TYPE``/``SUBS_CONTENT`` on line-end hyphens.

Quality flags, on a region in ``json`` when it has any (none of them changes its text):

- ``repetition``: a band still looped after its strip re-read (cut); ``truncated``: a read hit the token limit;
  ``reread``: a band looped and its strips read cleanly; ``enlarged`` (profile ``enlarge_stuck``): a band stuck on a
  table's dots was read at twice the size instead
- ``implausible``: its text was left out (see ``status``)
- ``disagrees``: under 30% of its words are anchored on a detected word that reads the same (8+ words): GLM-OCR and
  docTR read different text there
- ``overfull``: more text than print of the page's size could fill (30+ words of the page placed on detected ones):
  part of it is probably made up
- ``counted``: numbers that ran away ("1. 2. 3. ...") were cut from it; the text left is often made up too
- ``unsure`` (profile ``unsure`` over 0): GLM-OCR was guessing at 10 of its words in a row (``doubt`` says how much, for
  every region): text over damaged print is often made up there, or misread
- ``short``: 20+ detected words inside it and under half as many words in its text
"""
from __future__ import annotations

import statistics
import time
from collections import Counter

from newspaper_ocr import messages as _messages, verdict

#: wc of a word in the viewer's file, by how its box was found.
WC = {"anchor": 100, "gap": 80, "interp": 50, "block": 20}


def _may_hold_message(region) -> bool:
    """Whether the ALTO of *region* could hold a model's message: its words with those cut at a line's end whole, as
    the search takes them, or as printed, or its text."""
    ws = [w for ln in region.lines or [] for w in ln.words]
    return any(map(_messages.possible, ([w.full or w.text for w in ws if w.hyphen != 2], [w.text for w in ws],
                                        (region.text or "").split())))


def _cut_counting(layout, detected, regions: list[dict]) -> None:
    """Cut the numbers from the regions of *layout* that count on for longer than print does (and any other message in
    those), and place the words that are left again: among so many invented ones they stood in the wrong places.
    *regions* are the site JSON's.

    Numbers of one or two figures are too short to be anchors, so here those that the detector read too are looked up:
    three or more in a row in both (marks between them aside), right after a word it also read ("PAGE 1"), or from a run's
    first number on, which is the print the model counted on from.  The files don't say which those are, so the fixer
    isn't to judge the numbers again."""
    from difflib import SequenceMatcher
    from types import SimpleNamespace
    from newspaper_ocr.fixes import _in_text
    from newspaper_ocr.models import PageLayout
    from newspaper_ocr.word_geometry import _inside, add_word_geometry, lines_of
    norm = verdict.norm_word
    for r in list(layout.regions):
        if not _messages.counted(r.text.split()):
            continue
        words, tokens, toks = [], [], []                 # tokens: as the fixer has them, a hyphenated word whole
        for n, ln in enumerate(r.lines or []):
            for w in ln.words:
                word = SimpleNamespace(text=w.text, full=w.full, wc=w.confidence)
                if w.hyphen == 2 and toks:
                    toks[-1].words.append(word)
                    tokens[-1][0].append(len(words))
                else:
                    toks.append(SimpleNamespace(line=n, words=[word]))
                    tokens.append(([len(words)], w.full or w.text))
                words.append(word)
        at = _in_text(tokens, [w.text for w in words], [norm(t) for t in r.text.split()])
        if at is None:
            continue
        box = (r.bbox.x0, r.bbox.y0, r.bbox.x1, r.bbox.y1)
        read = [t for ln in lines_of([d for d in detected if _inside(d, box)]) for d in ln if (t := norm(d.text))]
        mine = [(w, t) for w in words if (t := norm(w.text))]
        first = {id(toks[i].words[0]) for i, _ in _messages.counted([t for _, t in tokens])}
        for w, t in mine:                               # read anywhere in the region: it may be lined up with another 1
            if id(w) in first and t in read:
                w.wc = 1.0
        for m in SequenceMatcher(None, [t for _, t in mine], read, autojunk=False).get_matching_blocks():
            same = mine[m.a:m.a + m.size]
            row = sum(t.isdigit() for _, t in same) >= 3
            for k, (w, t) in enumerate(same):
                row = row or id(w) in first
                if t.isdigit() and len(t) < 3 and (row or k and len(same[k - 1][1]) >= 3 and same[k - 1][1].isalpha()):
                    w.wc = 1.0
        gone = {k for i, j in _messages.find(toks) for k in range(i, j)}
        runs = _messages.counted([t.words[0].full or t.words[0].text for t in toks])
        if not any(k in gone for i, j in runs for k in range(i, j)):
            continue
        reg = regions[int(r.id)]
        reg.setdefault("raw_text", reg["text"])
        reg["fixes"] = reg.get("fixes", []) + ["message"]
        r.text, r.lines = verdict.drop_tokens(r.text, {x for k in gone for x in at[k]}).strip(), []
        reg["text"] = r.text
        if r.text:
            reg["flags"] = reg.get("flags", []) + ["counted"]
            add_word_geometry(PageLayout(image=None, regions=[r], width=layout.width, height=layout.height), detected)
        else:
            reg["status"] = "message"
            layout.regions.remove(r)


def _may_repeat(regions) -> bool:
    """Whether the words of any two *regions* share a place on the page, as text read twice does."""
    boxes = []
    for r in regions:
        if bs := [w.bbox for ln in r.lines or [] for w in ln.words]:
            boxes.append((min(b.x0 for b in bs), min(b.y0 for b in bs), max(b.x1 for b in bs), max(b.y1 for b in bs)))
    return any(min(a[2], b[2]) > max(a[0], b[0]) - 1 and min(a[3], b[3]) > max(a[1], b[1]) - 1       # px are rounded
               for i, a in enumerate(boxes) for b in boxes[i + 1:])


def _only(lines, keep):
    """The lines with only the words *keep* says (one yes or no per word); a line that loses some shrinks to the rest."""
    from newspaper_ocr.models import BBox, Line
    keep, out = iter(keep), []
    for ln in lines:
        ws = [w for w in ln.words if next(keep)]
        if len(ws) == len(ln.words):
            out.append(ln)
        elif ws:
            bs = [w.bbox for w in ws]
            box = BBox(min(b.x0 for b in bs), min(b.y0 for b in bs), max(b.x1 for b in bs), max(b.y1 for b in bs))
            out.append(Line(bbox=box, image=None, text=" ".join(w.text for w in ws), confidence=ln.confidence,
                            words=ws))
    return out


def page_outputs(image, articles: list[list], reads: dict, words=None, *, article_ids=None, page_path: str = "",
                 image_source: str = "", pipeline: dict | None = None, file_name: str | None = None,
                 alto: bool = True, alto_settings: str = "", describe: bool = False, messages: bool = False,
                 repeats: bool = False, margins: bool = False, check_labels: bool = False) -> dict:
    """A page's ``json``, ``words`` and ``alto`` (see the module docstring), ``sources`` (words by how their box was
    found), ``layout`` (the same regions, texts and words as a :class:`~newspaper_ocr.models.PageLayout`) and, where
    *messages* or *repeats* had anything to look at, ``repeated`` (words taken out because another region has them).

    *articles* are lists of regions (page px); *reads* maps (article, box) to a :class:`~.recognizers.server.Read`
    (or anything with ``text`` and ``flags``); *words* is a word detector called as ``words(image, regions=[boxes],
    outside=False)``, or None for no word positions.  *article_ids* names the articles (default ``a0``, ``a1``...).
    *check_labels* checks which regions are ads by the detected words (:mod:`~newspaper_ocr.label_check`).
    """
    from newspaper_ocr.formatters.alto import AltoFormatter
    from newspaper_ocr.models import BBox, PageLayout, Region
    from newspaper_ocr.word_geometry import add_word_geometry
    W, H = image.size
    ids = article_ids or [f"a{i}" for i in range(len(articles))]
    regions, lay_regs = [], []
    for ai, art in enumerate(articles):
        for bi, g in enumerate(art):
            box = [round(g.bbox.x0), round(g.bbox.y0), round(g.bbox.x1), round(g.bbox.y1)]
            v = verdict.settle(reads.get((ai, bi)), box)
            i = len(regions)
            regions.append(dict(bbox=box, label=g.label, text=v.text, status=v.status, article=ids[ai]))
            if v.flags:
                regions[-1]["flags"] = v.flags
            if getattr(reads.get((ai, bi)), "doubt", None) is not None:
                regions[-1]["doubt"] = round(reads[ai, bi].doubt, 3)
            if v.fixes:                                    # changed after reading: the raw read and the rules kept
                regions[-1].update(raw_text=v.raw_text or "", fixes=v.fixes)
            if v.text:
                lay_regs.append(Region(bbox=BBox(*box), image=None, label=g.label, text=v.text, confidence=1.0,
                                       id=str(i)))
    detected = (words(image, regions=[(r.bbox.x0, r.bbox.y0, r.bbox.x1, r.bbox.y1) for r in lay_regs],
                      outside=False) if words is not None and lay_regs else [])
    lay = PageLayout(image=None, regions=lay_regs, width=W, height=H)
    if words is not None:
        add_word_geometry(lay, detected)
        if messages:
            _cut_counting(lay, detected, regions)
    if margins and words is not None:                # margins read as text: likewise
        lay.regions = verdict.blank_margins(lay.regions, regions, detected, W, H)
    if describe:                                     # picture descriptions: blanked, out of the words and the ALTO
        lay.regions = verdict.blank_descriptions(lay.regions, regions, words is not None)
    src = Counter()
    wregs, shown = [], {}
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
                shown[id(w)] = x
                ws.append(x)
            lines.append(ws)
        wregs.append(dict(i=int(r.id), lines=lines))
        reg = regions[int(r.id)]
        b = r.bbox
        inside = sum(1 for d in detected if b.x0 <= (d.x0 + d.x1) / 2 <= b.x1 and b.y0 <= (d.y0 + d.y1) / 2 <= b.y1)
        extra = verdict.doubts(r.text, n, anchored, inside) if words is not None else []
        if extra:
            reg["flags"] = reg.get("flags", []) + extra
    doc = dict(page_path=page_path, image_source=image_source, width=W, height=H,
               processed_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), ocr_backend="glm-ocr",
               pipeline=dict(pipeline or {}), regions=regions)
    out = dict(json=doc, words=dict(width=W, height=H, regions=wregs), sources=src)
    if alto or ((messages or repeats) and words is not None):
        name = file_name if file_name is not None else page_path.split("/")[-1]
        out["alto"] = AltoFormatter(units="pixel", file_name=name, settings=alto_settings).format(lay)
    messages = messages and words is not None and any(map(_may_hold_message, lay.regions))
    repeats = repeats and words is not None and _may_repeat(lay.regions)
    if messages or repeats:
        # the model's messages ("The image provided is too blurry...") and print two regions read, found as check-alto
        # finds them (it needs where the words are, and their confidences: a message docTR read on the page is printed)
        # and taken out of all three files by the fixer's own code; the raw read is kept
        from newspaper_ocr.fixes import fix_page
        out["json"], out["words"], out["alto"], done = fix_page(out["json"], out["words"], out["alto"], trim=False,
                                                                messages=messages, repeats=repeats, counting=False)
        out["repeated"] = sum(len(c["text"].split()) for c in done if c["kind"] == "repeat" and "skipped" not in c)
    if not alto:
        out.pop("alto", None)
    final = out["json"]["regions"]                   # from the text and the words that are left
    heights = [w[3] - w[1] for r in out["words"]["regions"] for ln in r["lines"] for w in ln
               if w[5] == WC["anchor"] and len(w[4]) >= 3]
    word_px = statistics.median(heights) if len(heights) >= 30 else None
    for i in sorted(verdict.overfull_regions({i: (r["text"], r["bbox"]) for i, r in enumerate(final) if r["status"] == "ok"},
                                              word_px)):
        final[i]["flags"] = final[i].get("flags", []) + ["overfull"]
    if check_labels and words is not None:           # last: the rules above go by what the layout model saw
        from newspaper_ocr import label_check
        label_check.check_labels(final, detected)
    placed = {}
    kept = {id(x) for w in out["words"]["regions"] for ln in w["lines"] for x in ln}     # the fixer keeps the same lists
    for r in lay.regions:
        i, placed[int(r.id)] = int(r.id), r.lines
        if r.text != out["json"]["regions"][i]["text"]:   # a message or a repeat cut from a region: its words too
            stay = [id(shown[id(w)]) in kept for ln in r.lines for w in ln.words]
            src.subtract(w.source for w, k in zip((w for ln in r.lines for w in ln.words), stay) if not k)
            placed[i] = _only(r.lines, stay)
    out["layout"] = PageLayout(image=image, width=W, height=H, ordered=True, lines_detected=words is not None, regions=[
        Region(bbox=BBox(*r["bbox"]), image=None, label=r["label"], text=r["text"], status=r["status"], id=f"r{i}",
               confidence=1.0 if r["text"] else 0.0, lines=placed.get(i, []) if r["text"] else [])
        for i, r in enumerate(out["json"]["regions"])])
    return out
