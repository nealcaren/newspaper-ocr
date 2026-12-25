"""Post-recognition region repair for dense multi-column newspaper pages.

`LayoutProcessor` cleans the layout *before* OCR (geometric dedup, gap fill,
reading order). Some defects only become visible once you have the recognized
*text*, and this stage fixes those. It runs AFTER recognition and is
**non-destructive**: it returns a new :class:`PageLayout`; the input is untouched.

Passes
------
1. **Lossless dedup** — drop a region only when provably redundant: near-identical
   box (IoU >= ``iou_dup``, keep the higher-``status``/longer read, and append any
   passage of ``FOLD_MIN_WORDS``+ words only the dropped read has; a single
   misread word is the same text, not new text) or strict substring containment
   (inner text is a substring of the outer). Overlap that is only partial is
   left to :func:`drop_repeated_lines`.
2. **Container split** — PP-DocLayout often emits BOTH a tall full-column read AND
   the paragraph reads inside it (different shapes, so geometric dedup misses
   them; after OCR the text is duplicated). When a tall region shares a column
   with >= 2 smaller regions covering >= ``split_cover`` of its height, split it:
   keep only the vertical strips NOT covered by the inner regions (re-OCR each via
   ``recognizer``) and drop the container. Covered text survives via the cleaner
   inner regions; uncovered text (paragraphs the inner reads missed in their gaps)
   survives as new strip regions -> lossless AND de-duplicated. Requires a
   recognizer; without one the container is kept as-is.
3. **Fragmented-ad merge** — cluster overlapping fragments (pairwise IoU >=
   ``iou_merge``) that are partial detections of one display ad, union them, and
   re-OCR the union once for coherent text. Guarded: skip a merge whose union
   would engulf a non-member region (>= ``swallow_cover`` of it inside the union)
   — otherwise the re-OCR duplicates that sibling's text — or cover more than
   ``page_frac_guard`` of the page.
"""
from __future__ import annotations

import dataclasses
import re
from newspaper_ocr.models import BBox, PageLayout, Region
from newspaper_ocr.recognizers.base import RegionRecognizer


def _area(b: BBox) -> int:
    return max(0, b.width) * max(0, b.height)


def _inter(a: BBox, b: BBox) -> int:
    ix = min(a.x1, b.x1) - max(a.x0, b.x0)
    iy = min(a.y1, b.y1) - max(a.y0, b.y0)
    return max(0, ix) * max(0, iy)


def _iou(a: BBox, b: BBox) -> float:
    i = _inter(a, b)
    u = _area(a) + _area(b) - i
    return i / u if u else 0.0


def _cover(a: BBox, b: BBox) -> float:
    """Fraction of box ``a`` that lies inside box ``b``."""
    return _inter(a, b) / _area(a) if _area(a) else 0.0


def _union(boxes: list[BBox]) -> BBox:
    return BBox(min(b.x0 for b in boxes), min(b.y0 for b in boxes),
               max(b.x1 for b in boxes), max(b.y1 for b in boxes))


def _norm(s: str) -> str:
    return re.sub(r"\W+", "", (s or "").lower())


def _toks(s: str) -> set[str]:
    return set(re.findall(r"[a-z]{4,}", (s or "").lower()))


def _trigrams(text: str) -> set[tuple[str, ...]]:
    w = re.findall(r"[a-z]{2,}", text.lower())
    return {tuple(w[i:i + 3]) for i in range(len(w) - 2)}


def _chars(text: str) -> tuple[str, list[int]]:
    """*text*'s word characters, lowercased (as :func:`_norm`), and where each
    came from in *text*."""
    out, pos = [], []
    for m in re.finditer(r"\w", text or ""):
        for ch in m.group().lower():
            out.append(ch)
            pos.append(m.start())
    return "".join(out), pos


def _number_list(text: str) -> list[str]:
    """:func:`_numbers` in the order they occur."""
    return [m.replace(",", "") for m in re.findall(r"(?:\.(?=\d))?\d(?:[\d,]|\.(?=\d))*", text or "")]


def _contained(inner: str, outer: str) -> bool:
    """*inner* occurs in *outer* ignoring case, spacing and punctuation (so
    "news-paper" and "newspaper" match), starting and ending on word
    boundaries ("SALE" isn't in "Wholesale"; a comma or point between digits
    is no boundary, so "$50" isn't in "$50,000" or "$1.50"), with the same
    numbers in the same order as the passage it matched ("Tickets $1.00"
    isn't the "Tickets $100" of "Tickets $100. Coat check $1.00.")."""
    ni, _ = _chars(inner)
    no, pos = _chars(outer)
    if not ni:
        return False
    word = lambda i: 0 <= i < len(outer) and (outer[i].isalnum() or outer[i] == "_")
    digit = lambda i: 0 <= i < len(outer) and outer[i].isdigit()
    nums = _number_list(inner)
    k = no.find(ni)
    while k != -1:
        s0, s1 = pos[k], pos[k + len(ni) - 1]
        starts = not word(s0 - 1) and not (outer[s0 - 1:s0] in (",", ".") and digit(s0 - 2) and digit(s0))
        ends = not word(s1 + 1) and not (outer[s1 + 1:s1 + 2] in (",", ".") and digit(s1) and digit(s1 + 2))
        if starts and ends:
            lead = 1 if outer[s0 - 1:s0] == "." and digit(s0) else 0
            if _number_list(outer[s0 - lead:s1 + 1]) == nums:
                return True
        k = no.find(ni, k + 1)
    return False


def _numbers(text: str) -> set[str]:
    """Numbers in *text*, which trigrams skip: commas dropped, a decimal point
    before or between digits kept, trailing punctuation not ("$50,000" ->
    "50000", "$1.00" -> "1.00" (not "100"), ".50" -> ".50", "1888." -> "1888")."""
    return {m.replace(",", "") for m in re.findall(r"(?:\.(?=\d))?\d(?:[\d,]|\.(?=\d))*", text or "")}


#: A run of at least this many words the kept read lacks counts as new text
#: when folding a near-duplicate read; shorter runs are misreads of the same text.
FOLD_MIN_WORDS = 4

_WORD_SPAN = re.compile(r"[A-Za-z0-9]+")


def fold_new_text(kept: str, dropped: str, min_words: int = FOLD_MIN_WORDS) -> str:
    """Append to *kept* the passages of *dropped* it doesn't already have.

    A word of *dropped* is covered when a word pair through it occurs in
    *kept*.  Each run of at least *min_words* uncovered words is appended as
    its own line, cut from *dropped* as written.  So a re-read of the same
    paragraph that differs by a misread word adds nothing, while a sentence
    only *dropped* has is kept, whether or not the reads break lines in the
    same places (issue #40).  When under half of *dropped* is covered, it
    isn't a re-read of the same text, and it's appended whole.
    """
    kw = [w.lower() for w in _WORD_SPAN.findall(kept or "")]
    pairs = {(kw[i], kw[i + 1]) for i in range(len(kw) - 1)}
    spans = list(_WORD_SPAN.finditer(dropped or ""))
    words = [m.group().lower() for m in spans]
    covered = [False] * len(words)
    for i in range(len(words) - 1):
        if (words[i], words[i + 1]) in pairs:
            covered[i] = covered[i + 1] = True
    if words and sum(covered) < len(words) / 2:
        return "\n".join(t for t in (kept, dropped) if t and t.strip()).strip()
    new, start = [], None
    for i, c in enumerate(covered + [True]):
        if not c and start is None:
            start = i
        elif c and start is not None:
            if i - start >= min_words:
                # up to the next word, so trailing punctuation comes along
                end = spans[i].start() if i < len(spans) else len(dropped)
                new.append(dropped[spans[start].start():end].strip())
            start = None
    return "\n".join([kept or ""] + new).strip() if new else (kept or "")


def drop_repeated_lines(regions: list[Region], min_overlap: float = 0.2,
                        min_shared: float = 0.6) -> list[Region]:
    """Drop lines the smaller of two overlapping boxes shares with the larger.

    For each pair of boxes overlapping by more than *min_overlap* of the
    smaller one, a line of the smaller box goes when at least *min_shared* of
    its word 3-grams occur in the larger box's text and its numbers (which
    3-grams skip) all occur there too.  Typically a column box
    and a paragraph box inside it were both read, or two boxes overlap
    partway.  Lines under three words are kept, and so is a line whose
    3-grams only partly match: single words would make any line look
    duplicated.  A region left with no text is removed; the original read of
    a trimmed region is kept in ``text_primary``.

    On 189 American Stories front pages (DocLayout-YOLO + GLM-OCR), this took
    the share of 8-word passages printed twice on a page from 3.0% to 0.7%
    (issue #35).  Mutates and returns *regions*.
    """
    grams = [_trigrams(r.text or "") for r in regions]
    nums = [_numbers(r.text) for r in regions]
    trimmed = set()
    for i, small in enumerate(regions):
        a = _area(small.bbox)
        if not small.text or not a:
            continue
        larger = [j for j, big in enumerate(regions)
                  if j != i and grams[j]
                  and (_area(big.bbox), -j) > (a, -i)
                  and _inter(small.bbox, big.bbox) > min_overlap * a]
        if not larger:
            continue
        lines = small.text.split("\n")
        keep = []
        for line in lines:
            g, n = _trigrams(line), _numbers(line)
            # The words match, but a number the larger read lacks is new text.
            if g and any(len(g & grams[j]) >= min_shared * len(g) and n <= nums[j] for j in larger):
                continue
            keep.append(line)
        if len(keep) < len(lines):
            small.text_primary = small.text_primary or small.text
            small.text = "\n".join(keep).strip()
            trimmed.add(i)
    return [r for i, r in enumerate(regions) if r.text or i not in trimmed]


def drop_duplicate_regions(layout: PageLayout, contained_only: bool = False) -> PageLayout:
    """Remove text another region already has.

    First :class:`RegionRepair`'s lossless dedup pass (no re-OCR): a region
    goes when its box nearly matches another's (IoU >= 0.6; any passage unique to
    it are folded into the kept read) or when it sits inside another region
    and that region's text has its text as a run of whole words, numbers
    included (:func:`_contained`).  MinerU2.5 occasionally emits
    a page's layout as overlapping boxes over the same text — which pages tip
    into it depends on the GPU — and every overlapping box is then read; this
    is what keeps those pages from coming out with paragraphs printed twice.
    Then :func:`drop_repeated_lines` catches what those rules miss: partial
    overlaps, and reads that differ by a character.
    With *contained_only*, only whole regions go: one inside another whose
    text (numbers included) it repeats.  Nothing is trimmed or folded, so a
    line recognizer's regions keep text and lines in step, and a repeated line
    joined to a unique continuation stays.  The pipeline uses this for line
    recognizers on layouts that kept their boxes (AS YOLO + Tesseract).
    Returns a new layout; *layout* is untouched.
    """
    regions = [dataclasses.replace(r) for r in layout.regions]
    if contained_only:
        return dataclasses.replace(layout, regions=RegionRepair(iou_dup=1.01)._dedup(regions))
    kept = drop_repeated_lines(RegionRepair()._dedup(regions))
    return dataclasses.replace(layout, regions=kept)


class RegionRepair:
    def __init__(
        self,
        recognizer: RegionRecognizer | None = None,
        *,
        iou_dup: float = 0.6,
        iou_merge: float = 0.3,
        cover_in: float = 0.85,
        page_frac_guard: float = 0.6,
        swallow_cover: float = 0.6,
        split_cover: float = 0.6,
        min_strip: int = 60,
        lossless: bool = True,
    ) -> None:
        self.recognizer = recognizer
        self.lossless = lossless
        self.iou_dup = iou_dup
        self.iou_merge = iou_merge
        self.cover_in = cover_in
        self.page_frac_guard = page_frac_guard
        self.swallow_cover = swallow_cover
        self.split_cover = split_cover
        self.min_strip = min_strip
        self.actions: list[tuple] = []      # (kind, ...) log of what was done

    # -- re-OCR one crop through the recognizer, returning (text, status) --------
    def _ocr(self, page_img, box: BBox, label: str) -> tuple[str, str]:
        if self.recognizer is None:
            return "", "error"
        crop = page_img.crop(box.to_tuple())
        r = self.recognizer.recognize(Region(bbox=box, image=crop, label=label))
        return (r.text or "").strip(), r.status

    # -- public entry -----------------------------------------------------------
    def repair(self, layout: PageLayout) -> PageLayout:
        self.actions = []
        # Work on copies: the dedup fold and the id renumbering write to regions,
        # and the caller's layout must come back untouched.
        regions = [dataclasses.replace(r) for r in layout.regions]
        regions = self._dedup(regions)
        before = {id(r) for r in regions}
        regions = self._split_containers(regions, layout.image)
        if layout.ordered:
            # Keep the detector's reading order; slot recovered strips into it
            # instead of leaving them appended at the end.
            from newspaper_ocr.layout_processor import insert_in_order
            regions = insert_in_order([r for r in regions if id(r) in before],
                                      [r for r in regions if id(r) not in before])
        regions = self._merge_fragments(regions, layout.image,
                                        layout.width, layout.height)
        for i, r in enumerate(regions):
            r.id = f"r{i}"
        return PageLayout(image=layout.image, regions=regions,
                          width=layout.width, height=layout.height,
                          lines_detected=layout.lines_detected,
                          ordered=layout.ordered)

    # -- pass 1: lossless dedup -------------------------------------------------
    def _dedup(self, regions: list[Region]) -> list[Region]:
        n = len(regions)
        drop = [False] * n
        for i in range(n):
            if drop[i]:
                continue
            for j in range(i + 1, n):
                if drop[j]:
                    continue
                bi, bj = regions[i].bbox, regions[j].bbox
                if _iou(bi, bj) >= self.iou_dup:
                    a, b = regions[i], regions[j]
                    keep_i = (a.status == "ok", len(a.text or ""), _area(bi)) >= \
                             (b.status == "ok", len(b.text or ""), _area(bj))
                    v = j if keep_i else i
                    u = i if keep_i else j
                    if self.lossless:
                        regions[u].text = fold_new_text(regions[u].text or "",
                                                        regions[v].text or "")
                    drop[v] = True
                    self.actions.append(("dup", v))
                    if v == i:
                        break
                else:
                    ci, cj = _cover(bi, bj), _cover(bj, bi)
                    if ci >= self.cover_in or cj >= self.cover_in:
                        inner, outer = (i, j) if ci >= cj else (j, i)
                        if _contained(regions[inner].text, regions[outer].text):
                            drop[inner] = True
                            self.actions.append(("contained", inner))
                            if inner == i:
                                break
        return [r for k, r in enumerate(regions) if not drop[k]]

    # -- pass 2: split duplicated container reads -------------------------------
    def _split_containers(self, regions: list[Region], page_img) -> list[Region]:
        if self.recognizer is None:
            return regions
        keep = [True] * len(regions)
        added: list[Region] = []
        order = sorted(range(len(regions)), key=lambda i: -_area(regions[i].bbox))
        for a in order:
            if not keep[a]:
                continue
            A = regions[a].bbox
            if A.height < 400:
                continue
            intervals, inner_idx = [], []
            for b in range(len(regions)):
                if b == a or not keep[b]:
                    continue
                B = regions[b].bbox
                xov = min(A.x1, B.x1) - max(A.x0, B.x0)
                if xov > 0.5 * min(A.width, B.width) and _area(B) < _area(A):
                    y1, y2 = max(A.y0, B.y0), min(A.y1, B.y1)
                    if y2 > y1:
                        intervals.append((y1, y2))
                        inner_idx.append(b)
            if len(intervals) < 2:
                continue
            merged: list[list[int]] = []
            for y1, y2 in sorted(intervals):
                if merged and y1 <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], y2)
                else:
                    merged.append([y1, y2])
            covered = sum(y2 - y1 for y1, y2 in merged)
            if covered < self.split_cover * A.height:
                continue
            strips, cur = [], A.y0
            for y1, y2 in merged:
                if y1 - cur > self.min_strip:
                    strips.append((cur, y1))
                cur = max(cur, y2)
            if A.y1 - cur > self.min_strip:
                strips.append((cur, A.y1))
            recovered = []
            for y1, y2 in strips:
                bb = BBox(A.x0, y1, A.x1, y2)
                text, status = self._ocr(page_img, bb, regions[a].label)
                if text:
                    recovered.append(Region(bbox=bb, image=page_img.crop(bb.to_tuple()),
                                            label=regions[a].label, text=text, status=status))
            # Lossless guard: only drop the container if every token it holds is
            # reproduced by the inner regions + the recovered strips. Otherwise its
            # OCR caught words the paragraph reads missed/varied on -> keep it.
            if self.lossless:
                kept_tok = set().union(*[_toks(regions[b].text) for b in inner_idx]) if inner_idx else set()
                kept_tok |= set().union(*[_toks(s.text) for s in recovered]) if recovered else set()
                if _toks(regions[a].text) - kept_tok:
                    self.actions.append(("split_kept", a))   # unique tokens -> don't drop
                    continue
            keep[a] = False                    # covered text lives in the inner regions
            added.extend(recovered)            # uncovered text preserved as strips
            self.actions.append(("split", a, len(recovered)))
        return [r for k, r in enumerate(regions) if keep[k]] + added

    # -- pass 3: merge fragmented ads (anti-swallow) ----------------------------
    def _clusters(self, regions: list[Region]) -> list[list[int]]:
        n = len(regions)
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i in range(n):
            for j in range(i + 1, n):
                if _iou(regions[i].bbox, regions[j].bbox) >= self.iou_merge:
                    parent[find(i)] = find(j)
        groups: dict[int, list[int]] = {}
        for i in range(n):
            groups.setdefault(find(i), []).append(i)
        return [g for g in groups.values() if len(g) >= 2]

    def _merge_fragments(self, regions, page_img, page_w, page_h) -> list[Region]:
        clusters = self._clusters(regions)
        out: list[Region] = []
        done: set[int] = set()
        page_area = page_w * page_h
        for idx in range(len(regions)):
            c = next((cl for cl in clusters if idx in cl), None)
            if c is None:
                out.append(regions[idx])
                continue
            if c[0] in done:
                continue
            done.add(c[0])
            ub = _union([regions[i].bbox for i in c])
            members = set(c)
            if _area(ub) > self.page_frac_guard * page_area or any(
                k not in members and _cover(regions[k].bbox, ub) >= self.swallow_cover
                for k in range(len(regions))
            ):
                for i in c:                    # skip the merge; keep members as-is
                    out.append(regions[i])
                self.actions.append(("skip_merge", len(c)))
                continue
            labels = [regions[i].label for i in c]
            label = "advertisement" if any(l in ("doc_title", "figure_title") for l in labels) \
                else max(set(labels), key=labels.count)
            text, status = self._ocr(page_img, ub, label)
            if not text:                        # fallback: concatenate member reads
                text = "\n".join(regions[i].text for i in c if regions[i].text)
                status = "ok" if text else "error"
            elif self.lossless:                 # append any member text the re-OCR missed
                have = _toks(text)
                extra = [regions[i].text for i in c
                         if regions[i].text and (_toks(regions[i].text) - have)]
                if extra:
                    text = text + "\n" + "\n".join(extra)
                    self.actions.append(("merge_kept_member", len(extra)))
            out.append(Region(bbox=ub, image=page_img.crop(ub.to_tuple()),
                              label=label, text=text, status=status))
            self.actions.append(("merge", len(c)))
        return out
