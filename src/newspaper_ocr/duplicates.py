"""Text read twice through overlapping kept boxes, found against a census of printed words and removed (as-reocr's
``gated/hfprod_qa.py`` duplicates, QA_VERSION 6, and ``hfprod_export.drop_spans``).

The layout keeps AS YOLO's boxes as detected, so where two overlap the same print can be read by both.  Each region's
words are placed on the census words inside it (an article box leaving out its own headlines' words, as its crop masks
them); a census word claimed (anchor or gap) by two or more regions belongs to the smaller region it lies inside (else
the smallest claimant).  A run of 3+ consecutive tokens of one region placed on 3+ distinct census words that one other
region owns is removable only when, word for word, the owner's own token on the same census word is the same word
(:func:`strict_key`: case and quotes aside; numbers keep all their punctuation; one misread word is let through in a
long run, see :func:`_same_words`), those owner tokens are one unbroken stretch in the same order, and none of them is
removable itself.

The census is LoC's ALTO words where a page has them (:func:`alto_census`) or docTR's detected words
(:func:`detected_census`: with region scope, overlapping boxes each detect the same print, so two words overlapping
by IoU 0.5+ count once).  On 317 production pages with LoC ALTO, the LoC census gave exactly as-reocr's QA v6 runs;
the docTR one found 62% of LoC's runs but only 37% of its own were LoC's (568 runs against 340), so it is
**experimental: not for removing text** until its extra runs are checked on the images (same print detected twice
through differently cut crops is the suspect).
"""
from __future__ import annotations

import re
from collections import defaultdict
from difflib import SequenceMatcher

HEADS = {"headline", "title", "author"}
#: From this many words on, a run may differ from its owner's in one misread word...
ONE_MISREAD = 15
#: ...at least this much alike (difflib's ratio).
ALIKE = 0.6
_EDGE = "\"'“”‘’«»()[]{}.,;:!?…*"
_QUOTES = "\"'“”‘’«»()[]{}"


def strict_key(t: str) -> str:
    """How a deletion compares two words: case folded and quotes/brackets off the ends; a word without digits also
    loses sentence punctuation at its ends.  A number keeps all its punctuation ('$100', '$ 100', '.50' and '50' all
    differ)."""
    t = t.lower()
    return t.strip(_QUOTES) if any(c.isdigit() for c in t) else t.strip(_EDGE)


def _same_words(run: list[str], owner: list[str], census: list[str]) -> bool:
    """Whether the two readings agree word for word, or, in a run of :data:`ONE_MISREAD` words or more, but for one
    word spelled a little differently ("Sumerset", "Somerset").  A word with a digit always has to be the same:
    of "$300" and "$360" the copy that goes may be the right one.  Nor does a run go when its word looks like the
    right one, because the *census* reads it so, or because it is in the dictionary and the owner's isn't ("ironer",
    owner "troner"; needs wordfreq): only the misreading would be left."""
    from newspaper_ocr.word_geometry import _zipf, has_wordfreq
    differ = [(a, b, strict_key(c)) for a, b, c in
              zip(map(strict_key, run), map(strict_key, owner), census) if a != b]
    if not differ:
        return True
    a, b, c = differ[0]
    if (len(differ) > 1 or len(run) < ONE_MISREAD or c == a or any(ch.isdigit() for ch in a + b)
            or SequenceMatcher(None, a, b, autojunk=False).ratio() < ALIKE):
        return False
    known = [_zipf(re.sub(r"[^a-z]", "", w)) > 0 for w in (a, b)] if has_wordfreq() else [False, False]
    return not (known[0] and not known[1])


def _inside(b, r, pad=0):
    return r[0] - pad <= b[0] and r[1] - pad <= b[1] and b[2] <= r[2] + pad and b[3] <= r[3] + pad


def _centre_in(b, r):
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return r[0] <= cx <= r[2] and r[1] <= cy <= r[3]


def _area(r):
    return max(0, r[2] - r[0]) * max(0, r[3] - r[1])


def _box(d):
    return (d.x0, d.y0, d.x1, d.y1)


def find_duplicates(regions: list[dict], census: list) -> dict:
    """Removable duplicate runs on a page.

    *regions*: dicts with ``box`` (x0, y0, x1, y1), ``label``, ``text`` and ``heads`` (boxes of the same article's
    headlines, left out of an article box's census words; [] for headlines); *census*: DetWords in the same px.
    Returns ``runs`` ([{region, start, end, owner, owner_start, owner_end, text}], token spans on ``text.split()``),
    ``rejected`` (candidates that failed the word-for-word test, with ``reason``), ``dup_words`` and ``dup_tokens``.
    """
    from newspaper_ocr.word_geometry import DetWord, char_width, lines_of, place_region
    cw = char_width(census, 10.0)
    claims = defaultdict(list)                                      # census word -> [(region, token)]
    toks_of = {}
    for ri, reg in enumerate(regions):
        rb = reg["box"]
        heads = reg.get("heads", []) if reg["label"] not in HEADS else []
        keep = [j for j, d in enumerate(census) if _centre_in(_box(d), (rb[0] - 3, rb[1] - 3, rb[2] + 3, rb[3] + 3))
                and not any(_centre_in(_box(d), h) for h in heads)]
        toks = (reg.get("text") or "").split()
        toks_of[ri] = toks
        if not toks or not keep:
            continue
        by_id = {id(census[j]): j for j in keep}
        seq, gidx = [], []
        for li, ln in enumerate(lines_of([census[j] for j in keep])):
            for b in ln:
                seq.append(DetWord(b.x0, b.y0, b.x1, b.y1, b.score, b.text, li))
                gidx.append(by_id[id(b)])
        for ti, p in enumerate(place_region(toks, seq, rb, cw)):
            if p["src"] in ("anchor", "gap"):
                for j in p.get("det", []):
                    claims[gidx[j]].append((ri, ti))
    owner_of, tok_owner, own_tok = {}, defaultdict(dict), defaultdict(dict)
    for j, cs in claims.items():
        for ri, ti in cs:
            own_tok[j].setdefault(ri, ti)
        rs = {ri for ri, _ in cs}
        if len(rs) < 2:
            continue
        b = _box(census[j])
        within = [ri for ri in rs if _inside(b, regions[ri]["box"], pad=2)]
        own = min(within or rs, key=lambda ri: _area(regions[ri]["box"]))
        owner_of[j] = own
        for ri, ti in cs:
            if ri != own:
                tok_owner[ri].setdefault(ti, (own, j))
    removed_any = {ri: set(m) for ri, m in tok_owner.items()}
    runs, rejected = [], []
    for ri, tmap in tok_owner.items():
        s_ = sorted(tmap)
        groups, cur = [], [s_[0]]
        for t in s_[1:]:                                            # consecutive tokens with the same owner region
            if t == cur[-1] + 1 and tmap[t][0] == tmap[cur[-1]][0]:
                cur.append(t)
            else:
                groups.append(cur)
                cur = [t]
        groups.append(cur)
        for g in groups:
            if len(g) < 3:
                continue
            own = tmap[g[0]][0]
            rec = dict(region=ri, start=g[0], end=g[-1] + 1, tokens=len(g), owner=own,
                       text=" ".join(toks_of[ri][g[0]:g[-1] + 1])[:200])
            words = [tmap[t][1] for t in g]
            otoks = [own_tok[j].get(own) for j in words]
            reason = None
            if len(set(words)) < 3:
                reason = "fewer than 3 census words"
            elif any(o is None for o in otoks) or any(b_ != a_ + 1 for a_, b_ in zip(otoks, otoks[1:])):
                reason = "owner's words not one unbroken stretch"
            elif not _same_words([toks_of[ri][t] for t in g], [toks_of[own][o] for o in otoks],
                                 [census[j].text for j in words]):
                reason = "owner read different words"
            elif not any(c.isalnum() for t in g for c in toks_of[ri][t]):
                reason = "no letters or digits"
            elif removed_any.get(own, set()) & set(otoks):
                reason = "owner's words are themselves duplicates"
            if reason:
                rejected.append(dict(rec, reason=reason))
            else:
                runs.append(dict(rec, owner_start=otoks[0], owner_end=otoks[-1] + 1))
    return dict(runs=runs, rejected=rejected, dup_words=len(owner_of),
                dup_tokens=sum(len(v) for v in tok_owner.values()))


def drop_spans(text: str, spans) -> tuple[str, int]:
    """*text* without the words in token *spans* (on ``text.split()``), and how many words were removed.  What's
    left is joined with the text's own break at each cut (a newline if either side had one, else a space); text away
    from the cuts is untouched.  Spans that overlap one already applied, or fall outside the text, are skipped."""
    t = text or ""
    toks = [m.span() for m in re.finditer(r"\S+", t)]
    pieces, pos, removed, last = [], 0, 0, -1
    for s0, e0 in sorted(spans):
        if s0 < 0 or s0 <= last or e0 > len(toks) or e0 <= s0:
            continue
        a, b = toks[s0][0], toks[e0 - 1][1]
        pieces.append(t[pos:a])
        pos = b
        removed += e0 - s0
        last = e0 - 1
    if not removed:
        return t, 0
    pieces.append(t[pos:])
    out = pieces[0]
    for nxt in pieces[1:]:
        left, right = out.rstrip(" \t"), nxt.lstrip(" \t")
        if left.endswith("\n") or right.startswith("\n"):
            left, right = left.rstrip(" \t\n") + "\n", right.lstrip(" \t\n")
            sep = ""
        else:
            sep = " " if left and right else ""
        out = left + sep + right
    return out, removed


def remove_duplicates(articles: list[list], texts: dict, census: list) -> tuple[dict, dict]:
    """*texts* {(article, box): text} with removable duplicate runs dropped, and :func:`find_duplicates`' result
    (each run also naming ``key`` and ``owner_key``, the (article, box) of the region and its owner)."""
    keys, regs = [], []
    for ai, art in enumerate(articles):
        heads = [(h.bbox.x0, h.bbox.y0, h.bbox.x1, h.bbox.y1) for h in art if h.label in HEADS]
        for bi, g in enumerate(art):
            keys.append((ai, bi))
            regs.append(dict(box=(g.bbox.x0, g.bbox.y0, g.bbox.x1, g.bbox.y1), label=g.label,
                             text=(texts.get((ai, bi)) or "").strip(), heads=heads if g.label not in HEADS else []))
    found = find_duplicates(regs, census)
    spans = defaultdict(list)
    for r in found["runs"]:
        r["key"], r["owner_key"] = keys[r["region"]], keys[r["owner"]]
        spans[r["key"]].append((r["start"], r["end"]))
    out = dict(texts)
    for k, sp in spans.items():
        out[k] = drop_spans(texts.get(k) or "", sp)[0]               # the text as read (spans are on its split)
    return out, found


def alto_census(alto: bytes | str, width: float, height: float) -> list:
    """An ALTO file's words as DetWords in the px of a *width* x *height* image (one line id per TextLine); none when
    its Page gives no size to place them by."""
    import xml.etree.ElementTree as ET
    from newspaper_ocr.word_geometry import DetWord
    root = ET.fromstring(alto)
    ns = root.tag.split("}")[0] + "}" if root.tag.startswith("{") else ""
    pg = root.find(f".//{ns}Page")
    try:
        sx, sy = width / float(pg.get("WIDTH")), height / float(pg.get("HEIGHT"))
    except (AttributeError, TypeError, ValueError, ZeroDivisionError):
        return []
    out = []
    for li, line in enumerate(root.iter(f"{ns}TextLine")):
        for s in line.iter(f"{ns}String"):
            try:
                x, y = float(s.get("HPOS")) * sx, float(s.get("VPOS")) * sy
                w, h = float(s.get("WIDTH")) * sx, float(s.get("HEIGHT")) * sy
            except (TypeError, ValueError):
                continue
            out.append(DetWord(x, y, x + w, y + h, float(s.get("WC") or 1.0), s.get("CONTENT") or "", li))
    return out


def detected_census(words: list, iou: float = 0.5) -> list:
    """Detected words with the same print detected twice (IoU >= *iou*, through overlapping region crops) kept
    once (the higher score)."""
    def overlap(a, b):
        w = min(a.x1, b.x1) - max(a.x0, b.x0)
        h = min(a.y1, b.y1) - max(a.y0, b.y0)
        if w <= 0 or h <= 0:
            return 0.0
        inter = w * h
        return inter / ((a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0) - inter)
    cell = 64.0
    grid = defaultdict(list)                                         # kept words by the grid cells they touch
    cells = lambda d: [(cx, cy) for cx in range(int(d.x0 // cell), int(d.x1 // cell) + 1)
                       for cy in range(int(d.y0 // cell), int(d.y1 // cell) + 1)]
    kept = []
    for d in sorted(words, key=lambda d: -d.score):
        cs = cells(d)
        if any(overlap(d, k) >= iou for c in cs for k in grid[c]):
            continue
        kept.append(d)
        for c in cs:
            grid[c].append(d)
    return sorted(kept, key=lambda d: (d.y0, d.x0))
