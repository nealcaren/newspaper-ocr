"""Fixes after reading: a heading's spill of the line below it, and picture descriptions.

**Heading spill.**  A thin headline or byline box's crop (12 px of page around it) takes in the first line of the
region below, so that line is read twice.  A heading or byline whose text ends with exactly the first *k* word tokens
(3 <= k <= 25, the longest that matches; tokens lowercased with punctuation stripped) of a region below it, within the heading's last line, loses that
tail; the region below is left as it is, so the trim can only remove a duplicate, never invent text.  "Below": the
region overlaps the heading across more than 30% of the heading's width, and its top is between 15 px above and
40 px below the heading's bottom.  A heading is never trimmed to nothing.  On chicago-defender-003 (~600 pages)
19.9% of headings and bylines carried such a spill (18,295 doubled words); on muskogee 1.9%.

**Picture descriptions.**  GLM-OCR sometimes describes an illustration instead of transcribing it ("A farm scene with
a barn, a house, and a fence.").  :func:`is_description`: an ad, photograph or figure region whose whole text is one
or two sentences (at most 40 words, no digits or "$") opening as a description ("A/An/The ... image/picture/
illustration/drawing/engraving/woodcut/scene/photo/portrait/view/sketch ...", "An image of ...", "This/The image/
picture shows/depicts ..."), with under 10% of its words on docTR's word boxes when there are word positions (a printed caption has them).
Such a region gets status ``described`` and no text, like ``implausible``.

:func:`fix_page` applies either to a written page (its site JSON, ``words.json`` and pixel ALTO, kept consistent: a
region is changed only when its words and ALTO strings are the ones being removed), and :func:`fix_tree` to a tree of
them (``newspaper-ocr scheme-fix SITE_DIR``).

The raw read survives every fix: a region whose text is changed or blanked keeps the read in ``raw_text`` (the first
one, if fixed again) and names each rule applied in ``fixes`` (``spill_trim:k=7``, ``described``), so a later rule
can be undone or redone from the files alone.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

HEADINGS = {"headline", "author", "title"}
PICTURES = {"cartoon_or_advertisement", "photograph", "figure"}
_TOKEN = re.compile(r"\S+")


def _norm(t: str) -> str:
    return re.sub(r"[^\w]", "", t.lower())


def spill_length(head: str, below: str, min_k: int = 3, max_k: int = 25) -> int:
    """How many tokens at the end of *head* are exactly the first tokens of *below* (the longest k in
    [min_k, max_k], leaving at least one token of *head*), or 0.  The tail stays within *head*'s last line (GLM
    usually runs the spilled line on after the heading's own, with no break): a tail reaching back across a line
    break would take the heading's own words ("... GARVEY?")."""
    toks = list(_TOKEN.finditer(head))
    last = head.rstrip().rfind("\n")
    first_on_last = next((i for i, m in enumerate(toks) if m.start() > last), len(toks))   # 0 with no break
    h = [_norm(m.group()) for m in toks]
    b = [_norm(t) for t in below.split()]
    for k in range(min(max_k, len(h) - 1, len(b)), min_k - 1, -1):
        if len(h) - k >= first_on_last and h[-k:] == b[:k] and any(h[-k:]):
            return k
    return 0


def find_spills(regions: list) -> dict:
    """{index: k}: headings and bylines (regions as dicts with ``label``, ``bbox`` and ``text``) whose last k tokens
    are the first k of a region below them."""
    out = {}
    for i, r in enumerate(regions):
        if r.get("label") not in HEADINGS or not (r.get("text") or "").strip():
            continue
        x0, y0, x1, y1 = r["bbox"]
        best = 0
        for j, s in enumerate(regions):
            if j == i or not (s.get("text") or "").strip():
                continue
            a0, b0, a1, b1 = s["bbox"]
            over = min(x1, a1) - max(x0, a0)
            if over <= 0.3 * max(1, x1 - x0) or not (-15 <= b0 - y1 <= 40):
                continue
            best = max(best, spill_length(r["text"], s["text"]))
        if best:
            out[i] = best
    return out


def trim_tail(text: str, k: int) -> str:
    """*text* without its last *k* tokens (the rest as it was, trailing space dropped)."""
    spans = [m.span() for m in _TOKEN.finditer(text)]
    if k <= 0 or k >= len(spans):
        return text
    return text[: spans[-k - 1][1]].rstrip()


_OPENING = re.compile(
    r"^(?:(?:a|an|the)\s+(?:[\w'-]+\s+){0,4}?"
    r"(?:image|picture|illustration|drawing|engraving|woodcut|scene|photo|photograph|portrait|view|sketch|"
    r"cartoon|figure|diagram|depiction|silhouette)s?\b"
    r"|(?:an?\s+)?(?:image|picture|illustration|drawing|photo|photograph)\s+of\b"
    r"|(?:this|the)\s+(?:image|picture|illustration|drawing|photo|photograph)\s+(?:shows|depicts|is|features)\b)",
    re.I)


#: What follows the noun in a description ("a scene *with* ...", "an image *of a* ...", "the picture *shows* ...").
_GOES_ON = re.compile(r"\b(?:with|showing|depicting|holding|wearing|standing|sitting|riding|shows|depicts|features|"
                      r"of\s+(?:a|an|the|two|three|several|men|women|people)|on\s+an?|in\s+an?)\b", re.I)


def is_description(text: str, label: str, detected_share: float | None = None) -> bool:
    """Whether a region's text describes a picture instead of transcribing it (see the module docstring).  Besides
    the opening, the sentence must go on as a description does (``with``, ``showing``, ``of a``, ``shows``...), have
    5+ words and end with a full stop, so an ad's heading ("A View of New York", "The Great Sale of Picture
    Frames.") isn't taken for one; text on several lines or largely in capitals is printed copy ("THE ABOVE
    ILLUSTRATION REPRESENTS A NEW DESIGN OF THE / Seamless-Lined Ice-Pitcher", the one hit in 29,517 1865-1890
    pages), not a description."""
    t = (text or "").strip()
    if label not in PICTURES or not t or "\n" in t:
        return False                                 # GLM's descriptions are one line: several lines are print
    letters = [c for c in t if c.isalpha()]
    if sum(c.isupper() for c in letters) > 0.3 * len(letters):
        return False                                 # sentence case only: capitals are an ad's own copy
    words = t.split()
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", t) if s]
    m = _OPENING.match(t)
    if (not m or len(words) < 5 or len(words) > 40 or len(sentences) > 2 or not t.endswith(".")
            or re.search(r"[\d$]", t) or not _GOES_ON.search(sentences[0])):   # the first sentence goes on as one
        return False
    # a veto: a printed caption ("This photograph shows one of the boats...") sits on docTR's word boxes, an
    # invented description over a picture on none (but so do regions docTR missed: never a trigger)
    return detected_share is None or detected_share < 0.1


# --- written pages ----------------------------------------------------------------------------------------------

def _words_of(words_doc: dict, i: int):
    for r in words_doc.get("regions", []):
        if r.get("i") == i:
            return r
    return None


def _tail_words(wreg, k: int):
    """The last *k* words of a words.json region, as (line index, word index) in reading order."""
    flat = [(li, wi) for li, ln in enumerate(wreg["lines"]) for wi in range(len(ln))]
    return flat[-k:] if k <= len(flat) else None


def foreign_fixes(texts: dict, scripts="all") -> dict:
    """{key: (new text, fix)} for a page's reads (*texts*: {key: text}) under the page command's foreign-script
    policy: on a page whose letters are mostly Latin (fewer foreign letters than its own), a region that is mostly
    foreign script is blanked (``foreign_script``) and one with a few foreign characters in its text loses them
    (``foreign_strip``; Cyrillic look-alikes are fixed in place).  Latin-script languages (Spanish, French, German)
    are never foreign.  A page mostly in a foreign script is left as it is."""
    from newspaper_ocr.script_filter import (_page_counts, fix_homoglyphs, is_mostly_foreign, patterns,
                                              resolve_scripts, strip_foreign)
    from types import SimpleNamespace
    p = patterns(resolve_scripts(scripts))
    if p.foreign is None:
        return {}
    page = SimpleNamespace(regions=[SimpleNamespace(text=t) for t in texts.values()])
    foreign, latin = _page_counts(page, p)           # the page command's count, exactly
    if foreign >= latin:
        return {}
    out = {}
    for k, t in texts.items():
        if not t or not p.foreign.search(t):
            continue
        fixed = fix_homoglyphs(t, p.scripts)
        if is_mostly_foreign(fixed, scripts=p.scripts):
            out[k] = ("", "foreign_script")
        else:
            new = strip_foreign(fixed, p.scripts)
            if new != t:
                out[k] = (new, "foreign_strip")
    return out


_KINDS = {"bold": re.compile(r"\*\*\S|\S\*\*|__\S"), "italic": re.compile(r"(?<![*\w])\*[^*\s][^*\n]*\*(?!\*)"),
          "heading": re.compile(r"(?m)^\s*#{1,6}\s"), "latex": re.compile(r"\$|\\[a-zA-Z]+"),
          "table": re.compile(r"(?m)^\s*\|.*\|\s*$"), "fence": re.compile(r"```"),
          "html": re.compile(r"</?(?:table|tr|td|th|br|sup|sub|b|i|u)\b", re.I)}


def markup_kinds(text: str) -> list:
    """Which kinds of markup *text* has (for counts): bold, italic, heading, latex, table, fence, html."""
    return [k for k, rx in _KINDS.items() if rx.search(text or "")] or ["other"]


_MARKUP_KEY = re.compile(r"[*#|$`_~\\{}\[\]<>-]")


def _key(t: str) -> str:
    from newspaper_ocr.markup import to_plain
    return _MARKUP_KEY.sub("", to_plain(t, strict=True)).lower()


def align_plain(tokens: list, plain: list):
    """For a region's tokens as written (words.json or ALTO, in order) and its text's plain tokens: the plain token
    each written token becomes (None: dropped, pure markup like ``#``, ``|`` or ``|---|``), or None when they can't
    be aligned one to one (then the region is left as it is)."""
    from difflib import SequenceMatcher
    a, b = [_key(t) for t in tokens], [_key(t) for t in plain]
    out, used = [None] * len(tokens), [False] * len(plain)
    for tag, i0, i1, j0, j1 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "replace" and i1 - i0 == j1 - j0 and not all(
                a[i] and " " not in a[i] and (a[i] in b[j] or b[j] in a[i]) for i, j in zip(range(i0, i1), range(j0, j1))):
            return None                              # unlike tokens side by side: pairing them could misplace words
        if tag == "equal" or (tag == "replace" and i1 - i0 == j1 - j0):
            for i, j in zip(range(i0, i1), range(j0, j1)):
                out[i], used[j] = plain[j], True
        elif tag == "insert":
            return None                              # plain text the written tokens don't have
        elif tag in ("delete", "replace"):
            if tag == "replace" or any(a[i] for i in range(i0, i1)):
                return None                          # only pure markup may go
    return out if all(used) else None


def _set_contents(alto: str, new: dict) -> str:
    """The ALTO with these Strings' CONTENT replaced ({String ID: text})."""
    from xml.sax.saxutils import quoteattr
    for sid, text in new.items():
        alto = re.sub(r'(<String\b[^>]*\bID=(["\'])%s\2[^>]*?\bCONTENT=)(["\'])(?:(?!\3).)*\3' % re.escape(sid),
                      lambda m: m.group(1) + quoteattr(text), alto, count=1)
    return alto


def message_spans(alto: str) -> dict:
    """{TextBlock ID: (number of String tokens, [(first, last + 1) token spans])} of the model's messages in an
    ALTO file, found exactly as ``check-alto`` finds them (:func:`~newspaper_ocr.page_checks.remove_messages`: a
    listed message the word detector didn't support, what goes on about the image, the lists it ran on with)."""
    from newspaper_ocr.page_checks import _messages, _parse, known_messages
    known, out = known_messages(), {}
    for b in _parse(alto):
        spans = _messages(b, known)
        if spans:
            out[b.id] = (len(b.tokens), spans, any(len(t.words) > 1 for t in b.tokens))
    return out


def drop_tokens(text: str, gone: set) -> str:
    """*text* without its tokens at these indices.  Only the gaps where tokens went change: each run of removed
    tokens and the whitespace around it becomes one separator (a newline if either side had one, else a tab if
    either did, else a space), or nothing at the text's start or end.  The rest (empty table cells, paragraph
    breaks) stays as it was."""
    toks = list(_TOKEN.finditer(text))
    keep = [k for k in range(len(toks)) if k not in gone]
    if not keep:
        return ""
    out = [text[:toks[keep[0]].start()] if keep[0] == 0 else ""]
    for a, b in zip(keep, keep[1:]):
        out.append(toks[a].group())
        if b == a + 1:
            out.append(text[toks[a].end():toks[b].start()])
        else:
            gap = text[toks[a].end():toks[b].start()]
            out.append("\n" if "\n" in gap else "\t" if "\t" in gap else " ")
    out.append(toks[keep[-1]].group())
    out.append(text[toks[keep[-1]].end():] if keep[-1] == len(toks) - 1 else "")
    return "".join(out)


def _record_fix(r: dict, fix: str) -> None:
    """Keep the region's raw read (once) and name the fix."""
    r.setdefault("raw_text", r.get("text", ""))
    r["fixes"] = r.get("fixes", []) + [fix]


def _trimmed_before(r: dict) -> bool:
    return "spill" in r.get("flags", []) or any(f.startswith("spill_trim") for f in r.get("fixes", []))


def fix_page(doc: dict, words_doc: dict | None, alto: str | None, trim: bool = True,
             describe: bool = False, foreign: bool = False, markup: bool = False,
             messages: bool = False) -> tuple[dict, dict | None, str | None, list]:
    """A written page fixed: (site JSON, words.json, ALTO, [what was changed]).  A region is changed only when
    words.json and the ALTO both have its words and their ends are the tokens being removed (or have them removed
    already: a run interrupted between files is finished), so the three files stay consistent; a trimmed region is
    marked (flag ``spill``) and never trimmed again."""
    regions = doc.get("regions", [])
    changes = []
    if words_doc is None or alto is None or not is_our_pixel_alto(alto):
        return doc, words_doc, alto, ([dict(kind="page", skipped="no words.json or newspaper-ocr pixel ALTO")]
                                      if (trim or describe or foreign or markup or messages) else [])
    # TextBlock TB.n: n = rank among the regions the ALTO writer was given (those with text when written,
    # which includes regions this fixer blanked since; regions blanked while reading never had a block)
    block_of, n = {}, 0
    for i, r in enumerate(regions):
        if (r.get("text") or "").strip() or r.get("blanked_after"):   # blanked by this fixer: its block was numbered
            n += 1
            block_of[i] = f"TB.{n}"
    try:
        blocks = _alto_blocks(alto)
    except Exception as e:  # noqa: BLE001 - an ALTO that doesn't parse: the page is left alone
        return doc, words_doc, alto, [dict(kind="page", skipped=f"ALTO doesn't parse: {e}")]
    if markup:                                       # first, as while reading: the other rules see plain text
        from newspaper_ocr.markup import to_plain
        for i, r in enumerate(regions):
            text = r.get("text") or ""
            new = to_plain(text, strict=True).strip()
            if not text.strip() or new == text.strip():
                continue
            wreg = _words_of(words_doc, i)
            ws = [w for ln in (wreg or {}).get("lines", []) for w in ln]
            strings = blocks.get(block_of.get(i))
            if strings is None:                      # a region with text has a block: without one, don't guess
                changes.append(dict(region=i, kind="plain", kinds=markup_kinds(text), skipped="no ALTO block",
                                    text=text))
                continue
            plain = new.split()
            wmap = align_plain([w[4] for w in ws], plain) if ws else []
            smap = align_plain([c for _, c, _ in strings], plain) if strings else []
            kinds = markup_kinds(text)
            if wmap is None or smap is None or any(st for _, _, st in strings) or any(len(w) > 6 for w in ws):
                changes.append(dict(region=i, kind="plain", kinds=kinds, skipped="tokens don't align", text=text))
                continue
            changes.append(dict(region=i, kind="plain", kinds=kinds, text=new, was=text))
            _record_fix(r, "plain")
            r["text"] = new
            if not new:                              # nothing but markup: the region goes, its block number kept
                r["blanked_after"] = True
                words_doc["regions"][:] = [x for x in words_doc["regions"] if x.get("i") != i]
                alto = _drop_block(alto, block_of[i])
                continue
            if ws:
                it = iter(wmap)
                wreg["lines"] = [[w[:4] + [p] + w[5:] for w in ln for p in [next(it)] if p is not None]
                                 for ln in wreg["lines"]]
                wreg["lines"] = [ln for ln in wreg["lines"] if ln]
            if strings:
                alto = _drop_strings(alto, [sid for (sid, _, _), p in zip(strings, smap) if p is None])
                alto = _set_contents(alto, {sid: p for (sid, c, _), p in zip(strings, smap) if p is not None and p != c})
        blocks = _alto_blocks(alto)                  # the later rules compare with the new contents
        for c in changes:                            # and what was written is what was meant
            if c["kind"] == "plain" and "skipped" not in c and c["text"]:
                got = [x for _, x, _ in blocks.get(block_of[c["region"]], [])]
                if got != c["text"].split():         # never seen: the page is left as it was, and reported
                    return doc, words_doc, alto, [dict(kind="page", skipped=f"plain: region {c['region']}'s ALTO "
                                                                            f"strings aren't its text")]

    def blank(i, r, kind, status):
        """Blank region *i* in all three files if its words and ALTO strings are its text; else report it."""
        wreg = _words_of(words_doc, i)
        ws = [w for ln in (wreg or {}).get("lines", []) for w in ln]
        toks = [_norm(t) for t in r["text"].split()]
        strings = blocks.get(block_of.get(i))
        # either file may have lost the region already (a run interrupted before the page JSON was written)
        if (wreg is not None and [_norm(w[4]) for w in ws] != toks) or \
                (strings is not None and [_norm(c) for _, c, _ in strings] != toks):
            changes.append(dict(region=i, kind=kind, skipped="words or ALTO don't match"))
            return
        changes.append(dict(region=i, kind=kind, text=r["text"]))
        _record_fix(r, kind)
        r["text"], r["status"], r["blanked_after"] = "", status, True
        words_doc["regions"][:] = [x for x in words_doc["regions"] if x.get("i") != i]
        nonlocal alto
        if strings:
            alto = _drop_block(alto, block_of[i])

    if messages:                                     # the model's messages, as check-alto finds them in the ALTO
        region_of = {b: i for i, b in block_of.items()}
        found = message_spans(alto)
        for bid, (n, spans, hyph) in sorted(found.items(), key=lambda x: region_of.get(x[0], -1)):
            i = region_of.get(bid)
            if i is None:
                continue
            r = regions[i]
            said = [" ".join(r["text"].split()[a:z]) for a, z in spans] if r.get("text") else []
            if sum(z - a for a, z in spans) >= n:    # the whole region: blanked
                blank(i, r, "message", "message")
                continue
            # part of it: the tokens go from all three files, if they are the same tokens in each
            wreg = _words_of(words_doc, i)
            ws = [w for ln in (wreg or {}).get("lines", []) for w in ln]
            strings = blocks.get(bid) or []
            toks = [_norm(t) for t in (r.get("text") or "").split()]
            if hyph or [_norm(w[4]) for w in ws] != toks or [_norm(c) for _, c, _ in strings] != toks:
                changes.append(dict(region=i, kind="message", skipped="words or ALTO don't match", text=said))
                continue
            gone = {k for a, z in spans for k in range(a, z)}
            changes.append(dict(region=i, kind="message", text=said, whole=False))
            _record_fix(r, "message")
            r["text"] = drop_tokens(r["text"], gone)
            flat = [(li, wi) for li, ln in enumerate(wreg["lines"]) for wi in range(len(ln))]
            drop = {flat[k] for k in gone}
            wreg["lines"] = [[w for wi, w in enumerate(ln) if (li, wi) not in drop]
                             for li, ln in enumerate(wreg["lines"])]
            wreg["lines"] = [ln for ln in wreg["lines"] if ln]
            alto = _refit(_drop_strings(alto, [strings[k][0] for k in sorted(gone)]), bid)
        blocks = _alto_blocks(alto)

    if foreign:                                      # a region mostly in a foreign script (a few stray characters
        fx = foreign_fixes({i: r.get("text", "") for i, r in enumerate(regions)})   # are only reported)
        for i, (new, kind) in sorted(fx.items()):
            if kind == "foreign_script":
                blank(i, regions[i], "foreign_script", "foreign_script")
            else:
                changes.append(dict(region=i, kind="foreign_strip", skipped="stray characters: not rewritten",
                                    text=regions[i]["text"]))
    if trim:
        for i, k in sorted(find_spills(regions).items()):
            r = regions[i]
            if _trimmed_before(r):
                continue                                 # trimmed before: a repeated tail stays
            toks = r["text"].split()
            gone, kept = [_norm(t) for t in toks[-k:]], [_norm(t) for t in toks[:-k]]
            wreg = _words_of(words_doc, i)
            strings = blocks.get(block_of.get(i))
            wtoks = [w for ln in (wreg or {}).get("lines", []) for w in ln]
            if not wtoks or not strings:
                changes.append(dict(region=i, kind="spill", k=k, skipped="no words or ALTO strings"))
                continue
            wn = [_norm(w[4]) for w in wtoks]
            sn = [_norm(c) for _, c, _ in strings]
            done_words, done_alto = wn == kept, sn == kept   # removed already (an interrupted run)
            if not ((done_words or wn[-k:] == gone) and (done_alto or sn[-k:] == gone)):
                changes.append(dict(region=i, kind="spill", k=k, skipped="words or ALTO don't match"))
                continue
            if (not done_words and any(len(w) > 6 for w in wtoks[-k - 1:])) or \
                    (not done_alto and any(st for _, _, st in strings[-k - 1:])):
                changes.append(dict(region=i, kind="spill", k=k, skipped="hyphenated word at the cut"))
                continue
            _record_fix(r, f"spill_trim:k={k}")
            r["text"] = trim_tail(r["text"], k)
            if not done_words:
                tail = set(_tail_words(wreg, k))
                wreg["lines"] = [[w for wi, w in enumerate(ln) if (li, wi) not in tail]
                                 for li, ln in enumerate(wreg["lines"])]
                wreg["lines"] = [ln for ln in wreg["lines"] if ln]
            if not done_alto:
                alto = _drop_strings(alto, [sid for sid, _, _ in strings[-k:]])
            changes.append(dict(region=i, kind="spill", k=k, removed=" ".join(toks[-k:]), text=r["text"]))
    if describe:
        for i, r in enumerate(regions):
            wreg = _words_of(words_doc, i)
            ws = [w for ln in (wreg or {}).get("lines", []) for w in ln]
            share = (sum(1 for w in ws if len(w) > 5 and w[5] >= 80) / len(ws)) if ws else None   # on a box
            if is_description(r.get("text", ""), r.get("label", ""), share):
                blank(i, r, "described", "described")
    return doc, words_doc, alto, changes


def _alto_blocks(alto: str) -> dict:
    """{TextBlock ID: [(String ID, CONTENT, SUBS_TYPE), ...]} of an ALTO file (parsed, so attribute order and
    quoting don't matter)."""
    import xml.etree.ElementTree as ET
    tag = lambda e: e.tag.split("}")[-1]
    out = {}
    for b in ET.fromstring(alto.encode()).iter():
        if tag(b) == "TextBlock":
            out[b.get("ID")] = [(s.get("ID"), s.get("CONTENT") or "", s.get("SUBS_TYPE"))
                                for s in b.iter() if tag(s) == "String"]
    return out


def is_our_pixel_alto(alto: str) -> bool:
    """Whether an ALTO file is newspaper-ocr's pixel ALTO (the kind these fixes rewrite; never LoC's)."""
    k = alto.find("</Description>")
    head = alto[:k] if k >= 0 else alto[:16384]      # the header, however long its settings
    return "<softwareName>newspaper-ocr</softwareName>" in head and "<MeasurementUnit>pixel</MeasurementUnit>" in head


def _drop_strings(alto: str, ids: list) -> str:
    """The ALTO without these Strings, the space or hyphen beside each, and any TextLine left empty."""
    for sid in ids:
        alto = re.sub(r'(?:<SP\b[^>]*/>\s*)?<String\b[^>]*\bID=(["\'])%s\1[^>]*/>(?:\s*<HYP\b[^>]*/>)?'
                      % re.escape(sid), "", alto, count=1)
    alto = re.sub(r'(<TextLine\b[^>]*>\s*)(?:<SP\b[^>]*/>\s*)+', r"\1", alto)        # a line left opening with a space
    alto = re.sub(r'(?:\s*<SP\b[^>]*/>)+(\s*</TextLine>)', r"\1", alto)            # or ending with one
    alto = re.sub(r'(<SP\b[^>]*/>)(?:\s*<SP\b[^>]*/>)+', r"\1", alto)               # two spaces in a row
    return re.sub(r'<TextLine\b[^>]*>\s*</TextLine>\s*', "", alto)


_POS = re.compile(r'\b(HPOS|VPOS|WIDTH|HEIGHT)=(["\'])(-?\d+)\2')


def _box_of(tag: str):
    a = {k: int(v) for k, _, v in _POS.findall(tag)}
    return (a["HPOS"], a["VPOS"], a["HPOS"] + a["WIDTH"], a["VPOS"] + a["HEIGHT"]) if len(a) == 4 else None


def _set_box(tag: str, b) -> str:
    vals = dict(HPOS=b[0], VPOS=b[1], WIDTH=max(1, b[2] - b[0]), HEIGHT=max(1, b[3] - b[1]))
    return _POS.sub(lambda m: f'{m[1]}={m[2]}{vals[m[1]]}{m[2]}', tag)


def _refit(alto: str, block_id: str) -> str:
    """The TextBlock's lines and the block itself redrawn around the Strings left in them (as check-alto does
    after cutting words), so their boxes don't still cover what went."""
    m = re.search(r'<TextBlock\b[^>]*\bID=(["\'])%s\1[^>]*>.*?</TextBlock>' % re.escape(block_id), alto, re.S)
    if not m:
        return alto
    block = m.group()
    def line(lm):
        boxes = [b for b in (_box_of(t) for t in re.findall(r"<String\b[^>]*>", lm.group())) if b]
        if not boxes:
            return lm.group()
        u = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
        head = re.match(r"<TextLine\b[^>]*>", lm.group()).group()
        return _set_box(head, u) + lm.group()[len(head):]
    block = re.sub(r"<TextLine\b[^>]*>.*?</TextLine>", line, block, flags=re.S)
    boxes = [b for b in (_box_of(t) for t in re.findall(r"<TextLine\b[^>]*>", block)) if b]
    if boxes:
        u = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
        head = re.match(r"<TextBlock\b[^>]*>", block).group()
        block = _set_box(head, u) + block[len(head):]
    return alto[:m.start()] + block + alto[m.end():]


def _drop_block(alto: str, block_id: str) -> str:
    return re.sub(r'<TextBlock\b[^>]*\bID=(["\'])%s\1[^>]*>.*?</TextBlock>\s*' % re.escape(block_id), "", alto,
                  count=1, flags=re.S)


def _write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _write_all(files: list) -> None:
    """[(path, text), ...] written so that the page's files change together: every one written in full beside
    its target first, then all swapped in back to back (an interruption can only fall between two renames)."""
    tmps = []
    try:
        for path, text in files:
            tmp = path.with_name(path.name + f".tmp{os.getpid()}")
            tmps.append((tmp, path))
            tmp.write_text(text, encoding="utf-8")
        for tmp, path in tmps:
            os.replace(tmp, path)
    finally:                                         # nothing left beside the page if a write failed
        for tmp, _ in tmps:
            tmp.unlink(missing_ok=True)


def fix_tree(site: Path, trim: bool = True, describe: bool = False, dry_run: bool = False, report=None,
             foreign: bool = False, markup: bool = False, messages: bool = False,
             shard: tuple[int, int] | None = None) -> dict:
    """Fix every page under *site* (``page_NN.json`` with ``page_NN.words.json`` and ``page_NN.xml`` or
    ``.alto.xml`` beside it), rewriting the three files atomically unless *dry_run*.  *report* (a file) gets one JSON
    line per change.  ``shard=(i, n)`` takes every n-th page starting at i: no rule looks at another page, so shards
    can run at once.  Returns counts."""
    from newspaper_ocr.batch import shard_inputs
    counts = dict(pages=0, pages_changed=0, spill=0, spill_words=0, spill_skipped=0, described=0)
    out = open(report, "a", encoding="utf-8") if report else None
    try:
        for jp in shard_inputs([p for p in sorted(Path(site).rglob("*.json")) if not p.name.endswith(".words.json")],
                               shard):
            stem = jp.with_suffix("")
            wp = stem.with_name(stem.name + ".words.json")
            ap = next((x for x in (stem.with_name(stem.name + ".xml"), stem.with_name(stem.name + ".alto.xml"))
                       if x.exists() and is_our_pixel_alto(x.read_text(encoding="utf-8", errors="replace")[:65536])),
                      None)                          # newspaper-ocr's pixel ALTO, never LoC's
            doc = json.loads(jp.read_text(encoding="utf-8"))
            if "regions" not in doc:
                continue
            words = json.loads(wp.read_text(encoding="utf-8")) if wp.exists() else None
            alto = ap.read_text(encoding="utf-8") if ap else None
            counts["pages"] += 1
            doc, words, alto, changes = fix_page(doc, words, alto, trim=trim, describe=describe, foreign=foreign,
                                                 markup=markup, messages=messages)
            done = [c for c in changes if "skipped" not in c]
            counts["spill"] += sum(c["kind"] == "spill" for c in done)
            counts["spill_words"] += sum(c.get("k", 0) for c in done if c["kind"] == "spill")
            counts["spill_skipped"] += sum("skipped" in c and c["kind"] == "spill" for c in changes)
            counts["pages_skipped"] = counts.get("pages_skipped", 0) + sum(c["kind"] == "page" for c in changes)
            counts["described"] += sum(c["kind"] == "described" for c in done)
            counts["described_skipped"] = counts.get("described_skipped", 0) + sum(
                c["kind"] == "described" and "skipped" in c for c in changes)
            for c in changes:                         # markup converted (or not), by kind
                if c["kind"] == "plain":
                    for k in c["kinds"]:
                        key = f"plain_{k}" + ("_skipped" if "skipped" in c else "")
                        counts[key] = counts.get(key, 0) + 1
            for kk in ((("foreign_script", "foreign_strip") if foreign else ()) + (("plain",) if markup else ())
                       + (("message",) if messages else ())):
                counts[kk] = counts.get(kk, 0) + sum(c["kind"] == kk and "skipped" not in c for c in changes)
                counts[kk + "_skipped"] = counts.get(kk + "_skipped", 0) + sum(
                    c["kind"] == kk and "skipped" in c for c in changes)
            if out:
                for c in changes:
                    out.write(json.dumps(dict(page=str(jp), **c), ensure_ascii=False) + "\n")
            if done:
                counts["pages_changed"] += 1
                if not dry_run:                      # words and ALTO first, the page JSON last
                    _write_all(([(wp, json.dumps(words, ensure_ascii=False, separators=(",", ":")))]
                                if words is not None else []) + ([(ap, alto)] if ap is not None else [])
                               + [(jp, json.dumps(doc, ensure_ascii=False))])
    finally:
        if out:
            out.close()
    return counts
