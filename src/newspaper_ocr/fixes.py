"""The page rules (:mod:`newspaper_ocr.verdict`) applied to written pages.

:func:`fix_page` applies them to a written page (its site JSON, ``words.json`` and pixel ALTO, kept consistent: a
region is changed only when its words and ALTO strings are the ones being removed), and :func:`fix_tree` to a tree of
them (``newspaper-ocr fix SITE_DIR``).  What each rule looks for is in :mod:`newspaper_ocr.verdict`; what is
here is the editing of the three files.

The raw read survives every fix: a region whose text is changed or blanked keeps the read in ``raw_text`` (the first
one, if fixed again) and names each rule applied in ``fixes`` (``spill_trim:k=7``, ``described``), so a later rule
can be undone or redone from the files alone.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from types import SimpleNamespace

from newspaper_ocr import verdict
from newspaper_ocr.labels import PICTURE_LABELS
from newspaper_ocr.messages import counted
from newspaper_ocr.verdict import (HEADINGS, PICTURES, norm_word, drop_tokens, find_spills, foreign_fixes,  # noqa: F401
                                   is_description, message_spans, spill_length, trim_tail)   # some only re-exported

# --- written pages ----------------------------------------------------------------------------------------------

def _words_of(words_doc: dict, i: int):
    for r in words_doc.get("regions", []):
        if r.get("i") == i:
            return r
    return None


def _tokens(parts: list) -> list[tuple[list[int], str]]:
    """The text's tokens that a region's words are placed as, in order: (their indices, the token).  *parts* are the
    words as (as printed, which half of a word hyphenated across lines or None, that whole word); the two halves of one,
    side by side, are one token, as :func:`~newspaper_ocr.page_checks.parse_alto` has it."""
    out, k = [], 0
    while k < len(parts):
        printed, half, whole = parts[k]
        n = 2 if half == 1 and k + 1 < len(parts) and parts[k + 1][1:] == (2, whole) else 1
        out.append((list(range(k, k + n)), whole if n == 2 else printed))
        k += n
    return out


def _word_tokens(ws: list) -> list[tuple[list[int], str]]:
    """:func:`_tokens` of words.json words, which give the whole word on both halves and not which half each is."""
    parts, half = [], 0
    for w in ws:
        whole = w[6] if len(w) > 6 else None
        half = 0 if whole is None else 2 if half == 1 and whole == parts[-1][2] else 1
        parts.append((w[4], half or None, whole))
    return _tokens(parts)


def _string_tokens(strings: list) -> list[tuple[list[int], str]]:
    """:func:`_tokens` of a TextBlock's Strings (:func:`_alto_blocks`)."""
    return _tokens([(c, {"HypPart1": 1, "HypPart2": 2}.get(st), whole) for _, c, st, _, whole in strings])


def _two_words(tokens: list, printed: list, plain: list) -> dict:
    """Pairs of halves that aren't one hyphenated word but two words with bold marks between them, cut at a line's end
    ("night" / ".***The", read as "night.***The"): {index of the first half: (what its box holds, what the second's
    does)}, each a list of (word, which half of a hyphenated word or None, that whole word).  The cut stays where it
    was: "Cha" / "pel.**The" is "Cha" / "pel." "The", with "Chapel." still hyphenated.  *tokens* are
    :func:`_word_tokens` or :func:`_string_tokens`, *printed* the words as printed (a stored whole word can lack its
    last punctuation mark)."""
    from newspaper_ocr.formatters.alto import _pair_cut
    count = lambda t: sum(c.isalnum() for c in t)
    joined = ["".join(printed[k] for k in ks) for ks, _ in tokens]
    out = {}
    for g, p in align_plain(joined, plain) or []:
        ks = tokens[g[0]][0]
        if len(g) != 1 or len(ks) != 2 or len(p) != 2 or not re.search(r"\*\*|__", joined[g[0]]):
            continue
        a, b, one, two = count(printed[ks[0]]), count(printed[ks[1]]), count(p[0]), count(p[1])
        if not a or not b or a + b != one + two:
            continue
        if a == one:
            out[ks[0]] = [(p[0], None, None)], [(p[1], None, None)]
        elif a < one:                                # the first word is the one cut
            x, y, _ = _pair_cut(p[0], SimpleNamespace(text="x" * a))
            out[ks[0]] = [(x, 1, p[0])], [(y, 2, p[0]), (p[1], None, None)]
        else:                                        # the second is
            x, y, _ = _pair_cut(p[1], SimpleNamespace(text="x" * (a - one)))
            out[ks[0]] = [(p[0], None, None), (x, 1, p[1])], [(y, 2, p[1])]
    return out


def _word_cut(w: list, parts: list) -> list:
    """A words.json word made one word per part (:func:`_two_words`), its box cut across."""
    boxes = _split_box(w[:4], [t for t, *_ in parts]) if len(parts) > 1 else [w[:4]]
    return [list(bx) + [t] + w[5:6] + ([re.sub(r"^\W+|\W+$", "", whole)] if half else [])
            for bx, (t, half, whole) in zip(boxes, parts)]


def _tail_words(wreg, k: int):
    """The last *k* words of a words.json region, as (line index, word index) in reading order."""
    flat = [(li, wi) for li, ln in enumerate(wreg["lines"]) for wi in range(len(ln))]
    return flat[-k:] if k <= len(flat) else None


_KINDS = {"bold": re.compile(r"\*\*\S|\S\*\*|__\S"), "italic": re.compile(r"(?<![*\w])\*[^*\s][^*\n]*\*(?!\*)"),
          "heading": re.compile(r"(?m)^\s*#{1,6}\s"), "latex": re.compile(r"\$|\\[a-zA-Z]+"),
          "table": re.compile(r"(?m)^\s*\|.*\|\s*$"), "fence": re.compile(r"```"),
          "html": re.compile(r"</?(?:table|tr|td|th|br|sup|sub|b|i|u)\b", re.I)}


def markup_kinds(text: str) -> list:
    """Which kinds of markup *text* has (for counts): bold, italic, heading, latex, table, fence, html."""
    return [k for k, rx in _KINDS.items() if rx.search(text or "")] or ["other"]


_MARKUP_KEY = re.compile(r"[*#|$`_~\\{}\[\]<>-]")
_SYMBOLS = {"times": "×", "div": "÷", "cdot": "·", "pm": "±", "circ": "°", "prime": "′", "degree": "°"}
_SYMBOL = re.compile(r"\\(%s)(?![A-Za-z])" % "|".join(_SYMBOLS))
_RULE_CELL = re.compile(r"^[|:\-\s]+$")              # a table rule's cells ("|", ":---", "|---|:---:|")


def _key(t: str) -> str:
    from newspaper_ocr.markup import to_plain
    if _RULE_CELL.match(t):
        return ""
    t = _SYMBOL.sub(lambda m: _SYMBOLS[m[1]], t)    # "\\times" as the "×" the plain text has
    return re.sub(r"\s+", "", _MARKUP_KEY.sub("", to_plain(t))).lower()


def align_plain(tokens: list, plain: list):
    """How a region's tokens as written (words.json or ALTO, in order) become its text's plain tokens: a list of
    (written token indices, plain tokens), in order, or None when they can't be matched.  Written tokens not in a
    group are pure markup and go (``#``, ``|``, ``|---|``, a lone ``$``).  A group is one token to one
    (``**Bold**`` -> ``Bold``), neighbours that make one word together (``811`` ``$`` ``\\frac{1}{2}`` ``$`` ->
    ``811½``), or one token that holds two words (``her.**Frank`` -> ``her.`` ``Frank``), matched on their text
    without markup."""
    a, b = [_key(t) for t in tokens], [_key(t) for t in plain]
    out, i, j = [], 0, 0
    while i < len(tokens):
        if not a[i]:
            if j < len(b) and not b[j] and tokens[i] == plain[j]:
                out.append(([i], [plain[j]]))        # a token with no letters that stays ("*", "—")
                j += 1
            i += 1                                   # otherwise pure markup: it goes
            continue
        if j >= len(b) or not b[j]:
            return None
        if b[j].startswith(a[i]):                    # one word, from one token or several
            group, acc = [i], a[i]
            while acc != b[j]:
                i += 1
                if i >= len(tokens) or not b[j].startswith(acc + a[i]):
                    return None
                group.append(i)
                acc += a[i]
            out.append((group, [plain[j]]))
            j += 1
        elif a[i].startswith(b[j]):                  # one token, several words
            words, acc = [plain[j]], b[j]
            while acc != a[i]:
                j += 1
                if j >= len(b) or not b[j] or not a[i].startswith(acc + b[j]) or len(words) >= 3:
                    return None                      # (a box cut in more than three would be a guess)
                words.append(plain[j])
                acc += b[j]
            out.append(([i], words))
            j += 1
        else:
            return None
        i += 1
    return out if j == len(b) else None


def _split_box(box, words: list) -> list:
    """*box* (x0, y0, x1, y1) cut across into one box per word, by their lengths (a space's worth between)."""
    x0, y0, x1, y1 = box
    n = sum(len(w) for w in words) + len(words) - 1
    out, at = [], x0
    for w in words:
        end = at + (x1 - x0) * len(w) / max(1, n)
        out.append((round(at), y0, max(round(at) + 1, round(end)), y1))
        at = end + (x1 - x0) / max(1, n)
    return out


def _set_string_box(alto: str, sid: str, ids: list) -> str:
    """The String *sid* redrawn over the boxes of the Strings *ids* (a word made of neighbours)."""
    tags = {m.group(2): m.group(0) for m in re.finditer(r'<String\b[^>]*\bID=(["\'])([^"\']+)\1[^>]*/>', alto)}
    boxes = [b for b in (_box_of(tags[x]) for x in ids if x in tags) if b]
    if sid not in tags or not boxes:
        return alto
    u = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
    new = _set_box(tags[sid], u)
    wcs = [float(m[2]) for x in ids if x in tags for m in [re.search(r'\bWC=(["\'])([\d.]+)\1', tags[x])] if m]
    if wcs:                                          # the least sure of them, as words.json has it
        new = re.sub(r'\bWC=(["\'])[\d.]+\1', f'WC="{min(wcs):.2f}"', new, count=1)
    return alto.replace(tags[sid], new, 1)


def _split_string(alto: str, sid: str, words: list) -> str:
    """The String *sid* cut across into one String per word (IDs ``sid.1``...), with a space between."""
    from xml.sax.saxutils import quoteattr
    m = re.search(r'<String\b[^>]*\bID=(["\'])%s\1[^>]*/>' % re.escape(sid), alto)
    box = _box_of(m.group()) if m else None
    if not box:
        return alto
    tag, parts = m.group(), []
    for n, (bx, w) in enumerate(zip(_split_box(box, words), words)):
        t = re.sub(r'\bID=(["\'])[^"\']*\1', f'ID="{sid}.{n + 1}"', _set_box(tag, bx), count=1)
        t = re.sub(r'\bCONTENT=(["\'])(?:(?!\1).)*\1', lambda _: "CONTENT=" + quoteattr(w), t, count=1)
        if parts:
            gap = (round(prev[2]), bx[1], max(1, round(bx[0]) - round(prev[2])), bx[3] - bx[1])
            parts.append(f'<SP WIDTH="{gap[2]}" HPOS="{gap[0]}" VPOS="{gap[1]}"/>')
        parts.append(t)
        prev = bx
    return alto[:m.start()] + "".join(parts) + alto[m.end():]


def _set_contents(alto: str, new: dict) -> str:
    """The ALTO with these Strings' CONTENT replaced ({String ID: text})."""
    from xml.sax.saxutils import quoteattr
    for sid, text in new.items():
        alto = re.sub(r'(<String\b[^>]*\bID=(["\'])%s\2[^>]*?\bCONTENT=)(["\'])(?:(?!\3).)*\3' % re.escape(sid),
                      lambda m: m.group(1) + quoteattr(text), alto, count=1)
    return alto


def _string_cut(alto: str, sid: str, parts: list) -> str:
    """The ALTO with String *sid*, half of a hyphenated word, made one String per part (:func:`_two_words`).  The HYP
    after it stays only if its last part is still a first half."""
    from xml.sax.saxutils import quoteattr
    hyp = "" if parts[-1][1] == 1 else r"(?:\s*<HYP\b[^>]*/>)?"
    alto = re.sub(r'(<String\b[^>]*\bID=(["\'])%s\2[^>]*/>)%s' % (re.escape(sid), hyp),
                  lambda m: re.sub(r'\s+SUBS_(?:TYPE|CONTENT)=(?:"[^"]*"|\'[^\']*\')', "", m[1]), alto, count=1)
    ids = [sid]
    if len(parts) > 1:
        alto, ids = _split_string(alto, sid, [t for t, *_ in parts]), [f"{sid}.{n + 1}" for n in range(len(parts))]
    else:
        alto = _set_contents(alto, {sid: parts[0][0]})
    for x, (_, half, whole) in zip(ids, parts):
        if half:
            alto = re.sub(r'<String\b(?=[^>]*\bID=(["\'])%s\1)' % re.escape(x), lambda m: m[0]
                          + f' SUBS_TYPE="HypPart{half}" SUBS_CONTENT={quoteattr(whole)}', alto, count=1)
    return alto


def _record_fix(r: dict, fix: str) -> None:
    """Keep the region's raw read (once) and name the fix."""
    r.setdefault("raw_text", r.get("text", ""))
    r["fixes"] = r.get("fixes", []) + [fix]


def _numbers_in_runs(words: list) -> int:
    return sum(z - a for a, z in counted(words))


def _trimmed_before(r: dict) -> bool:
    return "spill" in r.get("flags", []) or any(f.startswith("spill_trim") for f in r.get("fixes", []))


def fix_page(doc: dict, words_doc: dict | None, alto: str | None, trim: bool = True,
             describe: bool = False, foreign: bool = False, markup: bool = False,
             messages: bool = False, repeats: bool = False,
             counting: bool = True, unconfirmed: dict | None = None) -> tuple[dict, dict | None, str | None, list]:
    """A written page fixed: (site JSON, words.json, ALTO, [what was changed]).  A region is changed only when
    words.json and the ALTO both have its words and their ends are the tokens being removed (or have them removed
    already: a run interrupted between files is finished), so the three files stay consistent; a trimmed region is
    marked (flag ``spill``) and never trimmed again.  *messages* takes numbers that count on without end too, unless
    *counting* is off (they were judged while reading, with more to go by).  *unconfirmed*
    ({region: indices of its text's words}) go: words another reader didn't find
    (:mod:`newspaper_ocr.second_reader`)."""
    regions = doc.get("regions", [])
    changes = []
    if words_doc is None or alto is None or not is_our_pixel_alto(alto):
        return doc, words_doc, alto, ([dict(kind="page", skipped="no words.json or newspaper-ocr pixel ALTO")]
                                      if (trim or describe or foreign or markup or messages or repeats
                                          or unconfirmed) else [])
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
            new = to_plain(text).strip()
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
            # two words cut at a line's end as if they were one hyphenated word: made two first, on copies
            lines = [list(ln) for ln in (wreg or {}).get("lines", [])]
            two = _two_words(_word_tokens(ws), [w[4] for w in ws], plain)
            at = [(ln, wi) for ln in lines for wi in range(len(ln))]
            for k in sorted((k + n for k in two for n in (0, 1)), reverse=True):
                ln, wi = at[k]
                ln[wi:wi + 1] = _word_cut(ln[wi], two[k][0] if k in two else two[k - 1][1])
            ws, cut = [w for ln in lines for w in ln], alto
            for k, parts in _two_words(_string_tokens(strings), [c for _, c, *_ in strings], plain).items():
                for x, part in zip(strings[k:k + 2], parts):
                    cut = _string_cut(cut, x[0], part)
            if cut is not alto:
                strings = _alto_blocks(cut)[block_of[i]]
            flat = [(li, wi) for li, ln in enumerate(lines) for wi in range(len(ln))]
            wmap = align_plain([w[4] for w in ws], plain) if ws else []
            smap = align_plain([c for _, c, *_ in strings], plain) if strings else []
            kinds = markup_kinds(text)
            # a word hyphenated across lines: its parts (words.json "full", ALTO SUBS_CONTENT) stay as they are
            # (the parts join to the plain word, or their whole word is it, punctuation aside)
            def _pair(parts, whole, ps):
                p = ps[0] if len(ps) == 1 else None
                if p is None or any(to_plain(x) != x for x in parts):
                    return False                     # markup inside a part: not as it should stay
                return "".join(x.rstrip("-") for x in parts[:-1]) + parts[-1] == p \
                    or norm_word(whole or "") == norm_word(p)
            whyph = lambda g, p: len(g) > 1 and all(len(ws[k]) > 6 for k in g) and _pair(
                [ws[k][4] for k in g], ws[g[0]][6], p)
            shyph = lambda g, p: len(g) > 1 and all(strings[k][2] for k in g) and _pair(
                [strings[k][1] for k in g], strings[g[0]][4], p)
            why = None
            if wmap is None or smap is None:
                why = "tokens don't align"
            elif any(len(g) > 1 and not whyph(g, p) and len({flat[k][0] for k in g}) > 1 for g, p in wmap) or \
                    any(len(g) > 1 and not shyph(g, p) and len({strings[k][3] for k in g}) > 1 for g, p in smap):
                why = "a word across lines"
            elif any(len(ws[k]) > 6 and not whyph(g, p) and (len(g) > 1 or ws[k][4] != " ".join(p))
                     for g, p in wmap for k in g) or \
                    any(strings[k][2] and not shyph(g, p) and (len(g) > 1 or strings[k][1] != " ".join(p))
                        for g, p in smap for k in g):
                why = "a hyphenated word changes"            # its parts stay as they are, or the region does
            if why:
                changes.append(dict(region=i, kind="plain", kinds=kinds, skipped=why, text=text))
                continue
            changes.append(dict(region=i, kind="plain", kinds=kinds, text=new, was=text))
            _record_fix(r, "plain")
            r["text"], alto = new, cut
            if wreg is not None:
                wreg["lines"] = lines
            if not new:                              # nothing but markup: the region goes, its block number kept
                r["blanked_after"] = True
                words_doc["regions"][:] = [x for x in words_doc["regions"] if x.get("i") != i]
                alto = _drop_block(alto, block_of[i])
                continue
            if ws:
                put = {}                             # (line, index) -> the word it becomes
                for g, p in wmap:
                    if whyph(g, p):                  # the two parts of a hyphenated word, as they were
                        for k in g:
                            put[flat[k]] = ws[k]
                        continue
                    w = list(ws[g[0]])
                    if len(g) > 1:                   # a word made of neighbours: their boxes joined
                        w[0], w[1] = min(ws[k][0] for k in g), min(ws[k][1] for k in g)
                        w[2], w[3] = max(ws[k][2] for k in g), max(ws[k][3] for k in g)
                        w[5] = min(ws[k][5] for k in g)
                    if len(p) == 1:
                        w[4] = p[0]
                        put[flat[g[0]]] = w
                    else:                            # a token holding several words: its box cut across
                        put[flat[g[0]]] = [list(bx) + [x] + w[5:6] for bx, x in zip(_split_box(w[:4], p), p)]
                wreg["lines"] = [[x for wi in range(len(ln)) if (li, wi) in put
                                  for x in (put[(li, wi)] if isinstance(put[(li, wi)][0], list) else [put[(li, wi)]])]
                                 for li, ln in enumerate(wreg["lines"])]
                wreg["lines"] = [ln for ln in wreg["lines"] if ln]
            if strings:
                kept = {k for g, p in smap for k in (g if shyph(g, p) else g[:1])}
                for g, p in smap:
                    if len(g) > 1 and not shyph(g, p):
                        alto = _set_string_box(alto, strings[g[0]][0], [strings[k][0] for k in g])
                alto = _drop_strings(alto, [strings[k][0] for k in range(len(strings)) if k not in kept])
                alto = _set_contents(alto, {strings[g[0]][0]: p[0] for g, p in smap
                                            if len(p) == 1 and strings[g[0]][1] != p[0] and not shyph(g, p)})
                for g, p in smap:
                    if len(p) > 1:
                        alto = _split_string(alto, strings[g[0]][0], p)
                alto = _refit(alto, block_of[i])
        blocks = _alto_blocks(alto)                  # the later rules compare with the new contents
        for c in changes:                            # and what was written is what was meant
            if c["kind"] == "plain" and "skipped" not in c and c["text"]:
                got, half = [], None
                for x in blocks.get(block_of[c["region"]], []):
                    if x[2] == "HypPart1":
                        half = x[1].rstrip("-")
                    elif x[2] == "HypPart2" and half is not None:
                        got.append(half + x[1])      # a hyphen pair as its word
                        half = None
                    else:
                        got.append(x[1])
                if [norm_word(x) for x in got] != [norm_word(t) for t in c["text"].split()]:  # never seen: page kept
                    return doc, words_doc, alto, [dict(kind="page", skipped=f"plain: region {c['region']}'s ALTO "
                                                                            f"strings aren't its text")]

    def blank(i, r, kind, status):
        """Blank region *i* in all three files if its words and ALTO strings are its text; else report it."""
        wreg = _words_of(words_doc, i)
        ws = [w for ln in (wreg or {}).get("lines", []) for w in ln]
        toks = [norm_word(t) for t in r["text"].split()]
        strings = blocks.get(block_of.get(i))
        # either file may have lost the region already (a run interrupted before the page JSON was written)
        if (wreg is not None and _in_text(_word_tokens(ws), [w[4] for w in ws], toks) is None) or \
                (strings is not None and _in_text(_string_tokens(strings), [x[1] for x in strings], toks) is None):
            changes.append(dict(region=i, kind=kind, skipped="words or ALTO don't match"))
            return
        changes.append(dict(region=i, kind=kind, text=r["text"]))
        _record_fix(r, kind)
        r["text"], r["status"], r["blanked_after"] = "", status, True
        if "flags" in r:                             # it holds nothing now
            r["flags"] = [f for f in r["flags"] if f not in ("overfull", "counted")]
            if not r["flags"]:
                del r["flags"]
        words_doc["regions"][:] = [x for x in words_doc["regions"] if x.get("i") != i]
        nonlocal alto
        if strings:
            alto = _drop_block(alto, block_of[i])

    halved = False                                   # a word stayed because only one of its halves was to go
    gone_from = {}                                   # {TextBlock: tokens cut from it}, for the ALTO at the end of a step

    def cut(i, bid, gone, kind, said, of_text=False):
        """Take the tokens *gone* of region *i*'s ALTO block from its text and words.json, and note them for the ALTO,
        if all three have the same words; else report it.  A word split at a line's end may be one token in one file
        and two in another: it goes only if all of it does.  *of_text*: *gone* counts the text's words instead."""
        r, wreg = regions[i], _words_of(words_doc, i)
        ws = [w for ln in (wreg or {}).get("lines", []) for w in ln]
        strings = blocks.get(bid) or []
        toks = [norm_word(t) for t in (r.get("text") or "").split()]
        wtoks = _word_tokens(ws)
        at = _in_text(_string_tokens(strings), [x[1] for x in strings], toks)
        wat = _in_text(wtoks, [w[4] for w in ws], toks)
        if at is None or wat is None:
            changes.append(dict(region=i, kind=kind, skipped="words or ALTO don't match", text=said))
            return
        out = set(gone) if of_text else {x for k in gone for x in at[k]}
        nonlocal halved
        while part := next((p for p in at + wat if out & set(p) and not set(p) <= out), None):
            out -= set(part)
            halved = True
        if not out:
            return
        changes.append(dict(region=i, kind=kind, text=said, whole=False))
        _record_fix(r, kind)
        before = r["text"].split()
        r["text"] = verdict.drop_tokens(r["text"], out)
        if kind == "message" and _numbers_in_runs(before) > _numbers_in_runs(r["text"].split()):     # what stands beside them is often made up
            r["flags"] = [f for f in r.get("flags", []) if f not in ("counted", "overfull")] + ["counted"]
        flat = [(li, wi) for li, ln in enumerate(wreg["lines"]) for wi in range(len(ln))]
        drop = {flat[x] for (idx, _), p in zip(wtoks, wat) if set(p) <= out for x in idx}
        wreg["lines"] = [[w for wi, w in enumerate(ln) if (li, wi) not in drop]
                         for li, ln in enumerate(wreg["lines"])]
        wreg["lines"] = [ln for ln in wreg["lines"] if ln]
        gone_from[bid] = {k for k, p in enumerate(at) if set(p) <= out}

    if foreign:                                      # a region mostly in a foreign script (a few stray characters
        fx = verdict.foreign_fixes({i: r.get("text", "") for i, r in enumerate(regions)})   # are only reported)
        for i, (new, kind) in sorted(fx.items()):
            if kind == "foreign_script":
                blank(i, regions[i], "foreign_script", "foreign_script")
            else:
                changes.append(dict(region=i, kind="foreign_strip", skipped="stray characters: not rewritten",
                                    text=regions[i]["text"]))
    if trim:
        for i, k in sorted(verdict.find_spills(regions).items()):
            r = regions[i]
            if _trimmed_before(r):
                continue                                 # trimmed before: a repeated tail stays
            toks = r["text"].split()
            gone, kept = [norm_word(t) for t in toks[-k:]], [norm_word(t) for t in toks[:-k]]
            wreg = _words_of(words_doc, i)
            strings = blocks.get(block_of.get(i))
            wtoks = [w for ln in (wreg or {}).get("lines", []) for w in ln]
            if not wtoks or not strings:
                changes.append(dict(region=i, kind="spill", k=k, skipped="no words or ALTO strings"))
                continue
            wn = [norm_word(w[4]) for w in wtoks]
            sn = [norm_word(c) for _, c, *_ in strings]
            done_words, done_alto = wn == kept, sn == kept   # removed already (an interrupted run)
            if not ((done_words or wn[-k:] == gone) and (done_alto or sn[-k:] == gone)):
                changes.append(dict(region=i, kind="spill", k=k, skipped="words or ALTO don't match"))
                continue
            if (not done_words and any(len(w) > 6 for w in wtoks[-k - 1:])) or \
                    (not done_alto and any(st for _, _, st, *_ in strings[-k - 1:])):
                changes.append(dict(region=i, kind="spill", k=k, skipped="hyphenated word at the cut"))
                continue
            _record_fix(r, f"spill_trim:k={k}")
            r["text"] = verdict.trim_tail(r["text"], k)
            if not done_words:
                tail = set(_tail_words(wreg, k))
                wreg["lines"] = [[w for wi, w in enumerate(ln) if (li, wi) not in tail]
                                 for li, ln in enumerate(wreg["lines"])]
                wreg["lines"] = [ln for ln in wreg["lines"] if ln]
            if not done_alto:
                alto = _drop_strings(alto, [sid for sid, *_ in strings[-k:]])
            changes.append(dict(region=i, kind="spill", k=k, removed=" ".join(toks[-k:]), text=r["text"]))
    if describe:
        for i, r in enumerate(regions):
            wreg = _words_of(words_doc, i)
            ws = [w for ln in (wreg or {}).get("lines", []) for w in ln]
            share = (sum(1 for w in ws if len(w) > 5 and w[5] >= 80) / len(ws)) if ws else None   # on a box
            if verdict.is_description(r.get("text", ""), r.get("label", ""), share):
                blank(i, r, "described", "described")
    if messages or repeats or unconfirmed:
        from newspaper_ocr.page_checks import without
    if unconfirmed:                                  # words a second reader didn't find
        blocks = _alto_blocks(alto)
        for i, gone in sorted(unconfirmed.items()):
            toks = regions[i]["text"].split()
            if gone and len(gone) == len(toks):
                blank(i, regions[i], "unconfirmed", "unconfirmed")
            else:                                    # with nothing to cut, still whether the files have the same words
                cut(i, block_of.get(i), set(gone), "unconfirmed", " ".join(toks[k] for k in sorted(gone)), of_text=True)
        alto = without(alto, gone_from) if gone_from else alto
        gone_from.clear()
    if messages:                                     # the model's messages, as check-alto finds them in the ALTO;
        blocks = _alto_blocks(alto)                  # from what the rules above left; only repeats come later
        region_of = {b: i for i, b in block_of.items()}
        pictures = {b: regions[i].get("text") for i, b in block_of.items() if regions[i].get("label") in PICTURE_LABELS}
        found = verdict.message_spans(alto, pictures, counting,
                                      {b for i, b in block_of.items() if "counted" in regions[i].get("flags", [])})
        for bid, (n, spans) in sorted(found.items(), key=lambda x: region_of.get(x[0], -1)):
            i = region_of.get(bid)
            if i is None:
                continue
            r = regions[i]
            said = [" ".join(r["text"].split()[a:z]) for a, z in spans] if r.get("text") else []
            if sum(z - a for a, z in spans) >= n:    # the whole region: blanked
                blank(i, r, "message", "message")
                continue
            cut(i, bid, {k for a, z in spans for k in range(a, z)}, "message", said)
        alto = without(alto, gone_from) if gone_from else alto
    again = repeats
    while again:                                     # print that two regions read, as check-alto finds it
        from newspaper_ocr.page_checks import mark_repeats, parse_alto
        gone_from.clear()
        halved, done = False, len(changes)
        blocks, found = _alto_blocks(alto), parse_alto(alto)
        region_of = {b: i for i, b in block_of.items()}

        def apart(a, b):
            """An article isn't compared with its own headings: its box is read with them whited out, so what looks the
            same there is printed twice."""
            r, q = regions[region_of[a]], regions[region_of[b]]
            labels = r.get("label"), q.get("label")
            return (r.get("article") is not None and r.get("article") == q.get("article")
                    and "article" in labels and any(x in HEADINGS for x in labels))

        def usable(b):
            """Whether its words are in all three files: a failed read's may be left out later, so they are no copy."""
            if b.id not in region_of or regions[region_of[b.id]].get("status", "ok") != "ok":
                return False
            i, strings = region_of[b.id], blocks[b.id]
            ws = [w for ln in (_words_of(words_doc, i) or {}).get("lines", []) for w in ln]
            toks = [norm_word(t) for t in (regions[i].get("text") or "").split()]
            if _in_text(_string_tokens(strings), [x[1] for x in strings], toks) is None or \
                    _in_text(_word_tokens(ws), [w[4] for w in ws], toks) is None:
                skipped = dict(region=i, kind="repeat", skipped="words or ALTO don't match")
                if skipped not in changes:
                    changes.append(skipped)
                return False
            return True
        found = [b for b in found if usable(b)]
        own = {}
        for r in regions:
            if r.get("label") in HEADINGS and r.get("article") is not None:
                own.setdefault(r["article"], []).append(r["bbox"])
        for b in found:                              # an article's words placed on its own heading: put there wrongly
            r = regions[region_of[b.id]]
            for x0, y0, x1, y1 in own.get(r.get("article"), []) if r.get("label") == "article" else []:
                for t in b.tokens:
                    t.still |= any(x0 <= (w.box[0] + w.box[2]) / 2 <= x1 and y0 <= (w.box[1] + w.box[3]) / 2 <= y1
                                   for w in t.words)
        mark_repeats(found, {b for b, i in region_of.items() if regions[i].get("label") in HEADINGS}, apart)
        for b in found:
            i, gone = region_of[b.id], {k for k, t in enumerate(b.tokens) if t.gone}
            if not gone:
                continue
            if len(gone) == len(b.tokens):
                blank(i, regions[i], "repeat", "repeat")
            else:
                cut(i, b.id, gone, "repeat", " ".join(b.tokens[k].words[0].full or b.tokens[k].words[0].text
                                                      for k in sorted(gone)))
        alto = without(alto, gone_from) if gone_from else alto
        again = halved and any("skipped" not in c for c in changes[done:])       # what stayed may be a copy now
    return doc, words_doc, alto, changes


def _in_text(tokens: list, printed: list, toks: list) -> list | None:
    """Where each of *tokens* (:func:`_tokens`; *printed* the words as printed) is in a text of the words *toks*: a word
    hyphenated across lines is one of its words, or its two halves.  None if they aren't the same words."""
    out, k = [], 0
    for idx, whole in tokens:
        halves = [norm_word(printed[x]) for x in idx]
        n = 1 if toks[k:k + 1] == [norm_word(whole)] else len(halves) if toks[k:k + len(halves)] == halves else 0
        if not n:
            return None
        out.append(range(k, k + n))
        k += n
    return out if k == len(toks) else None


def _alto_blocks(alto: str) -> dict:
    """{TextBlock ID: [(String ID, CONTENT, SUBS_TYPE), ...]} of an ALTO file (parsed, so attribute order and
    quoting don't matter)."""
    import xml.etree.ElementTree as ET
    tag = lambda e: e.tag.split("}")[-1]
    out = {}
    for b in ET.fromstring(alto.encode()).iter():
        if tag(b) == "TextBlock":
            out[b.get("ID")] = [(s.get("ID"), s.get("CONTENT") or "", s.get("SUBS_TYPE"), li, s.get("SUBS_CONTENT"))
                                for li, ln in enumerate(x for x in b.iter() if tag(x) == "TextLine")
                                for s in ln.iter() if tag(s) == "String"]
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
