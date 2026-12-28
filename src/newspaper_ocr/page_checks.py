"""Checks on finished ALTO files: remove the model's messages and repeated text, flag lines that may be invented.

Both work on the files :class:`~newspaper_ocr.formatters.alto.AltoFormatter`
wrote, with no image, model or GPU, so a finished run can be cleaned without
reading a page again.

* :func:`remove_messages` -- what the model wrote about the image instead of
  reading it ("The image provided is too blurry to accurately recognize any
  text.") goes.
* :func:`remove_repeats` -- where two ``TextBlock`` boxes overlap and one
  repeats the other's words, one copy goes.  The format of the file does not
  change: everything kept is written as it was, and only the boxes of a line or
  block that lost words are redrawn.
* :func:`suspect_lines` -- lines the word detector gives no support, and dates
  later than the issue.  They are reported, never changed.
"""
from __future__ import annotations

import re
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from xml.sax.saxutils import unescape

from newspaper_ocr.refusal_filter import known_messages, normalize

Box = tuple[int, int, int, int]

_BLOCK = re.compile(r"<TextBlock\b[^>]*>.*?</TextBlock>\n?", re.S)
_LINE = re.compile(r"<TextLine\b[^>]*>.*?</TextLine>\n?", re.S)
_ITEM = re.compile(r"<(String|HYP|SP)\b[^>]*/>")
_ATTR = re.compile(r'([\w:]+)=("[^"]*"|\'[^\']*\')')
_ENT = {"&quot;": '"', "&apos;": "'", "&#10;": "\n", "&#13;": "\r", "&#9;": "\t"}


@dataclass
class _Word:
    text: str
    wc: float
    box: Box
    xml: str                      # the String element as written
    hyp: str = ""                 # the HYP element after it
    hyp_box: Box | None = None
    part: str = ""                # HypPart1 / HypPart2
    full: str = ""


@dataclass
class _Line:
    id: str
    tag: str
    words: list[_Word]


@dataclass
class _Block:
    id: str
    tag: str
    lines: list[_Line]
    span: tuple[int, int]         # where it stands in the file
    tokens: list["_Token"] = field(default_factory=list)
    box: Box = (0, 0, 0, 0)       # around its words, as the file came


@dataclass
class _Token:
    """A word, or the two halves of one hyphenated across a line end."""
    key: str
    line: int
    words: list[_Word]
    gone: bool = False


def _attrs(tag: str) -> dict[str, str]:
    return {k: unescape(v[1:-1], _ENT) for k, v in _ATTR.findall(tag)}


def _box(a: dict[str, str]) -> Box:
    x, y = int(a["HPOS"]), int(a["VPOS"])
    return x, y, x + int(a["WIDTH"]), y + int(a.get("HEIGHT", 0))


def _key(s: str) -> str:
    return re.sub(r"[\W_]+", "", s.lower())


def _parse(xml: str) -> list[_Block]:
    blocks = []
    for bm in _BLOCK.finditer(xml):
        s = bm.group()
        tag = s[:s.index(">") + 1]
        lines = []
        for lm in _LINE.finditer(s):
            t = lm.group()
            ltag = t[:t.index(">") + 1]
            words: list[_Word] = []
            for im in _ITEM.finditer(t):
                a = _attrs(im.group())
                if im.group(1) == "String":
                    words.append(_Word(a["CONTENT"], float(a.get("WC", 0)), _box(a), im.group(),
                                       part=a.get("SUBS_TYPE", ""), full=a.get("SUBS_CONTENT", "")))
                elif im.group(1) == "HYP" and words:
                    words[-1].hyp, words[-1].hyp_box = im.group(), _box(a)
            lines.append(_Line(_attrs(ltag).get("ID", ""), ltag, words))
        b = _Block(_attrs(tag).get("ID", ""), tag, lines, bm.span())
        half = None
        for i, ln in enumerate(lines):
            for w in ln.words:
                if w.part == "HypPart2" and half is not None:
                    half.words.append(w)
                    half = None
                    continue
                tok = _Token(_key(w.full or w.text), i, [w])
                b.tokens.append(tok)
                half = tok if w.part == "HypPart1" else None
        b.box = _extent(b) or b.box
        blocks.append(b)
    return blocks


def _union(boxes) -> Box:
    boxes = list(boxes)
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def _shared(a: Box, b: Box) -> int:
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def _area(b: Box) -> int:
    return max(1, (b[2] - b[0]) * (b[3] - b[1]))


def _extent(b: _Block) -> Box | None:
    ws = [w.box for t in b.tokens if not t.gone for w in t.words]
    return _union(ws) if ws else None


class _Ink:
    """The surviving words of a block, looked up by where they are printed."""

    def __init__(self, tokens: list[_Token]):
        self.rows = sorted((w.box[1], i, w.box, t) for i, (t, w) in
                           enumerate((t, w) for t in tokens for w in t.words))
        self.tall = max((r[2][3] - r[2][1] for r in self.rows), default=0)

    def at(self, box: Box, share: float) -> list[_Token]:
        """Tokens whose box shares *share* of the smaller of the two boxes."""
        out = []
        for k in range(bisect_left(self.rows, (box[1] - self.tall,)), len(self.rows)):
            y, _, b, t = self.rows[k]
            if y >= box[3]:
                break
            if _shared(box, b) >= share * min(_area(box), _area(b)):
                out.append(t)
        return out


def _alike(a: str, b: str) -> bool:
    return a == b or (min(len(a), len(b)) >= 3 and SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.7)


def _repeated(loser: _Block, keeper: _Block) -> list[_Token]:
    """The tokens of *loser* that *keeper* has too.

    A token is matched when *keeper* reads the same word (or nearly) at the
    same place, or when it lies in *keeper*'s box in a run of words *keeper* has
    (eight, or three with one of them read at the same place).  In a line that is mostly matched, a word printed where
    *keeper* has some other word is a second reading of it and goes too; a word
    *keeper* has nothing for stays.  Runs under three words are left alone
    unless they are the whole line.
    """
    kt = [t for t in keeper.tokens if not t.gone]
    lt = [t for t in loser.tokens if not t.gone]
    kb = _extent(keeper)
    if not kt or not lt or kb is None:
        return []
    ink = _Ink(kt)
    keyed = [t for t in kt if t.key]
    grams = {tuple(t.key for t in keyed[i:i + 3]) for i in range(len(keyed) - 2)}
    inside = [any(_shared(w.box, kb) >= 0.5 * _area(w.box) for w in t.words) for t in lt]
    hit = [False] * len(lt)
    for i, t in enumerate(lt):
        if inside[i] and t.key:
            hit[i] = any(_alike(t.key, k.key) for w in t.words for k in ink.at(w.box, 0.4))
    real = [i for i, t in enumerate(lt) if t.key]
    run: list[int] = []                              # words in a row that keeper has too, wherever it has them
    for n in range(len(real) + 1):
        tri = real[n:n + 3]
        if len(tri) == 3 and all(inside[i] for i in tri) and tuple(lt[i].key for i in tri) in grams:
            run += [i for i in tri if i not in run[-2:]]
            continue
        # a short phrase can be printed twice: it needs a word both blocks read in the same place
        if run and real[min(n, len(real) - 1)] > run[-1] or n == len(real):
            if len(run) >= 8 or any(hit[i] for i in run):
                for i in run:
                    hit[i] = True
            run = []
    by_line = defaultdict(list)
    for i, t in enumerate(lt):
        by_line[t.line].append(i)
    out = []
    for idx in by_line.values():
        solid = [i for i in idx if lt[i].key]
        n = sum(hit[i] for i in solid)
        mostly = solid and n >= 0.6 * len(solid)
        claimed = [hit[i] or (inside[i] and any(ink.at(w.box, 0.4) for w in lt[i].words))
                   for i in idx]
        if mostly:
            go = [i for i, c in zip(idx, claimed) if c or not lt[i].key]
        else:
            go, run = [], []
            for i, c in list(zip(idx, claimed)) + [(-1, False)]:
                if c:
                    run.append(i)
                    continue
                good = [k for k in run if hit[k]]
                if len(good) >= 3 and len(good) >= 0.6 * len(run):
                    go += run
                run = []
        out += [lt[i] for i in go]
    return out


def _loser(a: _Block, b: _Block, column: float) -> tuple[_Block, _Block]:
    """Which of two overlapping blocks gives up the words both have, and which keeps them.

    The larger box usually has the whole column and the smaller a part of it,
    so the larger keeps them.  But a box much wider than the other may run
    across columns and read them row by row; then a full column (or more) of
    text in the smaller box is the better copy.
    """
    A, B = a.box, b.box           # as they came: a wide box stays wide after one of its columns went
    if _area(A) < _area(B):
        a, b, A, B = b, a, B, A
    wide, narrow = A[2] - A[0], B[2] - B[0]
    n = sum(not t.gone for t in b.tokens)
    if wide >= 1.6 * narrow and narrow >= 0.7 * column and n >= 20:
        return a, b
    if _shared(A, B) >= 0.6 * (_area(A) + _area(B) - _shared(A, B)):     # two reads of one box: the better supported
        sure = lambda x: sum(w.wc >= 0.995 for t in x.tokens if not t.gone for w in t.words)
        if sure(b) > sure(a):
            return a, b
    return b, a


def _set(tag: str, b: Box) -> str:
    for k, v in (("HPOS", b[0]), ("VPOS", b[1]), ("WIDTH", max(1, b[2] - b[0])), ("HEIGHT", max(1, b[3] - b[1]))):
        tag = re.sub(rf'\b{k}="[^"]*"', f'{k}="{v}"', tag, count=1)
    return tag


def _line_box(ws: list[_Word]) -> Box:
    return _union([w.box for w in ws] + [w.hyp_box for w in ws if w.hyp_box])


def _write_block(b: _Block) -> str:
    gone = {id(w) for t in b.tokens if t.gone for w in t.words}
    lines, boxes = [], []
    for ln in b.lines:
        ws = [w for w in ln.words if id(w) not in gone]
        if not ws:
            continue
        boxes.append(_line_box(ws))
        out, prev = [_set(ln.tag, boxes[-1])], None
        for w in ws:
            if prev is not None and w.box[0] > prev:
                out.append(f'<SP WIDTH="{w.box[0] - prev}" HPOS="{prev}" VPOS="{w.box[1]}"/>')
            out.append(w.xml)
            if w.hyp:
                out.append(w.hyp)
            prev = (w.hyp_box or w.box)[2]
        lines.append("\n".join(out + ["</TextLine>"]))
    return "\n".join([_set(b.tag, _union(boxes))] + lines + ["</TextBlock>"]) + "\n" if lines else ""


def _rewrite(xml: str, blocks: list[_Block]) -> str:
    """*xml* without the tokens marked gone; blocks that lost nothing stay byte for byte."""
    out, at = [], 0
    for b in blocks:
        if any(t.gone for t in b.tokens):
            out += [xml[at:b.span[0]], _write_block(b)]
            at = b.span[1]
    return "".join(out) + xml[at:]


# How the model goes on once it has written a message ("It appears to be a grayscale photograph of ...").
_MORE = re.compile(r"(it appears (to be|this|that)|due to the |"
                   r"(the|this) (image|text|document|content|background)( of the (image|text)| content| provided)? "
                   r"(is|are|appears?|seems?|should|contains?|shows?|has|does|cannot) |"
                   r"therefore |there (is|are) no |without clear |however the (text|image) |if there is )")
_STOP = re.compile(r"[.!?:][\"'”’)\]*]*$")


_NUMBER = re.compile(r"(\d{1,4})[.)]")


def _counting(toks: list[_Token], text: list[str]) -> list[tuple[int, int]]:
    """Lists the model ran on with: ten or more numbers in a row ("1. 2. 3. ...") with nothing after them, or
    the same few items over and over ("1. John Doe 2. Mary Smith 3. John Doe ..."), no word of them detected."""
    nums = [int(m[1]) if (m := _NUMBER.fullmatch(s)) else None for s in text]
    out, i = [], 0
    while i < len(toks):
        chain = [i] if nums[i] is not None else []
        while chain:
            k = chain[-1]
            nxt = next((j for j in range(k + 1, min(k + 10, len(toks))) if nums[j] == nums[k] + 1), None)
            if nxt is None:
                break
            chain.append(nxt)
        end = i + 1
        if len(chain) >= 10:
            items = [" ".join(text[a + 1:z]) for a, z in zip(chain, chain[1:])]
            stop = chain[-1] + 1
            for item in sorted(set(items), key=len, reverse=True):       # the last number's own item
                n = len(item.split())
                if n and " ".join(text[stop:stop + n]) == item:
                    stop += n
                    break
            if len(set(items)) <= 0.2 * len(items) and all(w.wc < 0.995 for t in toks[i:stop] for w in t.words):
                out.append((i, stop))
                end = stop
        i = end
    return out


def _messages(b: _Block, known: dict) -> list[tuple[int, int]]:
    """Where *b* holds the model's messages: (first, last + 1) token of each."""
    toks = b.tokens
    text = [t.words[0].full or t.words[0].text for t in toks]
    norm = [normalize(s).split() for s in text]
    ends = [bool(_STOP.search(t.words[-1].text)) for t in toks]

    def starts(i):
        return i == 0 or toks[i].line != toks[i - 1].line or ends[i - 1] or not norm[i - 1]

    def unsure(i, j):              # the detector did not find these words on the page
        ws = [w for t in toks[i:j] for w in t.words if normalize(w.text)]
        return sum(w.wc >= 0.995 for w in ws) <= 0.2 * len(ws)

    found, i = [], 0
    while i < len(toks):
        hit = 0
        # the model may go on from a heading ("THE WEEKLY NEWS The image provided is ..."), but not mid-sentence
        if norm[i] and (starts(i) or text[i].lstrip("*([\"'“")[:1].isupper()):
            words: list[str] = []
            for j in range(i, len(toks)):
                words += norm[j]
                if len(words) == 3 or (len(words) > 3 and len(words) - len(norm[j]) < 3):
                    if tuple(words[:3]) not in known["heads"]:
                        break
                if len(words) > known["longest"]:
                    break
                # a line's end is one of a sentence unless the next line goes on ("... pattern / that could be ...")
                last = j + 1 == len(toks) or toks[j + 1].line != toks[j].line and not text[j + 1][:1].islower()
                if (ends[j] or last) and (" ".join(words), text[j].endswith(":")) in known["keys"] and unsure(i, j + 1):
                    hit = j + 1
        if hit:
            found.append((i, hit))
        i = hit or i + 1
    if not found:
        return []
    # the sentences around a message that go on about the image
    taken = {k for i, j in found for k in range(i, j)}
    i = 0
    while i < len(toks):
        if i in taken or not norm[i] or not starts(i) or text[i].lstrip("*([\"'“")[:1].islower():
            i += 1
            continue
        j = i
        while j + 1 < len(toks) and not ends[j] and j + 1 not in taken:
            j += 1
        if ends[j] and _MORE.match(" ".join(w for n in norm[i:j + 1] for w in n) + " ") and not any(
                w.wc >= 0.995 for t in toks[i:j + 1] for w in t.words):
            found.append((i, j + 1))
            taken |= set(range(i, j + 1))
            i = j
        i += 1
    # and the lists it ran on with
    for i, j in _counting(toks, text):
        if not taken & set(range(i, j)):
            found.append((i, j))
            taken |= set(range(i, j))
    # nothing but rules, bullets and list numbers left: they came with the message
    if all(i in taken or re.fullmatch(r"[-–—*•_.|/]+|\d{1,2}[.)]", text[i]) and toks[i].words[0].wc < 0.995
           for i in range(len(toks))):
        return [(0, len(toks))]
    return sorted(found)


def remove_messages(xml: str) -> tuple[str, list[dict]]:
    """*xml* without the sentences a model wrote about the image instead of reading it.

    A sentence goes when it is one :mod:`~newspaper_ocr.refusal_sentences`
    lists, word for word, and the word detector did not find its words on the
    page.  In a block that holds one, a further sentence that goes on about the
    image ("It appears to be a grayscale photograph of ...") goes too if no
    word of it was detected.  So does a list the model ran on with (ten or more
    numbers with nothing after them, or with the same few items over and over),
    and a list number or rule when nothing else is left.  Returns the new text and one record per block: ``block``,
    ``lines``, ``words``, ``whole`` and the ``text`` that went, a passage each.
    """
    blocks, log = _parse(xml), []
    known = known_messages()
    for b in blocks:
        spans = _messages(b, known)
        if not spans:
            continue
        for i, j in spans:
            for t in b.tokens[i:j]:
                t.gone = True
        cut = [t for t in b.tokens if t.gone]
        log.append(dict(block=b.id, lines=list(dict.fromkeys(b.lines[t.line].id for t in cut)), words=len(cut),
                        whole=len(cut) == len(b.tokens),
                        text=[" ".join(t.words[0].full or t.words[0].text for t in b.tokens[i:j]) for i, j in spans]))
    return (_rewrite(xml, blocks), log) if log else (xml, [])


def remove_repeats(xml: str) -> tuple[str, list[dict]]:
    """*xml* (an ALTO file's text) with text that overlapping blocks repeat written once.

    Returns the new text and what went: one record per pair of blocks, with
    the ``TextBlock`` that lost words (``block``), the one that has them
    (``kept_in``), their number, their text, and whether the whole block went.
    A file with nothing repeated comes back as it was, byte for byte.
    """
    blocks = _parse(xml)
    widths = sorted((b.box[2] - b.box[0], len(b.tokens)) for b in blocks if b.tokens)
    half, seen, column = sum(n for _, n in widths) / 2, 0, 0.0
    for w, n in widths:                              # the width of the box a typical word is in
        seen += n
        if seen >= half:
            column = w
            break
    pairs = []
    for i, a in enumerate(blocks):
        for b in blocks[i + 1:]:
            A, B = _extent(a), _extent(b)
            if A and B and _shared(A, B):
                pairs.append((-_shared(A, B) / min(_area(A), _area(B)), len(pairs), a, b))
    log = []
    for _, _, a, b in sorted(pairs, key=lambda p: p[:2]):
        if not (_extent(a) and _extent(b)):
            continue
        loser, keeper = _loser(a, b, column)
        toks = _repeated(loser, keeper)
        if not toks:
            continue
        for t in toks:
            t.gone = True
        log.append(dict(block=loser.id, kept_in=keeper.id, words=len(toks),
                        whole=all(t.gone for t in loser.tokens),
                        text=" ".join(w.full or w.text for t in toks for w in t.words[:1])))
    return (_rewrite(xml, blocks), log) if log else (xml, [])


#: A run of at least this many words with no detector match is reported.
#: Chosen by comparing flagged runs with the scans; see docs/guide.md.
SUSPECT_RUN = 12

_MONTH = re.compile(r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*", re.I)
_YEAR = re.compile(r"\W*(1[6-9]\d\d|20\d\d)\W*")


def _month(w: str) -> bool:
    w = w.strip("(\"'“‘.,")
    m = _MONTH.fullmatch(w)
    return bool(m) and w[:1].isupper() and (w.lower() in {
        "january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
        "november", "december"} or len(w) <= 4)


def suspect_lines(xml: str, issue_date: str | None = None, min_run: int = SUSPECT_RUN) -> list[dict]:
    """Passages of an ALTO file that may not be on the page; the file is not changed.

    ``reason`` is one of

    * ``no_detector_match``: *min_run* or more words in a row in one block, none
      of them a word the detector read too (WC 1.00).
    * ``later_date``: a date (a month, perhaps a day, and a year) two or more
      years after *issue_date* (``YYYY`` or ``YYYY-MM-DD``), or the year after
      it when the detector didn't read that year.  A bare year isn't looked
      at: most are street numbers, telephone numbers and prices.

    Each record has the ``block``, its ``lines`` (``TextLine`` IDs), the number
    of ``words`` and the ``text``.  They are suspects: small or blotted print
    that the model read correctly is flagged as well.
    """
    issue = int(issue_date[:4]) if issue_date else None
    out = []
    for b in _parse(xml):
        ws = [(w, ln.id) for ln in b.lines for w in ln.words]

        def record(reason, part):
            return dict(reason=reason, block=b.id, lines=list(dict.fromkeys(i for _, i in part)), words=len(part),
                        text=" ".join(w.text for w, _ in part))

        run: list = []
        for w, i in ws + [(None, "")]:
            if w is not None and w.wc < 0.995:
                run.append((w, i))
                continue
            if len(run) >= min_run and any(c.isalnum() for x, _ in run for c in x.text):
                out.append(record("no_detector_match", run))
            run = []
        if issue is None:
            continue
        for k, (w, _) in enumerate(ws):
            m = _YEAR.fullmatch(w.text)
            if not m:
                continue
            late = int(m[1]) - issue
            if late < 1 or (late == 1 and w.wc >= 0.995):
                continue
            j = k - 1                                # back over the day ("21,", "4th") to the month
            if j >= 0 and re.fullmatch(r"\W*\d{1,2}(st|nd|rd|th|d)?\W*", ws[j][0].text, re.I):
                j -= 1
            if j >= 0 and _month(ws[j][0].text):
                out.append(record("later_date", ws[j:k + 1]))
    return out


def check_files(files, src, outdir, *, min_run: int = SUSPECT_RUN, skip_existing: bool = False, log=None) -> dict:
    """Check ALTO *files* under *src*, writing the cleaned ones at the same places under *outdir*.

    *log* is a text file object for one JSON line per page: ``file``,
    ``words``, ``messages`` (from :func:`remove_messages`), ``repeats`` (from
    :func:`remove_repeats`) and ``suspects`` (from :func:`suspect_lines`, on the
    cleaned text).  The issue date is taken from
    the path (``.../1918-06-22/page_01.xml``).  A file that can't be checked is
    logged with ``error`` and not written.  Returns the totals.
    """
    import json
    import os
    from pathlib import Path
    src, outdir = Path(src).resolve(), Path(outdir).resolve()
    if outdir == src or src in outdir.parents:
        raise ValueError("outdir must be outside the folder being checked")
    tot = dict(pages=0, words=0, messages=0, repeated=0, suspects=0, errors=0, skipped=0)
    for f in files:
        rel = Path(f).resolve().relative_to(src)
        to = outdir / rel
        if skip_existing and to.exists():
            tot["skipped"] += 1
            continue
        try:
            xml = Path(f).read_bytes().decode("utf-8")
            if "<alto" not in xml or "</alto>" not in xml:
                raise ValueError("not a whole ALTO file")
            clean, messages = remove_messages(xml)
            clean, repeats = remove_repeats(clean)
            date = re.findall(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?!\d)", rel.as_posix())
            rec = dict(file=rel.as_posix(), words=len(re.findall(r"<String\b", clean)), messages=messages,
                       repeats=repeats, suspects=suspect_lines(clean, date[-1] if date else None, min_run))
        except (ValueError, KeyError, OSError) as e:
            tot["errors"] += 1
            rec = dict(file=rel.as_posix(), error=f"{type(e).__name__}: {e}")
        else:
            to.parent.mkdir(parents=True, exist_ok=True)
            tmp = to.with_name(f".{to.name}.{os.getpid()}.tmp")
            tmp.write_bytes(clean.encode("utf-8"))
            tot["pages"] += 1
            tot["words"] += rec["words"]
            tot["messages"] += sum(r["words"] for r in messages)
            tot["repeated"] += sum(r["words"] for r in repeats)
            tot["suspects"] += len(rec["suspects"])
        if log is not None:                          # the record first: a page that is written is always logged
            log.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log.flush()
        if "error" not in rec:
            os.replace(tmp, to)
    return tot
