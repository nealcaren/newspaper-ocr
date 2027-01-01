"""The rules that decide a page's text after it is read: one place, in the order they run.

A scheme page goes through them in two phases, around word placement:

**Before words** (:func:`before_words`, then :func:`settle` per region), so a blanked region gets no words:

1. ``plain``: GLM's markdown and LaTeX to plain text (:func:`~newspaper_ocr.markup.to_plain`)
2. ``foreign_script`` / ``foreign_strip``: a foreign script on a Latin page (:func:`foreign_fixes`)
3. ``spill_trim:k=K``: a heading's spill of the line below it (:func:`find_spills`)
4. ``long_s``: the old long s read as f ("fuch") back to s (:mod:`~newspaper_ocr.long_s`)
5. ``implausible``: more text than the crop can hold (:func:`implausible`)

**After words**, for the rules that need to know what docTR saw:

6. ``margin``: text read off a blank margin or a cut-off strip of the next page (:func:`blank_margins`)
7. ``described``: a picture described, not transcribed (:func:`blank_descriptions`, :func:`is_description`)
8. the ``disagrees`` and ``short`` flags (:func:`doubts`), which change no text
9. ``message``: the model talking about the image, or counting without end (:func:`message_spans`; it reads the ALTO;
   ``repeats``, in :mod:`newspaper_ocr.fixes`, comes after it)
10. the ``overfull`` flag (:func:`overfull`), from the text that is left

``newspaper-ocr fix`` (:mod:`newspaper_ocr.fixes`) applies the same rules to written pages, where the
words and the ALTO have to change with the text.  Nothing here opens a file.

The raw read survives every rule: a region whose text changed keeps its first read in ``raw_text`` and names each
rule applied, in order, in ``fixes``.

**Heading spill.**  A thin headline or byline box's crop (12 px of page around it) takes in the first line of the
region below, so that line is read twice.  A heading or byline whose text ends with exactly the first *k* word tokens
(3 <= k <= 25, the longest that matches; tokens lowercased with punctuation stripped) of a region below it, within
the heading's last line, loses that tail; the region below is left as it is, so the trim can only remove a duplicate,
never invent text.  "Below": the region overlaps the heading across more than 30% of the heading's width, and its top
is between 15 px above and 40 px below the heading's bottom.  A heading is never trimmed to nothing.  On
chicago-defender-003 (~600 pages) 19.9% of headings and bylines carried such a spill (18,295 doubled words); on
muskogee 1.9%.

**Picture descriptions.**  GLM-OCR sometimes describes an illustration instead of transcribing it ("A farm scene with
a barn, a house, and a fence.").  :func:`is_description`: an ad, photograph or figure region whose whole text is one
or two sentences (at most 40 words, no digits or "$") opening as a description ("A/An/The ... image/picture/
illustration/drawing/engraving/woodcut/scene/photo/portrait/view/sketch ...", "An image of ...", "This/The image/
picture shows/depicts ..."), with under 10% of its words on docTR's word boxes when there are word positions (a
printed caption has them).  Such a region gets status ``described`` and no text, like ``implausible``.
"""
from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field

from newspaper_ocr import messages
from newspaper_ocr.messages import drop_tokens  # noqa: F401 - re-exported

#: Region statuses these rules blank a region with (its text is empty, its read is in ``raw_text``).
BLANKED = frozenset({"implausible", "described", "foreign_script", "message", "repeat", "margin"})
HEADINGS = {"headline", "author", "title"}
MARGIN_LABELS = {"article", "text"}
PICTURES = {"cartoon_or_advertisement", "photograph", "figure"}
_TOKEN = re.compile(r"\S+")
#: px of page around a region in its crop.
CROP_PAD = 12
#: Region text over this many characters per px of its padded crop is invented (status "implausible").
IMPLAUSIBLE_CHARS_PER_PX = 0.03


def norm_word(t: str) -> str:
    return re.sub(r"[^\w]", "", t.lower())


# --- the rules --------------------------------------------------------------------------------------------------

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


def spill_length(head: str, below: str, min_k: int = 3, max_k: int = 25) -> int:
    """How many tokens at the end of *head* are exactly the first tokens of *below* (the longest k in
    [min_k, max_k], leaving at least one token of *head*), or 0.  The tail stays within *head*'s last line (GLM
    usually runs the spilled line on after the heading's own, with no break): a tail reaching back across a line
    break would take the heading's own words ("... GARVEY?")."""
    toks = list(_TOKEN.finditer(head))
    last = head.rstrip().rfind("\n")
    first_on_last = next((i for i, m in enumerate(toks) if m.start() > last), len(toks))   # 0 with no break
    h = [norm_word(m.group()) for m in toks]
    b = [norm_word(t) for t in below.split()]
    for k in range(min(max_k, len(h) - 1, len(b)), min_k - 1, -1):
        if len(h) - k >= first_on_last and h[-k:] == b[:k] and any(h[-k:]):
            return k
    return 0


def _right_below(head, box, slack: float = 0) -> bool:
    """Whether *box* starts where the line under the heading box *head* does, give or take *slack* px more."""
    over = min(head[2], box[2]) - max(head[0], box[0])
    return over > 0.3 * max(1, head[2] - head[0]) - slack and -15 - slack <= box[1] - head[3] <= 40 + slack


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
            if j == i or not (s.get("text") or "").strip() or "repeat" in (s.get("fixes") or []):
                continue                             # one that lost a repeat doesn't start at the top of its box
            a0, b0, a1, b1 = s["bbox"]
            if not _right_below((x0, y0, x1, y1), (a0, b0, a1, b1)):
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


def implausible(text: str, box, pad: int = CROP_PAD) -> bool:
    """Whether *text* is more than a region's crop can hold (20+ characters, over 0.03 per px of the crop with *pad*
    px each side): GLM-OCR invented it, mostly on speck-sized boxes."""
    t = (text or "").strip()
    area = (box[2] - box[0] + 2 * pad) * (box[3] - box[1] + 2 * pad)
    return len(t) >= 20 and len(t) / max(1, area) > IMPLAUSIBLE_CHARS_PER_PX


#: The height of Dangerous Press's words, on which that limit was measured.
IMPLAUSIBLE_WORD_PX = 15


def overfull(text: str, box, word_px: float | None, pad: int = CROP_PAD) -> bool:
    """Whether *text* is more than print of the page's size (*word_px*, the usual height of its words) could fill:
    :func:`implausible`'s limit, lowered with the square of the words' height, so that a page scanned twice as large
    isn't allowed four times the text.  Only a flag: most such regions are made up in part, but real print can stand
    before that, and some are printed tables of numbers."""
    t = (text or "").strip()
    if not word_px or len(t) < 20:
        return False
    area = (box[2] - box[0] + 2 * pad) * (box[3] - box[1] + 2 * pad)
    return len(t) / max(1, area) > IMPLAUSIBLE_CHARS_PER_PX * min(1, (IMPLAUSIBLE_WORD_PX / word_px) ** 2)


#: More regions than this over the limit on one page: its print was measured wrong (a page of ads), and none is flagged.
OVERFULL_REGIONS = 5


def overfull_regions(regions: dict, word_px: float | None) -> set:
    """The keys of a page's *regions* ({key: (text, box)}) that are :func:`overfull`, or none if too many are."""
    full = {k for k, (t, box) in regions.items() if overfull(t, box, word_px)}
    return full if len(full) <= OVERFULL_REGIONS else set()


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


def message_spans(alto: str, pictures: dict | None = None, counting: bool = True, cut=()) -> dict:
    """{TextBlock ID: (number of tokens, [(first, last + 1) token spans])} of the model's messages in an ALTO file (a
    word hyphenated across lines is one token), found exactly as ``check-alto`` finds them
    (:func:`~newspaper_ocr.page_checks.remove_messages`: a listed message the word detector didn't support, what goes
    on about the image, the lists it ran on with), and the photographs it described in
    *pictures*, {TextBlock ID: text} of the picture regions.  *counting*: numbers that run away too, unless the run that
    wrote the file judged them (:func:`~newspaper_ocr.messages.counting_judged`).  *cut*: the blocks
    such a run was cut from before."""
    from newspaper_ocr.page_checks import parse_alto
    out, blocks = {}, parse_alto(alto)
    counting = counting and not messages.counting_judged(alto, blocks)
    for b in blocks:
        text = (pictures or {}).get(b.id) or ""
        lines = [n for n, ln in enumerate(text.split("\n")) for _ in ln.split()]
        spans = messages.find(b.tokens, lines if len(lines) == len(b.tokens) else None, counting, b.id not in cut)
        if spans:
            out[b.id] = (len(b.tokens), spans)
    return out


# --- the two phases ---------------------------------------------------------------------------------------------

def _change(read, text: str, fix: str, raw: str | None = None) -> None:
    """Give *read* its new text, keeping the raw read (the first one) and naming the fix."""
    read.raw_text = getattr(read, "raw_text", None) or (read.text if raw is None else raw)
    read.fixes = list(getattr(read, "fixes", None) or []) + [fix]
    read.text = text


def before_words(articles: list[list], reads: dict, *, markup: str = "keep", foreign_scripts="none",
                 trim_spill: bool = False, long_s: bool = False) -> None:
    """The rules that run on a page's reads before its words are placed (1 to 4 of the module docstring), applied to
    *reads* ({(article, box): :class:`~newspaper_ocr.recognizers.server.Read`}) in place.  *markup*,
    *foreign_scripts*, *trim_spill* and *long_s* are the profile's settings."""
    if markup == "plain":                          # GLM's markdown and LaTeX to plain text, as the page command
        from newspaper_ocr.markup import to_plain
        for r in reads.values():
            new = to_plain(r.text or "").strip()
            if new != (r.text or "").strip():
                _change(r, new, "plain")
    if foreign_scripts != "none":                  # the page command's foreign-script policy
        for k, (new, fix) in foreign_fixes({k: r.text for k, r in reads.items()}, foreign_scripts).items():
            _change(reads[k], new, fix)
    keys = [(ai, bi) for ai, art in enumerate(articles) for bi in range(len(art))]
    old = False                                    # a page with the long s read as f
    if long_s:
        from newspaper_ocr.long_s import fix_regions, on_page
        boxes = {k: (g.bbox.x0, g.bbox.y0, g.bbox.x1, g.bbox.y1)
                 for k, g in zip(keys, (g for art in articles for g in art))}
        old = on_page([r.text for k, r in reads.items()                   # not by what is going to be blanked
                       if r is not None and r.text and not (k in boxes and implausible(r.text, boxes[k]))])
    if trim_spill:                                 # a heading's spill of the line below it
        regs = [dict(label=g.label, bbox=(g.bbox.x0, g.bbox.y0, g.bbox.x1, g.bbox.y1),
                     text=(getattr(reads.get(k), "text", "") or "").strip())
                for k, g in zip(keys, (g for art in articles for g in art))]
        # the line read twice may be read with an f once and an s once
        same = [dict(r, text=re.sub(r"f(?=\w)", "s", r["text"].lower())) for r in regs] if old else regs
        for i, k in find_spills(same).items():
            _change(reads[keys[i]], trim_tail(regs[i]["text"], k), f"spill_trim:k={k}", raw=regs[i]["text"])
    if old:
        for k, new in fix_regions({k: r.text for k, r in reads.items() if r is not None}).items():
            _change(reads[k], new, "long_s")


@dataclass
class Verdict:
    """What a region goes into the page's files with."""
    text: str
    status: str
    flags: list = field(default_factory=list)
    raw_text: str | None = None
    fixes: list = field(default_factory=list)


def _flags(read) -> list[str]:
    """A read's flags as quality flags: their kinds, once each, in order (``repetition:1`` -> ``repetition``)."""
    out = []
    for f in getattr(read, "flags", []) or []:
        k = f.split(":")[0]
        if k != "error" and k not in out:
            out.append(k)
    return out


def settle(read, box) -> Verdict:
    """A region's text and status before words are placed: ``error`` (its read failed, or is None: missing),
    ``foreign_script`` (blanked by that rule), ``implausible`` (blanked here) or ``ok``."""
    t = (getattr(read, "text", "") or "").strip()
    # a read missing altogether is a failure too (as-reocr refuses such a page outright)
    failed = read is None or any(str(f).startswith("error") for f in getattr(read, "flags", []) or [])
    v = Verdict(t, "error" if failed else "ok", _flags(read), getattr(read, "raw_text", None),
                list(getattr(read, "fixes", None) or []))
    if not failed and "foreign_script" in v.fixes:
        v.status = "foreign_script"                # blanked: mostly a foreign script on a Latin page
    if implausible(t, box):                        # blanked, but the raw read survives (as for every fix)
        v.raw_text = v.raw_text or t
        v.fixes.append("implausible")
        v.status, v.text = "implausible", ""
        v.flags.append("implausible")
    return v


#: :func:`blank_margins`: a box reaches the page's side when it ends within this share of the width from it...
MARGIN_REACH = 0.012
#: ...and is a strip when it is narrower than this share of the page's median column.
MARGIN_STRIP = 0.6
#: A box this tall, as a share of the page, with no word in it that docTR sees is blank, wherever it is.
MARGIN_TALL = 0.5
#: A strip is judged on this many words or more that docTR could bear out (3+ Latin letters or digits), else it stays: a
#: column of prices, or of print in another script, has none.
MARGIN_WORDS = 3
#: This many different words of 3+ letters are a column's print, though docTR sees none of it (invented: up to 64 seen).
MARGIN_PROSE = 120


def _blank(reg: dict, why: str) -> None:
    """The site JSON's region *reg* without its text, which its ``raw_text`` keeps; *why* is its status and its fix."""
    reg.setdefault("raw_text", reg["text"])
    reg["fixes"] = reg.get("fixes", []) + [why]
    reg.update(text="", status=why)
    flags = [f for f in reg.pop("flags", []) if f != "counted"]      # it holds nothing now
    if flags:
        reg["flags"] = flags


def blank_margins(placed: list, regions: list[dict], detected: list, width: int, height: int) -> list:
    """What GLM-OCR made of margins, blanked: running text in a narrow strip at the page's side (line ends of the next
    page) that docTR doesn't bear out, and in a box half the page tall in which docTR sees no word.  A box where docTR
    sees nothing stays when it holds a column's worth of different words, and so does any other box: docTR misses real
    print too.  So do a box right under a heading that gave up its copy of the line below it, or neither would have the
    line, and a strip where the long s was put back: docTR reads that as f, and bears none of it out.  Arguments as in
    :func:`blank_descriptions`, *detected* docTR's words.  Returns the placed regions that keep their text."""
    body = [r for r in regions if r["label"] in MARGIN_LABELS]
    if not body or not detected:                           # docTR saw nothing on the whole page: no witness
        return placed
    from newspaper_ocr.word_geometry import norm
    column = statistics.median(r["bbox"][2] - r["bbox"][0] for r in body)
    trimmed = [r["bbox"] for r in regions if any(f.startswith("spill_trim") for f in r.get("fixes", []))]
    keep = []
    for r in placed:
        reg, b = regions[int(r.id)], r.bbox
        if (reg["label"] in MARGIN_LABELS and reg["status"] == "ok"
                and not any(_right_below(h, reg["bbox"], slack=1) for h in trimmed)):           # boxes are rounded here
            ws = [w for ln in (r.lines or []) for w in ln.words]
            borne = sum(w.source == "anchor" for w in ws)
            could = sum(len(norm(w.text)) >= 3 for w in ws)
            # 3 px: as word placement takes a region's words
            empty = not borne and not any(b.x0 - 3 <= (d.x0 + d.x1) / 2 <= b.x1 + 3
                                          and b.y0 - 3 <= (d.y0 + d.y1) / 2 <= b.y1 + 3 for d in detected)
            unlike = could >= MARGIN_WORDS and borne < 0.3 * could and "long_s" not in reg.get("fixes", [])
            side = b.x0 <= MARGIN_REACH * width or b.x1 >= (1 - MARGIN_REACH) * width
            if empty:              # blank, unless it reads as a column that docTR can't see (a noisy scan)
                blank = (b.y1 - b.y0 >= MARGIN_TALL * height
                         and len(set(re.findall(r"[^\W\d_]{3,}", reg["text"].lower()))) < MARGIN_PROSE)
            else:
                blank = side and unlike and b.x1 - b.x0 < MARGIN_STRIP * column
            if blank:
                _blank(reg, "margin")
                continue
        keep.append(r)
    return keep


def blank_descriptions(placed: list, regions: list[dict], have_words: bool = True) -> list:
    """Picture descriptions blanked, once words are placed.  *placed* are the page's regions with text and their
    lines of words, each ``id`` an index into *regions* (the site JSON's), whose text and status change here.
    Returns the placed regions that keep their text."""
    keep = []
    for r in placed:
        ws = [w for ln in (r.lines or []) for w in ln.words]
        share = (sum(w.source in ("anchor", "gap") for w in ws) / len(ws)   # tokens on a detected box
                 if ws and have_words else None)
        reg = regions[int(r.id)]
        if is_description(r.text, r.label, share):
            _blank(reg, "described")
        else:
            keep.append(r)
    return keep


def doubts(text: str, placed: int, anchored: int, detected: int) -> list[str]:
    """Flags for a region docTR reads differently (no text changes): ``disagrees``, under 30% of its *placed* words
    (8+) are *anchored* on a detected word that reads the same; ``short``, 20+ words *detected* inside it and under
    half as many in its text."""
    out = []
    if placed >= 8 and anchored < 0.3 * placed:
        out.append("disagrees")
    if detected >= 20 and len(text.split()) < 0.5 * detected:
        out.append("short")
    return out
