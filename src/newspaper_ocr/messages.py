"""What a model wrote about the image instead of reading it: the one place that says what such a message is.

Given a tiny, blank or blurry crop, VLMs answer about the image rather than
transcribing it: "The image provided is too blurry to accurately recognize any
text.", "Therefore, no text can be extracted from this image.", "I'm sorry, but
I can't read the text in this image."  On NewsBench (15 pages) gemini-3.5-flash-lite
wrote 162 words of this, deepseek-v4.1-flash 355 and gpt-5.6-luna 26 (#36); on
6.3M GLM-OCR boxes from Chronicling America (as-reocr), ~12,000 sentences.

Matching is by list, not by pattern.  The words these sentences use are all
over real newspaper prose ("any case of Catarrh that cannot be cured", "Boston
Transcript", "the image of God", "We are sorry to learn that Mr.", "unable to
recognize the prisoner"), and every pattern tried cut some of it.  The model
sentences, on the other hand, recur word for word, so
:data:`~newspaper_ocr.refusal_sentences.REFUSALS` lists the ones seen in real
output, and a sentence is cut only if it is one of them (compared ignoring case,
spacing and punctuation, except that a ":" ending matches only a ":").

The one pattern: a line that is nothing but a bracketed picture description,
``[Image of a man with a mustache and a suit]`` (an optional trailing ``.``
allowed), is a VLM describing a portrait cut, not reading it (GLM-OCR on the
Dangerous Press, gemma and gemini on NewsBench).  Only a whole line goes: a
bracket inside a sentence, or a line with text after the bracket, stays.  A
whole bracketed line that a paper did print ("[Image of the late Bishop
appears on page 4]") would go too; none turned up in the NewsBench gold or the
Dangerous Press reads checked.  ``[Image: ...]`` is left alone: gemini writes a
picture's printed caption that way ("[Image: Hopkins House, Where Washington
Stayed on First Visit to Providence.]"), so it holds text that is on the page.
``[Illustration of``, ``[Picture of`` and ``[Portrait of`` go only where the word
detector can show they aren't printed: an 1868 paper has "[Picture of coffin,
skull, and cross-bones.]" in a notice.

**Invented questions.** GLM-OCR sometimes writes a reading exercise: "1. What is the purpose of the image? 2. What is
the main theme of the image? 3. ..." or "# 1. What is the purpose of this image?" and an answer. Questions about
pictures are common in print (quizzes, picture puzzles, photographers' adverts, sermons), so only one is a sign:
numbered, and word for word one of :data:`QUESTIONS`. The numbered questions that follow it in order go with it,
whatever they ask, and so does the answer standing right after a question ("The purpose of this image is to ..."). In
10.3M Dangerous Press reads and 11.8M American Stories ones that sentence stood in 129 regions, none of which looked
like print; ~950 other regions had a question naming a picture, photograph or text, nearly all of them print. Without
a number it is left alone.

**Described photographs.**  "The image shows a large, open space with a high ceiling ...": the wording changes from read
to read, so these can't be listed.  They are known by how they start, and by standing in a picture region, so
``check-alto``, which has no labels, leaves them.  Papers print "the illustration shows" and "the picture shows", so
only "image" counts.  All of the 130 or so looked at on Dangerous Press scans were made up, but a printed heading,
lettering or caption can stand on the line above or below, so only the description's own line goes.

**Counting without end.**  On speckle or bare paper GLM-OCR can count ("1. 2. 3. ... 100."), often after an article it
read rightly.  :func:`counted` takes only runs longer than papers print, and :func:`find` only where the word detector
didn't read the numbers.

Two ways in, by what is known about the region:

* :func:`strip_refusals`, from its text alone (the page command, right after reading).  Listed sentences and
  picture-description lines go.
* :func:`find`, from its words as placed, with what the word detector saw (the scheme, ``fix --messages``,
  ``check-alto``).  The same go, but only if the detector did not find them on the page.  Since it can tell, it also
  takes what comes with a message: a sentence that goes on about the image, a list the model ran on with, rules and
  list numbers left over.
"""
from __future__ import annotations

import functools
import re

from newspaper_ocr.labels import PICTURE_LABELS
from newspaper_ocr.refusal_sentences import REFUSALS

_TOKEN = re.compile(r"\S+")
_BREAK = re.compile(r"(?<=[.!?:])(\s+)")
# Not a sentence end: a title, an abbreviation or an initial ("Mr. Smith at No. 4").
_ABBREV = re.compile(
    r"(?:\b(?:Mr|Mrs|Messrs|Dr|Sen|Maj|St|No|Nos|Co|Jr|Sr|Gen|Col|Capt|Lieut|Hon|Rev|Prof|Gov|Mt|Ft|Ave|Bro|Esq|vs|etc)"
    r"|\b[A-Z])\.$")
# A line that is only a picture description: "[Image of a man in a suit]".
_IMAGE_LINE = re.compile(r"^\s*\[\s*image[ \t]+of\b[^\[\]\n]*?[^\W_][^\[\]\n]*\]\s*\.?\s*$",
                         re.IGNORECASE)
# The same, and "[Illustration of", "[Picture of", "[Portrait of": papers print those now and then, so only where the
# word detector can tell (find).
_PICTURE_NOTE = re.compile(r"\[\s*(?:image|illustration|picture|portrait) of\b[^\[\]]*?[^\W_][^\[\]]*\]+\s*\.?",
                           re.IGNORECASE)
_NUMBER = re.compile(r"(\d{1,4})[.)]")
# What a message leaves behind: rules, bullets, list numbers ("1.", "1.1.").
_LEFT = re.compile(r"[-–—*•_.|/#]+|(?:\d{1,2}[.)]){1,3}")
# A list marker that is all a region has left once its item was cut ("1.", "-").
_MARKER = re.compile(r"^\s*(?:[-*•]|\d{1,2}[.)])\s*$")


def normalize(sentence: str) -> str:
    """Lower case, letters and digits only, single spaces."""
    return " ".join(re.sub(r"[^\w\s]", " ", sentence.lower()).split())


def _key(sentence: str) -> tuple[str, bool]:
    # A listed sentence ending in ":" (a preamble: "The text in the image is:")
    # matches only one ending in ":", and the rest only sentences that don't:
    # "The image contains a single line of text: John Smith, grocer" isn't a
    # listed "... text." sentence.
    return normalize(sentence), sentence.rstrip().endswith(":")


_KNOWN = frozenset(_key(s) for s in REFUSALS)


@functools.cache
def known_messages() -> dict:
    """The listed sentences for a word-by-word search: ``keys`` as :func:`_key`
    gives them, the first three words of each (``heads``) and the ``longest``."""
    words = [k.split() for k, _ in _KNOWN]
    return dict(keys=_KNOWN, heads={tuple(w[:3]) for w in words}, longest=max(map(len, words)))


def _sentences(line: str) -> list[tuple[str, str]]:
    """(sentence, the whitespace after it) for each sentence of *line*."""
    parts = _BREAK.split(line)                    # sentence, gap, sentence, gap, ...
    out: list[list[str]] = []
    for k in range(0, len(parts), 2):
        piece, gap = parts[k], parts[k + 1] if k + 1 < len(parts) else ""
        if out and _ABBREV.search(out[-1][0]):
            out[-1][0] += out[-1][1] + piece
            out[-1][1] = gap
        else:
            out.append([piece, gap])
    return [(p, g) for p, g in out]


def is_refusal(sentence: str) -> bool:
    return _key(sentence) in _KNOWN


#: The question that gives an invented exercise away, when it has a list number (as :func:`normalize` leaves it).
QUESTIONS = frozenset({"what is the purpose of the image", "what is the purpose of this image"})
_ITEM_WORDS = 40                                  # an item of the exercise is at most this long
# How its answer goes, right after the question ("The purpose of this image is to provide a clean ...").
_ANSWERS = (("the purpose of this image is ", "the purpose of the image is "), ("it serves as a visual guide ",))
_ASKS = re.compile(r"(what|who|whom|whose|where|when|why|how|which|is|are|does|do|did|can|could|should|would) ")


def _exercise(text: list[str], line=None) -> list[tuple[list[tuple[int, int]], bool]]:
    """Invented exercises in a region's tokens: (first, last + 1) of each question, with its answer, and whether the
    last one is cut off.  *line* gives each token's line in the text, where that is known."""
    def number(i):
        m = _NUMBER.fullmatch(text[i]) if i < len(text) else None
        return int(m[1]) if m else None

    def question(i):                              # where the question of the item numbered at i ends, or 0
        for j in range(i + 1, min(i + 1 + _ITEM_WORDS, len(text))):
            if number(j) is not None:
                return 0
            if re.search(r"\?[\"'”’)\]*]*$", text[j]):
                return j + 1 if _ASKS.match(normalize(" ".join(text[i + 1:j + 1])) + " ") else 0
            if _STOP.search(text[j]):             # a sentence that isn't one: print ("2. Flour, $5. Who buys it?")
                return 0
        return 0

    def cut_off(i):                               # the last item can be ("10. How does the image")
        rest = text[i + 1:]
        return (0 < len(rest) <= 20 and _ASKS.match(normalize(" ".join(rest)) + " ")
                and not any(_STOP.search(t) or _NUMBER.fullmatch(t) for t in rest)
                and (line is None or line[i] == line[-1]))

    def answered(i):                              # past the model's own answer standing at i, if one does
        for says in _ANSWERS:
            j = next((j for j in range(i, min(i + _ITEM_WORDS, len(text))) if _STOP.search(text[j])), None)
            if j is not None and normalize(" ".join(text[i:j + 1])).startswith(says):
                i = j + 1
        return i

    out, i = [], 0
    while i < len(text):
        end = question(i) if number(i) is not None else 0
        if not end or normalize(" ".join(text[i + 1:end])) not in QUESTIONS:
            i += 1
            continue
        start = i - 1 if i and re.fullmatch(r"#{1,6}", text[i - 1]) else i
        n, end, cut = number(i), answered(end), False
        items = [(start, end)]
        while not cut and number(end) == n + 1:
            nxt = question(end)
            if not nxt and cut_off(end):
                nxt, cut = len(text), True
            if not nxt:
                break
            nxt = answered(nxt)
            items.append((end, nxt))
            end, n = nxt, n + 1
        out.append((items, cut))
        i = end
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


_IMAGE_SHOWS = re.compile(r"(?:the|this) image (?:shows|depicts|features)\b")
#: Words the detector finds in the shapes of a photograph now and then: no sign that a description is print.
_SMALL = frozenset({"", "a", "an", "and", "in", "is", "of", "on", "the", "to", "with"})
_CENTURY = re.compile(r"\b(?:1\d|20)th[\s-]+century", re.IGNORECASE)


def _figures(text: str) -> bool:
    """Digits or "$", as an ad's copy has; the model's "from the late 19th century" doesn't count."""
    return any(c == "$" or c.isnumeric() for c in _CENTURY.sub("", text))       # "½" too


def describes_image(text: str) -> bool:
    """Whether *text*, a line in a picture region, is a paragraph that starts "The image shows" and ends as a sentence, in
    sentence case and without digits or "$" (an ad's copy has them)."""
    t = (text or "").strip()
    letters = [c for c in t if c.isalpha()]
    return bool(_IMAGE_SHOWS.match(t.lower()) and len(t.split()) >= 5 and t.endswith(".") and not _ABBREV.search(t)
                and not _figures(t) and sum(c.isupper() for c in letters) <= 0.3 * len(letters))


def strip_refusals(text: str, label: str | None = None) -> tuple[str, int]:
    """Return ``text`` without the listed sentences (and picture-description
    lines and invented exercises), and how many were cut.  In a picture region
    (by its *label*) a line that describes the image goes too.

    Everything else stays as read, including the whitespace between the
    sentences that remain (a table's tabs)."""
    if not text:
        return text, 0
    whole, out, cut, told = text, [], 0, 0
    lines = [n for n, ln in enumerate(text.split("\n")) for _ in ln.split()]
    if exercises := [span for items, _ in _exercise(text.split(), lines) for span in items]:
        text = drop_tokens(text, {k for i, j in exercises for k in range(i, j)})
        cut = len(exercises)
    for line in text.split("\n"):
        if _IMAGE_LINE.match(line):
            cut += 1
            continue
        if label in PICTURE_LABELS and describes_image(line):
            told += 1
            continue
        parts = _sentences(line)
        kept = [(p, g) for p, g in parts if not is_refusal(p)]
        if len(kept) != len(parts):
            cut += len(parts) - len(kept)
            line = "".join(p + g for p, g in kept).rstrip(" ")
            if not line.strip():
                continue
        out.append(line)
    if not cut + told:
        return whole, 0
    rest = "\n".join(out).strip(" \n\r")        # not tabs: a table's empty first cell
    # an exercise can leave its rules and its own number behind; two different numbers can be a printed list
    if not told and _MARKER.match(rest) or exercises and not told and all(_LEFT.fullmatch(t) for t in rest.split()) and len(
            {t for t in rest.split() if _NUMBER.fullmatch(t)}) <= 1:
        rest = ""
    return rest, cut + told


# --- with the word detector's support ----------------------------------------------------------------------------

# How the model goes on once it has written a message ("It appears to be a grayscale photograph of ...").
_MORE = re.compile(r"(it appears (to be|this|that)|due to the |"
                   r"(the|this) (image|text|document|content|background)( of the (image|text)| content| provided)? "
                   r"(is|are|appears?|seems?|should|contains?|shows?|has|does|cannot) |"
                   r"the purpose of (the|this) image is |it serves as a visual |"
                   r"therefore |there (is|are) no |without clear |however the (text|image) |if there is )")
_STOP = re.compile(r"[.!?:][\"'”’)\]*]*$")


def _counting(toks: list, text: list[str]) -> list[tuple[int, int]]:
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


#: A number of a run, with the marks GLM puts around it.
_COUNTED = re.compile(r"[(\[]?(\d{1,5})[.,)\]:;]*")
_MARKS = re.compile(r"[^\w$£¢#%]+")
#: Numbers in a row that no newspaper prints.  On 15,000 Dangerous Press pages, 35 of the 39 shorter runs were printed
#: (calendars, crosswords, lots in a legal notice, up to 65 numbers); the 29 looked at of the 46 longer ones were all
#: made up, most of exactly 100 or 841 numbers.  So were the 60 looked at of 161 on another 60,000 pages.  The length is what
#: protects small numbers on written pages: a word is anchored only from three characters on, so there docTR never
#: confirms 1 to 99 (page_outputs marks those it read).
RUN_AWAY = 80
#: Numbers at either end of a run searched for one the word detector read: the model can count on from print.
_RUN_ENDS = 10


def counted(words: list[str]) -> list[tuple[int, int]]:
    """Where *words* count up by one for :data:`RUN_AWAY` numbers or more ("1. 2. 3. ..."), with nothing but marks
    between them: (first, last + 1) of each run."""
    nums = [int(m[1]) if (m := _COUNTED.fullmatch(w)) else None for w in words]
    out, i = [], 0
    while i < len(words):
        if nums[i] is None:
            i += 1
            continue
        last, n, j = i, 1, i + 1
        while j < len(words) and (nums[j] == nums[last] + 1 or _MARKS.fullmatch(words[j])):
            if nums[j] is not None:
                last, n = j, n + 1
            j += 1
        if n >= RUN_AWAY:
            out.append((i, last + 1))
        i = last + 1
    return out


_BEFORE_NUMBER = re.compile(r"[(\[]?(?:nos?\.?|[$£¢#])", re.IGNORECASE)


def _runaways(toks: list, text: list[str]) -> list[tuple[int, int]]:
    """The runs of :func:`counted` that the word detector didn't read: at most a tenth of their numbers, and of those of
    three figures or more (on written pages nothing says whether it read the shorter ones); a small gap in a list it did
    read stays.  So does print the model counted on from, and what it counted up to:

    - every number the detector read, and near an end of the run those outside of it too
    - the first number after other print, unless it is 0 or 1 ("Published in 1900. 1901 1902 ..."; "No. 1. 2. 3. ...")
    - the last number, bare, before a word or sign ("... 89 90 DAYS", "... 90 % OFF")"""
    def value(k):
        return m[1] if (m := _COUNTED.fullmatch(text[k])) else ""

    out, before = [], 0                          # before: where the run before this one ends
    for i, j in counted(text):
        at = [k for k in range(i, j) if value(k)]
        seen = [any(w.wc >= 0.995 for w in toks[k].words) for k in at]
        a = max((n + 1 for n in range(_RUN_ENDS) if seen[n]), default=0)
        z = min((n for n in range(len(at) - _RUN_ENDS, len(at)) if seen[n]), default=len(at))
        while a and a < len(at) and seen[a]:           # and on, as far as it read every number
            a += 1
        while a < z < len(at) and seen[z - 1]:
            z -= 1
        tall = [s for k, s in zip(at[a:z], seen[a:z]) if len(value(k)) >= 3]
        if not tall:                                   # a list it read from 100 on: so was what comes before
            tall = [s for k, s in zip(at, seen) if len(value(k)) >= 3]
            tall = tall if len(tall) > _RUN_ENDS else []
        if (sum(tall) > 0.1 * len(tall) or sum(seen[a:z]) > 0.1 * (z - a)
                or len(at) - (z - a) > RUN_AWAY // 2 > z - a):                         # a gap in a list it read
            before = j
            continue
        if not a and i > before and (int(value(i)) > 1 or _BEFORE_NUMBER.fullmatch(text[i - 1])):
            a = 1
        if z == len(at) and text[at[-1]].isdigit() and j < len(text) and (text[j][:1].isalpha() or text[j][:1] in "%¢"):
            z -= 1
        before = j
        cut = [n for n in range(a, z) if not seen[n]]
        for n in cut:                                  # each number with the marks after it, up to one that stays
            end = at[n + 1] if n + 1 < z and not seen[n + 1] else at[n] + 1
            if out and out[-1][1] == at[n]:
                out[-1] = (out[-1][0], end)
            else:
                out.append((at[n], end))
    return out


def _merged(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """*spans* in order, those that overlap made one."""
    out: list[tuple[int, int]] = []
    for i, j in sorted(spans):
        if out and i < out[-1][1]:
            out[-1] = (out[-1][0], max(j, out[-1][1]))
        else:
            out.append((i, j))
    return out


_PROFILE = re.compile(r"<processingStepSettings>\s*Profile \S+ \((\d{4}-\d\d-\d\d[a-z]*)\):([^<]*)")
#: The profile version that first judged :func:`counted` runs while reading.
COUNTING_SINCE = "2026-12-31b"


def counting_judged(alto: str, blocks: list) -> bool:
    """Whether the run that wrote *alto* (its parsed *blocks*) has judged its numbers already.  It knew which of 1 to 99
    the word detector read, and the files don't say, so a list it kept is not to be judged again."""
    m = _PROFILE.search(alto)
    return bool(m and m[1] >= COUNTING_SINCE and not re.search(r"\bmessages=False\b", m[2])
                # it had a detector: without one all words have 0.2, and those merged from an older file 0.3; numbers of
                # one or two figures never get more than 0.8
                and any(w.wc >= 0.45 for b in blocks for t in b.tokens for w in t.words))


def possible(words: list[str]) -> bool:
    """Whether a region of these *words* could hold a message :func:`find` finds: a quick look at the text alone, so
    that the many pages without one needn't be searched.  Never False where :func:`find` would find something."""
    if any(w.startswith("[") for w in words):              # a picture's description
        return True
    if counted(words):
        return True
    norm = normalize(" ".join(words)).split()
    heads = known_messages()["heads"]
    if any(three in heads for three in zip(norm, norm[1:], norm[2:])):
        return True
    text = " ".join(norm)
    return any(q in text for q in QUESTIONS) or bool(_IMAGE_SHOWS.search(text))   # an exercise, a description


def find(toks: list, lines: list | None = None, counting: bool = True,
         tidy: bool = True) -> list[tuple[int, int]]:
    """Where a region with placed words holds the model's messages: (first, last + 1) token of each.  *toks* are its
    tokens (:func:`~newspaper_ocr.page_checks.parse_alto`): their printed ``line`` and their ``words``, each with its
    ``text`` and the word detector's support for it (``wc``).  *lines*, given for a picture region: the line of its
    text each token stands on; there "The image shows ..." is a message too, to the end of its line.  *counting* looks for numbers that run away.  Without *tidy* the marks and numbers beside a message stay, as they do
    beside such a run."""
    known = known_messages()
    text = [t.words[0].full or t.words[0].text for t in toks]
    norm = [normalize(s).split() for s in text]
    ends = [bool(_STOP.search(t.words[-1].text)) for t in toks]

    found: list[tuple[int, int]] = []

    def starts(i):
        return i == 0 or toks[i].line != toks[i - 1].line or ends[i - 1] or not norm[i - 1]

    def unsure(i, j):              # the detector did not find these words on the page
        ws = [w for t in toks[i:j] for w in t.words if normalize(w.text)]
        return sum(w.wc >= 0.995 for w in ws) <= 0.2 * len(ws)

    def again(i):                  # the description just before i, word for word: "[Image of a man] [Image of a man]"
        a, z = found[-1] if found else (0, 0)
        return z == i > a and text[i:i + z - a] == text[a:z]

    def pictured(i):               # where a bracketed picture description starting at i ends, or 0
        # after a heading or a name is fine, inside a sentence ("See the [Image of ...") is not
        if not text[i].startswith("[") or not (starts(i) or text[i][1:2].isupper() and not text[i - 1][:1].islower()
                                               or again(i)):
            return 0
        j = next((j for j in range(i, len(toks)) if "]" in text[j]), None)
        if j is None or not _PICTURE_NOTE.fullmatch(" ".join(text[i:j + 1])) or not unsure(i, j + 1):
            return 0
        # its own line in the text, which the printed lines don't keep: what follows must start afresh
        return 0 if j + 1 < len(toks) and text[j + 1][:1].islower() else j + 1

    def described(i):              # where the line of the text starting at i ends if it is a description, or 0
        if i and lines[i] == lines[i - 1]:
            return 0
        end = next((j for j in range(i, len(toks)) if lines[j] != lines[i]), len(toks))
        seen = {normalize(w.text) for t in toks[i:end] for w in t.words if w.wc >= 0.995}
        return end if seen <= _SMALL and describes_image(" ".join(text[i:end])) else 0

    told: list[tuple[int, int]] = []             # apart from found: nothing around a description goes with it
    # nor around numbers that run away: print often stands before them
    ran = _runaways(toks, text) if counting else []
    past, tidy = dict(ran), tidy and not ran
    i = 0
    while i < len(toks):
        if i in past:
            i = past[i]
            continue
        hit = pictured(i)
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
        if not hit and lines and (end := described(i)):
            told.append((i, end))
            i = end
            continue
        if hit:
            found.append((i, hit))
        i = hit or i + 1
    taken = {k for i, j in found + told + ran for k in range(i, j)}
    for items, cut in _exercise(text):
        gone: list[int] = []
        for i, j in items:                           # up to the first one the detector read on the page
            if not unsure(i, j) or cut and j == len(toks) and any(w.wc >= 0.995 for t in toks[i:j] for w in t.words):
                break
            gone += [k for k in range(i, j) if k not in taken]       # a listed sentence can have had its answer
        for k in gone:
            if found and found[-1][1] == k and k - 1 in gone:
                found[-1] = (found[-1][0], k + 1)
            else:
                found.append((k, k + 1))

    def left_over(k):              # a rule, a bullet or a list number, which came with a message (no number does with
        return (_LEFT.fullmatch(text[k]) and toks[k].words[0].wc < 0.995                          # a description)
                and not (told and re.search(r"\d", text[k])))

    if not found:
        whole = told and all(k in taken or tidy and left_over(k) for k in range(len(toks)))
        return [(0, len(toks))] if whole else _merged(told + ran)
    # the sentences around a message that go on about the image
    taken = {k for i, j in found + told + ran for k in range(i, j)}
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
    # and the lists it ran on with (beside a run they may be print)
    for i, j in _counting(toks, text) if tidy else ():
        if not taken & set(range(i, j)):
            found.append((i, j))
            taken |= set(range(i, j))
    # nothing but rules, bullets and list numbers left: they came with the message (beside a run they may be print)
    if all(k in taken or tidy and left_over(k) for k in range(len(toks))):
        return [(0, len(toks))]
    return _merged(found + told + ran)
