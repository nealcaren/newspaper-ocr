"""Turn VLM markup (HTML tables, LaTeX, Markdown) into plain newspaper text.

Document VLMs — MinerU2.5 above all — answer in the markup they were trained to
emit: tables as ``<table><tr><td>…``, anything math-like as ``\\( … \\)``, and
Markdown hard breaks, headings, bold and italics.  On a newspaper that markup is noise, so
:func:`to_plain` strips it by default (``Pipeline(markup="raw")`` keeps it).

What it handles, all seen in real MinerU output:

*HTML tables* (box scores, stock tables, mastheads) become one line per row
with tab-separated cells; other known tags are dropped and entities unescaped.
Text that merely contains ``<`` is left alone.

*LaTeX* spans are flattened: ``\\$`` → ``$``, ``\\frac{1}{2}`` → ``½``,
``\\left``/``\\right``/``\\mathrm`` wrappers and braces removed.  MinerU also
reads a printed dollar sign as an opening ``\\(`` with no closing ``\\)``; a
lone opener becomes ``$`` again.

GLM-OCR writes math as ``$...$`` instead (``$10\\frac{1}{2}$``), and fractions as
``\\frac12`` or ``N^{1/2}``; a ``$`` span is treated as math only if it holds a
LaTeX command or a ``^{``/``_{`` group, since printed dollar signs are far commoner.

*Markdown* pipe tables become one line per row with tab-separated cells, like
HTML tables.  Hard breaks (two trailing spaces), ``#`` headings, ``**bold**``,
``***bold italic***``, ``__bold__`` and ``*italic*`` markers are removed.  The
asterisks newspapers print stay: a footnote's or a timetable's ("*Daily"), a
"* * *" divider, a lone one, a "*,*", and any the model escaped as print (``\\*``, kept so).  The
exception is "**" or "***" run between two news items: the model writes bold the
same way, so those go, and a space keeps the items apart.

There is one set of rules, for the page command, the profiles, ``ndnp`` and
``fix --plain`` alike.

*Code fences*: GLM-OCR (above all on an empty or picture-only crop) wraps its
answer in ```` ```markdown ```` … ```` ``` ```` and answers an empty crop with
nothing but the fence (issue #75).  A line that is only a fence (three
or more backticks, optionally a language tag) is dropped, the content between fences
kept; backticks inside a line of text are left alone.  The recognizers that read
with GLM-OCR or a server do this themselves (:func:`strip_code_fences`), so under
``markup="raw"`` too: a fence wraps the read, it isn't markup of anything printed.
"""
from __future__ import annotations

import re
from html.parser import HTMLParser

MODES = ("plain", "raw")

# A line that is only a Markdown code fence: three or more backticks plus an
# optional language tag written right after them ("```markdown", or "``` markdown").
# "``` NEWS" (a space, then another word) isn't a fence line; a trailing "\r" (CRLF text) is.
_FENCE_LINE = re.compile(r"^[ \t]*`{3,}(?:[A-Za-z0-9_+.-]*|[ \t]+(?:markdown|md|text|html|latex))[ \t\r]*$", re.I)


def strip_code_fences(text: str) -> str:
    """Drop lines that are only a Markdown code fence (```` ``` ```` or
    ```` ```markdown ````), keeping what lies between them.  A fence-only read
    (GLM-OCR's answer to an empty crop) becomes ``""``; backticks inside a line
    of text are left alone."""
    if not text or "```" not in text:
        return text
    lines = text.split("\n")
    kept = [ln for ln in lines if not _FENCE_LINE.match(ln)]
    if len(kept) == len(lines):
        return text
    return "\n".join(kept).strip("\r\n")

# Tags VLMs emit. Only text containing one of these is treated as HTML.
_TAG_NAMES = r"(?:table|thead|tbody|tfoot|tr|td|th|br|p|div|span|sup|sub|b|i|u|em|strong|caption|h[1-6])\b"
_HTML_TAG = re.compile(rf"</?{_TAG_NAMES}[^>]*>", re.IGNORECASE)
#: One cut off at the text's end ("<td", "</", "<td colspan=").  "Children < 12 free" is print.
_CUT_TAG = re.compile(rf"</?(?:[a-z][a-z0-9]*|{_TAG_NAMES}[^<>]*)?$", re.IGNORECASE)
#: A "<" that opens no tag; HTMLParser fails on "<![illegible]>".
_PRINTED_LT = re.compile(r"<(?!/?[a-z]|!--)", re.IGNORECASE)
_CELL_END = {"td", "th"}
_LINE_END = {"tr", "br", "p", "div", "caption", "h1", "h2", "h3", "h4", "h5", "h6"}


_LAST_WORD = re.compile(r"[^\W_]+\Z")
#: Beginnings of names written with a capital inside ("**Mc**Donald").
_NAME_STARTS = {"mc", "mac", "da", "de", "del", "des", "dos", "della", "di", "du", "la", "le", "van", "von", "fitz"}


def _glued(left: str, right: str) -> bool:
    """Whether two words run together once the markup between them goes: "**Sunday**Rev." is "Sunday Rev.", but
    "**T**he" and "**Mc**Donald" are one word."""
    m = _LAST_WORD.search(left)
    if not m or not right[:1].isupper():
        return False
    word = m[0]
    follows = right[1:2].islower()
    if word.isdigit() and len(word) < 2:                                    # "**1**The council"
        return follows
    if len(word) < 2 or word.lower() in _NAME_STARTS:
        return False
    if len(word) <= 3:                                                      # "**Th**E", "**Ph**D", "**SUN**Day"
        return follows and not word.isupper()
    return not word[-1].isupper() or follows


#: Written closed up: degrees and initials ("B.Sc.", "Ph.D.", "J.B. Hill"), "e.g." and "p.m."; left and right of the mark.
_CLOSED_UP = ((re.compile(r"(?<!\w)(?:[A-Z]|LL|Ph|Litt)\.\Z"), re.compile(r"(?:Sc|Ed|Litt|Ph|[A-Z])\b")),
              (re.compile(r"(?<!\w)[ei]\.\Z"), re.compile(r"[ge]\b")),
              (re.compile(r"(?<!\w)[ap]\.\Z"), re.compile(r"m\b")))
#: A timetable's line for its marks ("***Daily except Sunday."): the marks beside its times are print.
_LEGEND = re.compile(r"(?mi)^[ \t]*\*+[ \t]*(?:daily|except|sundays?|saturdays?|weekdays?|week days?|runs?|stops?|meals?"
                     r"|flag|connects?)\b")


def _next_item(left: str, right: str) -> bool:
    """Whether stars between *left* and *right* stood between two items, as papers print them: after a sentence's end
    ("us.***Miss", "N. J.***Mrs.", "Alexander.***I", "church.***11 a. m.").  Not in a degree ("B.***Sc.") or a number
    ("3.***50")."""
    end = re.search(r"(\w?)[.,;:!?][\"”’)]*\Z", left)
    new = re.match(r"(?:[\"“‘(]?([^\W_])|'[A-Z])", right)
    if not end or not new or (new[1] or "").isdigit() and not end[1].isalpha():
        return False
    return not any(a.search(left) and b.match(right) for a, b in _CLOSED_UP)


def _whole_words(left: str, right: str) -> bool:
    return bool(re.search(r"[^\W\d_]{3}\Z", left) and re.match(r"[^\W\d_]{3}", right))


def _unwrap(rx: re.Pattern | str, text: str, items: bool = False) -> str:
    """*text* with each match of *rx* replaced by its group 1, and a space where that would glue two words (*items*:
    or two items, :func:`_next_item`)."""
    def joins(left, right, rest, words):
        left = left[-40:]
        return " " if _glued(left, right) or items and (_next_item(left, (right[:12] + rest)[:12]) or
                                                        words and _whole_words(left, right)) else ""

    def rep(m):
        before = m.string[max(0, m.start() - 200):m.start()].rstrip("*_}")
        after = m.string[m.end():m.end() + 12]
        # "These***lands***the", "***from their eyes***neither": the marks stand between words; in "***Sun***day" they
        # open before one
        words = before[-1:].isalpha() or " " in m[1]
        return joins(before, m[1], after, words) + m[1] + joins(m[1], after, "", words)
    return re.sub(rx, rep, text)


class _TextExtractor(HTMLParser):
    """Collect text, emitting a tab after each cell and a newline after each row."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag == "br":
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in _CELL_END:
            self.parts.append("\t")
        elif tag in _LINE_END:
            self.parts.append("\n")

    def handle_data(self, data):
        if _glued("".join(self.parts[-4:])[-40:], data[:2]):       # "<b>Sunday</b>Rev."
            self.parts.append(" ")
        self.parts.append(data)


def strip_html(text: str) -> str:
    """Strip HTML tags (tables to tab-separated rows); other text is untouched."""
    return _strip_html(text) if _HTML_TAG.search(text) else text


def _strip_html(text: str) -> str:
    # A region cut off mid-tag (e.g. by repetition truncation) ends in "<td".
    text = _PRINTED_LT.sub("&lt;", _CUT_TAG.sub("", text))
    parser = _TextExtractor()
    parser.feed(text)
    parser.close()
    out = "".join(parser.parts)
    # Trailing cell tabs and blank rows left by the row/cell markers.
    lines = [ln.rstrip("\t ").replace("\t\t", "\t") for ln in out.split("\n")]
    return "\n".join(ln for ln in lines if ln.strip())


# Superscript digit pairs MinerU writes for printed fractions, e.g. "4\(^{12}\)".
_FRACTIONS = {"12": "½", "14": "¼", "34": "¾", "13": "⅓", "23": "⅔", "18": "⅛"}
# Where the fraction is explicit (\frac, ^{a/b}, <sup>a/b</sup>), more glyphs are
# safe; an inferred superscript pair ("4^{12}") keeps to the six above, since
# "x^{15}" is a power far more often than ⅕.
_EXPLICIT_FRACTIONS = {**_FRACTIONS, "38": "⅜", "58": "⅝", "78": "⅞", "15": "⅕", "25": "⅖",
                       "35": "⅗", "45": "⅘", "16": "⅙", "56": "⅚"}
_SYMBOLS = {
    r"\therefore": "∴", r"\circ": "°", r"\times": "×", r"\cdot": "·",
    r"\prime": "′", r"\pm": "±", r"\div": "÷", r"\lbrack": "[", r"\rbrack": "]",
    r"\%": "%", r"\$": "$", r"\&": "&", r"\#": "#", r"\_": "_",
}
_MATH_SPAN = re.compile(r"\\\((.*?)\\\)|\\\[(.*?)\\\]", re.DOTALL)
_FRAC = re.compile(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}")
_WRAPPER = re.compile(r"\\(?:mathrm|text|textbf|mathbf|operatorname|mathit)\s*\{([^{}]*)\}")
# GLM-OCR's reading of the "@" between two prices ("$4.80@7.10", "15@16c", Richmond Planet 1910 and 1912): a circled
# mark right after the first price, holding either the second one ("$4.80$\textcircled{7.10}$") or a digit that is the
# "@" itself, the second price after it ("15$\textcircled{6}$ 16c").
# "@" in 132 of the 144 marks on ten Dangerous Press pages, 1900-1921, checked on the scans.
_AT = re.compile(r"(?<![\d.,])\\?(\$?\d[\d,]*(?:\.\d+)?(?:[½¼¾⅛⅜⅝⅞%]|[ac]\.?)?)( ?)"
                 r"\$ *\\textcircled *\{ *(\d[\d,]*(?:\.\d+)?) *\} *\$"
                 r"( ?(?=(?:\$ ?)?\d))?")
# A line of futures: one price per column, a stray mark between ("Nov. 21½ $\textcircled{2}$ 21½ $\textcircled{2}$ 21½").
_FUTURES = re.compile(r"\b(?-i:(?=[A-Z]))(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sept?(?:ember)?"
                      r"|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\b"
                      r"(?:[\d .:%½¼¾⅛⅜⅝⅞]|\$ ?\\textcircled ?\{\d\} ?\$)*\Z", re.I)
_SUPER_PAIR = re.compile(r"\^(?:\{\s*(\d)\s*(\d)\s*\}|(\d)(\d)(?![\d}]))")
# "N^{1/2}", "_{1/4}", "\frac12": fraction forms GLM-OCR writes inline.
_SUPER_SLASH = re.compile(r"[\^_]\s*\{\s*(\d)\s*/\s*(\d+)\s*\}")
# "$ _{1/4} $": a span holding nothing but such a fraction, spaces and all (land descriptions: "s e $ _{1/4} $").
_FRACTION_SPAN = re.compile(r"\s*[\^_]\s*\{\s*\d\s*/\s*\d+\s*\}\s*")
_FRAC_BARE = re.compile(r"\\[dt]?frac\s*(\d)(\d)(?!\d)")
# GLM-OCR wraps math in $...$; printed dollar signs are far commoner, so only a
# span with a LaTeX command or a ^{ / _{ group in it (and no plain words) is math.
_SUP_FRAC = re.compile(r"<sup>\s*(\d)\s*/\s*(\d+)\s*</sup>", re.I)
_LATEXY = re.compile(r"\\[a-zA-Z]|[\^_]\s*\{")


def _at(m: re.Match) -> str:
    """"@" where a circled mark stands for it (see _AT); a space where it can't be told, so no two numbers become one."""
    first, space, inside, gap = m.groups()
    text, after = m.string, m.string[m.end():]
    priced, first = first.startswith("$"), first.replace("$", "\\$")       # escaped: it opens no math
    line = text.rfind("\n", 0, m.start()) + 1
    if not (re.fullmatch(r"1[5-9]\d\d", first)                              # "in 1914 (1) 3 persons": a footnote
            or not priced and re.search(r"\d-\Z", text[line:m.start()])       # "9 11-16"
            or _FUTURES.search(text[line:m.start(2)])):
        second = re.match(r"\$|\d*\.\d", after) and not _AT.match(after)     # not the next pair's first price
        if gap is not None and len(inside) == 1 and (second or not priced):
            return f"{first}{space}@{space}"                                # "15@16c": the digit was the "@"
        if priced and not after[:1].isalpha():
            return f"{first}{space}@{space}{inside}{' ' if gap is not None else ''}"
    return f"{first} {inside}{' ' if gap is not None else ''}"


def _fraction(a: str, b: str) -> str:
    return _EXPLICIT_FRACTIONS.get(a.strip() + b.strip(), f"{a.strip()}/{b.strip()}")


def _frac_sub(rx: re.Pattern, text: str) -> str:
    """Replace explicit fractions with their glyph; one without a glyph right
    after a whole number gets a space ("10\\frac{1}{16}" -> "10 1/16", not
    "101/16")."""
    def rep(m):
        f = _fraction(m[1], m[2])
        return " " + f if "/" in f and m.start() > 0 and m.string[m.start() - 1].isdigit() else f
    return rx.sub(rep, text)


def _bare_fractions(text: str) -> str:
    """Fractions written as LaTeX outside any math span."""
    for rx in (_FRAC, _FRAC_BARE, _SUPER_SLASH):
        text = _frac_sub(rx, text)
    return text


def _flatten_math(body: str) -> str:
    # Explicit fractions first, braced ones included: the generic cleanup below
    # would strip "\\frac" from "\\frac12" and leave "12", and unwrapping
    # "9\\frac{7}{8}" falls back to "97/8".
    body = _bare_fractions(body)
    for cmd, sym in _SYMBOLS.items():
        body = body.replace(cmd, sym)
    body = re.sub(r"\\(?:left|right)\b\s*", "", body)
    body = _WRAPPER.sub(r"\1", body)
    # Unwrap brace groups that aren't fraction arguments, innermost first, so
    # nested fractions reduce to the simple form _FRAC matches.
    prev = None
    while prev != body:
        prev = body
        body = re.sub(r"(?<![}a-z])\{([^{}]*)\}", r"\1", body)
    body = _frac_sub(_FRAC, body)          # fractions whose arguments were nested
    body = _SUPER_PAIR.sub(lambda m: _FRACTIONS.get((m[1] or m[3]) + (m[2] or m[4]), m[0]), body)
    body = re.sub(r"\^\s*(?=[°′])", "", body)  # "32^{\circ}" -> "32°"
    body = re.sub(r"\\[a-zA-Z]+\s*", "", body)  # anything else unknown
    body = body.replace("{", "").replace("}", "")
    body = re.sub(r"\s+", " ", body).strip()
    return re.sub(r"\$ (?=\d)", "$", body)  # "\$ 25,000" -> "$25,000"


def _strip_latex(text: str) -> str:
    text = _MATH_SPAN.sub(lambda m: _flatten_math(m[1] if m[1] is not None else m[2]),
                          text)
    # MinerU drops the space after a closing "\)": "$25,000in Three Months".
    text = re.sub(r"(\$[\d,.]+)(?=[A-Za-z])", r"\1 ", text)
    # Leftover openers had no closer: MinerU's reading of a printed "$".
    return re.sub(r"\\\(\s*", "$", text)


_PLAIN_WORD = re.compile(r"(?<![\\A-Za-z])[A-Za-z]{2,}")


def _is_math(body: str) -> bool:
    """A $...$ span is math only with LaTeX in it and no plain words outside
    commands: "$1\\frac{1}{2} to $" is a price, a fraction and a price."""
    if not _LATEXY.search(body) or body != body.strip():
        return False
    bare = re.sub(r"\\[a-zA-Z]+|\{[^{}]*\}", " ", body)
    return not _PLAIN_WORD.search(bare)


def _strip_dollar_latex(text: str) -> str:
    """GLM-OCR's $...$ math, then bare fractions. A $ that doesn't open a math
    span stays a dollar sign and doesn't use up the next $ either."""
    def dollar(start):                    # next unescaped "$"
        while (k := text.find("$", start)) > 0 and text[k - 1] == "\\":
            start = k + 1
        return k

    out, i = [], 0
    while True:
        j = dollar(i)
        if j < 0:
            out.append(text[i:])
            break
        k = dollar(j + 1)
        nl = text.find("\n", j + 1)
        # A "$" right before a digit is the next price's sign ("$1\\frac12-$2"):
        # the span is a price range, not math.
        if (k < 0 or (0 <= nl < k) or k - j > 81 or text[k + 1:k + 2].isdigit()
                or not (_is_math(text[j + 1:k]) or _FRACTION_SPAN.fullmatch(text[j + 1:k]))):
            out.append(text[i:j + 1])
            i = j + 1
            continue
        out.append(text[i:j] + _flatten_math(text[j + 1:k]))
        i = k + 1
    return _bare_fractions("".join(out)).replace("\\$", "$")   # an escaped "\\$" is a dollar sign


_MD_ROW = re.compile(r"^\s*\|.*\|\s*$")
_MD_RULE_CELL = re.compile(r"^\s*:?-{3,}:?\s*$")


def _md_cells(line: str) -> list[str]:
    """Cells of a |-row: exactly one outer pipe stripped per side, so an empty
    first or last cell keeps its place."""
    s = line.strip()
    s = s[1:] if s.startswith("|") else s
    s = s[:-1] if s.endswith("|") else s
    return [c.strip() for c in s.split("|")]


def _is_md_rule(line: str, header: str | None) -> bool:
    """A |---|---| rule (pipes required) with as many cells as the row above it."""
    if "|" not in line or header is None or not _MD_ROW.match(header):
        return False
    cells = _md_cells(line)
    return all(_MD_RULE_CELL.match(c) for c in cells) and len(cells) == len(_md_cells(header))


def _strip_md_tables(text: str) -> str:
    """Markdown pipe tables (timetables, returns, price lists) to one line per
    row with tab-separated cells, as HTML tables are. A table is a |-row, a
    |---| rule with the same number of cells, and the |-rows after it; a bare
    "-----" divider or a stray "|" in text is left alone."""
    lines = text.split("\n")
    out, i = [], 0
    while i < len(lines):
        if i + 1 < len(lines) and _MD_ROW.match(lines[i]) and _is_md_rule(lines[i + 1], lines[i]):
            rows = [lines[i]]
            j = i + 2
            while j < len(lines) and _MD_ROW.match(lines[j]):
                rows.append(lines[j])
                j += 1
            for ln in rows:
                cells = _md_cells(ln)
                if any(cells):
                    out.append("\t".join(cells).rstrip("\t "))
            i = j
        else:
            out.append(lines[i])
            i += 1
    return "\n".join(out)


def _between(m: re.Match) -> str:
    """A space for an unpaired "**" that keeps two words, or a price and a word, apart; else the mark as it is."""
    word = re.search(r"\S*\Z", m.string[max(0, m.start() - 80):m.start()])[0]
    if word[-1:].isdigit() and not re.fullmatch(r"\$[\d.,]+", word):
        return m[0]
    return " " if _glued(word[-40:], m.string[m.end():m.end() + 2]) else m[0]


#: Stands for an escaped star ("\\*") while the markdown goes: a private-use character no read has.
_STAR = "\ue02a"


def _strip_markdown(text: str) -> str:
    text = re.sub(r"[ \t]+\n", "\n", text)            # hard breaks / trailing space
    # headings, every marker at once ("# # News"); after one marker a "#" before a number is print ("# #1 TEAM",
    # "# # 12 Main St."), and so is a line of only "#"s
    text = re.sub(r"(?m)^(?:#{1,6}[ \t]+)+(?=[^#\s]|#[^#\s])",
                  lambda m: "# " if len(m[0].split()) > 1 and m.string[m.end():].lstrip("*_")[:1].isdigit() else "", text)
    # '"**Hello**" he said': bold just inside a quotation, before its closing "**" is taken for the next opening one
    text = re.sub(r"""(?m)((?:^|(?<=[\s(]))")\*\*([^\s*"](?:[^*"\n]*[^\s*"])?)\*\*(?=["\s.,;:!?]|$)""", r"\1\2", text)
    # "her.**Frank": GLM's separator between items, glued between a sentence's end and the next: a space (first, so
    # bold pairing doesn't take two separators for the ends of a bold run)
    # (four stars, a closing single quote and a small letter too: "slowly.****Mr.", "there.'**Mr.", "Tamaqua.**spending")
    # (beside a timetable's legend only that form, as those marks are print)
    legend = _LEGEND.search(text.replace(_STAR, "*"))
    text = re.sub(r"(?<=[.,;:!?\"”’)])\*\*(?=[\"“‘(A-Z])" if legend else
                  r"(?:(?<=[.,;:!?\"”’)])|(?<=[.,;:!?]'))(?<!\*)(?:\*\*){1,2}(?=[\"“‘(A-Z])"
                  r"|(?<=[^\W\d_]{3}[.,;:!?])\*\*(?=[a-z]{3})", " ", text)
    # bold italic and bold on one line, never opening or closing on another "*" ("***" dividers stay)
    text = _unwrap(r"\*\*\*([^\s*](?:[^\n]*?[^\s*])?)\*\*\*", text, items=True)
    # an unpaired one between items, before the bold rule takes two of its stars ("N. J.***Mrs. Brown")
    if not legend:
        text = re.sub(r"(?<=[.,;:!?\"”’)'])\*\*\*(?=[\"“‘(A-Z])", lambda m: " " if _next_item(
            m.string[max(0, m.start() - 40):m.start()], m.string[m.end():m.end() + 12]) else m[0], text)
    text = _unwrap(r"\*\*([^\s*](?:[^\n]*?[^\s*])?)\*\*", text)
    # an unpaired "**" GLM writes between items ("her.**Frank", ". **Mrs. Walker"); not where the text also has
    # single "*" marks, a timetable's or a table's footnotes ("*Daily. **Daily except Sunday.")
    if not re.search(r"(?<!\*)\*(?!\*)", text.replace(_STAR, "*")):
        # between two words ("again**Hon. John", "$58.00**Mr."), not a timetable's mark ("8:30**Daily")
        text = re.sub(r"(?:(?<=[A-Za-z])|(?<=\d))\*\*(?=[A-Z])", _between, text)
        text = re.sub(r"(?<![*\w])\*\*(?=[\"“‘(A-Za-z])|(?<=[A-Za-z.,;:!?])\*\*(?![*\w])", "", text)
    text = re.sub(r"(?<!\w)__([^\s_](?:.*?[^\s_])?)__(?!\w)", r"\1", text)   # bold, underscores (not a form's ____)
    # italic: *word* or *a phrase* on one line (a lone "*" before a space, a footnote mark, stays)
    # (with a word in it: "*,*" is an asterism)
    return _unwrap(r"(?<![*\w])\*(?=[^*\n]*\w)([^\s*](?:[^*\n]*?[^\s*])?)\*(?![*\w])", text, items=True)


#: A price of whole dollars, or with cents in fives: "$100", "$1.00", "200.00".  "$.22 ½" and "$1.12 ½" are one price.
_WHOLE_PRICE = re.compile(r"(?:\$ ?\d[\d,]*|(?<![\d.,])\d[\d,]*\.\d[05])\Z")
_MEASURE = re.compile(r" ?(?:carats?|k(?:ara)?ts?|gals?|gallons?|cords?|pts?|pints?|qts?|quarts?|miles?|lbs?|pounds?|doz|dozen"
                      r"|oz|ounces?)\b", re.I)


def _next_measure(text: str, number_end: int, fraction_end: int) -> bool:
    """Whether the fraction after a number starts the next line of a price list ("$100 ½ Carats", "$1.00 ½ Gal."): a
    measure follows, and the number is a price, or is too large for it ("75 ¾ Carats", "200 ½ Pts.")."""
    measure = _MEASURE.match(text, fraction_end)
    if not measure:
        return False
    before = text[max(0, number_end - 20):number_end]
    if _WHOLE_PRICE.search(before):
        return True
    number = re.search(r"(?<![\d.,$])\d+\Z", before)
    least = 20 if measure[0].lower().startswith(" carat") else 100 if measure[0].startswith(" Pt") else None
    return bool(number and least and int(number[0]) >= least)


#: What GLM-OCR answers for a box with nothing in it but a line or a margin.
_ONLY_RULE = re.compile(r"\s*-{3,}(?:\s+-{3,})*\s*")


def to_plain(text: str) -> str:
    """Return *text* with HTML, LaTeX and Markdown markup removed (see the module docstring)."""
    if not text:
        return text
    text = strip_code_fences(text)
    if _ONLY_RULE.fullmatch(text):
        return ""
    text = _SUP_FRAC.sub(lambda m: _fraction(m[1], m[2]), text)   # "nw<sup>1/2</sup>" -> "nw½"
    text = strip_html(text)
    if "\\textcircled" in text:
        text = _AT.sub(_at, text)
    if "\\(" in text or "\\[" in text:
        text = _strip_latex(text)
    if "$" in text:                                  # "$ \\frac{1}{2} $": math with spaces inside its dollars
        text = re.sub(r"\$[ \t]+([^$\n]{1,80}?)[ \t]+\$", lambda m: "$" + m[1] + "$" if _LATEXY.search(m[1]) else m[0],
                      text)
    if "$$" in text:                                 # display math: $$...$$ as one span
        text = re.sub(r"\$\$(.+?)\$\$", lambda m: _flatten_math(m[1]) if _LATEXY.search(m[1]) else m[0], text,
                      flags=re.DOTALL)
    if "\\" in text or "^{" in text or "_{" in text:
        text = _strip_dollar_latex(text)
        text = _unwrap(_WRAPPER, text)               # \textbf{BOLD} outside math
    if "|" in text:
        text = _strip_md_tables(text)
    # Not tabs: a table's empty first cell keeps its column.
    text = text.replace("\\*", _STAR)                # an escaped star is print: out of the rules' sight
    text = _strip_markdown(text).replace(_STAR, "\\*")   # still escaped, so a second pass keeps it too
    # "811 ½": a fraction after its number is part of it
    text = re.sub(r"(\d) ([½⅓⅔¼¾⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞])(?!\w)",
                  lambda m: m[0] if _next_measure(m.string, m.end(1), m.end()) else m[1] + m[2], text)
    return text.strip(" \n\r")
