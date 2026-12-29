"""Drop non-Latin text a VLM invented on a Latin-script page.

Given a tiny or blank crop, MinerU2.5 (trained heavily on Chinese documents)
often answers in Chinese: a single ``信`` or ``表``, an exam question, a stock
code.  On 200 pages of 1900-1932 African American newspapers, 130 pages came
back with CJK characters (5,776 in all) from 685 regions, and the papers have
no CJK text at all (issue #30).

GLM-OCR does the same in other scripts, less often: an Arabic or Hebrew line
for a blank box (``النادي الثقافي``, ``א. מ. מ. מ.``), a Tamil, Telugu,
Devanagari, Thai or Tibetan fragment in place of a word ("theிரupper",
"Cutག་ Grove Ave."), a Cyrillic letter, or U+FFFD.  On 500 Dangerous Press
pages (production GLM-OCR) these turned up on about 1 page in 12, and the
papers print none of these scripts.  So the filter treats all of them as
foreign script: CJK, kana, Hangul, Cyrillic, Hebrew, Arabic, the Indic scripts
(Devanagari to Sinhala), Thai, Lao, Tibetan and U+FFFD.

**Greek is not foreign here.**  The Black press prints Greek-letter
fraternities and sororities (ΑΦΑ, ΚΑΨ, ΔΣΘ, ΑΚΑ), so Greek letters are left
alone and counted as neither foreign nor Latin.  Fullwidth punctuation is left
alone too: it stands for a printed ASCII mark, so removing it would lose one.

:func:`drop_foreign_hallucinations` decides from the page's own text whether
the page is Latin-script: whether Latin letters outnumber foreign characters
across all of its regions.  If so, a region whose letters are mostly foreign is
blanked and its status set to ``hallucination``, and stray foreign characters
in the remaining regions are removed.  The original read is kept in
``Region.text_primary``.  A page that is really in another script is left alone.

A Cyrillic letter that looks like a Latin one (``е`` for ``e``, ``о`` for
``o``) inside an otherwise Latin word is the Latin letter misread, so it is
swapped for that letter rather than removed ("nthе" -> "nthe", not "nth").

**Which scripts count as foreign is a setting** (``scripts=`` here,
``Pipeline(foreign_scripts=)``), because some papers do print them: Yiddish
and Hebrew papers, Russian, Arabic and Indic papers, and English pages with an
ad or a notice in one of those scripts.  ``"all"`` (default) is every script
above; ``"cjk"`` is CJK, kana, bopomofo and Hangul only (the filter before the
other scripts were added); ``"none"`` (or None/False) turns script filtering
off.  A collection of names from :data:`SCRIPTS` (``{"cjk", "arabic"}``) picks
scripts one by one.  A script that is not foreign counts as the page's own
letters, like Latin, so on a Yiddish page run with ``"cjk"`` the Hebrew text
is kept and a stray CJK character in it is still removed.  Cyrillic
look-alikes are fixed only when Cyrillic is foreign.

The ``*_cjk_*`` names are kept as aliases of the ``*_foreign_*`` ones; they
cover every foreign script by default.
"""
from __future__ import annotations

import re
import unicodedata

from newspaper_ocr.models import PageLayout

# Ideographs, kana, hangul and CJK punctuation.  Fullwidth forms (U+FF00-FFEF)
# are left out: they include fullwidth Latin letters and digits.
_CJK = re.compile(
    "[\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff]"
)

#: The scripts the filter can treat as foreign, by name, as character ranges:
#: every script a Latin-script newspaper doesn't print (Greek excepted; see above).
SCRIPTS: dict[str, str] = {
    "cjk": ("\u3001-\u303f\u3040-\u30ff\u3100-\u31ff\u3400-\u4dbf\u4e00-\u9fff"
            "\uac00-\ud7af\uf900-\ufaff\u1100-\u11ff"),  # CJK, kana, bopomofo, hangul
    "cyrillic": "\u0400-\u052f",
    "hebrew": "\u0590-\u05ff\ufb1d-\ufb4f",
    "arabic": ("\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff"
               "\ufb50-\ufdff\ufe70-\ufefc"),             # incl. presentation forms
    "indic": "\u0900-\u0dff",                             # Devanagari .. Sinhala
    "thai": "\u0e00-\u0eff",                              # Thai, Lao
    "tibetan": "\u0f00-\u0fff",
    "replacement": "\ufffd",                               # U+FFFD
}
#: Named settings for ``scripts=`` / ``Pipeline(foreign_scripts=)``.
PRESETS: dict[str, frozenset] = {
    "all": frozenset(SCRIPTS),
    "cjk": frozenset({"cjk"}),
    "none": frozenset(),
}
ALL = PRESETS["all"]


def resolve_scripts(spec) -> frozenset:
    """The set of script names a ``scripts=`` / ``foreign_scripts=`` value means.

    ``"all"``, ``"cjk"`` or ``"none"``; None/False for none and True for all;
    a single name from :data:`SCRIPTS`; or a collection of such names (presets
    included, so ``{"cjk", "arabic"}`` or ``["cjk", "replacement"]``).
    """
    if spec is None or spec is False:
        return frozenset()
    if spec is True:
        return ALL
    if isinstance(spec, frozenset) and spec <= ALL:
        return spec
    names = [spec] if isinstance(spec, str) else spec
    try:
        names = [n.lower() for n in names]
        ok = all(n in PRESETS or n in SCRIPTS for n in names)
    except (TypeError, AttributeError):
        ok = False
    if not ok:
        raise ValueError(f"foreign scripts must be 'all', 'cjk', 'none', None/False, or "
                         f"names from {sorted(SCRIPTS)}; got {spec!r}")
    out: set = set()
    for n in names:
        out |= PRESETS[n] if n in PRESETS else {n}
    return frozenset(out)


# Zero-width and bidi controls a VLM writes around RTL/Indic fragments.
_CONTROLS = "\u200b-\u200f\u202a-\u202e\u2066-\u2069"


class _Patterns:
    """Compiled patterns for one set of foreign scripts."""

    def __init__(self, scripts: frozenset):
        self.scripts = scripts
        fore = "".join(SCRIPTS[n] for n in sorted(scripts))
        # Letters of the scripts that aren't foreign count as the page's own.
        own = "".join(SCRIPTS[n] for n in sorted(set(SCRIPTS) - scripts - {"replacement"}))
        self.foreign = re.compile(f"[{fore}]") if fore else None
        self.own = re.compile(f"[A-Za-z\u00c0-\u024f{own}]")
        #: Character ranges of the scripts that aren't foreign (empty for "all").
        self.own_scripts = own
        # A foreign run as a whole: foreign characters, with the spaces and
        # controls between them ("النادي الثقافي" is one run); not across
        # tabs or newlines.
        self.run = (re.compile(
            f"[{_CONTROLS}]*{self.foreign.pattern}(?:[ {_CONTROLS}]*{self.foreign.pattern})*"
            f"[{_CONTROLS}]*") if fore else None)
        self.homoglyphs = "cyrillic" in scripts


_PATTERNS: dict = {}


def patterns(scripts=ALL) -> _Patterns:
    """The compiled patterns for *scripts* (any ``scripts=`` value), cached."""
    key = resolve_scripts(scripts)
    if key not in _PATTERNS:
        _PATTERNS[key] = _Patterns(key)
    return _PATTERNS[key]


_FOREIGN = patterns(ALL).foreign
_LATIN = re.compile("[A-Za-z\u00c0-\u024f]")

# Cyrillic letters drawn like Latin ones, as a VLM puts them inside a Latin word.
_HOMOGLYPHS = str.maketrans(
    "\u0430\u0435\u043e\u0440\u0441\u0443\u0445\u0456\u0458\u0455\u0501\u051b\u051d"
    "\u0410\u0412\u0415\u041a\u041c\u041d\u041e\u0420\u0421\u0422\u0425\u0406\u0408\u0405",
    "aeopcyxijsdqwABEKMHOPCTXIJS",
)
_CYRILLIC_IN_WORD = re.compile(r"\w*[\u0400-\u052f]\w*")
# Greek letters (society names: ΑΦΑ) count as real letters in a region, so a
# stray foreign character next to them can't blank the name.
_GREEK = re.compile("[\u0370-\u03ff\u1f00-\u1fff]")
#: A foreign run (every foreign script): foreign characters with the spaces and
#: zero-width/bidi controls between them; not across tabs or newlines.
FOREIGN_RUN = patterns(ALL).run

#: A region at or above this foreign share of its letters is blanked.
REGION_FOREIGN_MAX = 0.3
REGION_CJK_MAX = REGION_FOREIGN_MAX
#: ...unless it also holds this many different words of 3 or more Latin letters: then there is print in it, which only
#: loses the foreign characters (Dangerous Press: 34 of 2,650 blanked regions had 5 or more real words).
REGION_WORDS_KEPT = 5
_WORD = re.compile("[A-Za-z\u00c0-\u024f]{3,}")
_VOWEL = re.compile("[aeiouy\u00e6\u00f8\u0153\u0131]")                    # looked for without its accent


def _counts(text: str, p: _Patterns) -> tuple[int, int]:
    """Foreign characters and the page's own letters (Latin, and the letters of
    any script that isn't foreign) in *text*."""
    if p.foreign is None:
        return 0, 0
    return len(p.foreign.findall(text)), len(p.own.findall(text))


def _page_counts(layout: PageLayout, p: _Patterns) -> tuple[int, int]:
    """Foreign characters and own letters on the page, counted after fixing
    Cyrillic look-alikes."""
    foreign = latin = 0
    for r in layout.regions:
        c, l = _counts(fix_homoglyphs(r.text or "", p.scripts), p)
        foreign += c
        latin += l
    return foreign, latin


def _page_is_latin(layout: PageLayout, p: _Patterns) -> bool:
    """True if the page has foreign characters and more own letters than them."""
    foreign, latin = _page_counts(layout, p)
    return 0 < foreign < latin


def fix_homoglyphs(text: str, scripts=ALL) -> str:
    """Swap Cyrillic look-alike letters for Latin ones inside words that also
    have Latin letters ("nthе" -> "nthe"); an all-Cyrillic word is untouched.
    Does nothing unless Cyrillic is among the foreign *scripts*."""
    if not text or not patterns(scripts).homoglyphs:
        return text

    def fix(m):
        word = m[0]
        return word.translate(_HOMOGLYPHS) if _LATIN.search(word) else word
    return _CYRILLIC_IN_WORD.sub(fix, text)


def is_mostly_foreign(text: str, region_max: float = REGION_FOREIGN_MAX,
                      scripts=ALL) -> bool:
    """True if foreign script makes up at least *region_max* of the letters in
    *text* (Latin, Greek and non-foreign scripts count as the region's own) and
    there aren't :data:`REGION_WORDS_KEPT` different Latin-script words in it."""
    c, l = _counts(text or "", patterns(scripts))
    l += len(_GREEK.findall(text or ""))
    if not (c > 0 and c >= region_max * (c + l)):
        return False
    words = {w.lower() for w in _WORD.findall(text)}
    return sum(1 for w in words if _VOWEL.search(unicodedata.normalize("NFD", w))) < REGION_WORDS_KEPT


def strip_foreign(text: str, scripts=ALL) -> str:
    """Remove foreign-script characters (after fixing Cyrillic look-alikes),
    collapsing the runs of spaces they leave.  Tabs (table cells) are kept, and
    an ideographic space (U+3000) becomes a space rather than gluing two words.
    With no foreign scripts the text comes back unchanged."""
    p = patterns(scripts)
    if p.run is None or not text:
        return text
    text = p.run.sub("", fix_homoglyphs(text, p.scripts).replace("　", " "))
    return re.sub(r" {2,}", " ", text).strip(" \n\r")


def drop_foreign_hallucinations(layout: PageLayout,
                                region_max: float = REGION_FOREIGN_MAX,
                                scripts=ALL) -> PageLayout:
    """Blank mostly-foreign regions and strip stray foreign characters on a
    Latin-script page (one whose only foreign letters were Cyrillic look-alikes
    just gets those fixed)."""
    p = patterns(scripts)
    if p.foreign is None:
        return layout
    foreign, latin = _page_counts(layout, p)
    if foreign >= latin:
        return layout
    for r in layout.regions:
        if not p.foreign.search(r.text or ""):
            continue
        r.text_primary = r.text_primary or r.text      # keep an earlier raw read (a loop's, a fallback's)
        if is_mostly_foreign(fix_homoglyphs(r.text, p.scripts), region_max, p.scripts):
            r.text, r.status = "", "hallucination"
        else:
            r.text = strip_foreign(r.text, p.scripts)
    return layout


def stray_foreign_regions(layout: PageLayout,
                          region_max: float = REGION_FOREIGN_MAX,
                          scripts=ALL) -> list:
    """Regions of a Latin-script page with a few foreign characters in English text.

    These aren't invented regions but a single word swapped for a foreign one:
    GLM-OCR writes the translation of a printed word ("Steam船 are on the way"
    for "Steamers are on the way", "quiet and 甜菜 market" for "steady"), or a
    fragment of another script in its place ("theிரupper", "Cutག་ Grove"). On
    1.6M Chronicling America articles that was 4,416 boxes with CJK; stripping
    loses the word, so the pipeline reads these regions again (as-reocr). A
    region whose only foreign letters are Cyrillic look-alikes (fixed in place)
    isn't listed.
    """
    p = patterns(scripts)
    if p.foreign is None or not _page_is_latin(layout, p):
        return []
    out = []
    for r in layout.regions:
        text = fix_homoglyphs(r.text or "", p.scripts)
        if p.foreign.search(text) and not is_mostly_foreign(text, region_max, p.scripts):
            out.append(r)
    return out


# Old names, from when the filter covered CJK only (same keyword arguments).
def is_mostly_cjk(text: str, region_cjk_max: float = REGION_CJK_MAX) -> bool:
    return is_mostly_foreign(text, region_cjk_max)


strip_cjk = strip_foreign


def drop_cjk_hallucinations(layout: PageLayout,
                            region_cjk_max: float = REGION_CJK_MAX) -> PageLayout:
    return drop_foreign_hallucinations(layout, region_cjk_max)


def stray_cjk_regions(layout: PageLayout, region_cjk_max: float = REGION_CJK_MAX) -> list:
    return stray_foreign_regions(layout, region_cjk_max)
