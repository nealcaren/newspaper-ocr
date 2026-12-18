"""Pathological-repetition detection for VLM recognizer output.

Vision-language models occasionally fall into a loop and emit the same phrase
over and over instead of stopping.  The detection here mirrors the production
GLM-OCR pipeline (reference tag ``2025-03-07-col-fix``): windows are slid across
the *whole* text at every offset and counted with ``str.count``, rather than only
checking patterns anchored at the start of the text.

Both passes are O(n^2) in the length of a region's text, but ``str.count`` runs
in C and a region tops out at a few thousand characters, so the cost is
immaterial next to the VLM call that produced the text.
"""
from __future__ import annotations

from newspaper_ocr.markup import strip_html

# Production defaults (ocr_pipeline.py, tag 2025-03-07-col-fix).
MIN_LEN = 20
MIN_REPS = 5

# A runaway loop is one that runs to the end of the read: a unit of at most
# LOOP_MAX_UNIT characters repeated at least LOOP_MIN_REPS times, spanning at
# least LOOP_MIN_CHARS.  Repeated phrases earlier in the text (tax-sale lists,
# timetables) are real content and don't count (issue #35).
LOOP_MAX_UNIT = 200
LOOP_MIN_REPS = 6
LOOP_MIN_CHARS = 120


def _most_repeated(text: str, min_len: int) -> tuple[str | None, int]:
    """Return the most frequently occurring ``min_len``-char window and its count.

    Windows are tried at *every* offset, not just multiples of ``min_len``.  The
    stride matters for truncation: in a looping region every window inside the
    loop occurs the same number of times, so the winner is whichever offset is
    reached first, and a coarse stride picks one that starts mid-phrase — which
    moves the cut point off the phrase boundary.  Ties therefore resolve to the
    earliest offset, matching production.
    """
    best: str | None = None
    best_count = 0
    for start in range(len(text) - min_len + 1):
        window = text[start : start + min_len]
        count = text.count(window)
        if count > best_count:
            best, best_count = window, count
    return best, best_count


def has_repetition(
    text: str, min_len: int = MIN_LEN, min_reps: int = MIN_REPS
) -> bool:
    """True if any ``min_len``-char window occurs at least ``min_reps`` times.

    Note that ``str.count`` counts *non-overlapping* occurrences, so a phrase
    shorter than ``min_len`` is undercounted.  That's production's behaviour too,
    and it's the conservative direction: a real loop of a short phrase still
    repeats far more than ``min_reps`` times before it trips the detector.

    HTML is stripped first: a table repeats ``</td><td>`` on every cell,
    which would otherwise flag every box score as a loop.
    """
    text = strip_html(text)
    if len(text) < min_len * min_reps:
        return False
    # Short-circuit on the first qualifying window rather than scanning for the
    # maximum — detection only needs to know that one exists.
    for start in range(len(text) - min_len + 1):
        if text.count(text[start : start + min_len]) >= min_reps:
            return True
    return False


def truncate_repetition(text: str, min_len: int = MIN_LEN) -> str:
    """Cut ``text`` just after the second occurrence of its most repeated phrase.

    Keeping two occurrences (rather than one) preserves legitimately repeated
    text — mastheads, running heads, tabular labels — that happens to trip the
    detector.  Text with no repeated window is returned unchanged apart from
    surrounding whitespace.
    """
    phrase, count = _most_repeated(text, min_len)
    if phrase is None or count < 2:
        return text.strip()

    first = text.find(phrase)
    second = text.find(phrase, first + 1)
    if second == -1:
        return text.strip()
    return text[: second + len(phrase)].strip()


def tail_loop(text: str, min_reps: int = LOOP_MIN_REPS,
              min_chars: int = LOOP_MIN_CHARS) -> tuple[int, int] | None:
    """Return ``(start, period)`` of a loop that runs to the end of *text*.

    The tail is periodic when it equals itself shifted by one unit, which also
    holds when generation stopped partway through a unit.  The shortest period
    wins, and *start* is where the periodic run begins.  A loop must repeat
    *min_reps* times over at least *min_chars* characters.
    """
    t = text.rstrip()
    if len(t) < min_chars:
        return None
    for period in range(1, LOOP_MAX_UNIT + 1):
        n = max(period * min_reps, min_chars)
        if n > len(t):
            break
        tail = t[-n:]
        if tail[period:] == tail[:-period]:
            start = len(t) - n
            while start > 0 and t[start - 1] == t[start - 1 + period]:
                start -= 1
            return start, period
    return None


def is_runaway(
    text: str, min_len: int = MIN_LEN, min_reps: int = MIN_REPS,
    *, hit_limit: bool = False,
) -> bool:
    """True if the model looped instead of stopping.

    Either the read ends in a loop (see :func:`tail_loop`; HTML is stripped
    first, so empty table cells don't count), or generation hit the token
    limit (*hit_limit*) and some ``min_len``-char phrase occurs ``min_reps``
    times.
    """
    if tail_loop(strip_html(text)) is not None:
        return True
    return hit_limit and has_repetition(text, min_len, min_reps)


def truncate_runaway(text: str, min_len: int = MIN_LEN) -> str:
    """Cut a looping read after two units of its tail loop.

    Falls back to :func:`truncate_repetition` when the loop isn't at the end
    of the raw text (a read flagged for hitting the token limit).
    """
    loop = tail_loop(text)
    if loop is None:
        return truncate_repetition(text, min_len)
    start, period = loop
    return text[: start + 2 * period].strip()


# A read the server stopped for repetition (vLLM's repetition_detection) is a
# confirmed loop, often too short for tail_loop's defaults; its tail is looked
# for with this lower bar.
SERVER_LOOP_MIN_REPS = 3
SERVER_LOOP_MIN_CHARS = 6
# The longest loop unit looked for in a server-stopped read. The server's
# max_pattern_size is in tokens (64 in the recommended setting), and 64 tokens
# of newspaper prose run ~250-300 characters, past LOOP_MAX_UNIT: a 228-char
# cycle the server stopped was kept whole (issue #73). 512 allows 8 characters
# a token.
SERVER_LOOP_MAX_UNIT = 512


def _periodic_run(t: str, period: int, min_span: int) -> int | None:
    """Start of the longest run that ends *t* and has period *period*, if it
    spans at least *min_span* characters; else None.

    A run from *start* is periodic when ``t[start:-period] == t[start+period:]``,
    and if it holds for a start it holds for every later one, so the start is
    found by galloping, then bisecting, on slice comparisons (which run in C):
    O(log n) comparisons rather than a character-by-character walk back over
    a loop that can fill a 16k-token read.
    """
    n = len(t)
    if min_span > n or t[n - min_span:n - period] != t[n - min_span + period:]:
        return None

    def periodic(span: int) -> bool:
        return t[n - span:n - period] == t[n - span + period:]

    good, span = min_span, min_span
    while good < n:  # gallop: double the span until it breaks or covers t
        span = min(2 * good, n)
        if not periodic(span):
            break
        good = span
    else:
        return 0
    bad = span  # periodic(good) holds, periodic(bad) doesn't
    while bad - good > 1:
        mid = (good + bad) // 2
        if periodic(mid):
            good = mid
        else:
            bad = mid
    return n - good


def _server_tail(text: str, max_unit: int = SERVER_LOOP_MAX_UNIT) -> tuple[int, int] | None:
    """``(start, period)`` of the longest periodic run that ends *text* (ties:
    the shortest period), with at least SERVER_LOOP_MIN_REPS units over
    SERVER_LOOP_MIN_CHARS characters and a unit of at most *max_unit*
    characters. Longest, not shortest-period-first as in :func:`tail_loop`: a
    long loop of "Greenwich . . ." ends in a shorter " ." run that would
    otherwise be taken for the loop."""
    t = text.rstrip()
    best = None
    for period in range(1, min(max_unit, len(t) // SERVER_LOOP_MIN_REPS) + 1):
        if t[-1] != t[-1 - period]:
            continue  # cheap reject: the last unit doesn't even end like the one before
        start = _periodic_run(
            t, period, max(period * SERVER_LOOP_MIN_REPS, SERVER_LOOP_MIN_CHARS))
        if start is not None and (best is None or start < best[0]):
            best = (start, period)
            if start == 0:
                break  # the whole text is the loop: no longer run exists
    return best


def truncate_server_loop(text: str) -> str:
    """Cut a read the server stopped for repetition after two units of the
    loop its text ends in.

    Unlike :func:`truncate_runaway`, it never falls back to the page-wide most
    repeated phrase, which can sit well before the loop and cut real text:
    when no periodic tail of at least SERVER_LOOP_MIN_REPS units, each at
    most SERVER_LOOP_MAX_UNIT characters, is found (the server compares
    tokens, so the text may not be periodic in characters), the text is kept
    whole. Trailing whitespace is ignored when looking for the tail.
    The loop is found anywhere up to SERVER_LOOP_MAX_UNIT, not LOOP_MAX_UNIT,
    because the server stops loops whose unit is up to max_pattern_size
    tokens long (issue #73).
    """
    loop = _server_tail(text)
    if loop is None:
        return text.strip()
    start, period = loop
    return text[: start + 2 * period].strip()
