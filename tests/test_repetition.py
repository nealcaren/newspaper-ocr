"""Tests for runaway-loop detection (newspaper_ocr.repetition)."""

from newspaper_ocr.repetition import (
    has_repetition,
    is_runaway,
    tail_loop,
    truncate_runaway,
)

LOOP = "Body text here. " + "STRIKE AT THE MILL. " * 12
TAX_LIST = "\n".join(
    f"Square 765, lot {i}, Rose M. Taylor, ${i}.00" for i in range(13, 40)
)


def test_loop_at_end_is_runaway():
    assert is_runaway(LOOP)


def test_repeated_content_is_not_runaway():
    """A tax-sale list repeats phrases, but it doesn't end in a loop (#35)."""
    assert has_repetition(TAX_LIST)  # the old rule flagged it
    assert not is_runaway(TAX_LIST)


def test_repeated_content_counts_when_token_limit_hit():
    assert is_runaway(TAX_LIST, hit_limit=True)


def test_loop_cut_mid_unit_is_found():
    text = "Intro. " + "the cat sat on the mat, " * 10 + "the cat s"
    start, period = tail_loop(text)
    assert period == len("the cat sat on the mat, ")
    assert start <= len("Intro. ")


def test_short_periodic_tail_is_not_a_loop():
    assert tail_loop("Prices: " + "ab" * 20) is None  # under LOOP_MIN_CHARS


def test_empty_table_cells_are_not_a_loop():
    assert not is_runaway("<table>" + "<tr><td></td></tr>" * 30 + "</table>")


def test_truncate_keeps_two_units():
    out = truncate_runaway(LOOP)
    assert out.startswith("Body text here.")
    assert out.count("STRIKE AT THE MILL") == 2
