"""The page rules (newspaper_ocr.verdict) on their own: order, the raw read, statuses.  Their effect on the written
files is pinned by test_verdict_golden.py."""
from types import SimpleNamespace as NS

from newspaper_ocr import verdict as V
from newspaper_ocr.formatters.alto import UNWRITTEN
from newspaper_ocr import fixes
from newspaper_ocr.recognizers import server as reader
from newspaper_ocr.recognizers.server import Read


def _region(label, *box):
    return NS(label=label, bbox=NS(x0=box[0], y0=box[1], x1=box[2], y1=box[3]))


ARTICLE = [[_region("headline", 0, 0, 300, 20), _region("article", 0, 22, 300, 400)]]
BODY = "The council met on Monday and voted to pave the road"


def test_before_words_chains_the_rules_and_keeps_the_first_read():
    head = "**COUNCIL MEETS** The council met on"
    reads = {(0, 0): Read(head), (0, 1): Read(BODY)}
    assert V.before_words(ARTICLE, reads, markup="plain", foreign_scripts="all", trim_spill=True) == 0
    r = reads[0, 0]
    assert (r.text, r.raw_text, r.fixes) == ("COUNCIL MEETS", head, ["plain", "spill_trim:k=4"])
    assert reads[0, 1].text == BODY and not hasattr(reads[0, 1], "fixes")      # untouched: no trace


def test_before_words_does_nothing_unless_asked():
    reads = {(0, 0): Read("**COUNCIL MEETS** The council met on"), (0, 1): Read(BODY)}
    before = {k: r.text for k, r in reads.items()}
    assert V.before_words(ARTICLE, reads) == 0
    assert {k: r.text for k, r in reads.items()} == before


def test_settle_names_each_status():
    box = [0, 0, 300, 400]
    assert V.settle(Read(" x "), box) == V.Verdict("x", "ok")
    assert V.settle(None, box).status == "error"
    assert V.settle(Read("", ["error:0"]), box) == V.Verdict("", "error")
    foreign = Read("")
    foreign.raw_text, foreign.fixes = "\u6f22\u5b57", ["foreign_script"]
    assert V.settle(foreign, box).status == "foreign_script"
    v = V.settle(Read(BODY, ["repetition:0", "repetition:1"]), [0, 0, 4, 4])
    assert v == V.Verdict("", "implausible", ["repetition", "implausible"], BODY, ["implausible"])


def test_doubts():
    assert V.doubts("a b c d e f g h", 8, 2, 0) == ["disagrees"]
    assert V.doubts("a b c d e f g h", 8, 3, 17) == [] and V.doubts("a", 7, 0, 19) == []
    assert V.doubts("a b", 2, 2, 20) == ["short"]


def test_blanked_statuses_are_never_written_to_alto():
    assert V.BLANKED <= UNWRITTEN


def test_the_old_places_still_have_the_rules():
    assert fixes.find_spills is V.find_spills and fixes.is_description is V.is_description
    assert reader.implausible is V.implausible and reader.PAD == V.CROP_PAD
