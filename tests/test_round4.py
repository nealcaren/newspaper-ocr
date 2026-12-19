"""Review round 4 of #81: every final token written exactly once; census tokens keep Unicode and
numbers; non-finite HYP geometry; wordfreq required, not silently skipped."""
import random
import re
from pathlib import Path

import pytest
from PIL import Image

from newspaper_ocr import word_geometry as wg
from newspaper_ocr.alto_merge import fill_from_existing
from newspaper_ocr.formatters.alto import AltoFormatter, xml_text
from newspaper_ocr.models import BBox, Line, PageLayout, Region, Word
from newspaper_ocr.word_geometry import replacement_ok

XSD = Path(__file__).parent / "fixtures" / "alto-v2.0.xsd"
NS = "http://www.loc.gov/standards/alto/ns-v2#"
needs_wordfreq = pytest.mark.skipif(not wg.has_wordfreq(), reason="needs wordfreq")


def _schema():
    etree = pytest.importorskip("lxml.etree")
    return etree, etree.XMLSchema(etree.parse(str(XSD)))


def written_tokens(xml: str) -> list[str]:
    """The words an ALTO file says, in order: a HypPart1/HypPart2 pair counts as its SUBS_CONTENT."""
    out = []
    for m in re.finditer(r'<(?:\w+:)?String ([^>]*)/>', xml):
        attrs = dict(re.findall(r'(\w+)="([^"]*)"', m.group(1)))
        unesc = lambda v: v.replace("&quot;", '"').replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
        if attrs.get("SUBS_TYPE") == "HypPart2":
            continue
        out.append(unesc(attrs["SUBS_CONTENT"] if attrs.get("SUBS_TYPE") == "HypPart1" else attrs["CONTENT"]))
    return out


def _lines(rows):
    """rows of words; a word is 'text' or ('text', hyphen, full)."""
    lines, y = [], 10
    for row in rows:
        ws, x = [], 0
        for item in row:
            t, h, full = (item, 0, "") if isinstance(item, str) else item
            ws.append(Word(BBox(x, y, x + 10 * max(1, len(t)), y + 20), t, 1.0, "anchor", h, full))
            x += 10 * max(1, len(t)) + 10
        lines.append(Line(BBox(0, y, max(1, x), y + 20), None, " ".join(w.text for w in ws), words=ws))
        y += 30
    return lines


def _format(final, rows, units="inch1200"):
    r = Region(bbox=BBox(0, 0, 1000, 30 * len(rows) + 20), image=None, label="plain_text", text=final, lines=_lines(rows))
    return AltoFormatter(units=units).format(PageLayout(image=Image.new("RGB", (1200, 1600)), regions=[r], width=1200, height=1600))


# --- 1. one String per final token -----------------------------------------------------------------

@pytest.mark.parametrize("final,rows", [
    ("with in within", [["within", ("with", 1, "within")], [("in", 2, "within")]]),
    ("to day today", [["today", ("to", 1, "today")], [("day", 2, "today")]]),
    ("to day today", [["to", "day", "today", ("to", 1, "today")], [("day", 2, "today")]]),
    ("CAROLINA!", [[("Caro", 1, "Carolina")], [("lina", 2, "Carolina")]]),
    ("North Caro- lina tobacco", [["North", ("Caro", 1, "Carolina")], [("lina", 2, "Carolina"), "tobacco"]]),
])
def test_final_tokens_written_exactly(final, rows):
    xml = _format(final, rows)
    etree, schema = _schema()
    assert schema.validate(etree.fromstring(xml.encode())), schema.error_log
    assert written_tokens(xml) == final.split()


def test_whole_word_pair_takes_the_final_token():
    xml = _format("CAROLINA!", [[("Caro", 1, "Carolina")], [("lina", 2, "Carolina")]])
    assert 'CONTENT="CARO" SUBS_TYPE="HypPart1" SUBS_CONTENT="CAROLINA!"' in xml
    assert 'CONTENT="LINA!" SUBS_TYPE="HypPart2" SUBS_CONTENT="CAROLINA!"' in xml


VOCAB = ["the", "to", "day", "today", "with", "in", "within", "Carolina", "North", "market", "price", "prize",
         "$1.00", "$100", "1,000", "steady.", "tobacco,", "co-operate", "a", "of", "Raleigh", "Mr.", "now", "here",
         "nowhere", "CAROLINA!", "ten", "cents"]


def _noisy_case(rng):
    final = [rng.choice(VOCAB) for _ in range(rng.randint(3, 14))]
    reads = []
    for t in final:
        roll = rng.random()
        if roll < 0.6:
            reads.append(t)
        elif roll < 0.7:
            reads.append(t.upper() if rng.random() < 0.5 else t.strip(".,!"))
        elif roll < 0.8:
            reads.append(rng.choice(VOCAB))
        elif roll < 0.87:
            continue
        elif roll < 0.92:
            reads += [t, rng.choice(VOCAB)]
        else:
            reads.append(("SPLIT", t))
    rows, row = [], []
    for r in reads:
        if isinstance(r, tuple):
            t = r[1].strip(".,!") or r[1]
            if len(t) >= 4:
                cut = rng.randint(1, len(t) - 1)
                row.append((t[:cut], 1, t))
                rows.append(row)
                row = [(t[cut:], 2, t)]
                continue
            r = t
        row.append(r)
        if len(row) >= rng.randint(3, 6):
            rows.append(row)
            row = []
    if row:
        rows.append(row)
    return " ".join(final), [r for r in rows if r]


def test_fuzz_every_final_token_written_once():
    """Seeded fuzz: noisy line reads (case, punctuation, swaps, drops, insertions, hyphen splits) under a
    final text; the ALTO must say exactly the final tokens, a pair counted as its whole word."""
    rng = random.Random(81)
    etree, schema = _schema()
    for n in range(2000):
        final, rows = _noisy_case(rng)
        xml = _format(final, rows)
        assert written_tokens(xml) == xml_text(final).split(), (final, rows)
        if n % 50 == 0:
            assert schema.validate(etree.fromstring(xml.encode())), (final, rows, schema.error_log)


# --- 2. census tokens: Unicode and numbers --------------------------------------------------------

def test_replacement_sees_unicode_words():
    old = "2026 北京 上海 广州 深圳 天津 重庆 成都 武汉 南京"
    new = "2026 one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen"
    assert not replacement_ok(old, [new], new.split())


def test_replacement_sees_changed_numbers():
    words = "one two three four five six seven eight".split()
    old = "Total $1.00 " + " ".join(words)
    new = "Total $100 " + " ".join(words + ["nine", "ten", "eleven", "twelve", "thirteen", "fourteen"])
    reads = ["Total", "$1.00"] + words + ["nine", "ten", "eleven", "twelve", "thirteen", "fourteen"]
    assert not replacement_ok(old, [new], reads)
    assert wg.token_key("$1.00") != wg.token_key("$100") and wg.token_key("1,000.") == "1,000"


# --- 3. non-finite HYP geometry -------------------------------------------------------------------

@needs_wordfreq
@pytest.mark.parametrize("bad", ["NaN", "INF"])
def test_merge_skips_non_finite_hyp(bad):
    existing = (f'<?xml version="1.0"?><alto xmlns="{NS}"><Layout><Page WIDTH="2400" HEIGHT="3200"><PrintSpace><TextBlock>'
                '<TextLine><String HPOS="400" VPOS="400" WIDTH="200" HEIGHT="80" CONTENT="Caro" SUBS_TYPE="HypPart1" SUBS_CONTENT="Carolina"/>'
                f'<HYP HPOS="{bad}" VPOS="400" WIDTH="20" CONTENT="-"/></TextLine>'
                '<TextLine><String HPOS="400" VPOS="520" WIDTH="200" HEIGHT="80" CONTENT="lina" SUBS_TYPE="HypPart2" SUBS_CONTENT="Carolina"/>'
                '</TextLine></TextBlock></PrintSpace></Page></Layout></alto>')
    empty = AltoFormatter().format(PageLayout(image=Image.new("RGB", (600, 800)), regions=[], width=600, height=800))
    merged, n = fill_from_existing(empty, existing)
    etree, schema = _schema()
    assert schema.validate(etree.fromstring(merged.encode())), schema.error_log
    assert n == 2


# --- 4. wordfreq is required for word geometry ------------------------------------------------------

def test_word_geometry_without_wordfreq_is_an_error(monkeypatch):
    from newspaper_ocr.pipeline import Pipeline
    monkeypatch.setattr(wg, "has_wordfreq", lambda: False)
    with pytest.raises(ImportError, match="wordfreq"):
        Pipeline(detector="as_yolo", recognizer="tesseract", word_geometry=lambda image: [])


def test_dictionary_checks_raise_without_wordfreq(monkeypatch):
    import builtins
    real = builtins.__import__

    def no_wordfreq(name, *a, **k):
        if name == "wordfreq":
            raise ImportError("no wordfreq")
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", no_wordfreq)
    with pytest.raises(ImportError, match="newspaper-ocr\\[words\\]"):
        wg.is_split("suc", "cessful")
