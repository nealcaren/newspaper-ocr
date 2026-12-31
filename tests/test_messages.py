"""messages.find on a picture region's words: only a description's own words go (cases from the review of PR 185)."""
import pytest
from types import SimpleNamespace as NS

from newspaper_ocr.messages import find, strip_refusals


def _left(text, seen=()):
    """What is left of *text*, the word detector having confirmed the words *seen*."""
    lines = [n for n, ln in enumerate(text.split("\n")) for _ in ln.split()]
    toks = [NS(line=n, words=[NS(text=w, full="", wc=1.0 if w in seen else 0.5)]) for n, w in zip(lines, text.split())]
    gone = {k for i, j in find(toks, lines) for k in range(i, j)}
    return " ".join(t.words[0].text for k, t in enumerate(toks) if k not in gone)


@pytest.mark.parametrize("text, seen, left", [
    ("The image shows a church.", (), ""),
    ("SMITH'S\nThe image shows a church. It has a tower.\nMain Street", (), "SMITH'S Main Street"),
    ("The image shows a church.\n---", (), ""),
    ("The image shows a church.\n12.", (), "12."),
    ("The image shows a church.\nThe image shows our new range for $45.", (), "The image shows our new range for $45."),
    ("The image shows a church.\nThe text is by John Smith.", (), "The text is by John Smith."),
    ("Our guarantee. The image shows our latest model.", ("Our", "guarantee."),
     "Our guarantee. The image shows our latest model."),
    ("The image shows a church and the square.", ("The", "and"), ""),        # small words are found in any photograph
    ("The image shows a church.\n***", ("***",), "***"),
    ("The image shows the home of Sen. John Smith.", ("John", "Smith."), "The image shows the home of Sen. John Smith."),
    ("The image shows the offices of Smith Co. Buy now.", ("Buy", "now."),
     "The image shows the offices of Smith Co. Buy now."),
    ("The image shows the home of\nJohn Smith.", ("John", "Smith."), "The image shows the home of John Smith."),
    ("The image shows the home of Dr.\nJohn Smith.", ("John", "Smith."), "The image shows the home of Dr. John Smith."),
    ("This image features our best cloth at ½ price.", (), "This image features our best cloth at ½ price."),
    ("The Image. Shows at the Opera House.", (), "The Image. Shows at the Opera House."),
    ("The image shows a church.\n12.\n[Image of a man]", (), "12."),
    ("The image shows the home of Mr. John Smith.", ("John", "Smith."), "The image shows the home of Mr. John Smith."),
])
def test_only_the_descriptions_own_words_go(text, seen, left):
    assert _left(text, seen) == left


def test_a_number_beside_a_description_stays():
    assert strip_refusals("The image shows a church.\n12.", "figure") == ("12.", 1)
    assert strip_refusals("The image shows a church.\n12.\n[Image of a man]", "figure") == ("12.", 2)
    assert strip_refusals("The image shows a church.\n12.\n1. What is the purpose of the image?", "figure") == ("12.", 2)


def _count(a, z):
    return " ".join(f"{n}." for n in range(a, z + 1))


@pytest.mark.parametrize("text, seen, left", [
    ("The council met. " + _count(1, 100), (), "The council met."),                      # the print before it stays
    ("The council met.\n" + _count(1, 841) + "\nMr. Smith spoke.", (), "The council met. Mr. Smith spoke."),
    (_count(1, 100), (), ""),
    (" ".join(map(str, range(1703, 1850))), (), ""),
    ("Published in 1900. " + " ".join(map(str, range(1901, 1991))), (), "Published in 1900."),   # docTR missed the year
    ("Lots 107 | " + " ".join(map(str, range(109, 200))), (), "Lots 107 | 109"),
    ("Lots " + " ".join(map(str, range(101, 221))), tuple(map(str, range(101, 112))),            # as far as it read them
     "Lots " + " ".join(map(str, range(101, 112)))),
    ("Lots " + " ".join(map(str, range(101, 221))), tuple(map(str, range(209, 221))),
     "Lots 101 " + " ".join(map(str, range(209, 221)))),
    ("*** [Image of a man] " + " ".join(map(str, range(1, 81))), (), "***"),
    ("Lots " + " ".join(map(str, range(101, 221))), tuple(str(n) for n in range(101, 115) if n != 112),
     "Lots " + " ".join(str(n) for n in range(101, 115) if n != 112)),               # every number it read
    ("No. " + _count(1, 100), (), "No. 1."),
    ("Subscriptions $ " + " ".join(map(str, range(1, 101))), (), "Subscriptions $ 1"),
    (" ".join(map(str, range(1, 90))) + " $ 90 REWARD", (), "$ 90 REWARD"),
    (" ".join(map(str, range(1, 91))) + " DAYS SAME AS CASH", (), "90 DAYS SAME AS CASH"),
    (" ".join(map(str, range(1, 91))) + " % OFF", (), "90 % OFF"),
    ("Page " + " ".join(map(str, range(21, 101))), (), "Page 21"),                     # just 80 numbers
    (_count(1, 100) + " " + _count(500, 600), (), ""),                                  # one run right after another
    ("| 1 | " + " | ".join(map(str, range(2, 101))) + " |", (), "| |"),
    ("Lots " + _count(1, 100) + " 12.", (), "Lots 12."),                              # a number out of the run stays
    (_count(1, 65), (), _count(1, 65)),                                                # a crossword's squares
    (_count(521, 640), tuple(f"{n}." for n in range(521, 640)), _count(521, 640)),       # docTR read them
    ("Published in 1900. " + " ".join(map(str, range(1901, 1981))), ("1900.",),          # counting on from print
     "Published in 1900."),
    (_count(101, 200), tuple(f"{n}." for n in range(101, 201) if n != 150), _count(101, 200)),     # a crease in a list
    (_count(101, 220), tuple(f"{n}." for n in (*range(101, 141), *range(170, 221))), _count(101, 220)),
    (_count(55, 150), tuple(f"{n}." for n in range(100, 151)), _count(55, 150)),
    ("Lots " + _count(123, 400), ("126.", "128."), "Lots " + _count(123, 128)),
    (_count(1, 100), ("100.",), "100."),
    ("at 103, 105, 107, " + _count(109, 300), (), "at 103, 105, 107, 109."),
    (" | ".join(map(str, range(100, 180))), tuple(map(str, range(112, 124))), " | ".join(map(str, range(100, 180)))),
    (" ".join(map(str, range(10000, 10100))), (), ""),
    ("*** " + _count(1, 100), (), "***"),                                              # a printed ornament
    ("CITY NEWS [Image of a chart " + " ".join(map(str, range(1, 81))) + "]", ("CITY", "NEWS"), "CITY NEWS"),
    (_count(1, 70) + " and " + _count(71, 140), (), _count(1, 70) + " and " + _count(71, 140)),
])
def test_only_numbers_that_run_away_go(text, seen, left):
    assert _left(text, seen) == left
