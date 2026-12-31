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
