import time

import pytest

from newspaper_ocr import repetition
from newspaper_ocr.markup import to_plain

# Box score as MinerU2.5 returns it (Daily Tar Heel, March 4, 1960).
BOX_SCORE = (
    "<table><tr><td>CLEMSON</td><td>G</td><td>F</td><td>P</td><td>T</td></tr>"
    + "".join(
        f"<tr><td>{name}</td><td>3</td><td>8-10</td><td>1</td><td>14</td></tr>"
        for name in ["Patterson", "Krajack", "Mahaffey", "Gibbons", "Carver", "Wallace"]
    )
    + "</table>"
)


def test_table_becomes_tab_separated_rows():
    lines = to_plain(BOX_SCORE).split("\n")
    assert lines[0] == "CLEMSON\tG\tF\tP\tT"
    assert lines[1] == "Patterson\t3\t8-10\t1\t14"
    assert len(lines) == 7


def test_table_truncated_mid_tag():
    assert to_plain("<table><tr><td>Wallace</td><td>0</td><td") == "Wallace\t0"


def test_html_entities_and_breaks():
    assert to_plain("Smith &amp; Sons<br>Durham") == "Smith & Sons\nDurham"


def test_angle_brackets_in_prose_are_kept():
    assert to_plain("x < y and a > b") == "x < y and a > b"


@pytest.mark.parametrize("raw, plain", [
    (r"Made \(\$ 25,000\)in Three Months", "Made $25,000 in Three Months"),
    (r"a subscription of \(500 presented", "a subscription of $500 presented"),
    (r"held the floor \(4^{12}\) hours", "held the floor 4½ hours"),
    (r"\(\frac{1}{2}\) mile", "½ mile"),
    (r"low \(32^{\circ}\) today", "low 32° today"),
    (r"\( \mathrm{b} \) and \(\left( {x - {2x}}\right)\)", "b and ( x - 2x)"),
])
def test_latex(raw, plain):
    assert to_plain(raw) == plain


def test_markdown():
    text = "Dennis Rash  \nReceive UP\n## Endorsement\n**Bold** 5 * 3 *star*"
    assert to_plain(text) == "Dennis Rash\nReceive UP\nEndorsement\nBold 5 * 3 star"


def test_italics_bold_italics_and_printed_stars():
    assert to_plain("an *italic* word, __under__ and ***both***") == "an italic word, under and both"
    assert to_plain("$$\\frac{1}{2}$$ inch and \\textbf{BOLD}") == "½ inch and BOLD"
    for kept in ("* See page 2", "5 * 3 * 2", "a*b*c", "Price $1.50 each, $2 each", "$$100 $$ prize", "***",
                 "** Bold **", "Name ________ Address ________", "________"):
        assert to_plain(kept) == kept
    assert to_plain("Mrs. Marell. *** Look out, L. L. *** Montgomery") == \
        "Mrs. Marell. *** Look out, L. L. *** Montgomery"                   # asterisms are print
    assert to_plain("given away free. **Mrs. Walker came") == "given away free. Mrs. Walker came"
    assert to_plain("her.**Frank said") == "her. Frank said"
    for kept in ("*Daily. **Daily except Sunday.", "**11:40 P. M.", "Smith* and Jones**"):
        assert to_plain(kept) == kept, kept                   # timetable footnote marks
    assert to_plain("Apply to 811 $ \\frac{1}{2} $ West") == "Apply to 811½ West"


def test_plain_text_unchanged():
    text = "Entries accompanied by a $2 fee. Goal $3,000.\n\nNext paragraph."
    assert to_plain(text) == text


def test_table_is_not_a_repetition_loop():
    assert not repetition.has_repetition(BOX_SCORE)
    assert repetition.has_repetition("the same phrase again " * 10)



class TestGlmOcrMarkup:
    """GLM-OCR's forms, from the as-reocr gated reads (1.6M articles: LaTeX
    fractions in ~6,000 boxes, markdown tables in ~1,600)."""

    def test_markdown_table_to_rows(self):
        t = "# BONDS\n\n| | Bid. | Asked |\n| :--- | :--- | :--- |\n| North Carolina 6's | — | 137½ |\n| Virginia 3's | 70 | 71 |"
        assert to_plain(t) == "BONDS\n\n\tBid.\tAsked\nNorth Carolina 6's\t—\t137½\nVirginia 3's\t70\t71"

    def test_a_stray_pipe_is_not_a_table(self):
        assert to_plain("Pay $5 | or more | each") == "Pay $5 | or more | each"

    @pytest.mark.parametrize("raw,plain", [
        ("Board adjourned to $10\\frac{1}{2}$ a. m.", "Board adjourned to 10½ a. m."),
        ("Uplands $9\\frac{3}{4}@9\\frac{7}{8}; Orleans 10@10\\frac{1}{8}.", "Uplands $9¾@9⅞; Orleans 10@10⅛."),
        ("in 7:43\\frac12 and 7:36\\frac12.", "in 7:43½ and 7:36½."),
        ("Emma Pine: $N^{1/2}$ of the nw<sup>1/2</sup> of sec 3, $776.", "Emma Pine: N½ of the nw½ of sec 3, $776."),
        ("in 2.40$\\frac{3}{4}$.", "in 2.40¾."),
    ])
    def test_glm_fractions(self, raw, plain):
        assert to_plain(raw) == plain

    def test_prices_are_not_math(self):
        t = "Wheat $1.25 to $1.30; corn $9.99 and $10."
        assert to_plain(t) == t


class TestGlmMarkupDoesNoHarm:
    """Codex review of #70: numbers, prices, MinerU superscripts and pipes that
    aren't tables must come through unchanged (or correctly converted)."""

    @pytest.mark.parametrize("raw,plain", [
        ("$10\\frac12$ o'clock", "10½ o'clock"),                 # fraction before command stripping
        ("$1\\frac{1}{2} to $2", "$1½ to $2"),                   # prices around a fraction
        ("$1 \\cash {only}   to $2", "$1 \\cash {only}   to $2"),  # not math: left alone
        ("$x_{2}$", "x_2"),
        ("Pay $3 or $4 at the door.", "Pay $3 or $4 at the door."),
    ])
    def test_wrapped_fractions_and_prices(self, raw, plain):
        assert to_plain(raw) == plain

    @pytest.mark.parametrize("raw,plain", [
        ("\\(x^{15} y^{16}\\)", "x^15 y^16"),                    # powers, as on main
        ("\\(10^{150}\\)", "10^150"),
        ("\\(4^{12}\\)", "4½"),                                   # MinerU's printed fraction, as on main
    ])
    def test_mineru_superscripts_as_on_main(self, raw, plain):
        assert to_plain(raw) == plain

    @pytest.mark.parametrize("raw,plain", [
        ("A | B\n-----\nC", "A | B\n-----\nC"),                  # a bare divider isn't a table rule
        ("| NEWS |\n-----", "| NEWS |\n-----"),
        ("|A|B|\n|---|---|\n||7|", "A\tB\n\t7"),                  # an empty cell keeps its column
        ("| | Bid. | Asked |\n| :--- | :--- | :--- |\n| N.C. 6's | — | 137½ |", "\tBid.\tAsked\nN.C. 6's\t—\t137½"),
        ("|A|B|\n|---|---|---|\n|1|2|", "|A|B|\n|---|---|---|\n|1|2|"),  # rule doesn't fit the header
    ])
    def test_tables_only_when_they_are_tables(self, raw, plain):
        assert to_plain(raw) == plain


class TestFractionsAndPrices:
    """Codex round 2 of #70: a mixed fraction must stay the same number, and a
    price range keeps its dollar signs."""

    @pytest.mark.parametrize("raw,plain", [
        ("$9\\frac{7}{8}$", "9⅞"),
        ("$9\\frac78$", "9⅞"),
        ("$10\\frac{1}{16}$", "10 1/16"),           # no glyph: a space, not "101/16"
        ("$10\\frac{1} {2}$", "10½"),
    ])
    def test_mixed_fractions(self, raw, plain):
        assert to_plain(raw) == plain

    @pytest.mark.parametrize("raw,plain", [
        ("$1\\frac12-$2", "$1½-$2"),
        ("$1\\frac{1}{2}–$2", "$1½–$2"),
        ("$1\\frac12@$2", "$1½@$2"),
        ("$1\\frac{1}{2}-$2\\frac{1}{4}", "$1½-$2¼"),
        ("\\$1\\frac12-\\$2", "$1½-$2"),            # escaped dollars aren't delimiters
    ])
    def test_price_ranges_keep_their_dollars(self, raw, plain):
        assert to_plain(raw) == plain


class TestCodeFences:
    """Issue #75: GLM-OCR via OpenAiCompatRecognizer leaves ```markdown fences."""

    def test_empty_fenced_crop_is_empty(self):
        from newspaper_ocr.markup import strip_code_fences
        assert to_plain("```markdown\n\n```") == ""
        assert to_plain("```markdown\n```") == ""
        assert strip_code_fences("```markdown\n\n```") == ""
        assert to_plain("```") == ""

    def test_fenced_content_is_kept(self):
        raw = "```markdown\nTHE DAILY NEWS\n\nSecond paragraph.\n```"
        assert to_plain(raw) == "THE DAILY NEWS\n\nSecond paragraph."
        assert to_plain("  ```text \nBody\n   ```  ") == "Body"

    def test_inline_backticks_untouched(self):
        line = "He said ```hello``` to the crowd"
        assert to_plain(line) == line
        assert to_plain("``` and more words") == "``` and more words"
        # two backticks, or four-plus with words, aren't fence lines here
        assert to_plain("``") == "``"
        # a space then a word after the backticks isn't a language tag
        assert to_plain("``` NEWS") == "``` NEWS"

    def test_crlf_fences(self):
        assert to_plain("```markdown\r\n\r\n```") == ""
        assert to_plain("```markdown\r\nBody\r\n```\r\n") == "Body"

    def test_every_recognizer_strips_the_same_fences(self):
        from PIL import Image
        from newspaper_ocr.models import BBox, Region
        from newspaper_ocr.recognizers.glm_ocr import GlmOcrRecognizer
        from newspaper_ocr.recognizers.server import ServerReader
        for raw, want in (("```markdown\nHello\nsecond line\n```", "Hello\nsecond line"), ("  ```\ntext\n  ```", "text"),
                          ("```Text\nBody\n```", "Body"), ("```markdown\r\nBody\r\n```", "Body"),
                          ("``` NEWS\nBody", "``` NEWS\nBody"), ("````markdown\nBody\n````", "Body"),
                          ("``` markdown\nBody\n```", "Body"), ("```markdown\n```", ""), ("no `ticks`", "no `ticks`")):
            glm = GlmOcrRecognizer.__new__(GlmOcrRecognizer)
            GlmOcrRecognizer.__init__(glm, mode="api")
            glm._recognize_api = lambda image, raw=raw: raw
            region = Region(bbox=BBox(0, 0, 9, 9), image=Image.new("RGB", (9, 9)), label="article")
            assert glm.recognize(region).text == want
            assert ServerReader().clean(raw) == want

    def test_raw_markup_strip_helper_leaves_other_markup(self):
        from newspaper_ocr.markup import strip_code_fences
        raw = "```markdown\n**BOLD** <td>x</td>\n```"
        assert strip_code_fences(raw) == "**BOLD** <td>x</td>"
        assert strip_code_fences("```markdown\r\n\r\n```") == ""


def test_padded_subscript_fraction_spans():
    from newspaper_ocr.markup import to_plain
    assert to_plain("s e $ _{1/4} $ s w $ _{1/4} $ of section 20") == "s e ¼ s w ¼ of section 20"
    assert to_plain("Lot 3 $_{1/2}$ acre") == "Lot 3½ acre"
    assert to_plain("BUTTER $ 45 and $ 55") == "BUTTER $ 45 and $ 55"        # padded prices stay prices


@pytest.mark.parametrize("raw, plain", [
    ("**Sunday**Rev. Smith spoke", "Sunday Rev. Smith spoke"),
    ("at 3 on Sunday**Rev. Smith**", "at 3 on Sunday Rev. Smith"),
    ("**SUNDAY**Rev. J", "SUNDAY Rev. J"),
    ("**Sunday****Rev.** J", "Sunday Rev. J"),
    ("**May 4, 1912**The council", "May 4, 1912 The council"),
    ("<b>Sunday</b>Rev. X", "Sunday Rev. X"),
    ("**T**he council", "The council"),                       # a drop capital, a name, one word: as they were
    ("**Mc**Donald", "McDonald"), ("**RAIL**ROAD", "RAILROAD"), ("**Sun**day", "Sunday"), ("**Dr**. Hill", "Dr. Hill"),
    ("**Th**E MAN", "ThE MAN"), ("**Ph**D", "PhD"), ("**Ch**URCH", "ChURCH"), ("**SUN**Day", "SUNDay"),
    ("**Da**Silva", "DaSilva"), ("**Des**Verney", "DesVerney"),
    ("**Dr**Hill", "Dr Hill"), ("**1**The council", "1 The council"), ("<b>Sunda</b><b>y</b>Rev. X", "Sunday Rev. X"),
])
def test_taking_bold_out_does_not_glue_words(raw, plain):
    assert to_plain(raw) == plain


@pytest.mark.parametrize("raw, plain", [                               # GLM-OCR on market reports; the "@" is on the scans
    (r"$4.80$\textcircled{7.10}$; prime, $2.60$\textcircled{6.75}$;", "$4.80@7.10; prime, $2.60@6.75;"),
    (r"$4.75$\textcircled{5}$; city", "$4.75@5; city"),
    (r"15$\textcircled{6}$ 16c.", "15@16c."), (r"25 $\textcircled{6}$ 26a.", "25 @ 26a."), (r"12$\textcircled{7}$13c", "12@13c"),
    (r"$4.00$\textcircled{5}$ 5.50", "$4.00@5.50"), (r"$4.75$\textcircled{5}$ 200 hogs", "$4.75@5 200 hogs"),
    (r"$4.80$\textcircled{7.10}$$2.60$\textcircled{6.75}$", "$4.80@7.10 $2.60@6.75"),
    (r"$4.75$\textcircled{5}$ $2.60$\textcircled{6.75}$", "$4.75@5 $2.60@6.75"),
    (r"73$\textcircled{2}$ 74$\textcircled{2}$ 75", "73@74@75"),
    # State Ledger and Wichita Searchlight, 1900: market tables, "@" on the scan...
    (r"WHEAT—No. 2 hard. 63% $\textcircled{2}$ 64%", "WHEAT—No. 2 hard. 63% @ 64%"),
    (r"HOGS..... $ 4 80 $\textcircled{2}$ $ 4 85", "HOGS..... $ 4 80 @ $ 4 85"),
    (r"July... 161 head sold... 4 50 $\textcircled{2}$ 4 80", "July... 161 head sold... 4 50 @ 4 80"),
    # ...and none there: columns
    (r"New York. 9 11-16 $\textcircled{2}$ 9 11-16c", "New York. 9 11-16 2 9 11-16c"),
    (r"Nov. 21½ $\textcircled{2}$ 21½ $\textcircled{2}$ 21½ $\textcircled{2}$ 21½", "Nov. 21½ 2 21½ 2 21½ 2 21½"),
    (r"New York. 9 11-16$\textcircled{2}$ 9 11-16c", "New York. 9 11-16 2 9 11-16c"),
    (r"Dec. 1.05% $\textcircled{2}$ 1.06", "Dec. 1.05% 2 1.06"), (r"it may 4 50 $\textcircled{2}$ 4 80", "it may 4 50 @ 4 80"),
    (r"choice-$4.80$\textcircled{7.10}$", "choice-$4.80@7.10"),
    ("Nov. 21½ " + r"$\textcircled{2}$" + " 21½\tSpot 15 " + r"$\textcircled{6}$" + " 16c", "Nov. 21½ 2 21½\tSpot 15 @ 16c"),
    ("Spot 15 " + r"$\textcircled{6}$" + " 16c\tNov. 21½ " + r"$\textcircled{2}$" + " 21½", "Spot 15 @ 16c\tNov. 21½ 2 21½"),
    (r"Wheat: December. 77 $\textcircled{2}$ 78 $\textcircled{2}$", "Wheat: December. 77 2 78 2"), (r"\$4.80$\textcircled{7.10}$", "$4.80@7.10"),
    (r"$4.80$\textcircled{7.10}$ \text{to}$ 5.00", "$4.80@7.10 to$ 5.00"), (r"in 1914 $\textcircled{1}$ 3 persons", "in 1914 1 3 persons"),
    ("15" + r"$\textcircled{6}$" + "\t16c", "15 6\t16c"),                       # two cells of a table
    (r"15$\textcircled{6}$c.", "15 6c."), (r"in 1914$\textcircled{1}$ The", "in 1914 1 The"),
])
def test_the_at_between_two_prices(raw, plain):
    assert to_plain(raw) == plain


@pytest.mark.parametrize("raw, plain", [                                # no price before it: as any other math
    (r"$ \textcircled{c} $ A.N.P.", "c A.N.P."), (r"$\textcircled{1}$ for the best", "1 for the best"),
    (r"$x + \textcircled{1}$", "x + 1"), (r"$$\textcircled{1}$$", "1"), ("Ham\t" + r"$\textcircled{7}$" + "\tEggs", "Ham\t7\tEggs"),
])
def test_other_circled_marks_are_left_to_the_math(raw, plain):
    assert to_plain(raw) == plain


def test_an_at_inside_bold():
    assert to_plain(r"**$4.80$\textcircled{7.10}$**") == "$4.80@7.10"


def test_a_wrapper_outside_math_does_not_glue_words():
    assert to_plain("\\textbf{Sunday}Rev. J") == "Sunday Rev. J"
    assert to_plain("\\textbf{Sunday}\\textbf{Rev.} J") == "Sunday Rev. J"


@pytest.mark.parametrize("raw, want", [
    ("# # # NEWS OF THE WEEK", "NEWS OF THE WEEK"), ("## # Heading", "Heading"), ("# #1 TEAM", "#1 TEAM"),
    ("# # #", "# # #"),                                                             # a divider is print
    ("again**Hon.**John Smith", "again Hon. John Smith"), ("Received $58.00**Mr. Hill", "Received $58.00 Mr. Hill"),
    ('"**Hello**" he said', '"Hello" he said'), ('He said "**Hello**" to all', 'He said "Hello" to all'),
    ('"Come in."**Frank left', '"Come in." Frank left'), ("with us.***Miss Hill*** left", "with us. Miss Hill left"),
    ("York.**Mrs. Dixon is visiting her sister this week. Who is that fellow?**Mr. B",
     "York. Mrs. Dixon is visiting her sister this week. Who is that fellow? Mr. B"),
    ("free. ***Warden Temple, No. 16, met with them.***Mrs. Nora came",
     "free. Warden Temple, No. 16, met with them. Mrs. Nora came"), ("a ***B.***Sc. degree", "a B.Sc. degree"),
    ("the **N**ew York", "the New York"), ("**Boy**s wanted", "Boys wanted"), ("**10**c a pound", "10c a pound"),
])
def test_markdown_goes_in_one_pass(raw, want):
    assert to_plain(raw) == want == to_plain(want)


@pytest.mark.parametrize("raw, want", [
    ("# # 12 Main St.", "# 12 Main St."), ("# # **12** Main St.", "# 12 Main St."),
    ("**# 12 Main St.**", "# 12 Main St."), ("*Notice*\nSmith**", "Notice\nSmith**"),
    ("*Daily* **Daily except Sunday.", "Daily **Daily except Sunday."),
    ("8:30**Daily except Sunday.", "8:30**Daily except Sunday."),
    ('"**Trade unions are here', '" Trade unions are here'),                         # as before
])
def test_printed_marks_stay(raw, want):
    assert to_plain(raw) == want


@pytest.mark.parametrize("left, right, space", [
    ("Trenton, N. J.", "Mrs. Hill", True), ("at 8 p. m.", "Messrs. Lee", True), ("saw Mr. Alexander.", "I heard", True),
    ("new robes.", "A meeting", True), ("ill in bed.", "M. Samuel", True), ("at the carnival.", "L. H. Hill", True),
    ("stood there.", "'Mr. Hill", True), ("the game.", '"Penrod" is', True), ("at the church.", "11 a. m.", True),
    ("of Tamaqua.", "spending a week", True),
    ("Lee, B.", "Sc. of", False), ("Lee, D.", "D. of", False), ("cost 3.", "50 each", False), ("Hill.", "'s", False),
    ("J", "ohn went", False),
])
def test_three_stars_between_items(left, right, space):
    want = left + " " * space + right
    for raw in (f"***{left}***{right}", f"{left}***{right}***"):                     # either side of a pair
        assert to_plain(raw) == want == to_plain(want)


@pytest.mark.parametrize("raw, want", [
    (r"no matter what. \*\*\*\*\*He is a proof", r"no matter what. \*\*\*\*\*He is a proof"),     # as print: kept, escaped
    (r"\* See page 2 and **bold**", r"\* See page 2 and bold"), ("Virginia. *,* Price $1 75", "Virginia. *,* Price $1 75"),
    ("The *Imparcial* to-day", "The Imparcial to-day"), (r"The \*Imparcial\* to-day", r"The \*Imparcial\* to-day"),
    (r"\*Daily. **Daily except Sunday.", r"\*Daily. **Daily except Sunday."), (r"Smith\* and Jones**", r"Smith\* and Jones**"),
])
def test_escaped_stars_and_asterisms_stay(raw, want):
    assert to_plain(raw) == want == to_plain(want)


def test_bold_inside_a_word_stays_one_word():
    for raw, want in (("the **Sun**day paper", "the Sunday paper"), ("**Wash**ington", "Washington"),
                      ("Shame **you**; no", "Shame you; no")):
        assert to_plain(raw) == want


@pytest.mark.parametrize("raw, want", [
    ("Palmyra, N. J.***Mrs. Amos Brown is ill.** Mr. Lee", "Palmyra, N. J. Mrs. Amos Brown is ill. Mr. Lee"),
    ("moving slowly.****Mr. and Mrs. Lee", "moving slowly. Mr. and Mrs. Lee"),
    ("**Slowly.****Mr. Lee**", "Slowly. Mr. Lee"),
    ("'over there.'**Mr. and Mrs. Lee", "'over there.' Mr. and Mrs. Lee"),
    ("Mr. Hill of Tamaqua.**spending several weeks", "Mr. Hill of Tamaqua. spending several weeks"),
    ("ill at 12 Main street.*Mr. Anthony* is", "ill at 12 Main street. Mr. Anthony is"),
    ("Rev. J. Jordan,*D.D.*", "Rev. J. Jordan, D.D."),
    ("'**Hello**' he said", "'Hello' he said"), ("at 8 **p.**m. today", "at 8 p.m. today"),       # not split
    ('he said "*Hello*" and (*sic*).', 'he said "Hello" and (sic).'), ("a B.***Sc. degree", "a B.***Sc. degree"),
])
def test_stars_of_other_lengths_between_items(raw, want):
    assert to_plain(raw) == want


@pytest.mark.parametrize("raw, want", [
    ("These***lands***the state board", "These lands the state board"),
    ("from their eyes***neither shall*** he", "from their eyes neither shall he"),
    ('"***and God shall wipe tears from their eyes***neither shall', '"and God shall wipe tears from their eyes neither shall'),
    ("an LL.***D.*** degree", "an LL.D. degree"), ("Lee, M.***Ed.***", "Lee, M.Ed."), ("e.***g.*** this", "e.g. this"),
    ("the ***Sun***day paper", "the Sunday paper"), ("a B.***Sc***. degree", "a B.Sc. degree"),
    ("a Ph.***D.*** degree", "a Ph.D. degree"), ("at 8 p.*m.* today", "at 8 p.m. today"),
    ("8:30 a.m.***Boston\n***Daily except Sunday.", "8:30 a.m.***Boston\n***Daily except Sunday."),
    ("8:30 a.m.****Boston\n****Daily except Sunday.", "8:30 a.m.****Boston\n****Daily except Sunday."),
    ("Arr.**daily\n*Sunday only. **daily except Sunday.", "Arr.**daily\n*Sunday only. **daily except Sunday."),
])
def test_stars_inside_words_degrees_and_timetables(raw, want):
    assert to_plain(raw) == want


def test_stars_after_a_very_long_word_are_quick():
    start = time.monotonic()
    to_plain("a" * 40_000 + "**B " + "x.***Mr. " * 2_000)
    to_plain(("a" * 20 + "**B") * 4_000)
    assert time.monotonic() - start < 2


@pytest.mark.parametrize("raw", [
    "2 Carats... $100 ½ Carats... $45", "1 Carat... 75 ¾ Carats... 60", "1 Gal. $1.00 ½ Gal. .60", "$6.00 ¼ Cord $3.50",
    "1 mile 200.00 ½ mile 125.00", "Drum 200 ½ Pts.",
])
def test_a_fraction_that_starts_the_next_line_of_a_price_list(raw):
    assert to_plain(raw) == raw


@pytest.mark.parametrize("raw, want", [
    ("$.22 ½ lb.", "$.22½ lb."), ("8.57 ½ cwt.", "8.57½ cwt."), ("$1.12 ½ yd.", "$1.12½ yd."), ("12 ½ c lb.", "12½ c lb."),
    ("a 2 ½ Carat stone", "a 2½ Carat stone"), ("weighs 147 ¼ lbs.", "weighs 147¼ lbs."), ("5 ½ miles", "5½ miles"),
    ("75 ½ cords of wood", "75½ cords of wood"), ("cotton 200 ½ pts. up", "cotton 200½ pts. up"),
    ("Apply to 811 ½ West", "Apply to 811½ West"), ("$2 ½ million", "$2½ million"), ("$1.12 ½ lb.", "$1.12½ lb."),
])
def test_a_fraction_that_belongs_to_its_number(raw, want):
    assert to_plain(raw) == want


def test_a_read_that_is_only_a_rule_is_no_text():
    assert to_plain("---") == to_plain("---\n\n-----\n") == to_plain("\t---\u00a0") == ""
    assert to_plain("<table><tr><td>---</td><td>---</td></tr></table>") == "---\t---"      # no sales that day
    for kept in ("Sold.\n---\nWanted.", "-", "--", "* * *", "1-2"):
        assert to_plain(kept) == kept


@pytest.mark.parametrize("text, want", [
    ("<b>Fares</b>\nChildren < 12 free\nAdults 50c", "Fares\nChildren < 12 free\nAdults 50c"),
    ("<b>Fares</b>\nChildren <12 free", "Fares\nChildren <12 free"),
    ("<table><tr><td>Smith</td><td><![illegible]></td></tr></table>", "Smith\t<![illegible]>"),
    ("<tr><td>Smith</td><td", "Smith"), ("<tr><td>Smith</td><td colspan=", "Smith"), ("<tr><td>Smith</", "Smith"),
    ('<b>News</b>\n<a href="page', "News"), ("<b>News</b>\n<!-- unreadable", "News"),
    ("<!DOCTYPE html>\n<p>News</p>", "News"),
])
def test_a_printed_less_than_beside_html_is_kept(text, want):
    assert to_plain(text) == want
