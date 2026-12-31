"""Cutting the sentences VLMs write about the image, by exact list (refusal_sentences)."""

from __future__ import annotations

import pytest
from PIL import Image

from newspaper_ocr.models import BBox, PageLayout, Region
from newspaper_ocr.refusal_filter import drop_refusals, normalize, strip_refusals
from newspaper_ocr.refusal_sentences import REFUSALS


def _layout(*texts):
    regions = [Region(bbox=BBox(0, 10 * i, 100, 10 * i + 10), image=None, label="text", text=t)
               for i, t in enumerate(texts)]
    return PageLayout(image=Image.new("RGB", (100, 100)), regions=regions)


STORY = "The Afro-American Council met in Washington on Tuesday evening."


def test_refusal_region_is_blanked():
    layout = drop_refusals(_layout(STORY, "There is no legible text in this image.",
                                   "I’m sorry, but I can’t read the text in this image."))
    assert [r.text for r in layout.regions] == [STORY, "", ""]
    assert [r.status for r in layout.regions] == ["ok", "hallucination", "hallucination"]
    assert layout.regions[1].text_primary == "There is no legible text in this image."


def test_refusal_sentence_is_cut_from_real_text():
    text = "The image has been rotated 90 degrees clockwise.\nMr. Fortune spoke at length."
    layout = drop_refusals(_layout(text))
    assert layout.regions[0].text == "Mr. Fortune spoke at length."
    assert layout.regions[0].status == "ok"


def test_transcription_preamble_is_cut():
    assert strip_refusals("The text in the image is:\nLOST, a gray mare.") == ("LOST, a gray mare.", 1)


def test_page_without_refusals_is_unchanged():
    layout = drop_refusals(_layout(STORY, "Café prices, 5¢."))
    assert [r.text for r in layout.regions] == [STORY, "Café prices, 5¢."]
    assert all(r.text_primary == "" for r in layout.regions)


def test_matching_ignores_case_spacing_and_punctuation():
    assert strip_refusals("THE IMAGE PROVIDED IS TOO BLURRY TO ACCURATELY RECOGNIZE ANY TEXT")[0] == ""
    assert strip_refusals("[No text visible in the image]")[0] == ""
    assert strip_refusals("I'm sorry, but I can't read the text in this image.")[0] == ""     # straight quotes


def test_every_listed_sentence_is_cut_on_its_own():
    for s in REFUSALS:
        assert strip_refusals(s)[0] == "", s


# --- GLM-OCR on Chronicling America (as-reocr) --------------------------------

@pytest.mark.parametrize("text", [
    "The image provided is too blurry to accurately recognize any text.\nTherefore, no text can be extracted from this image.",
    "This image contains no text.",
    "No text is visible in the provided image.",
    "I am sorry, I cannot provide the text content of the image.",
    "The text is cut off and cannot be accurately transcribed.",
    "The text in the image is too blurry to be accurately transcribed. It appears to be a blank or partially obscured page.",
    "Please provide a clearer image.\n1.",
    "If you have a clearer image, please provide it so I can assist you further.",
    "It appears to be a grayscale background with no discernible features.",
])
def test_glm_refusals_are_cut_whole(text):
    assert strip_refusals(text)[0] == ""


@pytest.mark.parametrize("text,kept", [
    ("THE MOUNTAIN\nThis image contains no text.", "THE MOUNTAIN"),
    ("The image does not contain any text.\nCHARD STOCK LATHE.\nIn armory museum.", "CHARD STOCK LATHE.\nIn armory museum."),
    ("This image contains no text.\nThe picture shows our new courthouse.\nMayor Jones in the background.",
     "The picture shows our new courthouse.\nMayor Jones in the background."),
    ("1912. This image contains no text.\nCity returns", "1912.\nCity returns"),
    ("This image contains no text.\n\tBid\tAsked\n\t7\t9", "\tBid\tAsked\n\t7\t9"),
])
def test_only_listed_sentences_go(text, kept):
    assert strip_refusals(text)[0] == kept


@pytest.mark.parametrize("text", [
    # #36's newspaper prose about images
    "We are told that man was made in the image of God; that, although finite.",
    "though the image of his Creator has been lost by transgression",
    "I cannot see in your Constitution any grounds for the claim.",
    "I am sorry to say the text of the bill was not printed.",
    # Codex reviews of #70
    "I am sorry to say that the council has again refused to act on the petition of the residents of Second street.",
    "There are no words to express our grief at the loss of our beloved brother, who was called home on the 14th.",
    "I cannot see any reason why the bill should not pass.",
    "Unfortunately, I was unable to attend the meeting on Tuesday.",
    "I am unable to accept your kind invitation.",
    "The image is a fine likeness of the late president.",
    "Dear Sir: I'm sorry, but I must decline your offer. Yours truly, Brown.",
    "Mr. Jones was unable to recognize the prisoner. He was released.",
    "The court reporter was unable to transcribe the testimony. Court adjourned.",
    "The text is cut off at the foot of the column.",
    "The characters in this picture are all local actors.",
    "The witness was unable to recognize Mr. Smith at No. 4 Main St. yesterday.",
    # the gated reads (DP): the same words in real prose, many of them repeated
    "We offer One Hundred Dollars Reward for any case of Catarrh that cannot be cured by Hall's Catarrh Cure.",
    "WRITE moving picture plays; $50 each; all or spare time; no experience nor correspondence course.",
    "We are sorry to learn that Mrs. Brown is ill.",
    "The spot, in fact, is left by the image of the sun upon the retina and therefore moves with it.",
    "To the north, the smoke of a liner was just discernible through the thickening mist.",
    "This image was secured on an extremely sensitive plate, the making of which is Mr. Brown's own process.",
    "This picture shows one of the daintiest of spring models.",
    "This photograph shows the enlarged figures for the colossal group, \"Nations of the East.\"",
    "I CAN'T REFUSE A MAN\nA LITTLE OF MY REAL\nTOBACCO CHEW",
])
def test_newspaper_text_is_kept(text):
    assert strip_refusals(text) == (text, 0)


def test_a_refusal_not_on_the_list_is_kept():
    """The price of matching by list: a wording no model has been seen to write
    stays (add it to refusal_sentences when it turns up)."""
    t = "Regrettably the scan is too faint for me to make out."
    assert strip_refusals(t) == (t, 0)


def test_cuts_are_counted_and_logged(caplog):
    import logging
    caplog.set_level(logging.INFO, logger="newspaper_ocr.refusal_filter")
    drop_refusals(_layout(STORY, "This image contains no text.", "THE MOUNTAIN\nThis image contains no text."))
    assert "cut 2 sentence(s) from 2 region(s), 1 blanked" in caplog.text


def test_normalize():
    assert normalize("  The Image—provided: is  TOO blurry! ") == "the image provided is too blurry"


# --- Codex round 3 of #70 ------------------------------------------------------

R = "Please provide a clearer image."


def test_short_real_text_is_not_blanked():
    layout = drop_refusals(_layout("The text in the image is: $25"))
    assert layout.regions[0].text == "$25" and layout.regions[0].status == "ok"


@pytest.mark.parametrize("text,kept", [
    (f"{R} 1.\nFlour", "1.\nFlour"),               # a real list marker stays
    (f"{R} -\nFlour", "-\nFlour"),
    (f"{R} 1.\tFlour\t$5", "1.\tFlour\t$5"),        # and so does the tab after it
    (f"{R}\n1.", ""),                               # a marker alone is what's left of the item
])
def test_markers_and_spacing(text, kept):
    assert strip_refusals(text)[0] == kept


@pytest.mark.parametrize("text", [
    # GLM-OCR writes these, but a caption or editorial could print them: not listed
    "The image shows a building surrounded by trees. It burned in 1890.",
    "The background is indistinct and blurry.",
    "What is the purpose of the image?",
    "The sky is not visible in the image.",
    "The image contains a blank space where text should be placed.",
    # a listed "... text." sentence doesn't match one ending in ":"
    "The image contains a single line of text: John Smith, grocer",
    "The image does not contain any text: see page 4.",
])
def test_caption_like_sentences_are_kept(text):
    assert strip_refusals(text) == (text, 0)


# --- invented reading exercises ----------------------------------------------

LIST = ("1. What is the purpose of the image?\n2. What is the main theme of the image?\n"
        "3. What is the author's advice to the reader?\n4. How does the image")
ANSWERED = ("# 1. What is the purpose of this image?\nThe purpose of this image is to provide a clean and simple layout "
            "for a list of items, likely related to a product or service. It serves as a visual guide for users to easily "
            "access and reference the listed items.")


@pytest.mark.parametrize("text, kept, cut", [
    (LIST, "", 4),
    (LIST.replace("\n", " "), "", 4),
    ("Lodge No. 4 meets on Friday.\n" + LIST, "Lodge No. 4 meets on Friday.", 4),
    (ANSWERED, "", 1),
    (ANSWERED.replace("simple", "uncluttered").replace("reference", "compare"), "", 1),    # reworded
    (ANSWERED.removeprefix("# "), "", 1),                       # after markup="plain"
    (f"{ANSWERED}\n---\n{ANSWERED}\n# 1.1.", "", 2),
    ("1. What is the purpose of the image?\n2. Flour, $5 a barrel.", "2. Flour, $5 a barrel.", 1),
    ("1. What is the purpose of the image?\n2. Flour is $5. Who buys flour?", "2. Flour is $5. Who buys flour?", 1),
    ("1. What is the purpose of the image?\n2. Is this a photo\nLodge meets Friday", "2. Is this a photo\nLodge meets Friday", 1),
    ("1. What is the purpose of the image?\n1. 2. 3.", "1. 2. 3.", 1),
    (ANSWERED.split("\n")[0] + "\nThe Lodge meets on Friday.", "The Lodge meets on Friday.", 1),
])
def test_invented_exercise_is_cut(text, kept, cut):
    assert strip_refusals(text) == (kept, cut)


@pytest.mark.parametrize("text", [                              # print, from the Dangerous Press and American Stories
    '23-What motion picture star became famous in "Our Gang Comedies"?',
    "4. Is it good form to give photographs to newspapers?",
    '1. Who wrote it?\n2. Who directed the motion picture, "The Birth of a Nation"?',
    'How many objects in the picture above begin with the letter "R"?',
    "WHAT'S WRONG WITH THIS PICTURE?",
    "Who makes the pictures small and great? KIMBALL, the Artist.",
    "What was the text of the sermon?",
    "What is it that's just the image of a cat but still it isn't a cat?",
    "[Photo on Picture Page]", "[From new photograph.]", "[Pictures and Vaudeville]",
    "MONDAY NIGHT!!!!\n[Picture of coffin, skull, and cross-bones.]\nBeware! Beware!!",
    "[The photograph of J. Wilkes Booth, Exhibit No. 1, was shown to the witness.]",
    "What is the purpose of this image?",                       # no number: left alone
    "1. What is the purpose of the image of the saint?",
])
def test_printed_questions_about_pictures_are_kept(text):
    assert strip_refusals(text) == (text, 0)


# --- picture descriptions ----------------------------------------------------


@pytest.mark.parametrize("text", [
    "[Image of a man with a mustache and a suit]",
    "[Image of a man seated in a chair, holding a book].",
    "  [image of a woman's profile]  ",
    "[IMAGE OF a decorative border with diamond patterns]",
])
def test_a_picture_description_region_is_blanked(text):
    layout = drop_refusals(_layout(STORY, text))
    assert layout.regions[1].text == "" and layout.regions[1].status == "hallucination"
    assert layout.regions[1].text_primary == text


def test_a_picture_description_line_is_cut_from_real_text():
    text = "MRS. J. W. BROWN\n[Image of a woman with short hair, wearing a light-colored dress.]\nPresident"
    layout = drop_refusals(_layout(STORY, text))
    assert layout.regions[1].text == "MRS. J. W. BROWN\nPresident"
    assert layout.regions[1].status == "ok"
    assert layout.regions[1].text_primary == text


@pytest.mark.parametrize("text", [
    # a bracket inside a sentence, or with text after it on the line, is kept
    "See the [Image of the late Bishop Turner] on page 4.",
    "[Image of the late Bishop Turner appears on page 4] Rev. Smith said",
    "The [image of God] is in every man.",
    # gemini writes a picture's printed caption as "[Image: ...]": real text
    "[Image: Hopkins House, Where Washington Stayed on First Visit to Providence.]",
    "[Illustration]",
    "Image of a man with a mustache",
])
def test_other_brackets_are_kept(text):
    assert strip_refusals(text) == (text, 0)


def test_image_line_spacing_and_empty_bracket():
    assert strip_refusals("[Image  of a man in a suit]")[0] == ""
    assert strip_refusals("[Image of]") == ("[Image of]", 0)


_CHURCH = ("The image shows a large, open space with a high ceiling and a series of columns. The floor appears to be made of "
           "stone or concrete, and there are several large windows or openings. The architecture suggests a historical or "
           "institutional building, possibly a church or a public hall.")


def test_a_described_photograph_is_blanked():
    r = Region(bbox=BBox(0, 0, 500, 400), image=None, label="figure", text=_CHURCH)
    drop_refusals(PageLayout(image=None, regions=[r], width=500, height=400))
    assert (r.text, r.status, r.text_primary) == ("", "described", _CHURCH)


@pytest.mark.parametrize("text, label", [
    (_CHURCH, "text"),                                                         # not a picture
    ("The picture shows a man on horseback, with a dog.", "figure"),           # papers print this
    ("The illustration shows the application of this method to leaks.", "figure"),
    ("The image shows our new range, now $45, with a warming oven.", "figure"),  # an ad
    ("THE IMAGE SHOWS A MAN WITH A HAT.", "figure"),
])
def test_other_text_about_pictures_is_kept(text, label):
    assert strip_refusals(text, label) == (text, 0)


def test_print_above_a_description_stays():
    assert strip_refusals("SMITH'S STORE\n" + _CHURCH, "figure") == ("SMITH'S STORE", 1)
    assert strip_refusals(_CHURCH + "\nINTERIOR OF THE CHURCH", "figure") == ("INTERIOR OF THE CHURCH", 1)


def test_a_description_may_name_a_century():
    assert strip_refusals("The image shows a street of the late 19th century, with trees.", "figure") == ("", 1)
