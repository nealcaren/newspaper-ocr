"""VLM refusals and image descriptions, from GLM-OCR reads of Chronicling America (as-reocr)."""
import pytest

from newspaper_ocr.chatter import strip_chatter


@pytest.mark.parametrize("text", [
    "I am sorry, I cannot provide the text content of the image.",
    "This image contains no text.",
    "This image contains no text content.",
    "No text is visible in the provided image.",
    "I am unable to recognize the text in the image.",
    "The text is cut off and cannot be accurately transcribed.",
    "This image contains no text. This image contains no text.",
])
def test_whole_chatter_is_blanked(text):
    assert strip_chatter(text) == ("", True)


def test_descriptions_only_when_asked():
    t = "The image shows a large industrial facility with multiple tall buildings, chimneys, and a large dome-like structure."
    assert strip_chatter(t) == (t, False)
    assert strip_chatter(t, descriptions=True) == ("", True)


def test_a_caption_after_a_description_is_kept():
    t = ("The image shows a ship with a steering wheel, navigating through rough waters. The waves are depicted "
         "with a rough, textured appearance.\nED STATES NAVY.")
    assert strip_chatter(t, descriptions=True) == ("ED STATES NAVY.", True)


@pytest.mark.parametrize("text", [
    '"I cannot tell how the truth may be, I tell the tale as \'was told to me.\'',
    '"I can\'t tell you where Beulah is, John. She left here last night."',
    "I CAN'T REFUSE A MAN\nA LITTLE OF MY REAL\nTOBACCO CHEW",
    "This picture shows one of the daintiest of spring models.",
    "The illustration shows a dinner gown of black chantilly made over white taffeta.",
    "I cannot speak for other States, but I do assert that the oath is loosely administered.",
    "The image of a dove lies prone upon the stone.",
    "Unfortunately and the new officers were\nTHE WOMAN'S TE",
    # Codex review of #70: real paragraphs, which GLM-OCR returns as one line each
    "I am sorry to say that the council has again refused to act on the petition of the residents of Second street.",
    "There are no words to express our grief at the loss of our beloved brother, who was called home on the 14th.",
    "I cannot see any reason why the bill should not pass.",
    "Unfortunately, I was unable to attend the meeting on Tuesday.",
    "I am unable to accept your kind invitation.",
    "The image is a fine likeness of the late president.",
    "Sorry to hear the picture show at the opera house was poorly attended.",
])
def test_newspaper_text_is_kept(text):
    assert strip_chatter(text) == (text, False)


def test_a_refusal_in_a_long_region_is_left_alone():
    t = "This image contains no text. " + "The council met on Tuesday and passed the ordinance. " * 8
    assert strip_chatter(t) == (t, False)


def test_only_the_refusal_sentence_is_removed():
    assert strip_chatter("No text is visible in the image. CITY NEWS") == ("CITY NEWS", True)


@pytest.mark.parametrize("text,kept", [
    # from the 179 gated boxes the refusal rule touches
    ("The text in the image is too blurry to be accurately transcribed. It appears to be a blank or partially obscured page.", ""),
    ("1. The image contains a blank space where text should be placed.\n2. The text is likely a paragraph or a section title.", ""),
    ("This is a sample image of a document. The text is not clearly visible due to the blurry quality of the image.", ""),
    ("THE MOUNTAIN\nThis image contains no text.", "THE MOUNTAIN"),
    ("The image does not contain any text.\nCHARD STOCK LATHE.\nIn armory museum.", "CHARD STOCK LATHE.\nIn armory museum."),
    ("Gowns for Sum\nThe image is too blurry to read.", "Gowns for Sum"),
])
def test_chatter_around_a_refusal_goes_captions_stay(text, kept):
    assert strip_chatter(text) == (kept, True)


@pytest.mark.parametrize("text", [
    "This photograph shows the enlarged figures for the colossal group, \"Nations of the East,\" to crown the Arch of the Rising Sun.",
    "This photograph shows part of the destruction wrought in the Dutch town of Zierikzee by an aviator of unknown nationality.",
])
def test_photograph_captions_are_not_descriptions(text):
    assert strip_chatter(text, descriptions=True) == (text, False)
