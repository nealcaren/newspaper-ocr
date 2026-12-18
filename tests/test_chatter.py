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
    "The image shows a large industrial facility with multiple tall buildings, chimneys, and a large dome-like structure.",
])
def test_whole_chatter_is_blanked(text):
    assert strip_chatter(text) == ("", True)


def test_a_caption_after_a_description_is_kept():
    t = ("The image shows a ship with a steering wheel, navigating through rough waters. The waves are depicted "
         "with a rough, textured appearance.\nED STATES NAVY.")
    assert strip_chatter(t) == ("ED STATES NAVY.", True)


@pytest.mark.parametrize("text", [
    '"I cannot tell how the truth may be, I tell the tale as \'was told to me.\'',
    '"I can\'t tell you where Beulah is, John. She left here last night."',
    "I CAN'T REFUSE A MAN\nA LITTLE OF MY REAL\nTOBACCO CHEW",
    "This picture shows one of the daintiest of spring models.",
    "The illustration shows a dinner gown of black chantilly made over white taffeta.",
    "I cannot speak for other States, but I do assert that the oath is loosely administered.",
    "The image of a dove lies prone upon the stone.",
    "Unfortunately and the new officers were\nTHE WOMAN'S TE",
])
def test_newspaper_text_is_kept(text):
    assert strip_chatter(text) == (text, False)
