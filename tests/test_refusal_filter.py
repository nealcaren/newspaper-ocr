"""Tests for cutting VLM refusals and image descriptions."""

from __future__ import annotations

import pytest
from PIL import Image

from newspaper_ocr.models import BBox, PageLayout, Region
from newspaper_ocr.refusal_filter import drop_refusals, strip_refusals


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
    text, cut = strip_refusals("The text in the image is:\nLOST, a gray mare.")
    assert cut and text == "LOST, a gray mare."


def test_newspaper_prose_about_images_is_kept():
    for text in ["We are told that man was made in the image of God; that, although finite.",
                 "though the image of his Creator has been lost by transgression",
                 "I cannot see in your Constitution any grounds for the claim.",
                 "I am sorry to say the text of the bill was not printed."]:
        assert strip_refusals(text) == (text, False)


def test_page_without_refusals_is_unchanged():
    layout = drop_refusals(_layout(STORY, "Café prices, 5¢."))
    assert [r.text for r in layout.regions] == [STORY, "Café prices, 5¢."]
    assert all(r.text_primary == "" for r in layout.regions)


# --- GLM-OCR on Chronicling America (as-reocr, #70) ---------------------------

@pytest.mark.parametrize("text", [
    "I am sorry, I cannot provide the text content of the image.",
    "This image contains no text.",
    "This image contains no text content.",
    "No text is visible in the provided image.",
    "I am unable to recognize the text in the image.",
    "The text is cut off and cannot be accurately transcribed.",
    "This image contains no text. This image contains no text.",
    "The text in the image is too blurry to be accurately transcribed. It appears to be a blank or partially obscured page.",
    "1. The image contains a blank space where text should be placed.\n2. The text is likely a paragraph or a section title.",
    "This is a sample image of a document. The text is not clearly visible due to the blurry quality of the image.",
    "This image is too blurry to read. Please provide a clearer image.",
])
def test_glm_refusals_are_cut_whole(text):
    assert strip_refusals(text)[0] == ""


@pytest.mark.parametrize("text,kept", [
    ("THE MOUNTAIN\nThis image contains no text.", "THE MOUNTAIN"),
    ("The image does not contain any text.\nCHARD STOCK LATHE.\nIn armory museum.", "CHARD STOCK LATHE.\nIn armory museum."),
    ("Gowns for Sum\nThe image is too blurry to read.", "Gowns for Sum"),
])
def test_a_caption_beside_a_refusal_stays(text, kept):
    assert strip_refusals(text) == (kept, True)


def test_descriptions_only_when_asked():
    t = ("The image shows a ship with a steering wheel, navigating through rough waters. The waves are depicted "
         "with a rough, textured appearance.\nED STATES NAVY.")
    assert strip_refusals(t) == (t, False)
    assert strip_refusals(t, descriptions=True) == ("ED STATES NAVY.", True)


@pytest.mark.parametrize("text", [
    # real paragraphs, which GLM-OCR returns as one line each (Codex review of #70)
    "I am sorry to say that the council has again refused to act on the petition of the residents of Second street.",
    "There are no words to express our grief at the loss of our beloved brother, who was called home on the 14th.",
    "I cannot see any reason why the bill should not pass.",
    "Unfortunately, I was unable to attend the meeting on Tuesday.",
    "I am unable to accept your kind invitation.",
    "The image is a fine likeness of the late president.",
    # real text from the gated reads
    '"I cannot tell how the truth may be, I tell the tale as \'was told to me.\'',
    '"I can\'t tell you where Beulah is, John. She left here last night."',
    "I CAN'T REFUSE A MAN\nA LITTLE OF MY REAL\nTOBACCO CHEW",
    "This picture shows one of the daintiest of spring models.",
    "The illustration shows a dinner gown of black chantilly made over white taffeta.",
    "I cannot speak for other States, but I do assert that the oath is loosely administered.",
    "The image of a dove lies prone upon the stone.",
    "Sorry to hear the picture show at the opera house was poorly attended.",
    "This photograph shows the enlarged figures for the colossal group, \"Nations of the East,\" to crown the Arch.",
])
def test_newspaper_text_is_kept(text):
    assert strip_refusals(text) == (text, False)
    assert strip_refusals(text, descriptions=True) == (text, False)
