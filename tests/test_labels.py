"""Tests for the cross-detector label roles (newspaper_ocr.labels)."""
import pytest

from newspaper_ocr import labels
from newspaper_ocr.detectors.as_yolo import LAYOUT_CLASSES

DOCLAYOUT = {"title": "title", "plain_text": "body", "figure": "picture",
             "figure_caption": "caption", "abandon": "noise", "table": "table",
             "table_caption": "caption", "table_footnote": "caption",
             "isolate_formula": "formula", "formula_caption": "caption"}
PADDLEX = {"doc_title": "title", "paragraph_title": "title", "figure_title": "caption",
           "text": "body", "image": "picture", "table": "table", "header": "furniture",
           "footer": "furniture", "number": "furniture", "chart": "picture",
           "formula": "formula", "footnote": "caption", "seal": "picture"}
AS_YOLO = {"article": "body", "author": "body", "cartoon_or_advertisement": "picture",
           "headline": "title", "image_caption": "caption", "masthead": "title",
           "newspaper_header": "furniture", "page_number": "furniture",
           "photograph": "picture", "table": "table"}
MINERU = {"title": "title", "text": "body", "image": "picture", "image_block": "picture",
          "header": "furniture", "footer": "furniture", "page_number": "furniture",
          "table": "table", "chart": "picture", "list": "body",
          "equation_block": "formula"}


@pytest.mark.parametrize("vocab", [DOCLAYOUT, PADDLEX, AS_YOLO, MINERU],
                         ids=["doclayout", "paddlex", "as_yolo", "mineru"])
def test_every_detector_label_has_its_role(vocab):
    assert {k: labels.role(k) for k in vocab} == vocab


def test_as_yolo_vocabulary_is_covered():
    assert set(LAYOUT_CLASSES.values()) <= set(AS_YOLO)


def test_unknown_label_is_body_text():
    assert labels.role("something_new") == labels.BODY
