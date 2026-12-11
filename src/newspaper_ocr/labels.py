"""Roles for the layout labels every detector emits.

The detectors name the same things differently: DocLayout-YOLO's ``title`` and
``figure``, PaddleX's ``doc_title`` and ``image``, AS-YOLO's ``headline`` and
``photograph``, MinerU's ``title`` and ``image_block``.  Stages that care what a
region *is* (a title, a picture, text the recognizer reads) ask for its role
here instead of keeping their own label lists, so a stage works the same with
every detector (issue #39).  ``Region.label`` itself is left as the detector
gave it, for output and for MinerU's block prompts.
"""
from __future__ import annotations

TITLE = "title"            # headlines, section and paragraph titles
BODY = "body"              # running text
CAPTION = "caption"        # captions and footnotes to pictures and tables
PICTURE = "picture"        # photographs, drawings, ads, charts
TABLE = "table"
FORMULA = "formula"
FURNITURE = "furniture"    # running heads, folios, page numbers
NOISE = "noise"            # what the detector itself flags as discardable

_ROLES: dict[str, str] = {
    # titles
    "title": TITLE, "doc_title": TITLE, "paragraph_title": TITLE,
    "headline": TITLE, "masthead": TITLE,
    # running text
    "text": BODY, "plain_text": BODY, "article": BODY, "author": BODY,
    "abstract": BODY, "content": BODY, "reference": BODY, "reference_content": BODY,
    "aside_text": BODY, "algorithm": BODY, "list": BODY, "ref_text": BODY,
    # captions
    "figure_caption": CAPTION, "figure_title": CAPTION, "image_caption": CAPTION,
    "table_caption": CAPTION, "table_footnote": CAPTION, "formula_caption": CAPTION,
    "footnote": CAPTION, "vision_footnote": CAPTION, "chart_title": CAPTION,
    # pictures
    "figure": PICTURE, "image": PICTURE, "image_block": PICTURE,
    "photograph": PICTURE, "chart": PICTURE, "seal": PICTURE,
    "header_image": PICTURE, "footer_image": PICTURE,
    "cartoon_or_advertisement": PICTURE,
    # the rest
    "table": TABLE,
    "isolate_formula": FORMULA, "formula": FORMULA, "equation_block": FORMULA,
    "interline_equation": FORMULA, "formula_number": FORMULA,
    "header": FURNITURE, "footer": FURNITURE, "page_number": FURNITURE,
    "number": FURNITURE, "newspaper_header": FURNITURE,
    "abandon": NOISE,
}


def role(label: str) -> str:
    """The role of a detector label; an unknown label counts as body text."""
    return _ROLES.get(label, BODY)


def labels_with(*roles: str) -> frozenset[str]:
    """Every known label with one of *roles*."""
    return frozenset(k for k, v in _ROLES.items() if v in roles)


#: Labels per role, for the stages that test membership.
TITLE_LABELS = labels_with(TITLE)
CAPTION_LABELS = labels_with(CAPTION)
PICTURE_LABELS = labels_with(PICTURE)
#: Regions whose text the recognizer reads as prose.
TEXT_ROLES = frozenset({TITLE, BODY, CAPTION})
