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
    "footnote": BODY, "vision_footnote": BODY,
    # captions
    "figure_caption": CAPTION, "figure_title": CAPTION, "image_caption": CAPTION,
    "table_caption": CAPTION, "table_footnote": CAPTION, "formula_caption": CAPTION,
    "chart_title": CAPTION,
    # pictures
    "figure": PICTURE, "image": PICTURE, "image_block": PICTURE,
    "photograph": PICTURE, "chart": PICTURE, "seal": PICTURE,
    "header_image": PICTURE, "footer_image": PICTURE,
    "cartoon_or_advertisement": PICTURE,
    # the rest
    "table": TABLE,
    "isolate_formula": FORMULA, "formula": FORMULA, "equation_block": FORMULA,
    "interline_equation": FORMULA, "formula_number": FORMULA,
    "display_formula": FORMULA, "inline_formula": FORMULA,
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

#: Pictures the recognizer doesn't read (MinerU skips its picture and chart blocks), so
#: text boxes inside them are wanted.  DocLayout's ``figure`` *is* read, so a
#: box inside it would read its text twice.
UNREAD_PICTURE_LABELS = frozenset({"image", "image_block", "chart"})
#: Ads hold text and can span the page between two rows of columns, so they
#: keep their place in text flow instead of floating like a photograph.
FLOAT_LABELS = (PICTURE_LABELS | CAPTION_LABELS) - {"cartoon_or_advertisement"}
#: Body labels that don't merge with neighbours: MinerU skips ``list`` blocks
#: whole, so prose merged into one would be lost.
UNMERGED_BODY_LABELS = frozenset({"list"})
#: Regions whose text the recognizer reads as prose.
TEXT_ROLES = frozenset({TITLE, BODY, CAPTION})
