"""Drop the sentences a VLM writes about the image instead of a reading, from a page's regions (the page command).

What such a sentence is: :mod:`newspaper_ocr.messages`.  A region left with nothing but punctuation is blanked and its
status set to ``hallucination`` (``described`` for a picture described instead of read, which is not read again: a
photograph has nothing to read); the original read is kept in ``Region.text_primary``.
"""
from __future__ import annotations

import logging

from newspaper_ocr.labels import PICTURE_LABELS
from newspaper_ocr.messages import describes_image, is_refusal, known_messages, normalize, strip_refusals  # noqa: F401 - re-exported
from newspaper_ocr.models import PageLayout

logger = logging.getLogger(__name__)


def drop_refusals(layout: PageLayout) -> PageLayout:
    """Cut listed sentences; blank regions that held nothing else. Logs how many
    were cut, and keeps each changed region's read in ``text_primary``, so a
    batch's removals can be counted and checked."""
    sentences = regions = blanked = 0
    for r in layout.regions:
        text, cut = strip_refusals(r.text or "", r.label)
        if not cut:
            continue
        sentences += cut
        regions += 1
        r.text_primary = r.text_primary or r.text
        if not any(c.isalnum() for c in text):    # nothing real left ("$25" is real)
            described = r.label in PICTURE_LABELS and describes_image(r.text.rstrip().rpartition("\n")[2])
            r.text, r.status = "", "described" if described else "hallucination"
            blanked += 1
        else:
            r.text = text
    if sentences:
        logger.info("refusal filter: cut %d sentence(s) from %d region(s), %d blanked",
                    sentences, regions, blanked)
    return layout
