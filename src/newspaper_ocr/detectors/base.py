from __future__ import annotations
from abc import ABC, abstractmethod
from PIL import Image
from newspaper_ocr.models import PageLayout


class Detector(ABC):
    #: How :class:`~newspaper_ocr.layout_processor.LayoutProcessor` treats
    #: overlapping boxes from this detector: ``"merge"`` (dedup, then merge
    #: adjacent blocks; tuned on DocLayout-YOLO) or ``"keep"`` (keep every box
    #: as detected; for detectors whose boxes are already the units, as
    #: American Stories' are).  ``Pipeline(layout_overlaps="auto")`` reads this.
    layout_overlaps: str = "merge"

    @abstractmethod
    def detect(self, image: Image.Image) -> PageLayout:
        """Detect layout regions and lines in an image."""
