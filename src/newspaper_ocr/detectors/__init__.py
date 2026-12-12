from newspaper_ocr.detectors.base import Detector
from newspaper_ocr.detectors.as_yolo import AsYoloDetector
from newspaper_ocr.detectors.union import UnionDetector
from newspaper_ocr.registry import Registry

DETECTORS = Registry("detector")
DETECTORS.register("as_yolo", AsYoloDetector)

try:
    from newspaper_ocr.detectors.paddlex import PaddleXDetector
    DETECTORS.register("paddlex", PaddleXDetector)
except ImportError:
    pass

try:
    from newspaper_ocr.detectors.doclayout import DocLayoutYoloDetector
    DETECTORS.register("doclayout_yolo", DocLayoutYoloDetector)
except ImportError:
    pass

try:
    import mineru_vl_utils  # noqa: F401  (optional [mineru] extra)
    from newspaper_ocr.detectors.mineru import (
        MineruDetector, MineruHttpDetector, MineruVllmDetector,
    )
    DETECTORS.register("mineru", MineruDetector)
    DETECTORS.register("mineru-vllm", MineruVllmDetector)
    DETECTORS.register("mineru-http", MineruHttpDetector)
except ImportError:
    pass

# OvisOCR3 page parsing behind an OpenAI-compatible server: no extra dependencies.
from newspaper_ocr.detectors.ovis import OvisOcr3Detector  # noqa: E402
DETECTORS.register("ovis", OvisOcr3Detector)
