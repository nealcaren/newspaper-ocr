from newspaper_ocr.recognizers.base import LineRecognizer, RegionRecognizer
from newspaper_ocr.registry import Registry

RECOGNIZERS = Registry("recognizer")

try:
    from newspaper_ocr.recognizers.tesseract import TesseractRecognizer
    RECOGNIZERS.register("tesseract", TesseractRecognizer)
    RECOGNIZERS.register("tesseract-news", lambda **kw: TesseractRecognizer(model="news_combo_fast", mode="line", **kw))
except ImportError:
    pass

try:
    from newspaper_ocr.recognizers.tesserocr_backend import TesserocrRecognizer
    RECOGNIZERS.register("tesserocr", TesserocrRecognizer)
except ImportError:
    pass

try:
    from newspaper_ocr.recognizers.effocr import EffocrRecognizer
    RECOGNIZERS.register("effocr", EffocrRecognizer)
except ImportError:
    pass

try:
    from newspaper_ocr.recognizers.glm_ocr import GlmOcrRecognizer
    RECOGNIZERS.register("glm-ocr", GlmOcrRecognizer)
except ImportError:
    pass

try:
    from newspaper_ocr.recognizers.kraken import KrakenRecognizer
    RECOGNIZERS.register("kraken", KrakenRecognizer)
except ImportError:
    pass

try:
    from newspaper_ocr.recognizers.trocr import TrOCRRecognizer
    RECOGNIZERS.register("trocr", TrOCRRecognizer)
except ImportError:
    pass

try:
    from newspaper_ocr.recognizers.lightonocr import LightOnOcrRecognizer
    RECOGNIZERS.register("lightonocr", LightOnOcrRecognizer)
except ImportError:
    pass

try:
    from newspaper_ocr.recognizers.paddleocr_vl import PaddleOcrVlRecognizer
    RECOGNIZERS.register("paddleocr-vl", PaddleOcrVlRecognizer)
except ImportError:
    pass

try:
    import mineru_vl_utils  # noqa: F401  (optional [mineru] extra)
    from newspaper_ocr.recognizers.mineru import (
        MineruRecognizer, MineruHttpRecognizer, MineruVllmRecognizer,
    )
    RECOGNIZERS.register("mineru", MineruRecognizer)
    RECOGNIZERS.register("mineru-vllm", MineruVllmRecognizer)
    RECOGNIZERS.register("mineru-http", MineruHttpRecognizer)
except ImportError:
    pass

# OvisOCR3 behind an OpenAI-compatible server (companion to the "ovis" detector).
from newspaper_ocr.recognizers.ovis import OvisOcr3Recognizer  # noqa: E402
RECOGNIZERS.register("ovis", OvisOcr3Recognizer)

# User-supplied OCR devices via any OpenAI-compatible chat-completions endpoint.
# Nothing runs locally, so these stay useful as hosted models change: just name a
# model (--model / recognizer_model=) and set the API-key env var.
try:
    from newspaper_ocr.recognizers.openai_compat import (
        OpenAiCompatRecognizer,
        OpenRouterRecognizer,
    )
    RECOGNIZERS.register("openai", OpenAiCompatRecognizer)
    RECOGNIZERS.register("openrouter", OpenRouterRecognizer)
except ImportError:
    pass
