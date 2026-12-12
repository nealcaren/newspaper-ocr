from newspaper_ocr.formatters.base import Formatter
from newspaper_ocr.formatters.text import TextFormatter
from newspaper_ocr.formatters.json_fmt import JsonFormatter
from newspaper_ocr.formatters.hocr import HocrFormatter
from newspaper_ocr.formatters.alto import AltoFormatter
from newspaper_ocr.formatters.viewer import ViewerFormatter
from newspaper_ocr.registry import Registry

FORMATTERS = Registry("formatter")
FORMATTERS.register("text", TextFormatter)
FORMATTERS.register("json", JsonFormatter)
FORMATTERS.register("hocr", HocrFormatter)
FORMATTERS.register("alto", AltoFormatter)
FORMATTERS.register("viewer", ViewerFormatter)
# "html" is the name people reach for; same formatter.
FORMATTERS.register("html", ViewerFormatter)
