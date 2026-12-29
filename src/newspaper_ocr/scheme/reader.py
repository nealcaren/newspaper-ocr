"""Moved to :mod:`newspaper_ocr.recognizers.server` (#140): this name gives that same module."""
import sys

from newspaper_ocr.recognizers import server

sys.modules[__name__] = server
