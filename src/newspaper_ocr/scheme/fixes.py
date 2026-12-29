"""Moved to :mod:`newspaper_ocr.fixes` (#140): this name gives that same module."""
import sys

from newspaper_ocr import fixes

sys.modules[__name__] = fixes
