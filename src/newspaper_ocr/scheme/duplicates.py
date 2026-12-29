"""Moved to :mod:`newspaper_ocr.duplicates` (#140): this name gives that same module."""
import sys

from newspaper_ocr import duplicates

sys.modules[__name__] = duplicates
