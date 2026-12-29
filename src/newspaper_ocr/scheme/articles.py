"""Moved to :mod:`newspaper_ocr.crops` (#140): this name gives that same module."""
import sys

from newspaper_ocr import crops

sys.modules[__name__] = crops
