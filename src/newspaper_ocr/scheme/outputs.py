"""Moved to :mod:`newspaper_ocr.outputs` (#140): this name gives that same module."""
import sys

from newspaper_ocr import outputs

sys.modules[__name__] = outputs
