"""Moved to :mod:`newspaper_ocr.profiles` (#140): this name gives that same module."""
import sys

from newspaper_ocr import profiles

sys.modules[__name__] = profiles
