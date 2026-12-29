"""Moved to :mod:`newspaper_ocr.runner` (#140): this name gives that same module."""
import sys

from newspaper_ocr import runner

sys.modules[__name__] = runner
