"""The scheme's old import path (#140).  Its modules moved, and the old names give the same modules for now:

- ``scheme.runner``: :mod:`newspaper_ocr.runner`, reading many pages on a GPU server (``newspaper-ocr run``)
- ``scheme.profile``: :mod:`newspaper_ocr.profiles`, named and versioned settings (``newsprint-2026``)
- ``scheme.articles``: :mod:`newspaper_ocr.crops`, the layout, American Stories articles, and their crops
- ``scheme.reader``: :mod:`newspaper_ocr.recognizers.server`, reading crops on a server
- ``scheme.outputs``: :mod:`newspaper_ocr.outputs`, a page's site JSON, viewer words and ALTO
- ``scheme.duplicates``: :mod:`newspaper_ocr.duplicates`, text read twice through overlapping boxes
- ``scheme.fixes``: :mod:`newspaper_ocr.fixes`, the rules on written pages (``newspaper-ocr fix``)
"""
import warnings

warnings.warn("newspaper_ocr.scheme has moved: use newspaper_ocr.runner, .profiles, .crops, .recognizers.server, "
              ".outputs, .duplicates and .fixes", DeprecationWarning, stacklevel=2)
