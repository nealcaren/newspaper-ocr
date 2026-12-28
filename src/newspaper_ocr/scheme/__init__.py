"""The as-reocr production scheme (issue #110), with newspaper-ocr alone.

The scheme reads region crops from many pages against one OCR server (GLM-OCR on vLLM), so it isn't built on the
page-at-a-time :class:`~newspaper_ocr.pipeline.Pipeline`; it uses the library's pieces (the AS YOLO detector,
``LayoutProcessor(overlaps="keep")``, chunking, the loop test, docTR word geometry, the ALTO writer) in the order and
with the settings as-reocr measured:

- :mod:`.reader`: reading crops on a server, with the reply capped by crop area, looping bands re-read in strips,
  optional crop enlargement, and the implausible-text test.
- :mod:`.articles`: the layout (AS YOLO, boxes kept), American Stories article grouping, and crops with an article's
  own headlines masked.
- :mod:`.duplicates`: text read twice through overlapping boxes, found against a census of printed words and removed.
- :mod:`.outputs`: a read page's site JSON, viewer word boxes and ALTO, with docTR word positions and quality flags.
- :mod:`.profile`: named, versioned settings (``newsprint-2026``), recorded in every output.
- :mod:`.runner`: the batch runner for a GPU server (``newspaper-ocr scheme``).
"""
