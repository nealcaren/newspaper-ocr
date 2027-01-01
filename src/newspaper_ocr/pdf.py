"""PDF front-end: turn a scanned newspaper PDF into per-page images.

Most of our inputs are multi-page scans rather than loose page images.  Each page
usually carries the scan as an embedded image, which is what we want to OCR —
re-rendering it would only resample something that is already a bitmap.  Pages
without one (born-digital, or vector overlays) are rendered instead.

Two wrinkles this handles, both learned from the collection:

*Pick the largest embedded image, not the first.*  Google-scanned PDFs place a
small "Digitized by Google" strip ahead of the page scan, so ``images[0]`` yields
a sliver a few hundred pixels tall instead of the full broadsheet.

*Rotation.*  Many broadsheet scans arrive 90 degrees off, and titles in the same
collection were scanned in opposite directions, so the correction has to be a
per-run choice rather than a constant.  Layout detection on a sideways page
produces nothing usable, so this has to happen before the page reaches the
pipeline.

Requires PyMuPDF: ``pip install "newspaper-ocr[pdf]"``.
"""
from __future__ import annotations

import io
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from PIL import Image

from newspaper_ocr.page_image import to_rgb

#: Fallback render resolution for pages with no embedded scan.
DEFAULT_DPI = 300
#: A page of layered images is rendered at their resolution, up to this.
MAX_LAYERED_DPI = 600

# Clockwise degrees -> PIL transpose. Transpose is lossless and exact, unlike
# rotate(), which resamples; PIL's ROTATE_* constants are counter-clockwise.
_ROTATIONS = {
    90: Image.Transpose.ROTATE_270,
    180: Image.Transpose.ROTATE_180,
    270: Image.Transpose.ROTATE_90,
}


def _require_pymupdf():
    try:
        import pymupdf
    except ImportError:
        raise ImportError(
            "PyMuPDF is not installed. Install with:\n"
            '  pip install "newspaper-ocr[pdf]"'
        )
    return pymupdf


def rotate_image(image: Image.Image, degrees: int) -> Image.Image:
    """Rotate *degrees* clockwise. Accepts 0, 90, 180 or 270."""
    if degrees == 0:
        return image
    if degrees not in _ROTATIONS:
        raise ValueError(
            f"rotate must be 0, 90, 180 or 270 (clockwise), got {degrees!r}"
        )
    return image.transpose(_ROTATIONS[degrees])


def _largest_embedded_image(doc, page) -> Image.Image | None:
    """Return the page's largest embedded image by pixel area, if any."""
    best_xref = None
    best_area = 0
    for info in page.get_images(full=True):
        # (xref, smask, width, height, ...) — see PyMuPDF's Page.get_images.
        xref, width, height = info[0], info[2], info[3]
        area = width * height
        if area > best_area:
            best_xref, best_area = xref, area

    if best_xref is None:
        return None

    extracted = doc.extract_image(best_xref)
    if not extracted or not extracted.get("image"):
        return None
    return to_rgb(Image.open(io.BytesIO(extracted["image"])))


def _layered_dpi(doc, page) -> int | None:
    """The resolution to render a page at whose images are partly clear, None for a page without such: one image is
    then not the whole page (its text may be a layer over the paper's), and what its clear parts hide isn't white."""
    def key(xref, name):
        return doc.xref_get_key(xref, name)
    images = [(*i[:4], key(i[0], "ImageMask")[1] == "true" or key(i[0], "Mask")[0] == "array")      # 1 bit, or one colour
              for i in page.get_images(full=True)]
    if not any(smask or clear for _, smask, _, _, clear in images):       # no masks: most PDFs
        return None
    layered, sizes = False, []                             # (share of the page, dpi) of each image
    for xref, smask, width, height, clear in images:
        rects = page.get_image_rects(xref)
        if not rects:                                      # listed for the page, but not on it
            continue
        if smask:
            # a Pixmap, as Pillow can't open every kind of mask (JBIG2).  Many PDFs give a plain scan a mask that
            # hides nothing
            mask = _require_pymupdf().Pixmap(doc, smask)
            clear = clear or np.frombuffer(mask.samples_mv, np.uint8).min(initial=255) < 255
            width, height = max(width, mask.width), max(height, mask.height)
        layered |= bool(clear)
        side = max(rects[0].width, rects[0].height)
        if side:
            sizes.append((abs(rects[0]) / abs(page.rect), 72 * max(width, height) / side))
    if not layered:
        return None
    # the sharpest layer's, but not a small ornament's; a thin line of text is as small, so never under the default
    dpi = max([DEFAULT_DPI] + [d for share, d in sizes if share >= 0.01])
    return min(round(dpi), MAX_LAYERED_DPI)


def page_image(
    doc,
    page,
    dpi: int = DEFAULT_DPI,
    rotate: int = 0,
    prefer_embedded: bool = True,
) -> Image.Image:
    """Extract one page as an RGB image, rotated *rotate* degrees clockwise.

    Uses the largest embedded image when there is one, otherwise renders the
    page at *dpi*; a page of layered, partly clear images is rendered at their
    own resolution.  Pass ``prefer_embedded=False`` to always render — useful when
    a page's text is vector rather than scanned.
    """
    layered = _layered_dpi(doc, page) if prefer_embedded else None
    image = _largest_embedded_image(doc, page) if prefer_embedded and not layered else None
    if image is None:
        pixmap = page.get_pixmap(dpi=layered or dpi)
        image = Image.open(io.BytesIO(pixmap.tobytes("png"))).convert("RGB")
    return rotate_image(image, rotate)


def page_images(
    path: str | Path,
    dpi: int = DEFAULT_DPI,
    rotate: int = 0,
    pages: range | list[int] | None = None,
    prefer_embedded: bool = True,
) -> Iterator[Image.Image]:
    """Yield one RGB image per page of the PDF at *path*.

    Parameters
    ----------
    dpi:
        Render resolution for pages with no embedded scan.
    rotate:
        Clockwise rotation applied to every page — 0, 90, 180 or 270.
    pages:
        Zero-based page numbers to read.  Defaults to the whole document.
    prefer_embedded:
        Use the largest embedded image when present (the default) rather than
        re-rendering a page that is already a bitmap.

    Pages are yielded lazily, so a long run holds one page in memory at a time
    rather than the whole document.
    """
    pymupdf = _require_pymupdf()
    rotate_image(Image.new("RGB", (1, 1)), rotate)  # validate before opening

    with pymupdf.open(str(path)) as doc:
        numbers = range(doc.page_count) if pages is None else pages
        for number in numbers:
            yield page_image(
                doc,
                doc[number],
                dpi=dpi,
                rotate=rotate,
                prefer_embedded=prefer_embedded,
            )
