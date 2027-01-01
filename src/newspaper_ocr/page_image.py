"""A page image as the 8-bit RGB everything else works on, for the scans Pillow's own ``convert("RGB")`` spoils:
16-bit ones, whose values it cuts off at 255 (nearly the whole page turns white), and those with transparency, whose
clear parts it paints whatever colour is stored under them, mostly black."""
from __future__ import annotations

import numpy as np
from PIL import Image

_WHITE_IS_ZERO = 0      # TIFF's PhotometricInterpretation (tag 262)


def to_rgb(im: Image.Image) -> Image.Image:
    """*im* in RGB (always a new image): 16-bit values scaled to 8 bits, transparent parts white, like paper."""
    if im.mode == "I" or im.mode.startswith("I;16"):
        return _eight_bit(im).convert("RGB")
    if im.has_transparency_data:
        key = im.info.get("transparency")
        if isinstance(key, tuple) and max(key) > 255:      # a 16-bit colour PNG's, which Pillow opens in 8 bits
            im = im.copy()
            im.info["transparency"] = tuple(v >> 8 for v in key)
        rgba = im.convert("RGBA")
        if rgba.getextrema()[3][1] > 0:                    # an alpha of all zeros is a mistake: it would hide the page
            return Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
        return rgba.convert("RGB")
    return im.convert("RGB")


def _eight_bit(im: Image.Image) -> Image.Image:
    """A 16-bit grey image in 8 bits.  Its file needn't say how many of the 16 bits the scanner used, so it is the
    smallest depth that holds the page's values, but for the top 0.1%, which may be specks: paper is never so dark that
    a deeper scan would fit a smaller one.  Where zero is white the top values are ink, and a page may have hardly any:
    then all but 20 px count, and the depth is at least 12, so that the grain of blank paper isn't taken for ink."""
    a = np.clip(np.asarray(im), 0, 65535).astype(np.uint16)
    # Pillow turns the other depths' white-is-zero TIFFs the right way round, but not these
    inverted = im.mode.startswith("I;16") and getattr(im, "tag_v2", {}).get(262) == _WHITE_IS_ZERO
    key = im.info.get("transparency")                      # a PNG's one value that is clear
    clear = a == key if isinstance(key, int) else np.zeros(a.shape, bool)
    if clear.all():                                        # a mistake, as in to_rgb
        clear[:] = False
    counts = np.bincount(a[~clear], minlength=65536).cumsum()
    specks = counts[-1] // 1000
    high = int(np.searchsorted(counts, counts[-1] - (min(specks, 20) if inverted else specks)))
    top = 2 ** max(12 if inverted else 8, high.bit_length()) - 1
    table = (np.minimum(np.arange(65536), top) * 255 / top).round().astype(np.uint8)
    if inverted:
        table = 255 - table
    return Image.fromarray(np.where(clear, np.uint8(255), table[a]))
