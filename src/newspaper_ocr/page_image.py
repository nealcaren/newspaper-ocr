"""A page image as the 8-bit RGB everything else works on, for the scans Pillow's own ``convert("RGB")`` spoils:
16-bit ones, whose values it cuts off at 255 (nearly the whole page turns white), and those with transparency, whose
clear parts it paints whatever colour is stored under them, mostly black."""
from __future__ import annotations

import numpy as np
from PIL import Image

_DEPTHS = (8, 10, 12, 14, 16)       # bits a scanner may use of a 16-bit sample
_WHITE_IS_ZERO = 0                  # TIFF's PhotometricInterpretation (tag 262)


def to_rgb(im: Image.Image) -> Image.Image:
    """*im* in RGB (always a new image): 16-bit values scaled to 8 bits, transparent parts white, like paper."""
    if im.mode == "I" or im.mode.startswith("I;16"):
        return _eight_bit(im).convert("RGB")
    if im.has_transparency_data:
        rgba = im.convert("RGBA")
        if rgba.getextrema()[3][1] > 0:                    # an alpha of all zeros is a mistake: it would hide the page
            return Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
        return rgba.convert("RGB")
    return im.convert("RGB")


def _eight_bit(im: Image.Image) -> Image.Image:
    """A 16-bit grey image in 8 bits.  Its file needn't say how many of the 16 bits the scanner used, so white is the
    top of the smallest depth that holds every value: paper is never so dark that a deeper scan would fit a smaller
    one.  Where zero is white that says nothing (the highest value is the darkest ink, or a speck), and all 16 count."""
    a = np.clip(np.asarray(im), 0, 65535).astype(np.uint16)
    # Pillow turns the other depths' white-is-zero TIFFs the right way round, but not these
    inverted = im.mode.startswith("I;16") and getattr(im, "tag_v2", {}).get(262) == _WHITE_IS_ZERO
    key = im.info.get("transparency")                      # a PNG's one value that is clear
    clear = a == key if isinstance(key, int) else np.zeros(a.shape, bool)
    if clear.all():                                        # a mistake, as in to_rgb
        clear[:] = False
    top = 65535 if inverted else next(t for t in (2 ** b - 1 for b in _DEPTHS) if a.max(initial=0, where=~clear) <= t)
    table = (np.minimum(np.arange(65536), top) * 255 / top).round().astype(np.uint8)
    if inverted:
        table = 255 - table
    return Image.fromarray(np.where(clear, np.uint8(255), table[a]))
