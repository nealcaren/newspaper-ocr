"""Bands of a tall crop cut between two lines of print (newspaper_ocr.line_gaps)."""
import io

import numpy as np
import pytest
from PIL import Image

from newspaper_ocr import line_gaps as G
from newspaper_ocr.recognizers.server import ServerReader, _cut_out

W, PITCH = 400, 20


def column(h=2600, tilt=0.0, rule=False):
    """Lines of print 12 px high, 20 px apart, each a row of letters, falling *tilt* px a px to the right."""
    a = np.full((h, W), 210, np.uint8)
    for x in range(20, W - 20):
        if x % 8 < 5:
            for top in range(10, h - 30, PITCH):
                y = top + round(tilt * (x - W / 2))
                a[max(0, y):max(0, y + 12), x] = 40
    if rule:
        a[:, 200:203] = 30
    return a


def jpeg(a):
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "JPEG", quality=95)
    return buf.getvalue()


def lines_in(img, scale=1):
    """How many whole lines and how many cut ones an image has, down its middle and near both edges."""
    a, got = np.asarray(Image.open(io.BytesIO(img)).convert("L")), []
    for x in (26, 202, 370):
        dark = np.concatenate([[False], a[:, x * scale] < 120, [False]])
        got.append([int(n) for n in np.flatnonzero(dark[:-1] & ~dark[1:]) - np.flatnonzero(~dark[:-1] & dark[1:])])
    return got


@pytest.mark.parametrize("scale", [1, 2])
@pytest.mark.parametrize("tilt", [0, .01, -.015])
def test_every_line_is_in_one_band_and_whole(tilt, scale):
    crop = jpeg(column(tilt=tilt))
    r = ServerReader(scale=scale)
    spans, whole = r.spans(crop), lines_in(crop)
    assert len(spans) == (3 if scale == 1 else 6)
    assert all(a.y1 == b.y0 and a.fall1 == b.fall0 for a, b in zip(spans, spans[1:]))
    bands = [lines_in(b, scale) for b in r.bands(crop)]
    for k in range(3):
        got = [n for b in bands for n in b[k]]
        assert len(got) == len(whole[k])
        assert min(got[1:-1]) >= 10 * scale
    assert all(Image.open(io.BytesIO(b)).height <= 1000 + 10 * scale for b in r.bands(crop))


def test_a_printed_rule_does_not_hide_the_gaps():
    assert G.cut_between_lines(column(rule=True), 850, 990)


def test_without_a_gap_the_bands_overlap():
    a = np.where(np.add.outer(np.arange(2000), np.arange(W)) % 9 < 3, 20, 230).astype(np.uint8)
    assert G.bands(a, 1000, 60) == [G.Band(0, 1000), G.Band(940, 1940), G.Band(1880, 2000)]
    black = np.full((2000, W), 10, np.uint8)
    assert G.bands(black, 1000, 60)[0] == G.Band(0, 1000)                       # a black page edge is no gap


def test_no_band_starts_with_a_short_line():
    a = column()
    wide = G.bands(a, 1000, 60)[0].y1
    a[wide:wide + PITCH - 2, 120:] = 210                                       # a paragraph ends right under the cut
    a[wide - 60:wide - 60 + 12, 20:380] = 210                                  # and there is a wide gap above
    a[wide - 40:wide - 40 + PITCH - 2, 120:] = 210                             # over another short line
    y0 = G.bands(a, 1000, 60)[1].y0
    assert G.bands(a, 1000, 60)[1].cut
    under = a[y0:y0 + PITCH] < 120
    assert y0 < 1000 and under[:, 300:].any()


def test_small_and_odd_band_settings_end():
    a = column(300)
    for height, overlap in ((1, 1), (2, 5), (30, 29), (7, 0)):
        got = G.bands(a, height, overlap)
        assert got[-1].y1 == 300 and all(p.y0 < q.y0 <= p.y1 for p, q in zip(got, got[1:]))


def test_the_last_band_is_no_sliver():
    for h in range(1001, 1200, 7):
        got = G.bands(column(h), 1000, 60)
        assert got[-1].y1 == h and got[-1].y1 - got[-1].y0 >= 60


def test_a_short_line_is_seen_over_a_gap_of_one_px():
    """Tight print: a full line, 4 px of white, a short line, 1 px, a full line."""
    a = column(1800)
    a[850:912] = 210
    for k, (y0, y1, x1) in enumerate(((0, 14, 380), (18, 30, 100), (31, 43, 380), (46, 60, 380))):
        for x in range(20, x1):
            if (x + 3 * k) % 8 < 5:
                a[850 + y0:850 + y1, x] = 40
    y, _ = G.cut_between_lines(a, 852, 850 + 58)
    assert y == 850 + 44                                                       # not 850 + 16, over the short line


def test_print_that_starts_just_below_the_rows_looked_at_is_no_full_line():
    ink = np.zeros((2, 32), bool)
    ink[0, 0] = True
    assert not G._full_line(ink)
    ink[0] = True
    assert G._full_line(ink)


@pytest.mark.parametrize("scale", [1, 3])
@pytest.mark.parametrize("fall", [0, 3, 4, -4, -5])
def test_a_cut_leaves_no_px_in_both_bands_and_little_in_neither(fall, scale):
    im = Image.new("L", (400 * scale, 300 * scale), 200)
    a = np.asarray(im).copy()
    a[::5] = 40                                                                # rows of ink, under half of it all
    im = Image.fromarray(a)
    cut = np.zeros((2, *a.shape), bool)
    for k, band in enumerate((G.Band(0, 120, 0, fall), G.Band(120, 300, fall, 0, True))):
        out = np.asarray(_cut_out(im, band, scale))
        top = 0 if k == 0 else a.shape[0] - out.shape[0]
        cut[k, top:top + out.shape[0]] = out < 100
    ink = a < 100
    assert not (cut[0] & cut[1]).any()
    assert not (cut.any(axis=0) & ~ink).any()
    assert (ink & ~cut.any(axis=0)).sum(axis=0).max() <= scale                 # the px along a tilted cut, white there
