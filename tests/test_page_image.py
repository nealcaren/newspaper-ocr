"""Pages Pillow's convert("RGB") spoils: 16-bit scans and transparent images."""
import io

import numpy as np
import pytest
from PIL import Image

from newspaper_ocr import Pipeline
from newspaper_ocr import profiles
from newspaper_ocr.page_image import to_rgb
from newspaper_ocr.runner import PageRef, load_page

GRAY = np.array([[0, 60, 128, 200, 255]] * 8, np.uint8)          # ink to paper


def _saved(im, fmt, **kw):
    b = io.BytesIO()
    im.save(b, fmt, **kw)
    return b.getvalue()


def _open(im, fmt, **kw):
    return Image.open(io.BytesIO(_saved(im, fmt, **kw)))


def _same(im, want=GRAY):
    assert im.mode == "RGB"
    assert np.abs(np.asarray(im).astype(int) - want[..., None]).max() <= 1


@pytest.mark.parametrize("fmt", ["PNG", "TIFF", "JPEG2000"])
@pytest.mark.parametrize("bits", range(8, 17))
def test_a_16_bit_scan_keeps_its_greys(fmt, bits):
    a = (GRAY / 255 * (2 ** bits - 1)).round().astype(np.uint16)
    _same(to_rgb(_open(Image.fromarray(a), fmt)))


def test_a_16_bit_page_with_no_pure_white_keeps_its_brightness():
    paper = to_rgb(Image.fromarray(np.full((4, 4), 0xC000, np.uint16)))
    assert paper.getpixel((0, 0)) == (191, 191, 191)


@pytest.mark.parametrize("dtype", [np.int32, ">u2"])
def test_the_other_16_bit_modes(dtype):
    a = (GRAY.astype(np.uint16) * 257).astype(dtype)
    im = Image.fromarray(a) if dtype is np.int32 else Image.frombytes("I;16B", GRAY.shape[::-1], a.tobytes())
    _same(to_rgb(im))


@pytest.mark.parametrize("bits", [12, 14, 16])
def test_a_16_bit_tiff_whose_zero_is_white(bits):
    a = ((255 - GRAY) / 255 * (2 ** bits - 1)).round().astype(np.uint16)
    _same(to_rgb(_open(Image.fromarray(a), "TIFF", tiffinfo={262: 0})))


@pytest.mark.parametrize("mode", ["RGBA", "LA"])
def test_transparent_paper_is_white(mode):
    a = np.zeros((8, 5, 4), np.uint8)
    a[:, 0, 3] = 255                                             # black ink on nothing
    _same(to_rgb(_open(Image.fromarray(a).convert(mode), "PNG")), np.array([[0, 255, 255, 255, 255]] * 8))


@pytest.mark.parametrize("mode", ["P", "L", "RGB", "1"])
def test_one_colour_marked_transparent_is_white(mode):
    im = Image.fromarray(np.array([[0, 255, 255, 0]] * 8, np.uint8)).convert("1")
    im = im.convert("L").point(lambda v: 10 if v else 200).convert(mode) if mode != "1" else im
    clear = {"P": im.getpixel((1, 0)), "L": 10, "RGB": (10, 10, 10), "1": 0}[mode]
    out = np.asarray(to_rgb(_open(im, "PNG", transparency=clear)))[0, :, 0].tolist()
    assert out == ([255] * 4 if mode == "1" else [200, 255, 255, 200])


def test_a_page_whose_alpha_is_all_zero_is_not_hidden():
    a = np.dstack([GRAY, GRAY, GRAY, np.zeros_like(GRAY)])
    _same(to_rgb(Image.fromarray(a)))


@pytest.mark.parametrize("mode", ["RGB", "L", "CMYK", "1"])
def test_other_images_are_converted_as_before(mode):
    im = Image.fromarray(GRAY).convert(mode)
    assert np.array_equal(to_rgb(im), im.convert("RGB"))


def test_both_ways_of_reading_load_them(tmp_path):
    data = _saved(Image.fromarray(GRAY.astype(np.uint16) * 257), "PNG")
    path = tmp_path / "page.png"
    path.write_bytes(data)
    p = profiles.get("newsprint-2026")
    for im in (Pipeline._load_image(path), Pipeline._load_image(Image.open(path)), load_page(path, p),
               load_page(PageRef("page.png", data), p), load_page(Image.open(path), p)):
        _same(im)


def test_an_rgb_page_with_a_transparent_colour_goes_through_the_pipelines_loader():
    im = Image.new("RGB", (4, 4), (10, 10, 10))
    im.putpixel((3, 3), (90, 90, 90))
    im = _open(im, "PNG", transparency=(10, 10, 10))
    assert Pipeline._load_image(im).getpixel((0, 0)) == (255, 255, 255)


def test_the_grain_of_a_blank_16_bit_tiff_whose_zero_is_white_stays_faint():
    a = np.arange(250, dtype=np.uint16).reshape(10, 25)
    assert np.asarray(to_rgb(_open(Image.fromarray(a), "TIFF", tiffinfo={262: 0}))).min() >= 239


def test_a_speck_at_full_white_does_not_darken_a_12_bit_page():
    a = np.full((50, 50), 3900, np.uint16)
    a[0, 0], a[1] = 65535, 400
    out = np.asarray(to_rgb(Image.fromarray(a)))[..., 0]
    assert (out[0, 0], out[1, 0], out[2, 0]) == (255, 25, 243)


@pytest.mark.parametrize("clear", [0, 65535])
def test_a_16_bit_png_with_a_clear_value(clear):
    a = np.array([[clear, 400, 4095]], np.uint16)                # a 12-bit scan
    out = np.asarray(to_rgb(_open(Image.fromarray(a), "PNG", transparency=clear)))[0, :, 0]
    assert out.tolist() == [255, 25, 255]


def test_a_page_number_alone_on_a_16_bit_tiff_whose_zero_is_white():
    a = np.full((500, 500), 3855, np.uint16)
    a[:5, :5] = 60000
    out = np.asarray(to_rgb(_open(Image.fromarray(a), "TIFF", tiffinfo={262: 0})))[..., 0]
    assert (out[9, 9], out[0, 0]) == (240, 22)


def test_a_16_bit_colour_pngs_clear_value():
    """As Pillow opens it: 8-bit pixels, and the value still in 16."""
    im = Image.new("RGB", (3, 1), (128, 128, 128))
    im.putpixel((0, 0), (0, 0, 0))
    im.info["transparency"] = (32768, 32768, 32768)
    assert np.asarray(to_rgb(im))[0, :, 0].tolist() == [0, 255, 255]
    assert im.info["transparency"] == (32768, 32768, 32768)


def test_a_bad_pixel_on_a_12_bit_tiff_whose_zero_is_white():
    a = np.full((200, 200), 240, np.uint16)
    a[50:60] = 3800
    a[0, 0] = 65535
    out = np.asarray(to_rgb(_open(Image.fromarray(a), "TIFF", tiffinfo={262: 0})))[..., 0]
    assert (out[9, 9], out[55, 0]) == (240, 18)
