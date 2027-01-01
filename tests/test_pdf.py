"""Tests for the PDF front-end (issue #1, items 4 and 7)."""
from __future__ import annotations

import io

import pytest
from PIL import Image

pymupdf = pytest.importorskip("pymupdf", reason="PDF support is an optional extra")

from newspaper_ocr import pdf  # noqa: E402
from newspaper_ocr.pdf import page_images, rotate_image  # noqa: E402


def _png(w: int, h: int, color: str) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def google_scan(tmp_path):
    """A PDF shaped like a Google scan: banner strip embedded before the page.

    The banner is deliberately first in the page's image list and far smaller
    than the scan, which is exactly the case that makes ``images[0]`` wrong.
    """
    path = tmp_path / "google.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_image(pymupdf.Rect(0, 0, 612, 60), stream=_png(1000, 200, "red"))
    page.insert_image(pymupdf.Rect(0, 60, 612, 792), stream=_png(2400, 3000, "blue"))
    doc.save(str(path))
    doc.close()
    return path


@pytest.fixture
def two_page_pdf(tmp_path):
    path = tmp_path / "issue.pdf"
    doc = pymupdf.open()
    for color in ("blue", "green"):
        page = doc.new_page(width=612, height=792)
        page.insert_image(pymupdf.Rect(0, 0, 612, 792), stream=_png(1200, 1600, color))
    doc.save(str(path))
    doc.close()
    return path


class TestEmbeddedImageSelection:
    def test_picks_largest_embedded_image_not_the_first(self, google_scan):
        (image,) = page_images(google_scan)
        assert image.size == (2400, 3000)
        # Blue is the scan; red would mean we grabbed the banner.
        assert image.getpixel((5, 5)) == (0, 0, 255)

    def test_renders_pages_with_no_embedded_image(self, tmp_path):
        path = tmp_path / "vector.pdf"
        doc = pymupdf.open()
        doc.new_page(width=612, height=792).insert_text((72, 72), "Born digital")
        doc.save(str(path))
        doc.close()

        (image,) = page_images(path, dpi=150)
        # 612pt at 150dpi = 8.5in * 150 = 1275px wide.
        assert image.size == (1275, 1650)

    def test_prefer_embedded_false_forces_a_render(self, google_scan):
        (image,) = page_images(google_scan, dpi=72, prefer_embedded=False)
        assert image.size == (612, 792)


class TestRotation:
    def test_ninety_degrees_is_clockwise(self):
        image = Image.new("RGB", (100, 200), "white")
        image.putpixel((0, 0), (255, 0, 0))

        rotated = rotate_image(image, 90)
        w, _h = rotated.size

        assert rotated.size == (200, 100)
        # Clockwise sends the top-left corner to the top-right.
        assert rotated.getpixel((w - 1, 0)) == (255, 0, 0)

    def test_rotation_is_applied_to_pdf_pages(self, google_scan):
        (image,) = page_images(google_scan, rotate=90)
        assert image.size == (3000, 2400)

    def test_one_eighty_preserves_dimensions(self, google_scan):
        (image,) = page_images(google_scan, rotate=180)
        assert image.size == (2400, 3000)

    def test_zero_is_a_noop(self, google_scan):
        (image,) = page_images(google_scan, rotate=0)
        assert image.size == (2400, 3000)

    @pytest.mark.parametrize("degrees", [45, -90, 360, "90"])
    def test_rejects_other_angles(self, degrees):
        with pytest.raises(ValueError, match="rotate must be"):
            rotate_image(Image.new("RGB", (10, 10)), degrees)

    def test_bad_angle_is_rejected_before_the_file_is_opened(self, tmp_path):
        """Validation shouldn't depend on the PDF being readable."""
        with pytest.raises(ValueError, match="rotate must be"):
            next(page_images(tmp_path / "does-not-exist.pdf", rotate=45))


class TestMultiPage:
    def test_yields_one_image_per_page(self, two_page_pdf):
        images = list(page_images(two_page_pdf))
        assert len(images) == 2
        assert images[0].getpixel((5, 5)) == (0, 0, 255)
        assert images[1].getpixel((5, 5)) == (0, 128, 0)

    def test_pages_selects_a_subset(self, two_page_pdf):
        images = list(page_images(two_page_pdf, pages=[1]))
        assert len(images) == 1
        assert images[0].getpixel((5, 5)) == (0, 128, 0)

    def test_is_lazy(self, two_page_pdf):
        """Pages are produced on demand, not buffered up front."""
        import inspect

        assert inspect.isgenerator(page_images(two_page_pdf))


class TestPipelineIntegration:
    def test_ocr_pdf_runs_the_pipeline_per_page(self, two_page_pdf):
        from newspaper_ocr.pipeline import Pipeline

        pipe = Pipeline.__new__(Pipeline)
        seen: list[tuple[int, int]] = []

        def _run(image):
            seen.append(image.size)
            return f"page {len(seen)}"

        pipe.run = _run

        results = pipe.ocr_pdf(two_page_pdf, rotate=90)

        assert results == ["page 1", "page 2"]
        # Rotation reaches the pipeline, not just the caller.
        assert seen == [(1600, 1200), (1600, 1200)]


def test_a_16_bit_scan_in_a_pdf_keeps_its_greys(tmp_path):
    import numpy as np
    gray = np.tile(np.linspace(0, 65535, 300).astype(np.uint16), (400, 1))
    buf = io.BytesIO()
    Image.fromarray(gray).save(buf, "JPEG2000")
    doc = pymupdf.open()
    page = doc.new_page(width=300, height=400)
    page.insert_image(page.rect, stream=buf.getvalue())
    doc.save(str(tmp_path / "deep.pdf"))
    out = np.asarray(next(page_images(tmp_path / "deep.pdf")).convert("L")).astype(int)
    assert np.abs(out - (gray >> 8)).max() <= 2


@pytest.mark.parametrize("sharper", [1, 2])
def test_clear_paper_in_a_pdf_is_white(tmp_path, monkeypatch, sharper):
    """The stored colour is black all over; only the mask says where the ink is."""
    monkeypatch.setattr(pdf, "DEFAULT_DPI", 72)                # so that it comes out in the mask's own pixels
    import numpy as np
    alpha = np.zeros((400 * sharper, 300 * sharper), np.uint8)
    alpha[100 * sharper:200 * sharper] = 255
    ink, mask = io.BytesIO(), io.BytesIO()
    Image.new("RGB", (300, 400)).save(ink, "PNG")
    Image.fromarray(alpha).save(mask, "PNG")
    doc = pymupdf.open()
    page = doc.new_page(width=300, height=400)
    page.insert_image(page.rect, stream=ink.getvalue(), mask=mask.getvalue())
    doc.save(str(tmp_path / "clear.pdf"))
    out = np.asarray(next(page_images(tmp_path / "clear.pdf")).convert("L"))
    assert np.array_equal(out, 255 - alpha)


def _layered(path, paper, layer, clear=True):
    """A page of two images: paper with ink at the top, and over it a black layer that shows only at the bottom."""
    import numpy as np
    w, h = paper
    under = np.full((h, w), 230, np.uint8)
    under[h // 10:h // 5] = 20
    alpha = np.full(layer[::-1], 0 if clear else 255, np.uint8)
    alpha[-layer[1] // 5:] = 255
    files = [io.BytesIO() for _ in range(3)]
    for f, im in zip(files, (Image.fromarray(under), Image.new("RGB", layer), Image.fromarray(alpha))):
        im.save(f, "PNG")
    doc = pymupdf.open()
    page = doc.new_page(width=300, height=400)
    page.insert_image(page.rect, stream=files[0].getvalue())
    page.insert_image(page.rect, stream=files[1].getvalue(), mask=files[2].getvalue())
    doc.save(str(path))
    return path


@pytest.mark.parametrize("paper, layer", [((600, 800), (900, 1200)), ((900, 1200), (600, 800))])
def test_a_page_in_layers_keeps_them_all(tmp_path, monkeypatch, paper, layer):
    monkeypatch.setattr(pdf, "DEFAULT_DPI", 100)
    im = next(page_images(_layered(tmp_path / "layers.pdf", paper, layer))).convert("L")
    assert im.size == (900, 1200)                            # the sharper layer's
    assert [round(im.getpixel((450, y)) / 10) for y in (180, 600, 1150)] == [2, 23, 0]


def test_a_scan_with_a_mask_that_hides_nothing_is_taken_as_it_is(tmp_path, monkeypatch):
    path = _layered(tmp_path / "opaque.pdf", (300, 400), (601, 799), clear=False)
    monkeypatch.setattr(pymupdf.Page, "get_pixmap", lambda *a, **kw: pytest.fail("rendered"))
    assert next(page_images(path)).size == (601, 799)


@pytest.mark.parametrize("kind", ["stencil", "one clear colour"])
def test_a_text_layer_without_a_mask_image_is_kept(tmp_path, kind):
    """A sharp strip of text over a coarser scan: its clear parts are a 1-bit image's, or a colour's."""
    import numpy as np
    paper = io.BytesIO()
    Image.new("L", (850, 1100), 230).save(paper, "PNG")
    bits = np.ones((150, 1200), np.uint8)                    # 1: clear
    bits[:, 600:610] = 0
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_image(page.rect, stream=paper.getvalue())
    strip = io.BytesIO()
    Image.fromarray(bits * 255).save(strip, "PNG")
    x = page.insert_image(pymupdf.Rect(72, 72, 72 + 288, 72 + 36), stream=strip.getvalue())
    how = "/ImageMask true" if kind == "stencil" else "/ColorSpace/DeviceGray/Mask[1 1]"
    doc.update_object(x, f"<</Type/XObject/Subtype/Image/Width 1200/Height 150/BitsPerComponent 1{how}>>")
    doc.update_stream(x, np.packbits(bits, axis=1).tobytes())
    doc.save(str(tmp_path / "strip.pdf"))
    out = np.asarray(next(page_images(tmp_path / "strip.pdf")).convert("L"))
    assert out.shape == (3300, 2550)                         # the strip's 300 dpi, not the paper's 100
    assert out[375, 300 + 605] == 0 and abs(int(out[375, 400]) - 230) <= 1


def test_a_layered_page_is_never_rendered_coarser_than_the_default(tmp_path):
    """The dateline of a page may be a layer of its own, too thin to count as one."""
    im = next(page_images(_layered(tmp_path / "coarse.pdf", (150, 200), (150, 200))))
    assert im.size == (1250, 1667)                           # 300 x 400 pt at 300 dpi
