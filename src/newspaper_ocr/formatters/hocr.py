from dataclasses import replace

from newspaper_ocr.formatters.alto import region_lines
from newspaper_ocr.formatters.base import Formatter
from newspaper_ocr.models import BBox, Line, PageLayout, Word


class HocrFormatter(Formatter):
    """hOCR: a box per region and per line.

    A region read whole has text but no lines.  Tesseract still says where each word was, and the lines come from that.
    For other models the words are laid out over the region's box, as in the ALTO, so those positions are estimates.
    """

    def format(self, layout: PageLayout) -> str:
        lines = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            '<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.0 Transitional//EN" "http://www.w3.org/TR/xhtml1/DTD/xhtml1-transitional.dtd">',
            '<html xmlns="http://www.w3.org/1999/xhtml">',
            "<head><title>OCR Output</title></head>",
            "<body>",
            f'  <div class="ocr_page" title="bbox 0 0 {layout.width} {layout.height}">',
        ]
        cw = max(4.0, layout.width / 600)                  # a character's width, as AltoFormatter guesses it
        for i, region in enumerate(layout.regions):
            rb = region.bbox
            lines.append(f'    <div class="ocr_carea" id="block_{i}" title="bbox {rb.x0} {rb.y0} {rb.x1} {rb.y1}">')
            for j, line in enumerate(_lines(region, cw)):
                lb = line.bbox
                lines.append(f'      <span class="ocr_line" id="line_{i}_{j}" title="bbox {lb.x0} {lb.y0} {lb.x1} {lb.y1}">{_escape(line.text)}</span>')
            lines.append("    </div>")
        lines.append("  </div>")
        lines.append("</body>")
        lines.append("</html>")
        return "\n".join(lines)


def _lines(region, cw: float) -> list:
    if any((line.text or "").strip() for line in region.lines):
        return region.lines
    rows: dict = {}
    for w in region.read_words:
        rows.setdefault(w.line, []).append(Word(BBox(*map(round, w.box)), w.text, w.confidence / 100))
    read = [Line(BBox(min(w.bbox.x0 for w in ws), min(w.bbox.y0 for w in ws),
                      max(w.bbox.x1 for w in ws), max(w.bbox.y1 for w in ws)), None, words=ws) for ws in rows.values()]
    lines, b = region_lines(replace(region, lines=read), cw), region.bbox
    for ln in lines:
        if ln.words and ln.words[-1].hyphen == 1 and not ln.text.endswith("-"):      # split over two printed lines
            ln.text += "-"
    for ln in lines:                                       # a tiny region's words can be laid out past its edge
        x0, y0 = min(max(ln.bbox.x0, b.x0), b.x1 - 1), min(max(ln.bbox.y0, b.y0), b.y1 - 1)
        ln.bbox = BBox(x0, y0, max(x0 + 1, min(ln.bbox.x1, b.x1)), max(y0 + 1, min(ln.bbox.y1, b.y1)))
    return lines or region.lines


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
