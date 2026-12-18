from newspaper_ocr.formatters.base import Formatter
from newspaper_ocr.models import PageLayout


class HocrFormatter(Formatter):
    def format(self, layout: PageLayout) -> str:
        lines = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            '<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.0 Transitional//EN" "http://www.w3.org/TR/xhtml1/DTD/xhtml1-transitional.dtd">',
            '<html xmlns="http://www.w3.org/1999/xhtml">',
            "<head><title>OCR Output</title></head>",
            "<body>",
            f'  <div class="ocr_page" title="bbox 0 0 {layout.width} {layout.height}">',
        ]
        for i, region in enumerate(layout.regions):
            rb = region.bbox
            lines.append(f'    <div class="ocr_carea" id="block_{i}" title="bbox {rb.x0} {rb.y0} {rb.x1} {rb.y1}">')
            for j, line in enumerate(region.lines):
                lb = line.bbox
                if getattr(line, "words", None):   # lines pickled before Line.words lack it
                    # Word boxes (Pipeline(word_boxes=True)): one ocrx_word per word,
                    # x_wconf from how its box was found (see word_boxes).
                    words = " ".join(
                        f'<span class="ocrx_word" id="word_{i}_{j}_{k}" title="bbox {w.bbox.x0} {w.bbox.y0} '
                        f'{w.bbox.x1} {w.bbox.y1}; x_wconf {round(100 * w.confidence)}">{_escape(w.text)}</span>'
                        for k, w in enumerate(line.words))
                    lines.append(f'      <span class="ocr_line" id="line_{i}_{j}" title="bbox {lb.x0} {lb.y0} {lb.x1} {lb.y1}">{words}</span>')
                    continue
                lines.append(f'      <span class="ocr_line" id="line_{i}_{j}" title="bbox {lb.x0} {lb.y0} {lb.x1} {lb.y1}">{_escape(line.text)}</span>')
            lines.append("    </div>")
        lines.append("  </div>")
        lines.append("</body>")
        lines.append("</html>")
        return "\n".join(lines)


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
