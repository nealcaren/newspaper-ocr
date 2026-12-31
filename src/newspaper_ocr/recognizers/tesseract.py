from __future__ import annotations
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from newspaper_ocr.models import Line, ReadWord, Region
from newspaper_ocr.print_size import DEFAULT_TARGET, TARGET, enlarge, scale_for
from newspaper_ocr.recognizers.base import LineRecognizer
from newspaper_ocr.stray_marks import join_words


# Bundled tessdata directory (ships with the package)
_BUNDLED_TESSDATA = Path(__file__).resolve().parent.parent / "tessdata"

# Word boxes instead of plain text.  Not the "tsv" config file: a tessdata folder of one's own has none.
_TSV = ["-c", "tessedit_create_tsv=1", "-c", "tessedit_create_txt=0"]


def region_input(region: Region, model: str, upscale: bool) -> tuple[np.ndarray, float]:
    """The region's crop in grey, enlarged when its print is small (see print_size), and the scale."""
    gray = np.asarray(region.image.convert("L"))
    scale = scale_for(gray, TARGET.get(model, DEFAULT_TARGET)) if upscale else 1.0
    return enlarge(gray, scale), scale


def set_words(region: Region, tsv: str, scale: float) -> None:
    """Fill *region*'s ``read_words``, text and confidence from Tesseract's TSV of its crop."""
    region.read_words = []
    for row in tsv.splitlines():
        f = row.split("\t", 11)
        if len(f) < 12 or f[0] != "5" or not f[11].strip():
            continue
        x, y, w, h = (int(v) / scale for v in f[6:10])
        x, y = x + region.bbox.x0, y + region.bbox.y0
        region.read_words.append(ReadWord((x, y, x + max(w, 1), y + max(h, 1)), f[11].strip(), float(f[10]),
                                          (int(f[2]), int(f[3]), int(f[4]))))
    region.text = join_words(region.read_words)


class TesseractRecognizer(LineRecognizer):
    upscale = True                  # for one pickled before the setting existed

    def __init__(
        self,
        model: str = "eng",
        tessdata_dir: str | Path | None = None,
        mode: str = "region",
        upscale: bool = True,
    ):
        """
        Tesseract OCR recognizer using subprocess calls.

        Parameters
        ----------
        model : str
            Tesseract language/model name (e.g. "eng", "news_combo_fast").
        tessdata_dir : str or Path, optional
            Custom tessdata directory.  When *None* the recognizer checks
            the bundled ``models/tessdata/`` directory first, falling back
            to Tesseract's default search path.
        mode : str
            "line" (psm 7, one call per line) or "region" (psm 6, one call per region).
        upscale : bool
            Enlarge a region whose print is small, up to 3x, before reading it
            (see :mod:`newspaper_ocr.print_size`).  Single lines are read as they are.
        """
        if mode not in ("line", "region"):
            raise ValueError(f"mode must be 'line' or 'region', got '{mode}'")
        self.model = model
        # Auto-detect bundled tessdata when no explicit dir given
        if tessdata_dir is None:
            bundled = _BUNDLED_TESSDATA
            if (bundled / f"{model}.traineddata").exists():
                tessdata_dir = bundled
        self.tessdata_dir = str(tessdata_dir) if tessdata_dir else None
        self.mode = mode
        self.upscale = upscale
        self._check_installed()

    def _check_installed(self):
        try:
            subprocess.run(["tesseract", "--version"], capture_output=True, check=True)
        except FileNotFoundError:
            raise ImportError(
                "Tesseract is not installed. Install with:\n"
                "  macOS: brew install tesseract\n"
                "  Ubuntu: apt install tesseract-ocr"
            )

    def _build_cmd(self, image_path: str, psm: str) -> list[str]:
        cmd = ["tesseract", image_path, "stdout", "--psm", psm]
        if self.tessdata_dir:
            cmd.extend(["--tessdata-dir", self.tessdata_dir])
        cmd.extend(["-l", self.model])
        return cmd

    def recognize(self, line: Line) -> Line:
        """Recognize text in a single line crop (psm 7)."""
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            line.image.save(f.name)
            cmd = self._build_cmd(f.name, "7")
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            Path(f.name).unlink(missing_ok=True)
        line.text = result.stdout.strip()
        line.confidence = 0.9 if line.text else 0.0
        return line

    def recognize_region(self, region: Region) -> Region:
        """Recognize all text in a region crop using Tesseract's internal line segmentation (psm 6)."""
        gray, scale = region_input(region, self.model, self.upscale)
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "region.png")
            cv2.imwrite(path, gray)
            result = subprocess.run(self._build_cmd(path, "6") + _TSV, capture_output=True,
                                    encoding="utf-8", errors="replace", timeout=60 * scale ** 2)
        set_words(region, result.stdout, scale)
        region.confidence = 0.9 if region.text else 0.0
        return region
