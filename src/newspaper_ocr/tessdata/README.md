Tesseract models for historical newspapers.

**`news_alto_fast.traineddata`** is a modified version of `eng.traineddata` from
[tessdata_best](https://github.com/tesseract-ocr/tessdata_best), under the Apache License 2.0 (`LICENSE` here). In
December 2026 it was fine-tuned on 38,527 lines from 99 Black newspapers of 1900-1934 and converted to integers. The
text of the lines was read by GLM-OCR and kept where a second reader agreed on every word; no person transcribed it.

**`news_combo_fast.traineddata`** was fine-tuned earlier on about 60,000 lines of pre-1930 newspaper text.
