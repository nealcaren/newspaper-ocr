# Scores on NewsBench

[NewsBench](https://github.com/nealcaren/newsbench) is a set of dense, multi-column historical newspaper pages with
reference texts. `overall` is 1 − the character error rate, averaged over the pages, so it counts reading order.
`bowF1` compares the words in any order. Higher is better for both.

Some of the profile's rules were found by looking at NewsBench pages, so its scores may flatter it. A pair of very dense
pages decides many of the differences below.

## Current: 19 pages

One run each. The 0.17.0 scores use NewsBench `3818351`; most come from run files that aren't in this repository.

| Setup | Measured | overall | bowF1 |
|:---|:---|:---:|:---:|
| DocLayout-YOLO + GLM-OCR on vLLM (`doclayout-glm-vllm` in [the regression benchmark](../benchmarks/regression/)) | 0.17.0 | 0.990 | 0.992 |
| `--backend glm-ocr`, the same as `--profile newsprint-2026` | 0.17.0 | 0.988 | 0.990 |
| DocLayout-YOLO + Tesseract, `news_alto_fast` | 0.17.0 | 0.972 | 0.958 |
| MinerU2.5 on vLLM + DocLayout-YOLO hole fill | December 2026, `715481e` | 0.972 | 0.979 |
| DocLayout-YOLO + Tesseract, `eng` | 0.17.0 | 0.971 | 0.942 |

MinerU was not scored again for 0.17.0, and its reference version isn't recorded. The profile has the lower NewsBench score of the two GLM-OCR setups, but it left
out fewer printed words on 47 Dangerous Press pages (3,023 against 5,203 of 128,375; an unpublished comparison).

**Models that read a page by themselves**, without newspaper-ocr, rescored in January 2027 on the same 19 pages
(unpublished):

| Model | overall |
|:---|:---:|
| PaddleOCR-VL 1.8 | 0.982 |
| MiniCPM-OCR | 0.980 |
| OvisOCR3 | 0.977 |
| OvisOCR2 | 0.945 |
| dots.mocr | 0.937 |
| Chandra 2 | 0.869 |

PaddleOCR-VL and MiniCPM-OCR find the layout first, as newspaper-ocr does. Most of the distance between these models comes
from the two densest pages, about 10,000 words each, where some whole-page models leave out a large part of the text.

This replaces an earlier table of 15 pages, which gave OvisOCR2 -0.230, dots.ocr 0.533, TeleOCR -0.322 and MinerU2.5 0.966.
OvisOCR2 scored far higher when it was run and scored again. dots.ocr and TeleOCR were not.

## Older: 15 pages, versions 0.6 to 0.10

Kept for comparing setups with each other. **Don't compare these with the table above**: the pages, the reference texts
and the code have all changed. This is a selection.

| Detector | Recognizer | newspaper-ocr | overall | cased | bowF1 | $/100pg |
|:---|:---|:---:|:---:|:---:|:---:|:---:|
| MinerU2.5 + DocLayout holes | MinerU2.5 | 0.9.0 | 0.974 | 0.957 | 0.985 | $0.00 |
| MinerU2.5 (vLLM) + DocLayout holes | MinerU2.5 | 0.10.0 | 0.973 | 0.956 | 0.986 | $0.00 |
| DocLayout-YOLO | PaddleOCR-VL | 0.8.1 | 0.970 | 0.953 | 0.985 | $0.00 |
| MinerU2.5 | MinerU2.5 | 0.9.0 | 0.966 | 0.950 | 0.981 | $0.00 |
| DocLayout-YOLO | GLM-OCR | 0.8.1 | 0.959 | 0.943 | 0.985 | $0.00 |
| PaddleX | GLM-OCR | 0.7.0 | 0.937 | 0.922 | 0.980 | $0.00 |
| PaddleX | Gemini-flash-lite | 0.7.0 | 0.936 | 0.915 | 0.944 | $4.51 |
| DocLayout-YOLO | Tesseract | 0.8.1 | 0.919 | 0.889 | 0.910 | $0.00 |
| PaddleX | GLM-OCR | 0.6.0 | 0.919 | 0.905 | 0.961 | $0.00 |
| PaddleX | Tesseract | 0.7.0 | 0.899 | 0.874 | 0.891 | $0.00 |
| none (whole page) | Gemini-flash-lite | — | 0.820 | 0.803 | 0.867 | $2.88 |
| AS-YOLO | PaddleOCR-VL | 0.8.1 | 0.816 | 0.801 | 0.937 | $0.00 |
| AS-YOLO | GLM-OCR | 0.8.1 | 0.803 | 0.788 | 0.942 | $0.00 |
| none (whole page) | Tesseract | — | 0.677 | 0.662 | 0.844 | $0.00 |
| AS-YOLO | Tesseract | 0.8.1 | 0.620 | 0.602 | 0.706 | $0.00 |

`cased` is the overall score with capitals and punctuation counted. `$/100pg` is API spend; $0 is local. Versions 0.8.1 to
0.10.0 ran on an L40S GPU, 0.6.0 and 0.7.0 on a Mac and hosted APIs. What these runs showed:

- **Layout detection pays on dense pages.** Tesseract went from 0.677 on whole pages to 0.919 with layout detection, and
  Gemini-flash-lite from 0.820 to 0.936.
- **The detector mattered more than the recognizer.** With the recognizer fixed, changing the detector moved the score by
  about 0.15 for GLM-OCR and PaddleOCR-VL, and 0.30 for Tesseract.
- **The second pass over missed print helped the weaker detector.** With PaddleX, it took GLM-OCR from 0.919 to 0.937. With
  DocLayout-YOLO it changed little.

### Hosted models

The same model given the whole page in one call, or read region by region through newspaper-ocr with DocLayout-YOLO. The cost is
for the second way:

| Recognizer | whole page | + newspaper-ocr | Δ | $/100pg |
|:---|:---:|:---:|:---:|:---:|
| gpt-5.6-luna | 0.503 | 0.975 | +0.47 | $4.68 |
| gemini-3.5-flash-lite | 0.820 | 0.958 | +0.14 | $2.41 |
| mistral-small-2603 | 0.202 | 0.958 | +0.76 | $0.82 |
| deepseek-v4.1-flash | — | 0.957 | — | $3.47 |
| glm-5.3-flash | — | 0.938 | — | $0.76 |
| gemma-3-27b-it | 0.226 | 0.921 | +0.70 | $0.43 |

## MinerU with DocLayout-YOLO hole fill

MinerU2.5 finds its own layout and reading order, but misses some blocks. DocLayout-YOLO adds only the inked boxes MinerU
missed, and MinerU reads everything. Use an NVIDIA GPU: it also runs on a Mac or a CPU, but far too slowly to be practical.

```bash
pip install "newspaper-ocr[mineru,doclayout]"
newspaper-ocr page.jpg --detector mineru --hole-fill-detector doclayout_yolo --backend mineru
```

```python
from newspaper_ocr import Pipeline

pipe = Pipeline(detector="mineru", hole_fill_detector="doclayout_yolo", recognizer="mineru")
```

On the older 15 pages (`miss%` is the estimate of omitted words reported in those runs):

| System | overall | cased | bowF1 | miss% | $/100pg |
|:---|:---:|:---:|:---:|:---:|:---:|
| MinerU + DocLayout holes (0.9.0) | 0.974 | 0.957 | 0.985 | 1.6 | $0.00 |
| MinerU2.5 alone (0.9.0) | 0.966 | 0.950 | 0.981 | 2.7 | $0.00 |
| DocLayout + PaddleOCR-VL (0.8.1) | 0.970 | 0.953 | 0.985 | 1.8 | $0.00 |
| DocLayout + gpt-5.6-luna (hosted) | 0.975 | 0.951 | 0.951 | 3.6 | $4.68 |

With the `mineru-vllm` extra, and `mineru-vllm` as detector and backend, it took about 8 s a page on an L40S instead of
about 80, at the same accuracy (0.973). See the guide on [combining detectors](guide.md#combining-detectors-hole-fill) and
[MinerU backends](guide.md#mineru-backends).

See [error-analysis.md](error-analysis.md) for where these setups missed or repeated text, cropped from the scans, and
[benchmarks/newsbench](../benchmarks/newsbench/) for the scripts that ran the whole-page models.
