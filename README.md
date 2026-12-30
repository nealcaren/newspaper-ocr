# newspaper-ocr

Modular OCR pipeline for historical newspaper scans. Three-phase architecture with swappable backends at every stage.

## Pipeline

```
           Phase 1                    Phase 2                    Phase 3
           LAYOUT                     OCR                        POST-PROCESSING

          ┌──────────────────────┐   ┌──────────────────────┐   ┌──────────────────────┐
          │ Detection            │   │ Recognition          │   │ Text Cleaning        │
          │ (AS YOLO,            │   │ (Tesseract,          │   │ (dehyphenation,      │
Image ──→ │  DocLayout-YOLO,     │──→│  tesserocr, Kraken,  │──→│  line joining)       │──→ Output
JP2/JPG/  │  PP-DocLayout,       │   │  TrOCR, GLM-OCR,     │   │                      │    text
PNG/PDF   │  MinerU2.5;          │   │  LightOnOCR,         │   │ Spell Check          │    json
          │  + hole fill)        │   │  PaddleOCR-VL,       │   │ (SymSpell)           │    hOCR
          │ Layout Proc.         │   │  MinerU2.5, EffOCR,  │   │                      │    viewer
          │ (reading order,      │   │  hosted VLMs)        │   │                      │
          │  dedup, merge)       │   │                      │   │                      │
          └──────────────────────┘   └──────────────────────┘   └──────────────────────┘
```

**Phase 1 — Layout:** Detect regions (articles, headlines, ads) and text lines. Reorder into newspaper reading order (columns left-to-right, top-to-bottom). Deduplicate overlapping detections, fill gaps.

**Phase 2 — OCR:** Recognize text in each detected line or region. Swappable backends with different speed/accuracy tradeoffs.

**Phase 3 — Post-Processing:** Reconstruct continuous text from OCR'd lines. Rejoin hyphenated words across line breaks. Join continuation lines into paragraphs. Optional spell correction.

## Installation

```bash
pip install newspaper-ocr

# Tesseract (requires system install):
#   macOS: brew install tesseract
#   Ubuntu: apt install tesseract-ocr

# Linux + CUDA GPU, alternative: MinerU2.5 + DocLayout-YOLO hole fill
pip install "newspaper-ocr[mineru,doclayout]"

# Recommended (Mac or CUDA): DocLayout-YOLO + GLM-OCR
pip install "newspaper-ocr[doclayout]"    # DocLayout-YOLO detector
pip install "newspaper-ocr[glm-ocr]"      # GLM-OCR vision-language model

# Other optional backends:
pip install "newspaper-ocr[paddlex]"      # PP-DocLayout detector
pip install "newspaper-ocr[paddleocr-vl]" # PaddleOCR-VL VLM
pip install "newspaper-ocr[kraken]"       # Kraken OCR (fast, GPU optional)
pip install "newspaper-ocr[trocr]"        # TrOCR (fine-tuned, GPU recommended)
pip install "newspaper-ocr[lightonocr]"   # LightOnOCR (GPU required)
pip install "newspaper-ocr[api]"          # OpenAI/OpenRouter or any OpenAI-compatible endpoint
pip install "newspaper-ocr[pdf]"          # multi-page PDF input

# EfficientOCR (installed separately from fork):
pip install git+https://github.com/nealcaren/efficient_ocr.git
```

## Quick Start

### Python

```python
from newspaper_ocr import Pipeline

# Default: auto detector (DocLayout-YOLO when installed) + Tesseract recognition
pipe = Pipeline()
text = pipe.ocr("page.jp2")

# Linux + CUDA GPU, alternative: MinerU2.5 reads the page, DocLayout-YOLO fills its holes
pipe = Pipeline(detector="mineru", hole_fill_detector="doclayout_yolo", recognizer="mineru")

# Recommended (Mac or CUDA): DocLayout-YOLO + GLM-OCR
pipe = Pipeline(recognizer="glm-ocr")     # detector="auto" -> doclayout_yolo

# Multi-page PDF: one result per page
pages = pipe.ocr_pdf("issue.pdf")

# Bundled fine-tuned Tesseract model (free, fully local)
pipe = Pipeline(recognizer="tesseract", recognizer_model="news_combo_fast")

# JSON output with bounding boxes, confidence, and status
pipe = Pipeline(output="json")

# Batch processing
results = pipe.ocr_batch(["page1.jp2", "page2.jp2", "page3.jp2"])
```

### Command Line

```bash
newspaper-ocr page.jp2                                     # basic OCR
newspaper-ocr page.jp2 --backend glm-ocr --output json    # Mac/local: DocLayout + GLM-OCR, JSON
newspaper-ocr page.jp2 --detector mineru --hole-fill-detector doclayout_yolo \
    --backend mineru                                       # Linux + CUDA alternative
newspaper-ocr page.jp2 --model news_combo_fast            # bundled fine-tuned model
newspaper-ocr *.jp2 --outdir results/ --output text       # batch to files
newspaper-ocr issue.pdf --outdir results/                 # multi-page PDF, one file per page
newspaper-ocr page.jp2 --backend mineru --markup raw      # keep VLM HTML tables/LaTeX (default: plain text)
```

See the **[detailed guide](docs/guide.md)** for PDF input, every detector and
recognizer, the recovery ladder, the residual second pass, output formats
(incl. the JSON schema and review site), and the extension API.

## Which backend? (NewsBench results)

On [NewsBench](https://github.com/nealcaren/newsbench) — dense, multi-column
historical newspaper pages, n = 19. `overall` = 1 − CER (order-sensitive, ignores
case); `cased` keeps case + punctuation; `bowF1` is order-free bag-of-words F1.
Higher is better. All rows are local ($0 API spend).

| Detector | Recognizer | overall | cased | bowF1 |
|:---|:---|:---:|:---:|:---:|
| **DocLayout-YOLO** | PaddleOCR-VL 1.8 | **0.989** | **0.971** | **0.989** |
| **DocLayout-YOLO** | GLM-OCR | **0.988** | **0.970** | **0.989** |
| PaddleX | GLM-OCR | 0.977 | 0.959 | 0.985 |
| AS-YOLO | GLM-OCR | 0.974 | 0.956 | 0.981 |
| AS-YOLO (`newsprint-2026` profile) | GLM-OCR | 0.974 | 0.956 | 0.982 |
| **DocLayout-YOLO** | Tesseract | 0.970 | 0.948 | 0.941 |
| MinerU2.5 (vLLM) + DocLayout holes | MinerU2.5 | 0.969 | 0.950 | 0.977 |
| MinerU2.5 + DocLayout holes | MinerU2.5 | 0.965 | 0.946 | 0.979 |
| MinerU2.5 (vLLM) | MinerU2.5 | 0.961 | 0.943 | 0.974 |
| MinerU2.5 | MinerU2.5 | 0.960 | 0.941 | 0.976 |
| AS-YOLO | Tesseract | 0.959 | 0.938 | 0.923 |
| PaddleX | Tesseract | 0.947 | 0.926 | 0.925 |
| AS-YOLO | PaddleOCR-VL 1.8 | 0.904 | 0.887 | 0.939 |

_Run on 2026-12-29 with `main` at `5beb59a` (0.14.0) and each detector's and
recognizer's defaults, scored against NewsBench at `86b1733`.
[Per-page scores and how each row was run](benchmarks/newsbench/scores-2026-12-29.md)._

**GLM-OCR and PaddleOCR-VL are level on DocLayout-YOLO's boxes** (difference 0.001, 95%
interval -0.002 to 0.003). On AS-YOLO's boxes PaddleOCR-VL loses whole blocks of text;
on two pages, boxes ran into the 120-second limit.

**Nineteen pages don't settle the middle of the table.** Against the
`newsprint-2026` row, two of the differences tested are clear (95% intervals over pages):
DocLayout-YOLO + GLM-OCR is better by 0.014 (0.007 to 0.022), and PaddleX +
Tesseract is worse by 0.027 (0.011 to 0.044).

**NewsBench measures reading, not articles.** It barely penalizes a box that mixes two
articles, and its detector ranking hasn't held on Chronicling America pages, where
AS-YOLO missed the fewest words (#64). Check a detector on pages like yours.

**Don't compare these with scores published before.** They use the 19-page version of
NewsBench ([newsbench#2](https://github.com/nealcaren/newsbench/pull/2)), not the 15
pages scored earlier, and some reference texts have been corrected. The AS-YOLO rows were
also held down by a bug that cut boxes short on wide pages (fixed in #157; most
NewsBench pages are wider than tall).

Practical guidance:

- **Most users:** `detector="auto"` (→ DocLayout-YOLO) + `glm-ocr` (0.988), level with the top row. It runs on a Mac or a CUDA GPU.
- **No GPU:** DocLayout-YOLO + Tesseract still reaches 0.970, but gets fewer words right (bowF1 0.941).
- **Separate articles from Chronicling America-like pages:** the `newsprint-2026` profile (0.974).
- **Avoid** the whole-page (no-detector) path on dense pages — layout is the bottleneck.

**Older runs, not rerun** (15 pages, older reference texts, so not comparable with the table above):

| Detector | Recognizer | newspaper-ocr | overall | cased | bowF1 | $/100pg |
|:---|:---|:---:|:---:|:---:|:---:|:---:|
| PaddleX | Gemini-flash-lite | 0.7.0 | 0.936 | 0.915 | 0.944 | $4.51 |
| none (whole page) | Gemini-flash-lite | — | 0.820 | 0.803 | 0.867 | $2.88 |
| none (whole page) | Tesseract | — | 0.677 | 0.662 | 0.844 | $0.00 |

**The harness earns its keep.** In those older runs, the same recognizer went from the
raw whole page to the full detect → layout pipeline like this: Tesseract **0.677 → 0.919
(+0.24)** and Gemini-flash-lite **0.820 → 0.936 (+0.12)**.

## Leaderboard OCR models on NewsBench

Models that top general document-parsing leaderboards (e.g. OmniDocBench) do **not**
automatically top NewsBench — dense, multi-column newspaper pages are a layout and
reading-order problem, not just a character-recognition one. The dividing line is
whether a system does layout analysis at all.

**Hosted VLMs: the harness makes them; running whole-page breaks them.** The same
model, given the raw full page in one call vs. run through our detect → region →
reading-order harness (DocLayout-YOLO). These are older runs on 15 pages, not
comparable with the table above:

| Recognizer | whole page | + our harness | Δ | $/100pg |
|:---|:---:|:---:|:---:|:---:|
| gpt-5.6-luna | 0.503 | **0.975** | +0.47 | $4.68 |
| gemini-3.5-flash-lite | 0.820 | 0.958 | +0.14 | $2.41 |
| mistral-small-2603 | 0.202 | 0.958 | +0.76 | $0.82 |
| deepseek-v4.1-flash | — | 0.957 | — | $3.47 |
| glm-5.3-flash | — | 0.938 | — | $0.76 |
| gemma-3-27b-it | 0.226 | 0.921 | +0.70 | $0.43 |

Every model gains massively from the harness; the whole-page column is where
capable VLMs go to fail on multi-column layouts.

**End-to-end document models, whole-page** (no external harness; older runs, 15 pages):

| Model | overall | what it is |
|:---|:---:|:---|
| **MinerU2.5-1.2B** | **0.966** | full parsing **pipeline** — does its own layout + reading order |
| dots.ocr (~3B) | 0.533 | bare OCR VLM |
| OvisOCR2 (0.8B) | −0.230 | bare OCR VLM (over-generates ~2×) |
| TeleOCR (~7B) | −0.322 | bare OCR VLM (repetition collapse) |

_Runners for the next batch (OvisOCR2/3, dots.mocr, Chandra 2, PaddleOCR-VL-1.8,
MiniCPM-OCR-1.0) are in [`benchmarks/newsbench/`](benchmarks/newsbench/)._

The bare OCR VLMs — however high they rank on clean-document benchmarks — collapse
on newspapers (0.53 down to *negative*, where per-page edit distance exceeds the
gold length). **MinerU2.5 is the exception because it is a pipeline**: it runs its
own layout and reading-order stage internally, so it reached 0.966 in those runs.
The lesson isn't "our recognizer wins," it's
**layout handling is the whole game**: a raw model needs a layout pipeline — ours,
or one built in — to read a full page. Our harness supplies that layer to *any*
recognizer, from free Tesseract to a hosted VLM.

### MinerU with DocLayout hole fill

MinerU2.5 drops words in localized holes its layout misses; DocLayout-YOLO *covers*
those holes. Since 0.9.0 this combination is built in: **MinerU supplies the base
regions and their reading order, DocLayout adds only the inked boxes MinerU missed,
and MinerU reads everything**. It led earlier versions of the table above;
DocLayout-YOLO + GLM-OCR now scores higher, with one detector and one recognizer:

```bash
pip install "newspaper-ocr[mineru,doclayout]"
newspaper-ocr page.jpg --detector mineru --hole-fill-detector doclayout_yolo --backend mineru
```

```python
Pipeline(detector="mineru", hole_fill_detector="doclayout_yolo", recognizer="mineru")
```

On the 19 NewsBench pages, hole fill lifts MinerU from 0.960 to 0.965, and from 0.961 to
0.969 on vLLM. Most of the gain is on a few pages MinerU partly missed (one goes
0.895 → 0.994).

Holes are recognized with MinerU because they are isolated blocks in its comfort
zone; feeding it DocLayout's coarse *columns* makes it duplicate text, so without
MinerU's own boxes, use a region-native recognizer (GLM-OCR / PaddleOCR-VL). Any
two detectors can be combined this way (`hole_fill_detector=`); see the
[guide](docs/guide.md#combining-detectors-hole-fill). MinerU needs a CUDA GPU;
on a Mac it is impractically slow.

**On vLLM it is ~20× faster at about the same accuracy.** `pip install
"newspaper-ocr[mineru,mineru-vllm,doclayout]"` and use the `mineru-vllm` detector and
recognizer: ~8 s/page on an L40S instead of ~80 s (and no 30-minute repetition
loops), scoring 0.969 on NewsBench vs 0.965. See
[Running at scale](docs/guide.md#running-at-scale) for batch runs and Slurm.

```bash
newspaper-ocr issue.pdf --detector mineru-vllm --hole-fill-detector doclayout_yolo \
    --backend mineru-vllm --outdir results/
```

See [docs/error-analysis.md](docs/error-analysis.md) for where the top configs
still miss or over-transcribe, cropped from the scans.

## Architecture

Every stage is a swappable component behind an abstract interface (detector,
recognizer, formatter). Adding a backend is one file plus one registry entry —
see [docs/guide.md](docs/guide.md#architecture).

## License

MIT
