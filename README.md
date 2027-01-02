# newspaper-ocr

Reads scans of historical newspapers into text. It finds the columns, articles and headlines on a page, reads each one
with an OCR model, and puts the text back in reading order.

It is for researchers, libraries and archives with scanned pages (JPEG 2000, JPEG, PNG, TIFF or PDF), from one page to a whole
collection. Everything can run on your own machine, at no charge.

<img src="https://raw.githubusercontent.com/nealcaren/newspaper-ocr/main/docs/img/sample-scan.jpg" width="330"
alt="Scan of a 1902 newspaper column headed Cuba Will Be Favored">

What it read there, with GLM-OCR:

```text
CUBA WILL BE FAVORED

REPUBLICANS DECIDE FOR RE CIPROCITY.

Fifth Conference on Subject Results in the Adoption of the Ways and Means Proposition Providing for Twenty Percent Reduction—Life of Concession to Expire in December, 1903—Proceedings at Session

Washington, D. C., March 19.—The ways and means proposition for reciprocity with Cuba to the extent of 20 per cent reduction of duties, modified by the Sibley amendment, limiting the lifetime of the reduced rates to December, 1903, was adopted by the Republican conference tonight by a vote of 85 to 31.
```

(*The Professional World*, Columbia, Missouri, March 21, 1902.)

## Read your first page

You need Python 3.11 or newer. Pick one of two setups. The models download the first time you use them.

**Without a GPU: Tesseract.** Install [Tesseract](https://tesseract-ocr.github.io/tessdoc/Installation.html) first (`brew install tesseract` on a Mac,
`apt install tesseract-ocr` on Ubuntu). Then:

```bash
pip install "newspaper-ocr[doclayout]"
newspaper-ocr page.jpg --model news_alto_fast
```

`news_alto_fast` comes with the package. It is Tesseract's English model, trained further on newspapers of 1900-1934. Keep
the `doclayout` part: without it, a much weaker model finds the columns.

**With an NVIDIA GPU: GLM-OCR.** This reads best:

```bash
pip install "newspaper-ocr[glm-ocr]"
newspaper-ocr page.jpg --backend glm-ocr
```

It also runs without an NVIDIA GPU, on a Mac too, but then a page takes 5 to 6 minutes
(measured on an M3 Max).

| | Score, 19 test pages | Words missed | Time per page |
|:---|:---:|:---:|:---|
| GLM-OCR | 0.988 | about 0.04% | about 9 seconds on an L40S GPU, through a vLLM server (0.16.0) |
| Tesseract, `news_alto_fast` | 0.972 | 0.40% | about 23 seconds on an M3 Max Mac |

The score is 1 minus the share of characters that are wrong, missing or out of order, on the dense pages of
[NewsBench](https://github.com/nealcaren/newsbench). Some of the GLM-OCR rules were found by looking at those pages, so
try both setups on pages like yours. [All scores](https://github.com/nealcaren/newspaper-ocr/blob/main/docs/benchmarks.md)
include other models.

## Save the results

```bash
newspaper-ocr *.jpg --model news_alto_fast --outdir results/          # one text file per page
newspaper-ocr page.jpg --model news_alto_fast --output json --outdir results/
newspaper-ocr issue.pdf --model news_alto_fast --outdir results/      # needs newspaper-ocr[pdf]
```

`--output` can be:

- `text`: plain text, the default
- `json`: each region's text, box and status
- `alto`: ALTO XML for library platforms
- `hocr`: text with its position, to lay over the scan

If a run stops, give the same command again with `--skip-existing`.

## In Python

```python
from newspaper_ocr import Pipeline

pipe = Pipeline(recognizer="tesseract", recognizer_model="news_alto_fast")
text = pipe.ocr("page.jpg")
pages = pipe.ocr_pdf("issue.pdf")                  # one result per page

pipe = Pipeline.from_profile("newsprint-2026")     # GLM-OCR, as --backend glm-ocr reads
text = pipe.ocr("page.jpg")
```

`Pipeline(recognizer="glm-ocr")` is something else: it sends each region to a GLM-OCR server you have started at
`localhost:8080`. Without one it returns empty text and no error.

## Read a collection

With thousands of pages, run GLM-OCR on a GPU server and let `run` keep it busy:

```bash
pip install "newspaper-ocr[run]"
newspaper-ocr run --print-vllm-command             # prints the command that starts the server (vLLM, installed separately)
newspaper-ocr run --files-from pages.txt --outdir out/ --server http://localhost:8000/v1 --skip-existing
```

On one L40S GPU this read about 1,900 pages an hour. It writes JSON, word positions and ALTO for each page. The guide
covers [several GPUs and Slurm](https://github.com/nealcaren/newspaper-ocr/blob/main/docs/guide.md#running-at-scale).

**Libraries:** `newspaper-ocr ndnp` reads a Chronicling America (NDNP) batch again and writes new ALTO files that fit in
place of the old ones. See
[Re-OCR an NDNP batch](https://github.com/nealcaren/newspaper-ocr/blob/main/docs/guide.md#re-ocr-an-ndnp-batch).

## What to watch for

- **GLM-OCR can write text that isn't printed**, mostly on torn, blotted or faint pages. It reads like real text, so check
  against the scan before you quote. For collections, `run --unsure 1.0` followed by `reread` takes out much of it, and some
  real print with it.
- **Tesseract makes more plain misreadings**, often keeps the printed line breaks, and reads some pictures as scraps of letters.
- **Tables lose rows or figures** when a row of dots joins a name to its number.
- **The order can be wrong** on complicated pages, and a headline can end up with the wrong article.
- **Dates in mastheads are sometimes misread.** Take a page's date from its catalog record.
- **It has been tested mostly on American papers in English.** For papers printed in other scripts, such as Yiddish or
  Russian, use `--foreign-scripts`, or that text is removed as an error.

## More

- [Guide](https://github.com/nealcaren/newspaper-ocr/blob/main/docs/guide.md): every option, layout model, OCR model
  (including hosted ones such as GPT and Gemini) and output format, and how to add your own
- [Scores](https://github.com/nealcaren/newspaper-ocr/blob/main/docs/benchmarks.md) for each setup
- [Releases](https://github.com/nealcaren/newspaper-ocr/releases): what changed in each version
- [Questions and problems](https://github.com/nealcaren/newspaper-ocr/issues)

## License

newspaper-ocr's code is MIT. The bundled Tesseract model `news_alto_fast` is a modified version of Tesseract's English
model, under the [Apache License 2.0](https://github.com/nealcaren/newspaper-ocr/blob/main/src/newspaper_ocr/tessdata/README.md). The layout models it can download are
separate files with their own licenses and are not part of the package:

- The American Stories layout model, which `newsprint-2026` uses, names Ultralytics and AGPL-3.0 in its own file.
- [Newsprint](https://huggingface.co/NealCaren/newsprint-layout-yolov8m), an option (`--layout-model newsprint-layout`),
  is AGPL-3.0.

Neither is required: `--layout-model FILE.onnx` takes another model with the same labels, and other detectors work
without them.
