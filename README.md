# newspaper-ocr

Reads scans of historical newspapers into text. It finds the blocks of print on a page, such as columns and
headlines, reads each one with an OCR model, and puts the text back in reading order.

It is for researchers, libraries and archives with scanned pages (JPEG 2000, JPEG, PNG, TIFF or PDF), from one page to a whole
collection. Everything can run on your own machine, at no charge.

<img src="https://raw.githubusercontent.com/nealcaren/newspaper-ocr/main/docs/img/sample-page.jpg" width="740"
alt="A 1902 newspaper page three times: the scan, the scan with a box around each block of print (the larger ones numbered), and the page's text in place. A red box marks the start of one article, Cuba Will Be Favored, which is shown close up below, as scanned and as text.">

This is *The Professional World* of Columbia, Missouri, for March 21, 1902, read with GLM-OCR. Nothing was corrected by
hand, and there are mistakes: further down the same article, "conferees" came out as "conferences".

<details><summary>The close-up's text, to copy</summary>

```text
CUBA WILL BE FAVORED

REPUBLICANS DECIDE FOR RE CIPROCITY.

Fifth Conference on Subject Results in the Adoption of the Ways and Means Proposition Providing for Twenty Percent Reduction—Life of Concession to Expire in December, 1903—Proceedings at Session

Washington, D. C., March 19.—The ways and means proposition for reciprocity with Cuba to the extent of 20 per cent reduction of duties, modified by the Sibley amendment, limiting the lifetime of the reduced rates to December, 1903, was adopted by the Republican conference tonight by a vote of 85 to 31.
```

</details>

## Read your first page

You need Python 3.11 or newer. Pick one of two setups. The models download the first time you use them.

**Without a GPU: Tesseract.** Install [Tesseract](https://tesseract-ocr.github.io/tessdoc/Installation.html) first (`brew install tesseract` on a Mac,
`apt install tesseract-ocr` on Ubuntu). Then:

```bash
pip install "newspaper-ocr[doclayout]"
newspaper-ocr page.jpg --model news_alto_fast
```

The text appears in the terminal. To try it without a scan of your own, download the
[page shown above](https://raw.githubusercontent.com/nealcaren/newspaper-ocr/main/tests/sample-pages/professional-world_1902-03-21_02.jpg).

`news_alto_fast` comes with the package. It is Tesseract's English model, trained further on newspapers of 1900-1934. Keep
the `doclayout` part: without it, a much weaker model finds the columns.

**With an NVIDIA GPU: GLM-OCR.** This is the more accurate of the two:

```bash
pip install "newspaper-ocr[glm-ocr]"
newspaper-ocr page.jpg --backend glm-ocr
```

It also runs without an NVIDIA GPU, on a Mac too, but then a page takes 5 to 6 minutes
(measured on an M3 Max).

| | Score, 19 test pages | Words in lost passages | Time per page |
|:---|:---:|:---:|:---|
| GLM-OCR | 0.988 | about 0.04% | about 9 seconds on an L40S GPU, through a vLLM server (0.16.0) |
| Tesseract, `news_alto_fast` | 0.972 | 0.40% | about 23 seconds on an M3 Max Mac |

The score is 1 minus the average character error rate on the dense pages of
[NewsBench](https://github.com/nealcaren/newsbench), and it counts text in the wrong order as an error. Lost passages are
places where at least 8 words in a row are missing. The times are from unpublished single runs. Some of the GLM-OCR rules were found by looking at those pages, so
try both setups on pages like yours. [All scores](https://github.com/nealcaren/newspaper-ocr/blob/main/docs/benchmarks.md)
include other models.

## Save the results

These use Tesseract. For GLM-OCR, put `--backend glm-ocr` in place of `--model news_alto_fast`.

```bash
newspaper-ocr *.jpg --model news_alto_fast --outdir results/                   # one text file per page
newspaper-ocr page.jpg --model news_alto_fast --output json --outdir results/

pip install "newspaper-ocr[pdf]"                                               # once, to read PDFs
newspaper-ocr issue.pdf --model news_alto_fast --outdir results/               # one text file per page
```

Common choices for `--output`:

- `text`: plain text, the default
- `json`: each region's text, box and status
- `alto`: ALTO XML for library platforms, with a position for every word. GLM-OCR's setup finds the words on the scan. With
  Tesseract the positions are estimates, unless you add `--word-geometry doctr-regions` (needs `newspaper-ocr[words]`).

This is what the ALTO holds for the article at the top of this page, from
`newspaper-ocr page.jpg --backend glm-ocr --output alto --outdir results/`. The boxes come from words found on the scan.

<img src="https://raw.githubusercontent.com/nealcaren/newspaper-ocr/main/docs/img/word-positions.jpg" width="740"
alt="The opening of the article with a box drawn around every word, and below it the ALTO lines for its headline, Cuba Will Be Favored. The word FAVORED is highlighted in both: HPOS 1340, VPOS 1200, WIDTH 376, HEIGHT 108, in 1/1200 inch; on this scan, divide by four for pixels.">

If a run stops, give the same command again with `--skip-existing`. It skips every page that already has a file, so use a new
folder when you change the settings.

## In Python

With Tesseract:

```python
from newspaper_ocr import Pipeline

pipe = Pipeline(recognizer="tesseract", recognizer_model="news_alto_fast")
text = pipe.ocr("page.jpg")
pages = pipe.ocr_pdf("issue.pdf")                  # one result per page; needs newspaper-ocr[pdf]
```

With GLM-OCR, read as `--backend glm-ocr` reads:

```python
from newspaper_ocr import Pipeline

pipe = Pipeline.from_profile("newsprint-2026")
text = pipe.ocr("page.jpg")
```

`Pipeline(recognizer="glm-ocr")` is something else: it needs `httpx` and a GLM-OCR server you have started at
`localhost:8080`. Without a running server, versions after 0.17.0 stop with an error; 0.17.0 and earlier can return empty text instead.

## Read a collection

For thousands of pages, start GLM-OCR on a GPU server and let `run` keep it busy. First get the command that starts the
server. It uses [vLLM](https://docs.vllm.ai), which you install separately:

```bash
pip install "newspaper-ocr[run]"
newspaper-ocr run --print-vllm-command --vllm-memory 0.7      # leaves room on the GPU for finding word positions
```

Run the command it prints in another terminal and wait until the server is ready. Then:

```bash
newspaper-ocr run --files-from pages.txt --input-root pages/ --outdir out/ \
    --server http://localhost:8000/v1 --skip-existing
```

`pages.txt` has the path of one page image per line, and `pages/` is the folder that holds them all. `run` takes images, not
PDFs. For each page it writes JSON, word positions and ALTO. In an unpublished test of 0.17.0, one L40S GPU read about
1,900 pages an hour, not counting start-up, on 374 randomly chosen Library of Congress pages from 1880-1930.
`run --skip-existing` skips pages whose JSON file already exists. The guide covers
[several GPUs and Slurm](https://github.com/nealcaren/newspaper-ocr/blob/main/docs/guide.md#running-at-scale).

**Libraries:** `newspaper-ocr ndnp` reads a Chronicling America (NDNP) batch again and writes new ALTO files to replace the
old ones:

```bash
pip install "newspaper-ocr[glm-ocr]"
newspaper-ocr ndnp batch_nc_foo_ver01/ --outdir new/ --backend glm-ocr --copy-rest
```

`--copy-rest` makes the output a complete batch. By default `ndnp` adds back some English dictionary words from the old
OCR where the new reading found nothing nearby. `--no-merge` turns this off. See [Re-OCR an NDNP batch](https://github.com/nealcaren/newspaper-ocr/blob/main/docs/guide.md#re-ocr-an-ndnp-batch).

## What to watch for

- **GLM-OCR can write text that isn't printed**, mostly on torn, blotted or faint pages. It reads like real text, so check
  against the scan before you quote. For collections, `run --unsure 1.0` followed by `reread` takes out much of it, and some
  real print with it. `reread` needs the original images and a second model on its own
  server, and it rewrites the results, so keep a copy if you want the originals. See
  "Reading doubtful regions again" in the [guide](https://github.com/nealcaren/newspaper-ocr/blob/main/docs/guide.md#a-named-profile-on-a-gpu-server-the-as-reocr-scheme).
- **Tesseract makes more plain misreadings**, often keeps the printed line breaks, and reads some pictures as scraps of letters.
- **Tables lose rows or figures** when a row of dots joins a name to its number.
- **The order can be wrong** on complicated pages, and a headline can end up with the wrong article.
- **Dates in mastheads are sometimes misread.** Take a page's date from its catalog record.
- **It has been tested mostly on American papers in English.** On mostly Latin-script pages, GLM-OCR's text in
  some other scripts is removed as an error. To keep Hebrew, Cyrillic or Arabic print, add `--foreign-scripts cjk`; to
  keep everything, `--foreign-scripts none`. `run` doesn't have this option.

## More

- [Guide](https://github.com/nealcaren/newspaper-ocr/blob/main/docs/guide.md): the layout models, OCR models
  (including hosted ones such as GPT and Gemini), settings and output formats, and how to add your own.
  `newspaper-ocr --help` lists the options
- [Scores](https://github.com/nealcaren/newspaper-ocr/blob/main/docs/benchmarks.md) for each setup
- [Releases](https://github.com/nealcaren/newspaper-ocr/releases): what changed in each version
- [Questions and problems](https://github.com/nealcaren/newspaper-ocr/issues)

## License

newspaper-ocr's code is MIT. The bundled Tesseract model `news_alto_fast` is a modified version of Tesseract's English
model, under the [Apache License 2.0](https://github.com/nealcaren/newspaper-ocr/blob/main/src/newspaper_ocr/tessdata/README.md). The layout models it can download are
separate files with their own licenses and are not part of the package:

- The American Stories layout model, which `newsprint-2026` uses, names Ultralytics and AGPL-3.0 in its own file.
- [Newsprint](https://huggingface.co/NealCaren/newsprint-layout-yolov8m), an option (`newspaper-ocr run --layout-model newsprint-layout`),
  is AGPL-3.0.

Neither is required. `newspaper-ocr run --layout-model FILE.onnx` takes another YOLO model with the same labels, and the
Tesseract setup above uses DocLayout-YOLO instead. `--backend glm-ocr` uses the American Stories model.
