# newspaper-ocr — detailed guide

Full reference for the three-phase pipeline, every backend, and the output
formats. The [README](../README.md) covers install, quick start, and which
detector/recognizer to pick; this page has the rest.

## PDF Input

Most scans arrive as multi-page PDFs rather than loose images.

```python
pipe = Pipeline(recognizer="glm-ocr", output="json")

# One formatted result per page
pages = pipe.ocr_pdf("issue.pdf")

# Sideways broadsheet, turned clockwise before layout detection
pages = pipe.ocr_pdf("industrial-worker-1912.pdf", rotate=90)
```

From the command line, pass the PDF like any image. Each page is written to
`<stem>_p001.txt`, `<stem>_p002.txt`, … under `--outdir` (or printed in order,
with a page header on stderr):

```bash
newspaper-ocr issue.pdf --outdir results/ --output json
newspaper-ocr industrial-worker-1912.pdf --rotate 90 --pages 1-3,7 --outdir results/
```

`--pages` is 1-based; `--dpi` sets the render resolution for pages with no
embedded scan.

Requires: `pip install "newspaper-ocr[pdf]"`

Each page is taken from its **largest embedded image**, not the first one. Pages
scanned by Google carry a small "Digitized by Google" strip ahead of the page
image, so taking `images[0]` yields a few-hundred-pixel sliver instead of the
broadsheet. Pages with no embedded image at all (born-digital, vector text) are
rendered at `dpi` instead, 300 by default. So are pages made of
layered, partly clear images (text over paper), at the sharpest layer's resolution
(300 to 600 dpi).

`rotate` accepts 0, 90, 180 or 270 **clockwise**, applied before layout
detection — a sideways page produces nothing usable, and titles in the same
collection are sometimes scanned in opposite directions, so it is a per-run
choice rather than a constant.

To stream pages without holding every page's output in memory, use the
front-end directly:

```python
from newspaper_ocr.pdf import page_images

for i, image in enumerate(page_images("issue.pdf", rotate=90)):
    Path(f"page-{i:03d}.json").write_text(pipe.run(image))
```

`page_images` also takes `pages=` to select a subset (zero-based) and
`prefer_embedded=False` to always render.

## Image Input

Any image Pillow opens, turned into 8-bit RGB. 16-bit scans are scaled to 8 bits (also when the scanner used only 10, 12
or 14 of the 16), and transparent parts become white, like paper.

## Phase 1: Layout

Four detection backends, a way to combine two of them, plus battle-tested
newspaper layout post-processing.

### Detectors

| Detector | What it finds | Speed | Best for |
|----------|--------------|-------|----------|
| `doclayout_yolo` **(recommended)** | Regions only (10 categories) | varies | Newspapers/broadsheets; region-level OCR — best accuracy (DocLayout-YOLO, 1280px checkpoint) |
| `paddlex` | Regions only (20 categories) | varies | Newspapers/broadsheets; region-level OCR, detailed layout analysis |
| `as_yolo` | Regions + lines | ~2.5s/page on CPU (1 thread); ~0.1s on a GPU | Line-level OCR (Tesseract, EffOCR); Chronicling America-like pages (see below) |
| `mineru` | Regions, **in reading order** | varies (GPU) | MinerU2.5 layout; pair with `hole_fill_detector` and the `mineru` recognizer for the best NewsBench score. CUDA GPU; `[mineru]` extra |

The default is **`detector="auto"`**, which prefers `doclayout_yolo` when it is
installed, then `paddlex`, and otherwise falls back to `as_yolo` (with a warning).
The **detector — not the recognizer — is the dominant factor** on dense newspaper
pages (see the results table in the [README](../README.md)). DocLayout-YOLO
proposes finer, more complete regions, so it needs no residual recovery — but it
makes more recognizer calls (≈2× slower). Install the recommended detector with
`pip install "newspaper-ocr[doclayout]"` (or `[paddlex]`).

**AS-YOLO** was trained on Chronicling America. It ranks last on NewsBench with
GLM-OCR, but on 120 Chronicling America pages, scored against the words LoC's
ALTO and American Stories agree on, it missed the fewest of the detectors tried
and gave the best reading order (#64), so check it on pages like yours. Its ONNX
sessions use one thread by default (`AsYoloDetector(threads=1)`; ONNX Runtime's
own default starts a pinned thread per core of the whole machine, which slowed
page workers ~3×), and the CUDA provider when `onnxruntime-gpu` is installed,
falling back to CPU if CUDA fails to start.

The DocLayout-YOLO checkpoints are the official ones from the Hugging Face Hub —
[`juliozhao/DocLayout-YOLO-DocStructBench-imgsz1280-2501`](https://huggingface.co/juliozhao/DocLayout-YOLO-DocStructBench-imgsz1280-2501)
(default) and `juliozhao/DocLayout-YOLO-DocStructBench` (1024px) — downloaded and
cached on first use.

**Tiled detection (opt-in).** A broadsheet scan is shrunk 4–6× to fit the model's
1280 px input, and small isolated blocks (a poem stanza, a signature line, a dense
market column) can come out at low confidence or not at all. `tiled=True` adds a
pass over a 2×2 grid of overlapping tiles and adds tile boxes only where the
full-page boxes leave a hole; `tiled="auto"` does that only for pages whose long
side exceeds about 3,200 px.

```python
from newspaper_ocr.detectors.doclayout import DocLayoutYoloDetector
pipe = Pipeline(detector=DocLayoutYoloDetector(tiled="auto"), recognizer="glm-ocr")
```

It costs four more detector passes per page (about +2 s on CPU, negligible on a
GPU). On the 19 NewsBench pages it halved missed text on its own (Tesseract: miss
1.06% → 0.56%), but the residual pass now recovers most of the same text after
reading, so on top of it the gain is about +0.001 overall (Tesseract, GLM-OCR) —
hence off by default.

### Combining detectors (hole fill)

`hole_fill_detector` adds a second detector that contributes only the **holes**
the first one missed: boxes less than 15% covered by the primary's boxes (or by a
hole already accepted) that contain at least 1.2% ink. Everything the primary
found is kept as is, and each region's `source` records `primary` or `hole`.

```python
Pipeline(detector="mineru", hole_fill_detector="doclayout_yolo", recognizer="mineru")
Pipeline(detector="paddlex", hole_fill_detector="doclayout_yolo", recognizer="glm-ocr")
```

On the CLI: `--hole-fill-detector doclayout_yolo`. With no hole-fill detector,
output is identical to the primary alone. For finer control build the union
yourself:

```python
from newspaper_ocr.detectors import UnionDetector
UnionDetector(primary, secondary, overlap_max=0.15, ink_min=0.012,
              ink_thresh=128,               # None = per-page Otsu threshold
              exclude_labels={"abandon"})   # skip DocLayout's header/footer/noise class
```

**Reading order.** If the primary supplies its own reading order (MinerU does;
the layout is marked `ordered`), layout post-processing keeps it — no re-sort,
merge or gap fill — and each hole is inserted after its nearest predecessor in
that order (the latest region above it in its span; a much wider block above,
like a banner, starts a section instead). Row-by-row orders are detected and
handled. Otherwise holes join the page and the usual reading-order sort places
them.

**Pictures don't hide text.** The primary's picture regions (`image`,
`image_block`) don't count as coverage for the secondary's text boxes, since the
recognizer skips pictures; the secondary's own `figure` boxes still treat them as
covered. On the *Daily Tar Heel*, MinerU once boxed a whole 1963 news page as one
`image`; this recovered it (0 → 995 words). A primary picture covering more
than half the page (`max_picture_frac=0.5`) is a misread page, not a photo, so
it doesn't cover the secondary's `figure` boxes either, and low-confidence holes
inside a picture survive layout post-processing.

**MinerU tile retry.** MinerU writes its layout as text, and its 16,384-token
context fits about 680 boxes: dense small type boxed line by line stops partway
down the page. It also sometimes boxes a page, or part of one, as a single
`image`. When a layout has 500 or more boxes, or a picture covering more than
half of it, the MinerU detector lays out the left and right halves separately,
and keeps cutting any piece that still looks broken (alternating vertical and
horizontal cuts, down to eighths of the page). A split is kept only if its text
boxes cover more of the piece. On 200 pages of 1900–1932 Black newspapers this
took a 1914 *New York Age* page from 396 to 5,751 words and a 1905 one from
2,326 to 4,825 (issue #30). `MineruDetector(split_retry=False)` turns it off.

**Empty-read rescue.** The secondary's unused boxes ride along as
`PageLayout.alternates`. After recognition, any region covering at least 5% of
the page (not a headline, running head or picture) whose markup-free text is
under 50 characters is re-read from the alternates inside it, and the swap is
kept only if it yields more text. This catches a layout model that boxes a whole
classifieds page as one `table` and reads it as empty (a 1993 *Daily Tar Heel*
classifieds page: 0 → 3,315 words; the vendor's text layer has 3,436). On by
default; `Pipeline(rescue_empty_reads=False)` turns it off. Rescued regions
carry `source="rescue"`. Dense number tables (box scores, stock listings) are
where rescued text is least reliable.

**Text in pictures.** Illustrated ads are often boxed as `image`, and the
recognizer skips pictures, so their copy is lost. After recognition each empty
picture region is read as text, with any other region's box inside it whited
out, and the read is kept if it is clean, at least three words long, and free of
LaTeX (a text read of a photo comes back empty, as a letter or two, or as an
invented equation). The region keeps its picture label. `read_pictures="auto"`
(default) does this for the MinerU recognizers; `True` forces it for any
region recognizer, but GLM-OCR tends to *describe* photos ("The image contains
five photographs…"), which the gate doesn't catch. `False` turns it off.

**CJK hallucinations.** Given a tiny crop, MinerU often answers in Chinese.
On a page whose Latin letters outnumber its CJK characters, a region that is at
least 30% CJK is blanked (status `hallucination`, original text in
`text_primary`) and stray CJK characters elsewhere are removed. Before a region
is left blank it is read once more from a crop padded by 20 px and scaled up 2×,
and a clean read that isn't mostly CJK replaces the blank: the blanked regions
are mostly tiny headings (median 65 × 14 px on a 2,800 px page). A real CJK page
is left alone. On by default for every recognizer; `Pipeline(foreign_scripts="none")`
(or the older `cjk_filter=False`) turns it off.

The same rule covers the other scripts a VLM invents on an English page. These
are Cyrillic, Hebrew, Arabic, the Indic scripts (Devanagari to Sinhala), Thai,
Lao and Tibetan, plus U+FFFD. GLM-OCR writes `النادي الثقافي` for a blank box,
`حرَّجَة` for a picture, and Tamil or Tibetan fragments in place of a word
("theிரupper"). On 500 Dangerous Press pages that came to 71 regions on 42 pages
beyond the CJK ones. Greek is not treated as foreign, because the Black press
prints Greek-letter society names (ΑΦΑ, ΚΑΨ, ΔΣΘ). A Cyrillic look-alike inside a
Latin word ("nthе" with a Cyrillic е) becomes the Latin letter instead of being
removed. Stripping collapses runs of spaces but keeps tabs (table cells).

GLM-OCR does something subtler: inside an English sentence it writes the
Chinese translation of one printed word ("Steam船 are on the way" for
"Steamers", "quiet and 甜菜 market" for "steady"). Stripping the CJK loses the
word, so such a region is read again from a 1.5× upscaled crop, which came back
CJK-free 96% of the time on 300 Chronicling America boxes. Only the recovered
word is taken from the re-read: it is spliced in between the first read's own
text either side of the CJK, so a re-read that differs elsewhere (a name, an
amount) changes nothing else. If no word is recovered, the CJK is just removed.
A fragment in another foreign script (Tamil, Tibetan, Arabic, U+FFFD) inside an
English sentence is the same word-for-word swap, so it is re-read and spliced
in the same way.

**The old long s.** Until about 1800–1810 English print used ſ for s everywhere but at a word's end, and GLM-OCR
sometimes reads it as f ("fuch", "affortment", "to be fold"). On a page that shows this, such an f becomes s again:
where the word as read is no word, and for a word either way ("fold", "fame") next to words that nearly always go with
the s-word, if the other neighbour doesn't go with the f-word ("the fame of"). A page shows it with three different words of five letters or more that are common ones only with s, or two
if one has seven letters. On 30 test pages of 1773–1810 this corrected about 70% of the misread words; "fail" for "sail" is the
commonest one left. Two kinds of mistake remain: a real f-word between neighbours of the s-word ("made of fir"),
and, on about 1 page in 4,000 from 1865–1876 (dialect, mostly), a few words changed on a page without the long s. Turn it
off for papers after about 1830: `--no-long-s` or `Pipeline(long_s=False)`. It is on by default for region recognizers and in
the named profiles (setting `long_s`), and needs wordfreq (`newspaper-ocr[words]`; without it the text stays as read). It is
for English: a page or region with more common words of another language is left alone, but a short foreign phrase on an
English page may not be. `run` keeps the read in the site JSON's `raw_text`, with `long_s` in `fixes`. It was tested on
GLM-OCR only.

**Papers that print non-Latin scripts.** The default, `foreign_scripts="all"`,
assumes the page prints Latin script only (plus Greek), so text in Hebrew,
Cyrillic, Arabic or an Indic script on a mostly-English page is taken to be
invented and removed. That is wrong for a Yiddish or Hebrew paper, a Russian,
Arabic or Indic paper, or an English paper that carries an ad or a notice in
one of those scripts. For those, choose which scripts count as foreign:

| Setting | Treated as foreign | Use for |
|---|---|---|
| `"all"` (default) | CJK, kana, Hangul, Cyrillic, Hebrew, Arabic, Indic, Thai, Lao, Tibetan, U+FFFD | English (and other Latin-script) papers |
| `"cjk"` | CJK, kana, bopomofo, Hangul | Yiddish/Hebrew, Cyrillic, Arabic or Indic papers, or pages with such ads |
| `"none"` (or `None`/`False`) | nothing: no script filtering | CJK-language papers, or anything the filter shouldn't touch |

```python
Pipeline(recognizer="glm-ocr", foreign_scripts="cjk")
Pipeline(recognizer="glm-ocr", foreign_scripts={"cjk", "arabic"})  # pick scripts by name
```

On the command line: `--foreign-scripts {all,cjk,none}`. The names a set can
hold are in `newspaper_ocr.script_filter.SCRIPTS`: `cjk`, `cyrillic`, `hebrew`,
`arabic`, `indic`, `thai`, `tibetan` and `replacement` (U+FFFD). A script that is
not foreign counts as the page's own letters, like Latin, so on a Yiddish page
run with `"cjk"` the Hebrew is kept and a stray Chinese character in it is
still removed. Cyrillic look-alikes inside Latin words are fixed only when
Cyrillic is foreign. Greek is never treated as foreign. `cjk_filter` is the
older switch and still works: `cjk_filter=False` turns script filtering off
whatever `foreign_scripts` says.

For a batch run over a mixed collection, set this per title, not once for the
run. Catalogue records list each title's languages (Chronicling America and
the Library of Congress title records do, for example). Flag every title whose
languages include one written in a non-Latin script (Yiddish, Hebrew, Russian,
Ukrainian, Arabic, Hindi and so on) and run those titles with `"cjk"`, or with
`"none"` if the language is Chinese, Japanese or Korean. Everything else keeps
the default.

**Refusals.** Given a blank or blurry crop, a VLM may answer about the image
instead of reading it: "The image provided is too blurry to accurately
recognize any text.", "I'm sorry, but I can't read the text in this image."
These are cut sentence by sentence from a list of 938 seen in real output
(`newspaper_ocr.refusal_sentences`: GLM-OCR on 1.15M Chronicling America pages
and the Dangerous Press, and other VLMs on NewsBench), compared ignoring case, spacing and punctuation.
The words they use are everywhere in real papers ("any case of Catarrh that
cannot be cured", "the image of God", "We are sorry to learn that Mr."), so
there are no patterns: a wording no model has been seen to write stays, and can
be added to the list. A region left with nothing else is blanked (status
`hallucination`, read in `text_primary`). On that corpus the list cut 5.7
sentences and blanked 0.8 regions per 1,000 pages. Each page logs how many
sentences it cut. On by default; `Pipeline(refusal_filter=False)` turns it off.

The refusal filter also removes picture descriptions. A line that is only a bracketed description, `[Image of a man
with a mustache and a suit]` (with an optional trailing period), is cut, and a region left with nothing else is
blanked. Only whole lines go, so a bracket inside a sentence stays. `[Image: ...]` is kept, because Gemini uses it to
wrap a picture's printed caption.

In a picture region, a paragraph starting "The image shows", "depicts" or "features" (or "This image ...") is the
model describing a photograph, and is cut. Lines above and below stay, since a heading or caption there may be printed. A region left with
nothing else is blanked, with status `described`, and not read again. Papers print "the illustration shows" and "the
picture shows", so those stay, and so does a description with digits (other than "19th century") or a "$". `run` cuts these descriptions too, unless
the word detector read any of their words, small ones such as "the" aside, on the page.

It also removes the reading exercises GLM-OCR sometimes makes up ("1. What is the purpose of the image? 2. What is the
main theme of the image? ..."). The sign is that first question, word for word and with a list number. The numbered
questions right after it, and the model's own answers, go with it. Other questions about pictures are left alone,
because quizzes, picture puzzles and photographers' adverts print them.

**Text read twice.** Overlapping boxes (a column box and a paragraph box inside
it, or two boxes overlapping partway) are each read, so passages can come out
twice. For region recognizers, `region_dedup="auto"` (default) drops a box that
nearly matches another or whose text is contained in it, then drops each line
of the smaller of two overlapping boxes (overlap above 20% of the smaller box)
when at least 60% of the line's word 3-grams are in the larger box's text and so
are its numbers ("$50,000" isn't a repeat of a read with "$500,000"). Lines
under three words are kept. On 149 American Stories front pages read with
DocLayout-YOLO + GLM-OCR, repeated 8-word passages went from 6.7% of the text to
1.5%. A trimmed region keeps its original read in `text_primary`;
`Pipeline(region_dedup=False)` turns this off.

### Layout Processing

Ported from the [Dangerous Press](https://dangerouspress.org) production pipeline. Applied automatically after detection:

1. **Filter** low-confidence detections
2. **Rescue** missed regions in gaps between accepted detections
3. **Deduplicate** overlapping regions (three-pass: contained, title-text, near-duplicate)
4. **Fill column gaps** using geometric column detection
5. **Reading order** — column-aware sorting (full-width headers first, then column-by-column)
6. **Merge** vertically adjacent blocks into coherent regions
7. **Drop empty text regions** — text-labeled regions the line detector found nothing in

Disable with `layout_processing=False`.

**American Stories YOLO keeps its boxes.** Steps 3 and 6 were tuned on
DocLayout-YOLO, whose boxes are blocks to be joined. AS YOLO's boxes are already
the units (articles, headlines, bylines, ads), and the two steps undo them: a
headline inside the top of an article box is dropped as contained, and
neighbouring articles are merged. On 40 Chronicling America pages from
1866–1889, matching boxes one-to-one at IoU ≥ 0.5 against American Stories' own
published text boxes (articles, headlines, bylines), they kept 33% of AS's boxes
and 19% of its headlines; the boxes as detected match 80% and 76%. So for AS
YOLO (`overlaps="keep"`) steps 3 and 6 are skipped, and an empty box that step 7
will drop counts for finding columns but doesn't cover a gap, so it can't hide
the text under it. Boxes survive layout processing, but boxes that overlap are
each read: `region_dedup="auto"` then removes repeated lines, and a region whose
every line repeats a larger one is removed, headline or not (a line with a
number the larger read lacks is kept). Because the boxes are kept,
`region_dedup="auto"` also runs for line recognizers here (Tesseract, the
default), which it otherwise skips, but only removes a nested region whose whole
text (numbers included) the larger read already has: their text is built from
lines, so trimming lines would lose a unique continuation. `region_dedup=False`
turns it off. The detector sets the policy (`AsYoloDetector.layout_overlaps =
"keep"`; the others `"merge"`; `UnionDetector` follows its primary), and
`Pipeline(layout_overlaps="merge" | "keep")` overrides it. Layouts whose
detector supplies reading order (MinerU) skip both.

Stage 7 runs only when a line detector actually ran, which the detector reports
as `PageLayout.lines_detected`. A text region with no lines is a layout false
positive when something looked and found nothing; when nothing looked — a
region-only detector such as `paddlex`, or `skip_lines=True` — every region is
line-less, so the stage is skipped and those regions go on to region-level OCR
instead. The flag defaults to `False`: a detector has to opt in, because letting
a false positive through costs one wasted OCR call while wrongly dropping a
region loses real text.

The tuned constants (column `gap_thresh`, the narrow-column merge, the merge
height cap, the confidence bands) are a 1:1 port of a specific revision of the
production pipeline, pinned as `newspaper_ocr.PIPELINE_REFERENCE_TAG`
(`2025-03-07-col-fix`). Diff against that tag before changing them — drift here
changes column segmentation, and therefore the output text, for every page.

## Phase 2: OCR

Recognition backends with different speed/accuracy tradeoffs.

| Backend | Mode | Speed | CER* | How it works |
|---------|------|-------|------|-------------|
| `tesseract` (eng) | line | ~106s | 9.0% | Stock Tesseract, LSTM sequence model |
| `tesseract` (news_combo_fast) | line | ~93s | 2.9% | Bundled fine-tuned model for single lines (tight crops) |
| `tesseract` (news_alto_fast) | region | — | — | **Bundled fine-tuned model for pages** (see below) |
| `tesseract` | region | ~38s | — | Subprocess per region, Tesseract's own line segmentation |
| `tesserocr` | line | ~26s | — | C API bindings, no subprocess overhead |
| `tesserocr` | region | ~25s | — | C API, region-level |
| `kraken` | line | ~10s | 3.5% | Kraken LSTM, ~10x faster than Tesseract |
| `trocr` | line | ~35s | 3.6% | Fine-tuned TrOCR, GPU recommended |
| `glm-ocr` | region | ~300s | 1.7% | GLM-OCR VLM (~1.3B params), GPU recommended |
| `lightonocr` | region | ~500s | **1.1%** | LightOnOCR-2-1B VLM, GPU required |
| `paddleocr-vl` | region | varies | — | PaddleOCR-VL VLM (~0.96B params), GPU recommended; good fallback for regions another model failed on |
| `mineru` | region | ~30–80s (L40S) | — | MinerU2.5 (1.2B), reads a page's regions in batches; MinerU block types keep their own prompts. CUDA GPU; `[mineru]` extra |
| `effocr` | line | ~50s | 11.2% | Contrastive char/word matching, ONNX |
| `openai` / `openrouter` | region | varies | — | Any OpenAI-compatible endpoint — bring your own hosted model |

*CER measured on pre-1930 newspaper text at R2 (35%) resolution. Times on a single newspaper page (~1,100 lines).

**Apple Silicon memory cap.** On a Mac the GPU shares system memory, so local
models (MinerU, LightOnOCR, TrOCR) cap their GPU memory at half of macOS's
recommended GPU working set. An oversized batch then fails with an out-of-memory
error instead of pushing the whole machine into swap. Raise or remove the cap with
`NEWSPAPER_OCR_MPS_MEMORY_FRACTION` (e.g. `0.8`, or `0` for no limit); an explicit
`PYTORCH_MPS_HIGH_WATERMARK_RATIO` takes precedence.

### Bundled Fine-Tuned Models

The package ships two Tesseract models for historical newspapers. Neither is the default: name one with
`recognizer_model` (CLI: `--model`). Use `news_alto_fast` for pages. For a model of your own with the same name, pass
`tessdata_dir` to the recognizer: the bundled one is found first.

```python
pipe = Pipeline(recognizer="tesseract", recognizer_model="news_alto_fast")
```

On the 19 NewsBench pages and on 94 patches typed from Dangerous Press scans:

| Model | Overall | bowF1 | Missed | Extra | Words wrong, patches |
|-------|---------|-------|--------|-------|----------------------|
| `news_alto_fast` (5.2 MB) | **.972** | **.956** | **0.40%** | 0.68% | **31.8%** |
| `eng` (stock) | .971 | .942 | 0.69% | 0.92% | 37.1% |
| `news_combo_fast` (1.5 MB) | .962 | .938 | 0.96% | **0.62%** | 35.3% |

Overall, `news_alto_fast` and `eng` are nearly tied; `news_alto_fast` has a higher bag-of-words F1 (bowF1) and misses less.
It isn't comparable with the README's older table of 15 pages. The pages were read at commit 866a26f with this model
added and its stray-mark cutoff set to 101, as it is now, and scored against NewsBench 3818351. To repeat it, from
`benchmarks/regression`:

```bash
NB=/path/to/newsbench      # checked out at 3818351
python bench.py run doclayout-tess --label alto --newsbench $NB --no-cache \
    --pipeline-kw '{"recognizer_model": "news_alto_fast"}'
python bench.py score runs/doclayout-tess/alto --newsbench $NB
```

The patches are an unpublished comparison: words wrong per 100 typed words, with the image enlarged by a fixed amount (3×
for `news_combo_fast`, 1.5× for the others). They were typed by an AI and no person has checked them.

- **`news_alto_fast`** was fine-tuned from Tesseract's `tessdata_best` English model (Apache 2.0) on 38,527 lines from
  99 Black newspapers, 1900-1934. The text is GLM-OCR's, kept where a second reader agreed on every word; no person
  transcribed it. 7,067 of the lines have a column rule or a speck added at an end, to teach it to ignore them. Its weak
  spot is pictures, which it can read as scraps of text.
- **`news_combo_fast`** was fine-tuned on about 60,000 lines of pre-1930 newspaper text. On tight crops of single lines it
  gets 2.9% of characters wrong against 9.0% for `eng`; `mode="line"` and the `tesseract-news` backend are where it was tested.

### Small print (Tesseract)

Tesseract's line finder expects an x-height of 10 px or more by default, and body type on a 2,800 px page is about that size. In region mode
`tesseract` and `tesserocr` therefore measure each region's print and enlarge it, up to 3×, to an x-height of 28 px for
`news_combo_fast` and 16 px for other models. Larger print, and a region with too little of it to measure (a short heading), is left as it is. On 229 article blocks from Dangerous Press
pages, words that differ from GLM-OCR's read:

| Model | As scanned | Enlarged |
|-------|-----------|----------|
| `news_combo_fast` | 61.0% (it returned half the words) | 10.7% |
| `eng` | 14.9% | 11.8% |

`TesseractRecognizer(upscale=False)` turns it off. Lines read one at a time (`mode="line"`) are not enlarged.

### Kraken Backend

Kraken is ~10x faster than Tesseract per line with comparable accuracy (3.5% CER). The pre-trained model downloads automatically from HuggingFace on first use (~3MB).

```python
pipe = Pipeline(recognizer="kraken")
```

Requires: `pip install "newspaper-ocr[kraken]"`

### LightOnOCR Backend

LightOnOCR-2-1B achieves the lowest CER (1.1%) on historical newspaper text. Requires GPU (CUDA or MPS).

```python
pipe = Pipeline(recognizer="lightonocr")
```

Requires: `pip install "newspaper-ocr[lightonocr]"`

### GLM-OCR Backend

```python
pipe = Pipeline(recognizer="glm-ocr")
```

On the command line, `--backend glm-ocr` is another name for `--profile newsprint-2026` (and for `--profile ndnp-2026`
in `newspaper-ocr ndnp`), so GLM-OCR reads a page the same way whichever command you use: see "In the ordinary command"
below for what it does. The model runs in this process (without an NVIDIA GPU, on a Mac too, a page takes minutes), or on `--server URL`; `--model` names it. Options the profile
settles, such as `--detector` or `--word-geometry`, are refused. Until 0.16 this backend put DocLayout boxes, GLM-OCR and
the steps of `Pipeline` together, on a server at `localhost:8080`. For one more release, `--backend glm-ocr-old` still
does, with all its options.

`Pipeline(recognizer="glm-ocr")`, above, is unchanged: it puts a pipeline together from parts. In Python, the profile is
`Pipeline.from_profile("newsprint-2026")`.

The recognizer runs either against a local MLX/vLLM server (`mode="api"`, the default) or
directly through transformers on a GPU (`mode="local"`).

```python
from newspaper_ocr.recognizers.glm_ocr import GlmOcrRecognizer

pipe = Pipeline(
    recognizer=GlmOcrRecognizer(
        mode="local",
        timeout=120,             # per-region wall-clock budget, both modes
        max_retries=2,
        repetition_min_len=20,   # loop detector, production defaults
        repetition_min_reps=5,
    )
)
```

`timeout` is enforced in local mode as well as API mode, so a pathological
region can't hang a whole batch: generation is guarded by `SIGALRM` where it is
available, with a between-token deadline as a portable backstop. A region that
exhausts its retries gets the text `[OCR timeout]` and `status="timeout"` rather
than silently empty text. In local mode on a CUDA GPU the model loads with
`.to("cuda")` (needs no `accelerate`); the default 120s budget suits large
newspaper column crops. (Both were fixed in 0.8.1 — earlier versions returned
empty output on GPU.)

### Bring your own OCR device

The built-in backends run models locally, but hosted models change fast and you
may want to point the pipeline at your own. There are two ways in — no fork
required.

**1. Any OpenAI-compatible endpoint (`openai` / `openrouter`).** These region
recognizers speak the OpenAI vision chat-completions protocol, so the same
backend works against OpenAI, OpenRouter, Together, Groq, or a local
vLLM/LM-Studio/Ollama server — you just name a model and point at a `base_url`.
Nothing is downloaded; the model lives behind the endpoint.

```bash
# CLI: --model names the hosted model; the key comes from the env var
export OPENAI_API_KEY=sk-...
newspaper-ocr page.jp2 --backend openai --model gpt-4o-mini --output text

export OPENROUTER_API_KEY=sk-or-...
newspaper-ocr page.jp2 --backend openrouter --model "openai/gpt-4o-mini"
```

```python
from newspaper_ocr import Pipeline
from newspaper_ocr.recognizers.openai_compat import OpenAiCompatRecognizer

pipe = Pipeline(
    recognizer=OpenAiCompatRecognizer(
        base_url="https://openrouter.ai/api/v1",   # or your own server
        model="openai/gpt-4o-mini",
        api_key_env="OPENROUTER_API_KEY",          # key read from the environment
        prompt="Transcribe all text exactly as it appears.",  # tune per language/document
        timeout=60,
        max_retries=2,
        extra_headers={"X-Title": "newspaper-ocr"},  # e.g. OpenRouter attribution
    ),
    output="text",
)
```

Requires: `pip install "newspaper-ocr[api]"`. It inherits the same retry,
timeout, and repetition-loop handling as the other region recognizers.
`concurrency=` sets how many of a page's regions are in flight at once (default
1). With one `vllm serve` instance and 4 client worker processes, each sending a
page's regions concurrently, GLM-OCR ran at 4.2 s/page on an L40S (8 workers:
3.4 s), against 10.7 s for one in-process engine, with identical output. The
token-limit field is auto-detected — it sends `max_tokens` and transparently
switches to `max_completion_tokens` for models that require it (o1 / gpt-5
family).

**Serving GLM-OCR faster with vLLM (0.31+).** Three settings cut GLM-OCR's
time per page by about a third on 60 Chronicling America pages (8 page workers,
one L40S), with no change in accuracy (issue #69):

```bash
vllm serve zai-org/GLM-OCR --served-model-name glm-ocr \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
  --api-server-count 2 \
  --gpu-memory-utilization 0.75 --max-model-len 16384 --max-num-seqs 256 \
  --limit-mm-per-prompt '{"image": 1}'
```

```python
rec = OpenAiCompatRecognizer(
    base_url="http://localhost:8000/v1", model="glm-ocr", api_key="none",
    prompt="Text Recognition:", concurrency=48,
    extra_body={"temperature": 0,
                "repetition_detection": {"max_pattern_size": 64,
                                         "min_pattern_size": 1, "min_count": 32}},
)
```

- GLM-OCR's MTP head accepts 2.5 of 3 drafted tokens per step on newspaper
  text (one token accepts 0.94 of 1); four tokens was no faster than three.
- A second API server process: the front end decodes and preprocesses every
  crop, and with one process the GPU sat at about half its compute. Four
  processes were no faster than two.
- `repetition_detection` makes the server end a read whose output tokens
  repeat (`finish_reason "repetition"`), instead of letting a loop run to
  `max_tokens`. Those reads (about one region in 450 on these pages, mostly
  dot leaders) are what set the slowest page's time. The recognizer treats such a
  read as a loop: it is cut after two units of the loop its text ends in (kept
  whole if the tail isn't periodic in characters), flagged `repetition`, and,
  with `chunk_tall_regions=True` and a crop taller than `chunk_height`, re-read
  in bands. Keep `min_count` well above a
  line's worth of spaced dots (`. . .` is one token per dot); 16 lost words
  that 32 didn't.

| | s/page | slowest page (s) |
|---|---|---|
| MTP 1 token (as before) | 1.79 | 60–83 |
| + loop stop | 1.45 | 60 |
| MTP 3 + 2 API servers | 1.49 | 74 |
| all three | 1.26 | 35 |

FP8 weights (`--quantization fp8`) ran no faster and lost words; more page
workers (16) and client-side streaming with an early stop didn't help either.

Token usage is tracked per instance so you can price a run. `rec.last_usage`
holds the most recent response's `usage`, `rec.usage_totals` accumulates across
the run, and `rec.cost(input_per_mtok, output_per_mtok)` estimates spend:

```python
rec = OpenAiCompatRecognizer(model="gpt-5.6-luna")
Pipeline(recognizer=rec).analyze(page)   # RGB image
print(rec.usage_totals)                  # {'requests': 23, 'prompt_tokens': 51502, ...}
print(rec.cost(0.20, 1.20))              # ~$0.02 for a full page at that model's price
```

Pass `extra_body=` to add fields to every request (e.g. `{"temperature": 0}`,
or OpenRouter's `{"usage": {"include": True}}` to get billed cost back). When the
endpoint returns a `cost` (OpenRouter does), it accumulates in
`rec.usage_totals["reported_cost"]` — exact dollars, no price table needed:

```python
rec = OpenRouterRecognizer(
    model="google/gemini-3.5-flash-lite",
    extra_body={"usage": {"include": True}},
)
Pipeline(detector="paddlex", recognizer=rec).analyze(page)
print(rec.usage_totals["reported_cost"])   # e.g. 0.0318 — actual OpenRouter spend
```

**2. Plug in any function.** For anything not OpenAI-shaped, pass a callable that
takes a `PIL.Image` and returns text. The pipeline wraps it as a region
recognizer (with the same error/timeout/loop handling), so it needs no
subclassing:

```python
from newspaper_ocr import Pipeline

def my_ocr(image):
    # call your own service, model, or API however you like
    return call_my_service(image)

pipe = Pipeline(recognizer=my_ocr, output="text")
```

For more control (subclass a recognizer, or register a named backend), see
`RegionRecognizer`/`LineRecognizer` in `newspaper_ocr.recognizers.base` and the
`RECOGNIZERS` registry in `newspaper_ocr.recognizers`.

### Recovering failed regions (splitting + fallback)

For region-level recognizers, two options add a recovery ladder for regions the
primary model fails on:

```python
pipe = Pipeline(
    recognizer="glm-ocr",         # primary
    fallback="paddleocr-vl",      # backup model for regions the primary failed on
    chunk_tall_regions=True,      # split tall regions that time out or loop, re-OCR the bands
)
```

The ladder runs **primary → chunked re-OCR (same model) → fallback (different
model)**:

- **`chunk_tall_regions`** — when the primary times out or loops on a region
  taller than `chunk_height` (default 500px), the crop is split into overlapping vertical
  bands (`chunk_overlap`, default 50px), each band is re-OCR'd with the *same*
  recognizer, and the texts are stitched back together (overlap de-duplicated).
  The region becomes `ok` if every band read, or `chunked_partial` if some band
  still timed out or looped. For a loop this recovers the text after the point
  where the model got stuck, which truncation alone throws away.
- **`band_tall_regions`** (pixels, off by default) — regions taller than this
  are read as overlapping bands of equal height from the start, in the same
  batched call as everything else, and stitched back together. With
  `chunk_tall_regions` also on, a band that loops or times out is re-read in
  `chunk_height` bands before the join; a region read whole is left to the
  ladder, and no region is chunk-retried twice. The retry only does anything
  when `chunk_height` is below the band height: the measured setting for
  ~3,850-px Chronicling America pages with GLM-OCR is

  ```python
  Pipeline(recognizer="glm-ocr", band_tall_regions=1000, chunk_tall_regions=True,
           chunk_height=250, short_read_check=False)
  ```

  On 26 regions GLM-OCR looped on, 250-px re-reads found 0.58 of LoC's words
  against 0.29 for the stored read (issue #64); with the defaults
  (`chunk_height=500`) and `band_tall_regions=500` no band is ever retried.
- **`fallback`** — any region left in a failure state is re-OCR'd by the fallback
  recognizer, **do-no-harm**: for `timeout`/`error` regions any usable read is
  taken; for partial regions (`repetition`/`chunked_partial`) the fallback text
  replaces the primary's only if it is a clean `ok` read. The original text is
  preserved in `region.text_primary` and the fallback engine recorded in
  `region.engine`.

`paddleocr-vl` is the intended fallback — a different VLM often succeeds where the
primary looped or timed out. It runs on a single CUDA GPU (as of 0.8.1). Despite
being the smaller model (~0.96B params vs GLM-OCR's ~1.3B) it is ~5× slower per
page — the cost is its per-region decoding, not size — but slightly more accurate.

One caveat on where you run it: `SIGALRM` can only be armed on the main thread
of a Unix process, and that is what interrupts a hung call mid-forward-pass. In
a worker thread (or on Windows) only the between-token deadline applies —
generation still stops at the budget, but a call that hangs *inside* a single
forward pass is reported as a timeout only once it returns. Run batches on the
main thread if you need hangs bounded rather than just detected.

The loop detector looks for a read that *ends* in a loop: a unit of up to 200
characters repeated at least 6 times (and over at least 120 characters) through
to the end. On a hit the text is cut after two units of the loop, the region is
marked `status="repetition"`, and the untruncated read is kept in
`region.text_primary`. Phrases repeated earlier in a read are left alone: tax-sale
lists ("Square 765, lot 13 … lot 14 …"), timetables and legal notices repeat
for real, and the older any-phrase-five-times rule clipped them (issue #35).
When the endpoint reports that generation stopped at `max_tokens`
(`openai_compat`, and `glm-ocr` in API mode), a read where any
`repetition_min_len`-character phrase occurs `repetition_min_reps` times also
counts as a loop.

Requires: `pip install "newspaper-ocr[glm-ocr]"`

See [dangerouspress-ocr-finetune](https://github.com/nealcaren/ocr-finetune) for the training pipeline.

### Residual second pass (recover detector misses)

The recovery ladder above fixes regions the recognizer *failed on*. `ResidualOcr`
fixes a different error: text the **detector never boxed at all** — whole
mastheads, side columns, or inter-block strips the recognizer therefore never
sees. Once a strong recognizer saturates precision, this undetected text is the
dominant remaining error (recall).

It runs after recognition and is **non-destructive** (returns a new
`PageLayout`). As of 0.7.0 it is **on by default for region-level recognizers**
(GLM-OCR and other VLMs), where it is validated and do-no-harm gated; it stays off
for line recognizers such as Tesseract. Control it with `residual_ocr`:

```python
from newspaper_ocr import Pipeline

Pipeline(recognizer="glm-ocr")                       # residual ON (auto: region recognizer)
Pipeline(recognizer="glm-ocr", residual_ocr=False)   # opt out
Pipeline(recognizer="tesseract")                     # residual OFF (auto: line recognizer)
Pipeline(recognizer="tesseract", residual_ocr=True)  # force on (uses recognize_region)
```

As of 0.9.0, `"auto"` also skips pages whose detector supplies its own reading
order (MinerU): its fine boxes leave little real residue, and on NewsBench the pass
only added duplicates there (MinerU + DocLayout holes: 0.974 without, 0.966 with).

`residual_ocr` accepts `"auto"` (default — on for region recognizers), `True`
(force on for any region-capable recognizer), or `False`. On the CLI, region
recognizers get it automatically; pass `--no-residual` to opt out.

To run it by hand (e.g. after a custom `analyze`), it's also a standalone pass:

```python
from newspaper_ocr.residual_ocr import ResidualOcr

pipe = Pipeline(recognizer="glm-ocr", residual_ocr=False)  # disable the built-in
residual = ResidualOcr(recognizer=pipe.recognizer)
layout = residual.recover(pipe.analyze("page.jpg"))
```

How it works: mask every pass-1 region box, find the leftover ink, cut it into
column-shaped blocks (a recursive XY-cut on the ink projections, with a valley
split for multi-column blobs), re-OCR each block, and merge the results back in
reading order. Because covered ink is erased before detection, recovered crops
can't duplicate captured text, so precision is preserved with no dedup. A block's
geometry thresholds derive from the page's own column width, so it adapts across
DPIs and column counts.

- **Gated / do-no-harm** — skips a page unless a meaningful fraction of its ink
  (default 10%) lies outside every detected box, so already-covered pages are a
  no-op.
- Recovered regions carry `engine="residual"` for auditing.
- Works with region recognizers and line recognizers that expose
  `recognize_region` (e.g. Tesseract).

On [NewsBench](https://github.com/nealcaren/newsbench) with PaddleX + GLM-OCR,
over pages with complete gold it lifts mean bowF1 0.961 → 0.980 and CER 0.919 →
0.937 by recovering columns PaddleX missed. With the stronger DocLayout-YOLO
detector there is little left uncovered, so residual is a near-no-op — it matters
most for the dependency-light PaddleX path.

### Re-reading short reads

A region recognizer sometimes reads only part of a box it was given: a garbled
line or two of a paragraph, the right edge of each line, a few words of a tall
strip. On the 19 NewsBench pages almost all of MinerU's missed text was in boxes
like that. With `short_read_check` (default `"auto"`: on for region recognizers
when the `tesseract` binary is installed), boxes whose read is sparse for their
size are read by Tesseract as evidence, and a box with many more confident
Tesseract words than words in its read is re-read with a white margin, a little
page context, a 2× upscale and in bands. The re-read that agrees best with
Tesseract's words replaces the original (kept in `text_primary`) if it's clearly
better; the words still come from the recognizer.

It costs about 0.3 s of Tesseract per page (more on a page with too few read
boxes to compare, where up to 12 boxes are checked), plus about five recognizer
reads per flagged box. On the 19 NewsBench pages it flagged 9 boxes with MinerU
and none with GLM-OCR, and cut MinerU's missed text from 1.26% to 0.24%. With a
hosted API those extra reads are billed. Turn it off with
`short_read_check=False` (CLI: `--no-short-read-check`).

### Photo noise (Tesseract)

Every region is read, pictures included, and Tesseract reads a photo as strings
of letter-like noise. `picture_text_filter` (default `"auto"`: on for line
recognizers such as Tesseract) blanks a picture's read when under 30% of its
words occur in the page's other text; real copy inside an illustrated ad mostly
shares the page's words and is kept. The original read stays in `text_primary`.

In region mode, where Tesseract also gives each word's box and confidence, a closer rule replaces the 30% one. A word is
known when it holds three or more letters that occur as a word in the page's text outside pictures. A read with under 5% known
words is blanked, however sure Tesseract was; otherwise the unknown words with a confidence under 50 are dropped. Pages with
fewer than 50 such words outside pictures, and reads mostly in another script, are left alone. On 64 held-out pages with
pictures, against the 30% rule:

| Model | Scraps left | Real words lost |
|-------|-------------|-----------------|
| `news_alto_fast` | 2,441 → 847 | 17% → 7% |
| `news_combo_fast` | 923 → 242 | 15% → 13% |
| `eng` | 1,965 → 872 | 20% → 9% |

The cut in scraps is clear; the gain in real words is not certain on so few pages. Names, headings in display type and a
price standing alone can still be dropped.

### Smudges and column rules (Tesseract)

Tesseract reads specks, smudges and column rules as letters. In region mode the words it
places are checked: a word with no letter or digit is dropped unless it is `&`, `$`, a fraction or a row of dots, stands between
two words, or is a dash beside one; a word with a confidence under 90 (96 for `eng`; any, for `news_alto_fast`) is dropped when the ink under it is only a line or a speck. The original read stays in
`text_primary`; `Pipeline(stray_mark_filter=False)` turns it off. On 72 held-out Dangerous Press pages:

| Model | False words per 1,000, without | With | Good words lost | Real punctuation standing alone, lost |
|-------|-----|-----|-----|-----|
| `eng` | 5.7 | 1.7 | 3 of 176,627 | 73 of 275 |
| `news_combo_fast` | 0.8 | 0.5 | 5 of 176,730 | 24 of 189 |
| `news_alto_fast` | 2.1 | 1.1 | 5 of 182,668 | 45 of 225 |

## Phase 3: Post-Processing

### Text Cleaning

Reconstructs continuous text from OCR'd lines:

- **Dehyphenation**: `"com-" + "plete"` → `"complete"` (when next line starts lowercase)
- **Line joining**: Continuation lines joined with spaces
- **Paragraph breaks**: Detected via vertical gaps, column shifts, or terminal punctuation + uppercase
- **Semantic dashes preserved**: Em-dashes and spaced dashes kept intact

Disable with `text_cleaning=False` or `--no-text-cleaning`.

### Markup Cleanup

Document VLMs answer in the markup they were trained on — MinerU2.5 especially.
By default (`markup="plain"`) it is stripped to newspaper text:

| Model output | Plain text |
|:---|:---|
| `<table><tr><td>Haner</td><td>5</td><td>1-2</td>…` | one line per row, cells tab-separated: `Haner⇥5⇥1-2…` |
| `Made \(\$ 25,000\)in Three Months` | `Made $25,000 in Three Months` |
| `a subscription of \(500 presented` (a `$` misread as math) | `a subscription of $500 presented` |
| `the floor \(4^{12}\) hours`, `\(\frac{1}{2}\)` | `4½ hours`, `½` |
| `Dennis Rash  ⏎Receive…`, `## Head`, `**Bold**`, `***Both***`, `__Bold__`, `*italic*` | hard break, heading, bold and italic markers removed |
| GLM-OCR: `$10\frac{1}{2}$ o'clock`, `7:43\frac12`, `N^{1/2}`, `$10\frac{1}{16}$` | `10½ o'clock`, `7:43½`, `N½`, `10 1/16` |
| GLM-OCR: `\| Bid. \| Asked \|` ⏎ `\| :--- \| :--- \|` ⏎ `\| N.C. 6's \| 137½ \|` | one line per row, cells tab-separated |

The rules are the same for the page command, the profiles, `ndnp` and `fix --plain`.
Text without markup passes through unchanged (`<` in prose, `$2 fee`, a footnote's or a
timetable's `*Daily`, a `* * *` divider), except that a fraction written apart from its
number is closed up (`811 ½` → `811½`) and text that is nothing but `---`, GLM-OCR's answer for an empty box, is
taken out. A `$…$` span counts as math only if it holds a LaTeX command and no
plain words, so prices stay prices (`$1.25 to $1.30`, `$1\frac12-$2` →
`$1½-$2`); a `|` in running text or a bare `-----` divider isn't a table. Pass `markup="raw"` or `--markup raw` to keep the model's HTML,
LaTeX and Markdown — e.g. to render tables. The repetition detector always
looks at tag-free text, so a table's repeated `</td><td>` is never mistaken for
a generation loop.

LaTeX in a newspaper scan is nearly always the model hallucinating on a stamp or
ornament; cleanup flattens it but cannot tell it was invented.

### Spell Correction

Optional SymSpell-based correction (`spell_check=True`):

- Corrects words not found in dictionary (edit distance ≤ 2)
- Preserves capitalization, punctuation, numbers, abbreviations
- Supports custom frequency dictionaries for corpus-specific vocabulary
- Logs all corrections for review

```python
pipe = Pipeline(spell_check=True)

# With corpus-specific dictionary
from newspaper_ocr.spell_checker import SpellChecker
checker = SpellChecker(dictionary_path="my_newspaper_words.txt")
```

## Running at scale

Two things make a large collection practical: a fast MinerU backend and a CLI
that survives being killed.

### MinerU backends

MinerU2.5 is registered under three names; pick one for both `--detector` and
`--backend` (they share one loaded model):

| Name | Backend | Use |
|:---|:---|:---|
| `mineru` | Hugging Face transformers | CUDA, MPS or CPU; simplest install |
| `mineru-vllm` | in-process vLLM engine | CUDA only; ~20× faster on full pages |
| `mineru-http` | a running vLLM server (`MINERU_SERVER_URL`) | many CPU workers sharing one GPU server |

```bash
pip install "newspaper-ocr[mineru,mineru-vllm,doclayout,pdf]"
newspaper-ocr issue.pdf --detector mineru-vllm --hole-fill-detector doclayout_yolo \
    --backend mineru-vllm --outdir results/ --output json
```

The `mineru-vllm` extra pins `vllm<0.29`: `mineru-vl-utils` 2.0.x registers
its no-repeat logits processor through the interface vLLM 0.29 replaced, and
the engine fails at startup on newer releases. GLM-OCR's MTP weights need a
newer vLLM, so run MinerU and a vLLM-served GLM-OCR from separate environments.

Measured on 30 *Daily Tar Heel* pages (L40S): 259 s on `mineru-vllm` vs
5,492 s on `mineru`. Most of the gap is batching, the rest is MinerU's
no-repeat logits processor, which vLLM runs and transformers doesn't: two pages
that looped for ~29 minutes each on transformers took ~15 s. NewsBench (n = 15):
0.973 vs 0.974.

What the `mineru-vllm` engine sets, and why:

- **`gpu_memory_utilization=0.75`** — vLLM claims its share up front; the rest
  is left for a hole-fill detector. Override with `NEWSPAPER_OCR_VLLM_GPU_MEMORY`.
- **Prefix caching off.** With it on, re-running layout on a page whose prompt
  was cached gave different blocks than the cold run — on one NewsBench page 681
  instead of 203, halving its score. Off, repeats are identical to the cold run.
- **PyTorch sampling** (`VLLM_USE_FLASHINFER_SAMPLER=0`). vLLM's default
  FlashInfer sampler compiles a CUDA kernel on first use and fails on cluster
  nodes without `nvcc`. Set the variable to `1` to opt back in.

Layout is reproducible run to run; recognition can still differ by a character
here and there, because vLLM batches requests differently each time. Scores are
unaffected. vLLM's batch-invariant mode (`VLLM_BATCH_INVARIANT=1`) removes it at
~3× the cost.

### A named profile on a GPU server (the as-reocr scheme)

`newspaper-ocr run` runs `newsprint-2026`, as-reocr's production scheme for Chronicling America and Dangerous Press
(issue #110). It doesn't use `Pipeline`. The code is in `newspaper_ocr.runner`, `.profiles`, `.crops`,
`.recognizers.server`, `.recognizers.local`, `.verdict`, `.outputs` and `.fixes`. (This command was `newspaper-ocr scheme` and the
modules were `newspaper_ocr.scheme`; `fix` was `scheme-fix`. The old names still work for now, with a
`DeprecationWarning` on the old imports, so Python run with `-W error` needs the new ones.) What it does:
- AS YOLO with boxes kept, then American Stories articles, with an article's own headlines masked in its box
- 12-px grey crops read by GLM-OCR on vLLM, with the reply capped by crop area and looping bands re-read in 250-px
  strips
- a region whose crop is over 1,000 px tall, padding and enlargement included, is read in bands, cut in the white space above a full line of print; where there is none,
  the bands overlap by 60 px and the lines read twice are looked for in the text
- implausible text left out; numbers that count on for 80 or more left out where docTR did not read them (flagged `counted`)
- print two regions read left in one of them (not with `--no-words`)
- docTR word positions

For each page it writes the site JSON, the viewer's `words.json` and pixel ALTO.

```bash
vllm serve ...    # the exact command: newspaper-ocr run --outdir x --print-vllm-command
newspaper-ocr run --files-from pages.txt --input-root pages/ --outdir out/ --server http://localhost:8000/v1 \
    --shard 3/50 --skip-existing --log out/log-3.jsonl      # --scale 2 for Dangerous Press
```

Every output records the profile, its version and any value changed on the command line (`--scale`,
`--concurrency`). **Scale.** The profile reads crops at 1×. Low-resolution collections like Dangerous Press (pages about 2,100 px wide, body type about 15 px tall) should use `--scale 2` (+2.6 type F1 on DP), or `--scale auto` once its measurement is fast enough. `--scale auto` enlarges a page's crops 2× when the median height of its docTR words (3+ characters) is under 17 px. The height is measured during layout, on the CPU: docTR detection alone (word boxes at least 1.5× as wide as tall; no recognizer) on windows of up to 1024 px square of the page's 3 largest article regions (ads and display blocks read larger type), once per issue folder (`measure_per`), in `--measure-workers` processes of their own (2). Layout workers are single-threaded at about 2.4 GB each, and `--layout-only` warns when workers × memory exceeds the Slurm job's limit. It travels with the page and in crop shards, so the GPU side reads straight away. Shards made without heights fall back to detecting each page on the GPU before reading. This is provisional: it rests on Dangerous Press (~15 px, +2.6 F1 at 2×) and the 1865–1890 E15 pages (~19 px, +0.2 points for 2.2× the reading time). JPEG 2000 pages are read at reduce 1 (`jp2_reduce`), and all coordinates are in that image's
pixels. Layout runs on the CPU in `--workers` processes (default: the job's CPUs less 4). Pages stream:
- each page's crops go to the server as soon as its layout is done
- up to `--pages-in-flight` pages (64) are on their way at once, with 384 requests in flight
- docTR work (the `auto` scale's word detection, word placement, the files) runs meanwhile in `--gpu-threads`
  threads

With vLLM and docTR on one GPU, give the server about 0.7 of its memory (`--print-vllm-command --vllm-memory 0.7`). At 2× crops GLM's activations are bigger: on a 44 GB L40S use 0.65 or less, with 3 docTR workers at 0.07. The docTR cap covers only torch's allocator, not each process's CUDA context, about 0.5 GB each.

**Tables cut at their dots.** GLM-OCR can get stuck writing a table's dot leaders ("Richmond . . . . . ."; a rule of dashes
counts too), and the loop guard then cuts the table there ("Richmond . ."). With `--enlarge-stuck` (off in the named
profiles) a band stuck that way is read once more at twice the size, unless its 250-px strips read cleanly or failed on a
server error. That read replaces the cut one if it doesn't loop, has at least half as many words again (and five more),
keeps 80% of the cut read's words and has as many figures; otherwise the cut read stays. It also stays if any part of the
second read fails, comes back empty or cut short, or holds more text than its size could. Such regions carry the flag
`enlarged`. Nothing checks that the figures are right or beside the right names: on 714 test pages about 3% of the words it
added were wrong, repeated or out of place (judged by Claude against the scans). It is for papers full of tables: on
ordinary pages it added under 0.02% of the words. Don't use it on faint lists of names and amounts (the Negro World's
donation lists), where amounts came loose from their names. It has no effect on crops already enlarged (`--scale 2`).

**Without a server.** `--reader local` runs GLM-OCR in the same process with transformers (on CUDA if there is a GPU,
else on the CPU), with the same crops, bands, reply caps and re-reads:

```bash
pip install "newspaper-ocr[run,glm-ocr]"
newspaper-ocr run page.jp2 --outdir out/ --reader local
```

It reads one crop at a time, so it suits a few pages, not a collection. The files record that they were read this way.
A server on your own machine works too, if it speaks the OpenAI chat API: point `--server` at it.

**In the ordinary command.** `--profile` reads a few pages the same way, but prints or writes what the ordinary command
does (text, JSON, hOCR, ALTO or HTML; PDFs too), instead of `run`'s three files:

```bash
newspaper-ocr --profile newsprint-2026 page.jp2                                    # GLM-OCR in this process
newspaper-ocr --profile newsprint-2026 --server http://localhost:8000/v1 issue.pdf --outdir out/ -o alto
```

```python
pipe = Pipeline.from_profile("newsprint-2026")                                     # server="http://...", scale=2
text = pipe.ocr("page.jp2")
```

`--backend glm-ocr` means the same as `--profile newsprint-2026`. Without either, Tesseract reads the page. The profile settles the detector, the recognizer and the
rest, so options like `--backend` are refused beside it (`--foreign-scripts` and `--model` work). Coordinates are in the pixels of the image you gave, also for a
JPEG 2000, which `run` reads and measures at half size. It reads one page at a time; for a collection, use `run`.

**docTR is the usual limit.** Two docTR threads in one process top out near 1 page/s on an L40S, and more threads
contend rather than scale. `--doctr-workers 4` runs docTR in four processes, each with its own model and capped at
`--doctr-gpu-fraction 0.07` of the GPU's memory (0.05, about 2.2 GB on an L40S, is too little for a big page's batch), the way as-reocr ran it. Each process finishes pages whole:
word detection, placement and files. With `--scale auto`, pages' text heights come from layout; `--detect-workers` more processes detect words before
reading only for crop shards made without heights.

A page waiting for docTR moves out of `--pages-in-flight` into `--finish-queue` (128), so reading keeps going while
docTR catches up.

**CPU budget per GPU job.** At GLM's rate on an L40S (~1.7 pages/s on light Dangerous Press pages):
- layout: about 5–6 cores
- docTR: 6–8
- placement and files: 3–4

So give an all-in-one GPU job about 32 CPUs, or split layout out. Clusters and clouds rarely have 32 CPUs per GPU
(Longleaf L40S nodes have 8, Azure's A100 VMs about 12 cores), so large runs split it, as as-reocr production did:

```bash
# CPU jobs (cheap, many): layout and crops, one shard per task
newspaper-ocr run --files-from pages.txt --input-root pages/ --shard 7/400 --workers 8 \
    --layout-only --crops-out crops/shard_0007.parquet
# GPU jobs: read and finish from the shards (the page images must be reachable: --input-root rebases them)
newspaper-ocr run --from-crops crops/shard_0007.parquet --input-root pages/ --outdir out/ \
    --doctr-workers 4 --doctr-gpu-fraction 0.07 --skip-existing --log out/log-7.jsonl
```

Pages can also come from Hugging Face image shards (`--from-parquet SHARD.parquet`: an `image` column of bytes and
path). The dataset path names the outputs, so Dangerous Press drops into its site layout:

```bash
newspaper-ocr run --from-parquet src/shard_0012.parquet --outdir OUT/site --scale auto \
    --alto-suffix .xml --image-source hf://NealCaren/newspaper-pages/ --doctr-workers 4 --skip-existing
```

With `--layout-only`, a parquet page's image travels in the crop shard, so the GPU half needs no image files.

A docTR call that runs out of GPU memory is retried with its batches halved, so a tight cap costs speed rather than
pages.

Crops are bigger than the page they come from: about 1.5 MB a page on Dangerous Press, against 1.1 MB for the
page JPEG. That's because of quality-90 JPEGs, the padding, and overlapping boxes cut twice. When the shards travel
(layout on one cluster, GPUs on another), use `--layout-only --no-crop-images`: the shard keeps only the regions,
under 1 KB a page, and the GPU job cuts the crops from the page image in its `--workers` processes.

A shard keeps each page's articles and crops, its size and its path. It is read only with the same layout settings
(`jp2_reduce`, `ads`, `mask`, `reach`, `pad`, `mask_neighbours`, `span_headlines`, `furniture`, `join_boxes`, `read_mastheads`, `layout_model`, `weak_boxes`, `page_order`).
With layout split out, a GPU job needs roughly one core per docTR process
plus one or two for the request threads, so about 6 for `--doctr-workers 4`. That figure is provisional until
measured. Each page's log record has its seconds per stage
(`layout_s`, `detect_s`, `read_s`, `finish_wait_s`, `finish_s`...) and the requests in flight, which show where pages
wait.

**Neighbours masked in the pad** (`mask_neighbours`, on in `newsprint-2026` since 2026-12-29c): other regions are
whited out where they fall in a crop's 12-px pad, never inside its own box. A thin heading keeps its white margin
but can't take in the first line below it. On Dangerous Press (47 silver pages, 2×) type F1 went 0.8290 → 0.8297
and heading spills 42 → 1; on chicago-defender-003, spills went 4,106 → 44; on E15 it was neutral. Crop shards cut
before this read as unmasked, so `--no-mask-neighbours` to use them.

**Mastheads and running headers** (`read_mastheads`, on in `newsprint-2026` since 2026-12-31d; `--no-read-mastheads`): they are
read, each an article of its own; page numbers aren't (`furniture` reads those too). The layout model puts some headings and notices in these boxes.
With `page_order` this took NewsBench (19 pages) from 0.979 to 0.984. Don't take a page's date from this text: 4 of 47
Dangerous Press pages got a wrong year. It changes the articles and crops, so crop shards must be made with the same value:
read shards made before 2026-12-31d with `--no-read-mastheads --no-page-order`.

**Print in two boxes**: the layout keeps every box as detected, so print inside two of them is read twice, and the
repeat is taken out once both are read (`repeats`, on). It needs word positions, so nothing is taken out with
`--no-words`. It misses print in a big box over several columns with smaller boxes inside it, which `join_boxes` is for.
The other rules for this (`gaps_first`, `mask_owned`, `mask_nested`, and `duplicates`, which used LoC's words) are gone:
with word positions, they added almost nothing to these two.

**Boxes put together** (`join_boxes`, off; `--join-boxes`), for the retrained YOLOv8m layout model: of two article, ad,
table or caption boxes, the smaller goes when 70% of it is inside the larger, which grows to take in what stuck out (to
at most 1.15 times its width, and over at most 30% of a third box). The smaller of two heading boxes goes when 80% of it is inside the larger.
A box it takes out can be the one that showed how wide a column is, and the gap filled under it then comes out narrower or
is lost: on 194 real pages that changed 2 with each layout model,
and cut no words.
It changes the articles and crops, so crop shards must be made with the same value.

**Another layout model** (`layout_model`, `weak_boxes`; both off): `--layout-model newsprint-layout` lays pages out with
[Newsprint](https://huggingface.co/NealCaren/newsprint-layout-yolov8m), a YOLOv8m tuned from American Stories' model on
boxes that agents corrected, with its `weak_boxes`. It is downloaded when first used, at a fixed commit; on a machine
without internet, run `hf download` there first as the error message says. It is a separate file under AGPL-3.0. Use it
with `--join-boxes`, and with `read_mastheads`, which `newsprint-2026` has on.

Use it when articles, ads and headlines need to be told apart. On 140 new pages, 20 from each decade from the 1860s to the
1920s, its boxes scored 0.69 (mean AP50) against 0.42 for American Stories' model. It isn't the default, for three
reasons. Its text is no clearer: about level on 110 pages mostly from the 1900s, and perhaps a little less complete on
worn pages from before 1900. It calls more articles ads (2.8% against 0.6%). And it more often draws one box over several
items or columns, which can lose their text: on 27 of 893 other pages, against 16.

`--layout-model FILE.onnx` takes another YOLO model that has American Stories' labels; a file with other labels is
refused. A YOLO checkpoint becomes such a file with `yolo export model=best.pt format=onnx imgsz=1280`. Outputs and crop
shards record the file's name and the start of its sha256, not its path, so the CPU and GPU halves can keep it in
different places, but both need it. `--layout-model american-stories` is the default.

`weak_boxes` (`--weak-boxes`) is for a model that gives many unsure boxes. `newsprint-layout` turns it on, and its values
(`as_yolo.WeakBoxes`) are that model's. A box at or above its label's confidence (article 0.44, ad 0.52, headline 0.44,
others 0.40) is kept. A weaker one, down to 0.03, is kept only if at most a quarter of it is inside the boxes kept so far
and it holds more than half of none of them. Without `weak_boxes` the model's boxes overlap far too much. American
Stories' model has other confidences, so don't use `weak_boxes` with it. A column 70% or more of the page's height (of
its width or the model's input size, if larger) is looked at a second time, as without `weak_boxes`, and the second
look's boxes are picked the same way.

**Article or ad** (`check_labels`, off; `--check-labels`): the layout model sees the page too small to read, so it
takes ads set like news for articles, and some articles for ads. With this on, a small model in the package (numpy
only, about 0.1 s a page) looks at the words docTR found in each article and ad box, and swaps the label where they
clearly say otherwise. Nothing else changes: not the boxes, the text, the reading order or the crops. A region it
looked at has `ad_score` (0 article, 1 ad), one it changed keeps the layout model's label as `model_label`, and the
page's `pipeline` records the model and its cutoffs. It needs word positions, so not `--no-words`.

On 140 new pages from the 1860s to the 1920s, with `newsprint-layout`, ads called articles went from 17.1% to 7.3%, and
articles called ads from 2.8% to 1.4%. With American Stories' model the first went from 24.5% to 8.3%; the second was
0.6% and then 0.8%, which could be chance. On the 20 pages from the 1920s the boxes scored about the same with and without
it. It takes lists of bills a county paid for ads. It was trained on 632 pages from 1865 to 1919; AI agents labeled both
those and the 140.

**Headlines over several columns** (`span_headlines`, off until tested on more newspapers; `--span-headlines`): the
reading order finishes the stories above a headline before starting its columns, but only for columns it covers at least
half of. A centred headline over three columns can cover the middle one and a fifth of the others, so on a page of
stacked stories the sorter ran down the outer columns through both stories. With this on, a headline spans every body
box that starts right below it (from a quarter of its height above its bottom to its whole height below) and that it
covers at least a tenth of, when two or more stand side by side. A column that a headline beside this one covers more
of isn't spanned, and nothing is when something else starts under the headline further left (that would be a line across the
page, such as a date line). The headline also joins the first of those columns as its article, whatever `reach` is,
instead of the nearest one it covers half of (unless that column's top is a gap the layout filled in, which can't own a
headline: it then joins as before). A byline or centred deck that stands alone between it and the columns goes with it;
headings side by side there are the columns' own. A headline that moves to another article this way is still whited out
of the box it would have joined. A column that runs past the headline is read in full, as before.
Layout is where this acts, so crop shards must be made with the same value, and pages already written don't change.

**The page's heading first** (`page_order`, on in `newsprint-2026` since 2026-12-31d; `--no-page-order`, `Pipeline(page_order=True)`):
the detectors box a page's heading (its name, date line and number) in pieces, and the reading order put each piece just
before the column under it, so it was read in the middle of the text. With this on, the low rows at the very top of the page come
first, each left to right, when they carry a heading's label or stand over two columns; the first row that doesn't ends the
heading, so headlines at the tops of columns stay with them. It also takes a box of running text right under a picture,
wider than a column and no wider than the picture, for its caption, so it no longer closes the columns the picture
stands in. On 137 pages not used to design it (90 Chronicling America, 47 Dangerous Press; two detectors) it changed 70
layouts; a blind AI check of the scans preferred the new order in 53, the old in 2, and found no difference in 15,
mostly specks boxed above the text. A box in the side margin doesn't hide the heading, and the heading's boxes are no column's headlines. Since 2026-12-31e a
headline over columns whose tops are level (within a quarter of its height) also joins the leftmost of them, in the profiles.
Only the order changes with `overlaps="keep"`; with `"merge"`, which neighbours merge can change too.

**On by default** (since 2026-12-30c; more kinds of model message since 2026-12-30d): markup converted to plain text, foreign scripts handled as the page command
does, the model's messages removed (found as `check-alto` finds them, after word placement), print that two regions
read left in one of them (`repeats`, since 2026-12-31), and the heading-spill
trim. The separate setting `blank_descriptions`, for other descriptions of pictures, stays off until checked at scale.

**Fixes after reading** (profile settings: `trim_spill`, `messages`, `repeats` and `margins` on, `blank_descriptions` off; and `newspaper-ocr fix SITE_DIR` for pages
already written, keeping each page's JSON, `words.json` and pixel ALTO consistent):
- `margins` (on since 2026-12-31e; only while reading, not in `fix`): running text is blanked, with status `margin`, in a
  narrow strip at the page's side (line ends of the next page) when docTR bears out under 30% of its words, and in a box
  half the page tall in which docTR sees no word. Where docTR sees nothing, 120 or more different words count as a real
  column on a scan too noisy for docTR, and stay. So do a box right under a heading that gave its copy of the line below up
  (`trim_spill`), and a box where the long s was put back. Nothing is blanked without word positions.
- `trim_spill`: a headline or byline whose crop took in the first line of the region below loses that duplicate tail
  (3–25 tokens matching exactly). The region below is left as it is, so a miss only leaves a duplicate.
- `long_s` (while reading only, on since 2027-01-01): the old long s read as f is s again, on pages that show it.
- `repeats` (while reading only): where two regions overlap and one repeats the other's words, one copy goes from the
  page's JSON, `words.json` and ALTO, by `check-alto`'s rule (see "Check finished ALTO files"), except that a heading
  keeps words that are whole lines of the box around it, which loses them, and otherwise gives them up. A failed read is
  no copy, and an article isn't compared with its own headings, which its crop leaves out. A region left with nothing is blanked, with status `repeat`; the
  raw read stays in `raw_text`. It needs word positions, so not with `--no-words`.
- `blank_descriptions`: an ad, photograph or figure that GLM described rather than transcribed ("A farm scene with a
  barn...") is blanked, with status `described`.

Foreign scripts follow the page command's `--foreign-scripts` policy (`foreign_scripts`, default `all`): on a
Latin-script page a region mostly in a non-Latin script is blanked (status `foreign_script`) and stray characters
are stripped. A region with five or more different Latin-script words (three letters or more, with a vowel) is never blanked: it
only loses the foreign characters (`fix` leaves such a region as it is, and reports it). Spanish, French and German are Latin script and never touched. `fix --foreign-scripts` blanks
such regions in written trees; stray characters there are only reported.

`fix --plain` converts GLM's markdown and LaTeX in written pages, and `fix --messages` removes the
model's messages ("The image provided is too blurry...") as `check-alto` finds them, and descriptions of photographs
("The image shows ...") in picture regions, which `check-alto` can't tell from the ALTO. Both also cut 80 or more numbers
that count up by one where docTR didn't read them. Pages that `run` wrote with a profile of 2026-12-31b or later and word positions had that done
while reading, and their numbers are left alone. On older pages nothing says whether docTR read 1 to 99, so a printed list that
long could go: look at `--dry-run --report` first. `fix` also trims headings unless given `--no-trim-spill`. A page's three files are written in full beside it and then swapped in together.

On a big tree, `fix --shard I/N --summary-json fix-I.json` fixes every N-th page, so N of them can run at once
(a Slurm array). Give each its own `--report` too. The summary file has the counts as JSON and is written only when the
shard finishes, so a script can check it (keep it outside the tree, where it would count as a page); a second run should count 0 `pages_changed`.

`fix --dry-run --report changes.jsonl` counts without writing. A region is changed only when its words and
ALTO strings are the ones being removed, a changed or blanked region keeps the raw read in `raw_text` and names its rules in `fixes` (`spill_trim:k=7`, `described`), so a rule can be undone from the files alone, trimmed regions are never trimmed twice, and only
newspaper-ocr's own pixel ALTO is edited.

**Reading doubtful regions again** (off unless asked for). On torn or blotted scans GLM-OCR can write fluent text that
isn't printed. `run --unsure 1.0` flags the regions where it was guessing (`unsure`; each region's `doubt` says how much),
and `newspaper-ocr reread` reads those again with a second model, LightOnOCR-3, once GLM-OCR's server has stopped:

```bash
newspaper-ocr run ... --outdir out/ --unsure 1.0
newspaper-ocr reread --print-vllm-command                  # start the second model with it
newspaper-ocr reread out/ --images pages/ --server http://localhost:8001/v1
```

A word stays if the second model read nearly the same in the same place, or if docTR read it. The second model never adds
a word. The second reading is in `second_read`; where words went, the text as it was is in `raw_text`, and a region with
nothing left has the status `unconfirmed`. Some real print goes too, mostly whole passages in torn or dark places. A
failed or cut-off second reading changes nothing, and a stopped run is finished by running the command again. The pages
need word positions (not `--no-words`), and those read with `mask_owned` or `mask_nested`, options since removed, can't be
read again. A page whose three files don't have the same words is left alone and counted as an error. The command ends
with exit status 1 if a page was left alone or the server didn't answer a request. About one reading in a hundred is cut
off, which is only counted (`failed`): those regions keep their text. An answer that ends in a loop is used up to the loop.

It can be used on any scans, without sorting out the damaged ones first: most pages have few flagged regions, and
choosing single regions by their doubt found as many or more unsupported words than choosing pages with many of them. On
one L40S, 600 randomly drawn Negro World pages took 3.1 s each to read, and reading again added this (starting the
second model takes about 2.5 minutes more):

| `--unsure` | regions read again | added per page | words that fit nothing printed, 279 test boxes (24,540 before) |
|---|---|---|---|
| 0.75 | 11.8% | 2.1 s | 1,499 |
| 1.0 | 8.2% | 1.5 s | 3,592 |

Between the two limits, much of what goes is real print or a misread word: of the ten such regions that lost most on 100
randomly drawn pages, three held mostly real print and two were invented. On badly damaged pages the share of flagged
regions is about three times as high, and they take longer. `reread` holds 32 pages at once and needs about 6 GB of
memory for it; `--workers 8` needs under 3 GB and takes about a quarter longer.

`reread --unsure` sets another limit than the run's. A region is read again only once, so to compare limits use
`--dry-run`, or a fresh copy of the pages for each.

It doesn't catch numbers that count on without end, of which GLM-OCR is sure: `messages` cuts those.

**Checking a finished tree.** `newspaper-ocr verify` says whether every page is there and sound, and changes nothing:

```bash
newspaper-ocr verify out/ --expected pages.txt --images pages/ --report verify.jsonl
```

`pages.txt` has one image path per line, relative to `--input-root`. Each page needs its site JSON, `words.json` and
ALTO, all parsing, with the right `page_path`, one page size, every word box inside the page, and the same words in all
three files, region by region. The totals are printed as JSON, and the exit status is 1 if any page has a problem, so a batch can be marked done by it. A page without files
whose image can't be decoded counts as `unreadable`, not as a problem. `--jobs 16` checks a big tree in 16 processes;
`--shard I/N` splits it between machines.

It also counts **late dates**, years well past the issue's, which GLM sometimes invents in datelines. Most are real
(bond maturities, appropriations), so they are never a problem by themselves. They are worth comparing when the same
pages are read two ways: `newspaper-ocr verify new/ --against old/` gives both trees' regions, words, flags and late
dates, and `--report` lists the pages whose late dates differ.

### Batch runs

Whenever `--outdir` is given, the CLI runs in batch mode:

- each page is written atomically (temp file + rename), so an output file only
  exists if it is complete;
- `--skip-existing` skips pages whose output exists — rerun the same command
  after a crash or time limit and it resumes;
- a failing page is logged and skipped, and the exit status is 1 at the end;
- `--log run.jsonl` appends one line per page: `status`, `seconds`, `regions`,
  `chars`, `flagged` (regions with a non-`ok` status) and any `error`;
- `--files-from list.txt` reads inputs from a file, `--shard I/N` takes every
  N-th input starting at I, and `--input-root DIR` mirrors input folders under
  `--outdir`.

The same runner is available from Python as `newspaper_ocr.batch.run_batch`.

A collection that mixes English titles with titles in Yiddish, Russian, Arabic
and other non-Latin scripts should be split by title, and the non-Latin titles
run with `--foreign-scripts cjk` (or `none` for CJK-language titles); see
"Papers that print non-Latin scripts" above.

### Many GPUs, one list (`newspaper-ocr queue`)

`--shard I/N` gives each job a fixed share: a slow or dead job leaves its share undone, and someone has to notice.
With a queue, any number of workers take the next shard nobody has. A shard counts as done only once `verify` finds
all its pages sound.

```bash
# once: what to read, and the `run` settings (after --) that every worker must share
newspaper-ocr queue init Q --files-from pages.txt --pages-per-shard 2000 -- --scale 2
# CPU jobs, as many as you like: layout and crops
newspaper-ocr queue layout Q --input-root pages/ --crops crops/ -- --workers 14
# one per GPU, beside its own vLLM: take shards whose crops are there, until none is left
newspaper-ocr queue work Q --input-root pages/ --crops crops/ --outdir out/ --stop-after 9.5 -- \
    --server http://localhost:8000/v1 --doctr-workers 3 --doctr-gpu-fraction 0.07
newspaper-ocr queue status Q
```

`pages.txt` has image paths relative to `--input-root`, as for `verify`. `examples/queue_worker.sh` starts the server
and the worker for one GPU, under Slurm or on a plain machine. Workers can be added or stopped at any time.

**CPUs and GPUs.** Layout and reading are drawn separately because they need CPUs and GPUs in different proportions:
an all-in-one job wants about 32 CPUs a GPU, and few machines have them. What follows `--` at `work` and `layout` is
that machine's own (`--workers`, `--doctr-workers`, `--concurrency`...), so each kind of machine can have its own
balance. On the Dangerous Press run (2x crops, layout done first) an L40S with 8 CPUs and 3 docTR processes read about
0.45 pages a second, a Blackwell with 16 CPUs and 4 docTR processes about 0.84. `status` gives pages an hour for each
stage, and says when no laid-out shard is waiting to be read, which means the GPUs may be short of layout. A GPU
worker gives up after `--wait` minutes (30) without crops.

**Two server processes on an L40S.** One process takes in the requests and prepares the images, and an L40S waited for
it. `--print-vllm-command --vllm-servers 2` (`VLLM_SERVERS=2` for the script) read 2,207 pages an hour against 1,963:
187 Chronicling America pages at 1x with word positions and `--unsure 1.0`, each run once, both with an experimental
early stop for looping replies that isn't in the package. Not tested on a Blackwell, where requests rarely wait.

**Shard size.** Every shard starts `run` and its models anew. On an L40S with 8 CPUs, 73–101 seconds passed between one
shard's last page and the next one's first. At 0.45 pages a second that is at most 2% of a 2,000-page shard (74 minutes),
4% of a 1,000-page one, and nearly half of a 50-page one. A shard that is let go or reclaimed keeps its finished pages, so
large shards lose little.

**When something goes wrong:**

- *A page fails.* The shard is let go and tried again, reading only the pages that aren't sound. After `--max-tries`
  (3) it is failed and left for you, and the rest goes on. `status` says why; `read/logs/<shard>.verify.jsonl` in the
  queue names the pages. `queue retry Q SHARD` (or `--all`) gives it its tries back.
- *A worker is told to stop* (`scancel` with `--signal=B:TERM@120`, Ctrl-C). It lets go of its shard; no try is counted.
- *A worker dies.* Its shard stays taken: `status` shows who holds it, since when, and when its last page was read.
  Nothing is taken back automatically, because a silent worker, or one `squeue` doesn't show, may still be running. Once
  you know it is dead, `queue reclaim Q SHARD`, or `--owner JOBID` for all it holds. This counts as a try, so a shard
  that kills its workers stops too. On a machine that stays up, check with `nvidia-smi` that nothing of the dead worker
  still holds the GPU (its OCR server, if the script that started it was killed too) before you start another there.
- *The OCR server dies, or three different shards in a row fail in one worker.* That worker stops.

**Two sites.** Machines that share no storage need a queue each. `queue init Q --site longleaf=2 --site azure=1 ...`
splits the shards into `Q/longleaf` and `Q/azure`, aiming at pages in those proportions (shards stay whole, so with only a
few, or very uneven ones, the shares are rough); copy the second to its site. Both refuse to run with
another profile version or layout model than the queue was made with, so the two halves are read alike. Afterwards, bring
the page files together and check them all: `newspaper-ocr verify out/ --expected Q/pages.txt`.

**Where the queue can live.** Claims need storage that lets only one machine create a file: a local disk, NFS or Lustre.
On Azure that is a VM's own disk (one VM, any number of GPUs) or an Azure Files NFS share. Blob storage mounted
with BlobFuse doesn't promise it, so the queue refuses to be there; the pages and outputs can be.

### Slurm job arrays

Give every array task the same input list and its own shard and log:

```bash
#!/bin/bash
#SBATCH --array=0-15
#SBATCH --partition=l40-gpu,a100-gpu   # start on whichever frees first
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=11:00:00
export HF_HUB_OFFLINE=1   # pre-download models on the login node
newspaper-ocr --files-from all.txt --shard "$SLURM_ARRAY_TASK_ID/16" \
  --input-root collection/ --outdir out/ --output json \
  --detector mineru-vllm --hole-fill-detector doclayout_yolo --backend mineru-vllm \
  --skip-existing --log "out/logs/task-$SLURM_ARRAY_TASK_ID.jsonl"
```

`--shard` interleaves inputs, so each task gets a similar mix of short and long
issues. Resubmitting the same array after a timeout picks up where each task
stopped.

## Output Formats

| Format | Flag | Content |
|--------|------|---------|
| `text` | `--output text` | Plain text, paragraphs separated by blank lines |
| `json` | `--output json` | Structured: regions, lines, bounding boxes, confidence, status |
| `hocr` | `--output hocr` | HTML with spatial coordinates (for text overlay on images) |
| `viewer` | `--output viewer` | OpenSeadragon review page: the scan, clickable region boxes, synced text pane (also registered as `html`) |
| `alto` | `--output alto` | ALTO v2 in the NDNP profile, with a box per word when `--word-geometry doctr` is on (see below) |

### Word positions and ALTO for library platforms

Chronicling America and the state newspaper sites built on Open ONI (DigitalNC
and others) index a page from its ALTO file: search text from each word's
`CONTENT`, hit highlighting from its box.  A region recognizer (GLM-OCR,
MinerU) gives a region's text but not where each word is printed, so
`word_geometry="doctr"` adds a pass that finds them:

```python
from newspaper_ocr import Pipeline
from newspaper_ocr.formatters.alto import AltoFormatter

pipe = Pipeline(detector="doclayout_yolo", recognizer="glm-ocr", word_geometry="doctr")
layout = pipe.analyze("0532.jp2")
xml = AltoFormatter(dpi=300, file_name="0532.jp2", physical_img_nr=532).format(layout)
```

On the CLI: `newspaper-ocr page.jp2 --backend mineru --word-geometry doctr -o alto`. With `--backend glm-ocr` the
word boxes come without an option.

`word_geometry="doctr-regions"` (`--word-geometry doctr-regions`) reads each layout region with text on its own crop
(6 px of page around it, tiled inside it when large) and keeps the words centred in it, instead of tiling the whole
page. No tile seam cuts a word in a column, and the detector doesn't see the neighbouring columns. On 38 Chronicling
America pages (1865–1890), it put 92.5% of held-out words in their true box, against 89.6% for page tiles, at 4.6
against 4.1 s per page on an L40S. The text census still gets the page's words outside every region from page tiles. The crops are packed into shared tiles (24 px of white between them), about 18 per page instead of one per
region: on those pages placement was unchanged and an L40S page went from 6.6 to 4.5 s. `DoctrWords(scope="regions",
pack=False)` gives each region its own tile.

**Speed.** On an L40S, a packed page's GPU work is about 1.1 s, and the rest is CPU work that `DoctrWords` can move or
spread. On CUDA the defaults (`gpu_prep="auto"`, `reco_amp="auto"`) are `gpu_prep="batched"` and `reco_amp=True`: on
the 38 E15 pages placement was unchanged (anchors 66.5%, hold-out 95.11% against 95.15%) and a page went from 3.2 to
2.0 s, 3,094 pages an hour with 4 processes per L40S. On the CPU both are off. Each can be set:
- `gpu_prep=True` prepares detection tiles and word crops on the GPU. A batch's crops go up as one tensor, and each is
  resized as docTR resizes it (bilinear, antialiased, rounded to uint8 levels). On CPU, the reads on two review pages
  were identical to docTR's own path (3,182/3,182 and 5,530/5,530). On CUDA, interpolation can differ by a rounding
  level, so check reads before relying on that. `gpu_prep="batched"` resamples all of a batch's crops in one call:
  faster, but about 1% of reads change.
- `post_threads=4` runs the detector's post-processing (OpenCV contours) one tile per thread. The boxes are
  identical, but with several processes per GPU the threads compete for cores (4x slower post-processing on an
  8-core L40S node with 4 processes), so leave it at 1 there.
- `reco_amp=True` runs the recognizer under bf16 autocast on CUDA (it does nothing on CPU), decoding its logits in
  float32.
- `timings` (and the pipeline's debug log) show the seconds per stage.
It needs `pip install "newspaper-ocr[words]"` (docTR and wordfreq).

**Fine-tuned docTR models.** docTR's pretrained `db_resnet50` (detection) and
`crnn_vgg16_bn` (recognition) are the defaults. Either can be replaced by a
model in docTR's Hub format: a directory with `config.json` (`arch`, `task`
and, for recognition, `vocab` and `input_shape`) and `pytorch_model.bin`, as
docTR's `push_to_hf_hub` writes it, or a Hugging Face repo holding one,
written `hf:user/repo` (or `hf:user/repo@revision` to pin a version):

```python
from newspaper_ocr.word_geometry import DoctrWords

words = DoctrWords(det_arch="./models/newsprint-det", reco_arch="hf:someone/newsprint-reco")
pipe = Pipeline(detector="doclayout_yolo", recognizer="glm-ocr", word_geometry=words)
```

On the CLI: `--word-geometry doctr --word-det-model ./models/newsprint-det
--word-reco-model hf:someone/newsprint-reco`. A local directory that doesn't
exist, a model for the wrong task, or weights whose shapes don't fit the config
(a vocab of another length) raise an error. A recognizer trained with a
non-default decoding length (PARSeq, ViTSTR, MASTER, SAR) needs `max_length` in its
`config.json`.

The detector's post-processing can be set too, with `det_params` (docTR's defaults are for DBNet; LinkNet
and FAST use a `bin_thresh` of 0.1, and FAST an `unclip_ratio` of 1.0):
- `bin_thresh`, the probability-map threshold (0.3)
- `box_thresh`, a box's minimum mean score (0.1)
- `unclip_ratio`, how far a box is expanded around its detected core (1.5)
- `opening`, the size of the square morphological opening on the binary map (3; 1 turns it off)

For example, `DoctrWords(det_params=dict(bin_thresh=0.25, opening=1))`. Small newsprint type can lose its thin
core to the default 3×3 opening.

**How words are placed.** docTR detects every word on the page and reads it
(roughly). A word of ours that reads the same as a detected word takes its box;
the words between two such anchors are aligned to the detected words between
them by width and by how much each detected read looks like the word, so a
slip can't run past the next anchor. Words left over go on their printed line
next to their placed neighbours. A word whose box is too short for it (the
detector broke it into fragments) takes the unclaimed fragments beside it on
its line. Each `Word` records how it was placed
(`source`), and its ALTO `WC` follows: 1.0 anchor, 0.8 aligned, 0.5 on its line,
0.2 laid out in its region. A word broken across a line end is written as
`HypPart1` + `HYP` + `HypPart2` with the whole word in `SUBS_CONTENT`, where the
detector saw the printed hyphen or its reads of the two parts spell the word.

**Text the layout lost** (`text_census`, on with `word_geometry` for region
recognizers). The detected words are also a census of the page's text: a
picture region over 10% of the page whose read has words (a layout model that
boxed columns and ads as one figure) is laid out and read again on its own; a
region read short of the words detected in it (two columns in one box) is split
at its gutters and re-read; and detected words outside every region (display
type in ads) are read as new regions.

Inside a region, a read can also leave text out: a side panel of an ad, a price
column, the tail of a list. The region's words are placed on the detected words
inside it, and a block of 8 or more detected words that none of them claimed is
cropped and read when it looks like text and isn't already read. "Looks like text"
means at least 6 dictionary words, making up 60% or more of its words with
letters; numbers don't count, so a price list qualifies. Words inside a region
nested in or overlapping this one belong to that region, and its text counts as
already read. The read becomes a new region just after the region if it isn't
text those regions have, 90% of its words are ones the detector saw in the block
(each counted once), it covers at least half the block, and it doesn't repeat
itself. This step needs wordfreq. In 5,139
Chronicling America pages from as-reocr, LoC's ALTO showed 0.27% of its words in
blocks like this that GLM-OCR had skipped (ads 46%, articles 36%, tables 7%);
`census_repair(..., inside=False)` turns the step off.

On 21 DigitalNC pages (1855-1949, 21 titles), against DigitalNC's ABBYY ALTO:

| | |
|---|---|
| words both read the same whose box is inside ABBYY's | 99% |
| words of 6+ letters on the right line | about 98% |
| dictionary words we have that ABBYY garbled or lacks | about 15,000 (720 a page) |
| ABBYY dictionary words with nothing of ours nearby | 113 of 48,396 (0.2%); 21 after `fill_from_existing` |
| ALTO v2 schema | all 21 valid |
| whole page, GLM-OCR on vLLM + word geometry (L40S) | 11-33 s; docTR 3-12 s of it |

A hand check of 210 of our dictionary words that ABBYY reads differently found
184 right in the right place, 9 right in the wrong place (placed on their line,
`WC` 0.5 or less), 2 wrong and 15 that couldn't be judged from the scan.

**Replacing a library's ALTO.** Write the new file with the same file name,
`PHYSICAL_IMG_NR` and image (the formatter's `dpi` is the image's, so
coordinates line up), and keep whatever the old OCR read that the new one has
nothing for:

```python
from newspaper_ocr.alto_merge import fill_from_existing
merged, kept = fill_from_existing(xml, open("0532.xml").read())
```

or `python -m newspaper_ocr.alto_merge NEW.xml EXISTING.xml OUT.xml`. The old
file's dictionary words with no word of the new one nearby are added, with
their own boxes, in a `TextBlock` with `ID="TB.fill"` and `WC="0.30"`, so a
replacement never loses a searchable word.

Open ONI builds search text from `CONTENT` line by line and ignores
`SUBS_CONTENT`, so on those sites a word broken across lines is found by
neither half, whoever made the file.

### Re-OCR an NDNP batch

`newspaper-ocr ndnp BATCH_DIR --outdir NEW_DIR` replaces the OCR of a Chronicling America (NDNP) batch with
drop-in ALTO that Open ONI or chronam can reload:

```bash
newspaper-ocr ndnp batch_nc_foo_ver01/ --outdir batch_nc_foo_ver01_reocr/ --backend glm-ocr --copy-rest \
    --log reocr.jsonl
```

Each page image (`*.jp2`) with an ALTO file beside it (`0001.jp2` and `0001.xml`) is read again, and the new file:
- keeps the old file's `sourceImageInformation/fileName`, `Page/@PHYSICAL_IMG_NR`, `MeasurementUnit` and
  `TextBlock` language
- keeps the old page size exactly. The resolution comes from the image and the old `Page` size (`inch1200`:
  image pixels × 1200 / `WIDTH`, across and down), which is what Open ONI scales highlights by. NDNP scans aren't
  all 300 dpi: an Alaska Daily Empire page from 1917 is 400. A page whose image doesn't fit the old size (the two
  resolutions differ by more than 1%) is skipped, not written with shifted boxes.
- gets the old file's dictionary words we have nothing near, added back as in `alto_merge` (`--no-merge` to skip).
- goes to its old relative path under `--outdir`.

**With a profile.** `--profile ndnp-2026`, which `--backend glm-ocr` stands for, reads the pages with the newsprint settings (see "A named profile on a GPU
server") instead of `--backend` and `--detector`, and also reads the page numbers, which
`newsprint-2026` leaves out:

```bash
newspaper-ocr ndnp batch_nc_foo_ver01/ --outdir batch_nc_foo_ver01_reocr/ --profile ndnp-2026 \
    --server http://localhost:8000/v1 --shard 0/4 --log reocr-0.jsonl
```

Text read twice through overlapping boxes is removed, as in `run`. Each command reads one page at a time, so
run several shards beside one server to keep it busy, then `--skip-existing --copy-rest` once over the whole batch.
Without `--server`, GLM-OCR runs in the same process. `--foreign-scripts` still works, for papers in other scripts.

Pages without an old ALTO file are skipped and logged (`no_alto`). By default only the new ALTO files are written.
`--copy-rest` writes a complete batch and updates the files that record the ALTO files' fixity:
- the BagIt manifests, the tag manifests and `Payload-Oxum`
- in each validated issue METS (`*_1.xml`), the replaced file's PREMIS digest, size and creating application.
  Nothing else in the METS changes, line endings included.

Open ONI checks none of these when loading, but `bagit validate` and LC's validator do.

What stays as it was:
- The per-page PDFs keep the old OCR as their hidden text. Open ONI only serves them for download.
- Open ONI builds a page's text and word coordinates from the ALTO alone, so there's no `ocr.txt` or `ocr.xml` to
  write.

To reload a batch Open ONI already has, run `purge_batch`, then `load_batch`. `--skip-existing`, `--shard I/N` and
`--log` work as for page runs. Each log line has the page's status (`ok`, `no_alto`, `size_mismatch`, `bad_alto`,
`unsupported_units`, `skipped` or `error`), words written, words merged from the old file, and the resolution used.

### Check finished ALTO files

`newspaper-ocr check-alto` cleans ALTO files newspaper-ocr already wrote. It needs only the files: no page images,
model or GPU, and about 0.1 s a page.

```bash
newspaper-ocr check-alto site/ --outdir site-clean/ --log checks.jsonl      # --shard I/N, --skip-existing
```

It takes every `page_*.xml` under the folder (`--pattern` for other names), writes the cleaned file at the same place
under `--outdir`, and adds a line per page to the log. The files it reads are never changed. In Python:
`page_checks.remove_messages(xml)`, `page_checks.remove_repeats(xml)` and `page_checks.suspect_lines(xml, issue_date)`.

**The model's messages are removed.** Given a blank or blurred crop, a model may write about the image ("The image
provided is too blurry to accurately recognize any text.") instead of reading it. A sentence goes when it is one of those
listed in `refusal_sentences.py`, word for word, and at most one in five of its words was detected on the page (`WC`
1.00). In a block with such a sentence, others that go on about the image ("It appears to be a page from a book or a
report.") go too if none of their words was detected, and so does a list the model ran on with ("1. 2. 3. ..." up to
841, or "1. John Doe 2. Mary Smith" over and over). Bracketed descriptions (`[Image of a man in a suit]`,
and `[Illustration of`, `[Picture of` or `[Portrait of`) and made-up reading exercises go too, if at most one in five
of their words was detected. Everything that goes is in the log's `messages`: the page, the
`TextBlock` and `TextLine` IDs, and the text. In 65,785 finished Dangerous Press files it found messages on 627 pages
(823 blocks, about 39,000 words). Of 60 of those blocks compared with the scans, none had printed text removed. In some
of them there is print the model failed to read, so the log also shows where a second reading could help. Numbers
that count up by one for 80 or more go too, where docTR didn't read them, except in files whose run judged them already
(profile 2026-12-31b or later, with word positions). Descriptions
of a picture alone ("The image shows two people walking") are left, because a caption could say that; from 12 words up
they are normally listed as suspects.

**Repeated text is removed.** Where two `TextBlock` boxes overlap and one repeats the other's words, one copy stays.
Words count as repeated when both blocks read them (or nearly) in the same place, or in a run of eight or more in
the same order where the other block has something printed at half their places. A line with a number
stays where the other block has another number, unless the word detector supports only the other. The
larger box keeps them, unless it is much wider than the other and the smaller one holds a full column's width of text:
a box across columns is often read row by row, so there the column's copy is the better one. Words only one block has
stay where they are. The format doesn't change: blocks that lost nothing are written byte for byte as they were, IDs
are kept (so they can have gaps), and boxes shrink to the words left. On 279 Dangerous Press pages from 24 papers,
four-word passages found in two overlapping blocks fell from 1.18% of words to 0.25%.

**Suspect lines are listed, not changed.** They are in the log's `suspects`, with their `TextBlock` and `TextLine` IDs:
- `no_detector_match`: 12 or more words in a row (`--min-run`) none of which the word detector read too (`WC` 1.00).
- `later_date`: a date with a year two or more years after the issue's (from the `YYYY-MM-DD` in the path), or the
  year after it when the detector didn't read that year. Bare years aren't used: most are street numbers, telephone
  numbers and prices.

A suspect is not a proven error. Compared by eye with the scans, 47 of 80 runs of 12 or more words had invented or
repeated wording or wrong names and figures; the rest was small, blotted or decorative print read correctly, or nearly.
Of 40 runs of 5 to 11 words only 7 did, which is why they aren't flagged, though it means short inventions are missed.
Of the 35 dates flagged on those 279 pages, 30 were wrong.

### JSON schema

The JSON formatter is the stable contract for downstream passes (review sites,
article segmentation, LLM enrichment). Each region carries:

| Field | Meaning |
|-------|---------|
| `id` | Stable per-page handle, `r0`, `r1`, ... in reading order |
| `label` | Region class from the detector (`text`, `title`, ...) |
| `bbox` | `x0`, `y0`, `x1`, `y1` in page pixels |
| `text` | Recognized text |
| `status` | `ok`, `timeout`, `repetition`, `error`, `chunked_partial`, `hallucination` or `described`; with a named profile also `implausible`, `foreign_script`, `message`, `repeat` or `margin` |
| `confidence` | Detection confidence |
| `source` | `primary` or `hole` when detectors are combined (omitted otherwise) |
| `lines` | Per-line `text` / `confidence` / `bbox`, when the recognizer is line-level |

`status` is how a caller finds regions worth re-OCRing without re-reading the
images: `timeout` means the recognizer hit its wall-clock budget (the text is
the placeholder `[OCR timeout]`), `repetition` means the model looped and the
text was truncated, `error` means recognition raised, and `chunked_partial`
means a tall region was split into bands and at least one band still failed, so
the merged text is real but incomplete. `hallucination` means the read was in a
script the page doesn't use (CJK on an English page), or only a VLM's refusal,
and was blanked. `described` means the model described a photograph instead of reading it; that is blanked too. The profiles blank a region as `implausible` (more text than its box can hold),
`foreign_script`, `message` (only the model's own words, or numbers that count on without end) or `repeat` (another region
has the same print, so there is nothing to read again) or `margin` (a blank margin, or a cut-off strip of the next page); `reread` as `unconfirmed` (nothing the second model or docTR read too).

## Review Site

Checking a run means looking at the scan next to the text. `ReviewSite` writes a
static site that does that: one OpenSeadragon page per scan, an index over the
issue, and a `manifest.json` with every region.

```python
from newspaper_ocr import Pipeline
from newspaper_ocr.pdf import page_images
from newspaper_ocr.viewer import ReviewSite

pipe = Pipeline(recognizer="glm-ocr")
site = ReviewSite("site/industrial-worker-1912-05-01", title="Industrial Worker")

for image in page_images("issue.pdf", rotate=90):
    site.add_page(pipe.analyze(image))

site.write()
```

`Pipeline.analyze` is `run` without the formatting step — it returns the
`PageLayout`, so a page can be written to the site and to JSON without OCRing it
twice.

On a page: click a region on the scan and its text scrolls into view; click a
paragraph and the viewer zooms to its box. Regions are tinted by `status`, so
timeouts and truncated loops stand out instead of hiding in the JSON. Dragging
pans as usual — only a click selects.

`manifest.json` is the machine-readable half, carrying each page's dimensions and
every region's `id`, `label`, `bbox`, `text`, `status` and `confidence`, plus
per-page and whole-issue status counts. A re-OCR pass can find the regions worth
redoing from it without touching the images.

Pages load OpenSeadragon from a CDN, so the site needs network access to work.
For an offline or archival copy, drop `openseadragon.min.js` (and its `images/`
sprite directory) into the output and pass `openseadragon_url=`. Page scans are
written to `scans/` precisely so they don't collide with those sprites.

## Architecture

Every stage is a swappable component behind an abstract interface. Adding a new backend = one file + one registry entry.

```python
# Custom detector
from newspaper_ocr.detectors.base import Detector
class MyDetector(Detector):
    def detect(self, image) -> PageLayout: ...

# Custom recognizer
from newspaper_ocr.recognizers.base import LineRecognizer
class MyRecognizer(LineRecognizer):
    def recognize(self, line) -> Line: ...

# Plug into pipeline
pipe = Pipeline(detector=MyDetector(), recognizer=MyRecognizer())
```
