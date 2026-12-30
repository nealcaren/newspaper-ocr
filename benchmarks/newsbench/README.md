# End-to-end document models on NewsBench

Runs for the README's **"End-to-end document models, whole-page"** table: each model
gets the raw full newspaper page with no newspaper-ocr harness, and does whatever layout
handling it has built in. The question is how far a model gets on a dense multi-column page
on its own, compared with the detect → region → reading-order harness.

Scoring and the corpus live in [NewsBench](https://github.com/nealcaren/newsbench); this
folder holds the runners; they write raw outputs to `results/` (not committed yet).

| `--model` | Checkpoint | Params | What it is | Runtime |
|:---|:---|:---:|:---|:---|
| `ovisocr2` | ATH-MaaS/OvisOCR2 | 0.8B | bare page VLM → Markdown | vLLM 0.22.1 |
| `ovisocr3` | ATH-MaaS/OvisOCR3 | 0.8B | bare page VLM → Markdown | vLLM 0.22.1 |
| `dots-mocr` | rednote-hilab/dots.mocr | 3B | page VLM → layout JSON (bbox, category, text) in reading order | vLLM ≥ 0.11 |
| `chandra2` | datalab-to/chandra-ocr-2 | 5B | page VLM → layout HTML | vLLM 0.17.0 + `chandra-ocr` |
| `glm-ocr` | zai-org/GLM-OCR | 0.9B | bare page VLM → text (`Text Recognition:`), cap 32,768 | vLLM 0.31 |
| `glm-ocr-8k` | zai-org/GLM-OCR | 0.9B | the same, capped at 8,192 tokens | vLLM 0.31 |
| `paddleocr-vl-1.8` | PaddleOCR-VL-1.8 | 0.9B | **pipeline**: PP-DocLayoutV4 layout + reading order, then region VLM | `paddleocr` ≥ 3.8 (paddle-native) |
| `minicpm-ocr` | openbmb/MiniCPM-OCR-1.0 | 1.3B | **pipeline**: PP-DocLayoutV4 layout, then region VLM | `minicpm-ocr` SDK + vLLM 0.35.0 |

Chandra 2's weights use a modified OpenRAIL-M license (research and personal use are fine);
the others are Apache-2.0 or MIT.

## Running (Longleaf, one L40S)

```bash
cd benchmarks/newsbench
mkdir -p logs                             # SLURM opens --output before the script runs
sbatch --export=ALL,TARGET=all setup_envs.sbatch   # CPU job: per-model envs under envs/
sbatch --export=ALL,MODEL=ovisocr3,NEWSBENCH=$HOME/newsbench newsbench_e2e.sbatch
# smoke test first: add LIMIT=1 to --export
```

`newsbench_e2e.sbatch` starts the model's vLLM server, waits for `/health`, runs
`run_e2e.py`, then shuts the server down. Pages already in `results/` are skipped, so a job
that timed out can be resubmitted. Failed pages are left missing and retried on the next run.

**MiniCPM-OCR**'s own installer source-builds a pinned vLLM commit. Stock vLLM 0.35.0
already contains that commit and registers the model, so `setup_envs.sh` installs it from
PyPI into a separate env (`envs/minicpm-vllm`) next to the SDK env.

## Outputs

- `results/e2e-<model>/<page-id>.txt` — plain text that NewsBench scores
- `results/e2e-<model>/_raw/<page-id>.md` — the model's output before Markdown/HTML stripping
- `results/e2e-<model>/_run.json` — checkpoint and seconds per page

Score in place from a NewsBench checkout:

```bash
python score.py --results /path/to/newspaper-ocr/benchmarks/newsbench/results
python scoresheet.py --results /path/to/newspaper-ocr/benchmarks/newsbench/results
```

## Settings that differ from the model cards

- **Output caps raised.** The cards cap generation at 16,384 tokens (Ovis), 24,000 (dots)
  and 12,384 (Chandra). A dense broadsheet is roughly 15–25k tokens of plain text, so the caps
  are raised to 32,768 (Ovis, dots) and 28,000 (Chandra), with server context lengths raised
  to match. Otherwise truncation, not reading, would be what gets measured.
- **No Docker.** Chandra's `chandra_vllm` launcher runs the `vllm/vllm-openai:v0.17.0`
  container. Longleaf has no Docker, so the sbatch calls `vllm serve` directly with the same
  flags, apart from the larger `--max-model-len`.
- **No FlashInfer sampler for Ovis.** vLLM 0.22.1 JIT-compiles it with `nvcc`, which the
  GPU nodes don't have; `VLLM_USE_FLASHINFER_SAMPLER=0` (decoding is greedy either way).
- **No DSpark for MiniCPM.** The tutorial's speculative-decoding draft model is left off;
  it only affects speed.
- **Headers and footers are kept** (Chandra `include_headers_footers=True`; dots.mocr
  `Page-header`/`Page-footer` cells are included), because the NewsBench gold usually
  transcribes running heads (e.g. `188 THE LIBERATOR. NOVEMBER 18.`). Only `Picture` cells and image tags are dropped.
- Pages are 9–28 MP. Each model downscales to its own limit (Ovis 2880², dots ≈ 11.3 MP,
  Chandra ≈ 6.3 MP); PaddleOCR-VL and MiniCPM detect layout on the full page first.

## Chandra 2 against the harness

Revolution Crossroads (Library of Congress and Smithsonian, 2026) re-OCR'd 78,000
Chronicling America pages with Chandra OCR 2. A method note that summer
(Clifford et al., [*Reading the Archive by Machine*](https://working-papers-in-critical-search.github.io/paper-004-ocr-benchmark/))
scored it at 83.2 F1 on eight full newspaper pages against 44.7 for GLM-OCR, with GLM-OCR
covering only 52% of the text. That run sent GLM-OCR the whole page in one request
capped at 8,192 tokens; the harness never does that, it reads DocLayout's regions with
GLM-OCR. On cropped lines (BLN600) the paper has the two nearly tied (CER 0.58% vs 0.67%).

Four runs settle which result holds for newspaper pages, all on the same 19 NewsBench pages:

| Run | What it measures | Where |
|:---|:---|:---|
| `e2e-chandra2` | Chandra whole page, its own layout (`ocr_layout`) | this folder, `MODEL=chandra2` |
| `doclayout-chandra-vllm` | Chandra reading DocLayout's regions (`ocr` prompt) | `../regression`, `CONFIG=doclayout-chandra-vllm` |
| `doclayout-glm-vllm` | the current harness: DocLayout + GLM-OCR (baseline 0.9878 overall) | `../regression`, `CONFIG=doclayout-glm-vllm` |
| `e2e-glm-ocr-8k`, `e2e-glm-ocr` | GLM-OCR whole page, the paper's cap and a large one | this folder, `MODEL=glm-ocr-8k` / `glm-ocr` |

Chandra whole page against Chandra in regions separates its layout from its reading;
Chandra in regions against GLM-OCR in regions is the recognizer swap. The two whole-page
GLM-OCR runs test whether the paper's 52% is the token cap.

```bash
cd benchmarks/newsbench && mkdir -p logs
NB=/work/users/${USER:0:1}/${USER:1:1}/$USER/nocr-test/newsbench
sbatch --export=ALL,TARGET=chandra2 setup_envs.sbatch     # also builds the region run's server
sbatch --export=ALL,TARGET=glm-ocr setup_envs.sbatch
# whole page (downloads the Chandra and GLM-OCR weights on first run)
sbatch --export=ALL,MODEL=chandra2,NEWSBENCH=$NB newsbench_e2e.sbatch
sbatch --export=ALL,MODEL=glm-ocr-8k,NEWSBENCH=$NB newsbench_e2e.sbatch
sbatch --export=ALL,MODEL=glm-ocr,NEWSBENCH=$NB newsbench_e2e.sbatch
# regions, once the chandra2 job has cached the weights (the bench job runs offline)
cd ../regression && mkdir -p logs
# both region runs on the same code, so the recognizer is the only difference
sbatch --export=ALL,CONFIG=doclayout-glm-vllm,LABEL=chandra-cmp,REPO=$(git rev-parse --show-toplevel) longleaf.sbatch
sbatch --export=ALL,CONFIG=doclayout-chandra-vllm,LABEL=chandra-cmp,REPO=$(git rev-parse --show-toplevel) longleaf.sbatch
```

Then score all of them against the harness in one table (the first run is the baseline;
`bench.py score` reads `run_e2e.py`'s result folders as well as its own):

```bash
W=/work/users/${USER:0:1}/${USER:1:1}/$USER
python ../regression/bench.py score $W/nocr-test/bench/runs/doclayout-glm-vllm/chandra-cmp \
    $W/nocr-test/bench/runs/doclayout-chandra-vllm/chandra-cmp \
    results/e2e-chandra2 results/e2e-glm-ocr-8k results/e2e-glm-ocr --newsbench $NB
```

`miss` is the share of gold words in dropped passages of eight or more words. That is the
paper's coverage failure, so it is the column to read beside `overall`.

The region run sends what chandra-ocr's own client sends: its `ocr` prompt, temperature 0
with top_p 0.1, and each crop resized by its `scale_to_fit` (small crops enlarged to at
least 50,176 pixels, large ones shrunk under 6.3 MP on a 28 px grid). Its server uses
`chandra_vllm`'s flags. The client's retries at higher temperature after a repetition are
left out, as for every recognizer the harness benchmarks; repetition shows in the status
counts instead. Chandra gives block boxes only, so ALTO with word boxes would still need
`--word-geometry doctr`.
