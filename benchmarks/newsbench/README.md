# End-to-end document models on NewsBench

Runs for the table of whole-page models in [docs/benchmarks.md](../../docs/benchmarks.md): each model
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
