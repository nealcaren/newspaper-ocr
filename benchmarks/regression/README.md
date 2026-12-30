# Regression benchmark

Every PR that can change output reports its effect against a baseline run of
`main`, using `bench.py` on the [NewsBench](https://github.com/nealcaren/newsbench)
pages. See the module docstring for what each score means.

| config | pipeline | where |
|:---|:---|:---|
| `doclayout-tess` | DocLayout-YOLO + Tesseract | local, a few minutes |
| `doclayout-glm-vllm` | DocLayout-YOLO + GLM-OCR behind `vllm serve` | Longleaf (`longleaf.sbatch`) |
| `doclayout-glm-mlx` | DocLayout-YOLO + GLM-OCR on an MLX server | Mac, server on :8080 |
| `doclayout-chandra-vllm` | DocLayout-YOLO + Chandra OCR 2 behind `vllm serve` (see `../newsbench/README.md`) | Longleaf (`longleaf.sbatch`) |
| `mineru-dl` | MinerU2.5 (vLLM) + DocLayout-YOLO hole fill | Longleaf (`longleaf.sbatch`) |

## Local

```bash
NB=~/GitHub/newsbench
python bench.py run doclayout-tess --label main --newsbench $NB        # on main
python bench.py run doclayout-tess --label my-branch --newsbench $NB   # on the branch
python bench.py score runs/doclayout-tess/main runs/doclayout-tess/my-branch --newsbench $NB
```

Run against a worktree's code with `PYTHONPATH=<worktree>/src`; `_run.json` records
the git revision, and `+dirty` if `src/` had uncommitted changes.

## Longleaf

```bash
cd benchmarks/regression && mkdir -p logs
sbatch --export=ALL,CONFIG=doclayout-glm-vllm,LABEL=main,REPO=$(git rev-parse --show-toplevel) longleaf.sbatch
sbatch --export=ALL,CONFIG=mineru-dl,LABEL=main,REPO=$(git rev-parse --show-toplevel) longleaf.sbatch
```

Runs land in `/work/.../nocr-test/bench/runs/<config>/<label>/`, and all checkouts
share one read cache there.

For `doclayout-glm-vllm`, `SPEC_N` sets the server's MTP speculative tokens
(default 1), and `RECOGNIZER_KW` passes extra `OpenAiCompatRecognizer` options as
JSON (`"extra_body"` merges into the request, e.g. vLLM's
`repetition_detection`; credentials and endpoints are refused). Both are part of
the read-cache key. `bench.py` reads `RECOGNIZER_KW` from the environment (the
same as `--recognizer-kw`). JSON has commas, so set it in the environment, not
in `--export`:

```bash
RECOGNIZER_KW='{"extra_body": {"repetition_detection": {"max_pattern_size": 64, "min_pattern_size": 1, "min_count": 32}}}' \
  sbatch --export=ALL,CONFIG=doclayout-glm-vllm,LABEL=rd,SPEC_N=3,REPO=$(git rev-parse --show-toplevel) longleaf.sbatch
```

## The read cache, and noise

Two uncached runs of the same `main` code (2026-12-11, 19 pages) differ by:

| config | overall | bowF1 | extra / dup |
|:---|:---:|:---:|:---:|
| `doclayout-tess` | 0 | 0 | 0 (deterministic) |
| `doclayout-glm-vllm` | up to 0.005 | up to 0.0015 | 0.1% |
| `mineru-dl` | 0.0005 | 0.0001 | up to 0.3% |

Most of GLM-OCR's spread is one event: on one run it looped on a full column of
`mss3413201776-3` (status `repetition`) and read it cleanly on the others, which
moved that page by 0.1 and the mean by 0.005. vLLM with speculative decoding
isn't batch-invariant even at temperature 0. MinerU's spread includes its own
layout detection, which also varies run to run; a MinerU branch run reuses only
the reads of crops whose boxes came out the same (about half on a layout-only
change).

MinerU's *layout* isn't deterministic either: on two pages (mss3413201417-29,
mss3413201776-3) each run lands in one of two layouts, 0.9662 overall with 2,162
regions or 0.9708 with 2,134, which a change was twice wrongly credited with.
`bench.py` therefore caches MinerU's own layouts too (keyed by page and the MinerU
detector code); the DocLayout hole fill around it isn't cached, so changes there
still show.

The read cache takes the read noise out of layout-only comparisons: a branch reuses
`main`'s reads for every crop it didn't change, so the delta reflects the change,
not the sampler. When a PR changes recognizer code, the cache key changes with it
and every region is read fresh; then treat MinerU deltas below the table's values
as noise. Run `main` first so its reads are in the cache, then the branch.

## Baselines

`baselines/<config>.json` holds the committed summary of the `main` run each PR
compares against (`score --json`). Update it when a PR that moves the numbers
merges.
