# Regression benchmark

Every PR that can change output reports its effect against a baseline run of
`main`, using `bench.py` on the [NewsBench](https://github.com/nealcaren/newsbench)
pages. See the module docstring for what each score means.

| config | pipeline | where |
|:---|:---|:---|
| `doclayout-tess` | DocLayout-YOLO + Tesseract | local, a few minutes |
| `doclayout-glm-vllm` | DocLayout-YOLO + GLM-OCR behind `vllm serve` | Longleaf (`longleaf.sbatch`) |
| `doclayout-glm-mlx` | DocLayout-YOLO + GLM-OCR on an MLX server | Mac, server on :8080 |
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

## The read cache, and noise

vLLM output isn't bit-identical across runs (batching changes the numerics), and
MinerU NewsBench scores drift about ±0.004 between identical runs. The read cache
takes that noise out of layout-only comparisons. A branch reuses `main`'s reads for
every crop it didn't change, so the delta reflects the change, not the sampler. When
a PR changes recognizer code, the cache key changes with it and every region is read
fresh; treat deltas under about 0.004 on the vLLM configs as noise.

## Baselines

`baselines/<config>.json` holds the committed summary of the `main` run each PR
compares against (`score --json`). Update it when a PR that moves the numbers
merges.
