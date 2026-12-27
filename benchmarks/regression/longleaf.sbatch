#!/bin/bash
# Run one bench.py config on a Longleaf GPU node, against the code in $REPO.
#
#   mkdir -p logs     # SLURM opens --output before the script runs
#   sbatch --export=ALL,CONFIG=doclayout-glm-vllm,LABEL=main,REPO=$PWD/../.. longleaf.sbatch
#   sbatch --export=ALL,CONFIG=mineru-dl,LABEL=main,REPO=... longleaf.sbatch
#
# REPO is a checkout of the branch under test; its src/ shadows the installed
# package. BENCH (default: REPO's own) is the bench.py to run, so a branch made
# before the harness existed can be measured with main's harness. The envs need different vLLMs (as in #35): MinerU's no-repeat logits
# processor needs vllm<0.29, and GLM-OCR's MTP weights need 0.31.
#SBATCH --job-name=nocr-bench
#SBATCH --partition=l40-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
W=${WORK:-/work/users/${USER:0:1}/${USER:1:1}/$USER}
: "${CONFIG:?set CONFIG}" "${LABEL:?set LABEL}" "${REPO:?set REPO to the checkout under test}"
NEWSBENCH=${NEWSBENCH:-$W/nocr-test/newsbench}
# Shared across checkouts, so a branch reuses main's cached reads.
CACHE=${CACHE:-$W/nocr-test/bench/cache/reads.sqlite}
OUT=${OUT:-$W/nocr-test/bench/runs/$CONFIG/$LABEL}
# module and conda's activate scripts trip -e/-u on harmless things; the env
# is checked explicitly after activation instead
set +eu
module purge 2>/dev/null; module load anaconda/2024.02; eval "$(conda shell.bash hook)"
set -eu
export PYTHONNOUSERSITE=1 HF_HOME=${HF_HOME:-$W/hf_cache} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR=$W/tmp VLLM_CACHE_ROOT=$W/vllm_cache VLLM_USE_FLASHINFER_SAMPLER=0
export PYTHONPATH=$REPO/src
mkdir -p "$TMPDIR" logs
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
SERVER_PID=
cleanup() {
  [ -n "$SERVER_PID" ] || return
  kill -TERM -- -"$SERVER_PID" 2>/dev/null
  for _ in $(seq 30); do kill -0 "$SERVER_PID" 2>/dev/null || return; sleep 1; done
  kill -KILL -- -"$SERVER_PID" 2>/dev/null
}
trap cleanup EXIT

EXTRA=()
case "$CONFIG" in
  doclayout-glm-vllm)
    ENV=${GLM_ENV:-$W/envs/as-reocr-glm}
    set +eu; conda activate "$ENV"; set -eu
    [ "${CONDA_PREFIX:-}" = "$ENV" ] || { echo "conda activate $ENV failed"; exit 1; }
    PORT=$((20000 + SLURM_JOB_ID % 20000))
    setsid vllm serve zai-org/GLM-OCR --served-model-name glm-ocr --port "$PORT" \
      --speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": ${SPEC_N:-1}}" \
      --gpu-memory-utilization 0.75 --max-model-len 16384 --max-num-seqs 256 \
      --limit-mm-per-prompt '{"image": 1}' > "logs/vllm-$SLURM_JOB_ID.log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 120); do
      kill -0 "$SERVER_PID" 2>/dev/null || { echo "vLLM died"; tail -20 "logs/vllm-$SLURM_JOB_ID.log"; exit 1; }
      models=$(curl -sf "http://127.0.0.1:$PORT/v1/models" 2>/dev/null || true)
      [[ $models == *'"glm-ocr"'* ]] && break
      sleep 5
    done
    [[ ${models:-} == *'"glm-ocr"'* ]] || { echo "vLLM never came up"; exit 1; }
    EXTRA=(--server "http://127.0.0.1:$PORT/v1" --served-name glm-ocr) ;;
  doclayout-chandra-vllm)
    # Chandra OCR 2 reading DocLayout's regions. bench.py runs in the GLM env
    # (newspaper-ocr + DocLayout); the server runs from the vLLM 0.17.0 venv that
    # benchmarks/newsbench/setup_envs.sh builds for chandra2, which is the
    # version Datalab's chandra_vllm pins. Flags are chandra_vllm's (L40: 48 GB).
    ENV=${GLM_ENV:-$W/envs/as-reocr-glm}
    set +eu; conda activate "$ENV"; set -eu
    [ "${CONDA_PREFIX:-}" = "$ENV" ] || { echo "conda activate $ENV failed"; exit 1; }
    CHANDRA_VLLM=${CHANDRA_VLLM:-$REPO/benchmarks/newsbench/envs/chandra/bin/vllm}
    [ -x "$CHANDRA_VLLM" ] || { echo "no $CHANDRA_VLLM; run benchmarks/newsbench/setup_envs.sh chandra2"; exit 1; }
    PORT=$((20000 + SLURM_JOB_ID % 20000))
    setsid "$CHANDRA_VLLM" serve datalab-to/chandra-ocr-2 --served-model-name chandra --port "$PORT" \
      --dtype bfloat16 --no-enforce-eager --max-model-len 18000 --max-num-seqs 64 \
      --max-num-batched-tokens 8192 --gpu-memory-utilization 0.85 --enable-prefix-caching \
      --mm-processor-kwargs '{"min_pixels":3136,"max_pixels":6291456}' \
      > "logs/vllm-$SLURM_JOB_ID.log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 180); do
      kill -0 "$SERVER_PID" 2>/dev/null || { echo "vLLM died"; tail -20 "logs/vllm-$SLURM_JOB_ID.log"; exit 1; }
      models=$(curl -sf "http://127.0.0.1:$PORT/v1/models" 2>/dev/null || true)
      [[ $models == *'"chandra"'* ]] && break
      sleep 5
    done
    [[ ${models:-} == *'"chandra"'* ]] || { echo "vLLM never came up"; exit 1; }
    EXTRA=(--server "http://127.0.0.1:$PORT/v1" --served-name chandra) ;;
  mineru-dl)
    ENV=${MINERU_ENV:-$W/envs/as-reocr}
    set +eu; conda activate "$ENV"; set -eu
    [ "${CONDA_PREFIX:-}" = "$ENV" ] || { echo "conda activate $ENV failed"; exit 1; } ;;
  *) echo "unknown CONFIG=$CONFIG"; exit 2 ;;
esac
python -c "import newspaper_ocr, vllm; print(newspaper_ocr.__file__, 'vllm', vllm.__version__)"
BENCH=${BENCH:-$REPO/benchmarks/regression/bench.py}
python "$BENCH" run "$CONFIG" --label "$LABEL" \
  --newsbench "$NEWSBENCH" --cache "$CACHE" --out "$OUT" ${NO_CACHE:+--no-cache} \
  ${FORCE:+--force} ${PIPELINE_KW:+--pipeline-kw "$PIPELINE_KW"} "${EXTRA[@]}"
