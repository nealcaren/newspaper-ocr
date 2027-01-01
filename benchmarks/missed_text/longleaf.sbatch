#!/bin/bash
# trial.py find on one L40S.  First, on a CPU node: trial.py layout PAIRS.tsv OUT
#   sbatch --export=ALL,REPO=<checkout>,PAIRS=<file>,OUT=<folder> longleaf.sbatch
#SBATCH --job-name=nocr-missed
#SBATCH --partition=l40-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=00:40:00
set -euo pipefail
W=${WORK:-/work/users/${USER:0:1}/${USER:1:1}/$USER}
: "${REPO:?}" "${PAIRS:?}" "${OUT:?}"
export PYTHONNOUSERSITE=1 HF_HOME=$W/hf_cache HF_HUB_OFFLINE=1 TMPDIR=$W/tmp VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=$W/vllm_cache
export PYTHONPATH=$REPO/src
PY=$W/envs/doctr/bin/python PORT=$((20000 + SLURM_JOB_ID % 20000)) SERVER=
trap '[ -n "$SERVER" ] && kill -TERM -- -"$SERVER" 2>/dev/null || true' EXIT
set +eu; module purge 2>/dev/null; module load anaconda/2024.02; eval "$(conda shell.bash hook)"; conda activate "$W/envs/as-reocr-glm12"; set -eu
setsid vllm serve zai-org/GLM-OCR --served-model-name glm-ocr --gpu-memory-utilization 0.7 --max-model-len 16384 \
  --max-num-seqs 512 --limit-mm-per-prompt '{"image": 1}' --host 127.0.0.1 --port "$PORT" \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 2}' > "$OUT/server.log" 2>&1 &
SERVER=$!
for _ in $(seq 300); do
  kill -0 "$SERVER" 2>/dev/null || { tail -20 "$OUT/server.log"; exit 1; }
  curl -sf "http://127.0.0.1:$PORT/health" > /dev/null && break
  sleep 2
done
"$PY" "$REPO/benchmarks/missed_text/trial.py" find "$PAIRS" "$OUT" --url "http://127.0.0.1:$PORT/v1" ${LIMIT:+--limit $LIMIT}
"$PY" "$REPO/benchmarks/missed_text/trial.py" report "$OUT"
