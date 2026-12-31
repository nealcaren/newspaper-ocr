#!/bin/bash
# Read the listed boxes with each token's confidence kept, on one Longleaf L40S (confidence.py): at 1x and 2x, timed with
# and without, and a few with the speed-up (MTP) off to check that the values don't depend on it.
#
#   sbatch --export=ALL,REPO=<checkout>,IN=<folder with boxes.jsonl, speed.jsonl, check.jsonl>,OUT=<a new folder> longleaf.sbatch
#SBATCH --job-name=nocr-confidence
#SBATCH --partition=l40-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
set -euo pipefail
W=${WORK:-/work/users/${USER:0:1}/${USER:1:1}/$USER}
: "${REPO:?}" "${IN:?}" "${OUT:?}"
[ ! -e "$OUT" ] || { echo "$OUT exists: give a new folder"; exit 1; }
mkdir -p "$OUT"
export PYTHONNOUSERSITE=1 HF_HOME=$W/hf_cache HF_HUB_OFFLINE=1 TMPDIR=$W/tmp VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=$W/vllm_cache
set +eu
module purge 2>/dev/null; module load anaconda/2024.02; eval "$(conda shell.bash hook)"
conda activate "$W/envs/as-reocr-glm12"
set -eu
PORT=$((20000 + SLURM_JOB_ID % 20000)); SERVER=
stop() { [ -n "$SERVER" ] && { kill -TERM -- -"$SERVER" 2>/dev/null || true; wait "$SERVER" 2>/dev/null || true; }; SERVER=; }
trap stop EXIT
serve() {   # log name, more options
  local log=$OUT/$1.log; shift
  setsid vllm serve zai-org/GLM-OCR --served-model-name glm-ocr --host 127.0.0.1 --port "$PORT" \
    --gpu-memory-utilization 0.85 --max-model-len 16384 --max-num-seqs 512 --limit-mm-per-prompt '{"image": 1}' "$@" > "$log" 2>&1 &
  SERVER=$!
  for _ in $(seq 120); do
    kill -0 "$SERVER" 2>/dev/null || { echo "vLLM died"; tail -20 "$log"; exit 1; }
    curl -sf "http://127.0.0.1:$PORT/health" > /dev/null && { echo "server up at $SECONDS s"; return; }
    sleep 5
  done
  echo "vLLM never came up"; exit 1
}
export PYTHONPATH=$REPO/src
run() { "$W/envs/doctr/bin/python" "$REPO/benchmarks/confidence/confidence.py" "$@"; echo "  ($SECONDS s into the job)"; }
S="--server http://127.0.0.1:$PORT/v1"
serve mtp --speculative-config '{"method": "mtp", "num_speculative_tokens": 2}'
run read "$IN/check.jsonl" --out "$OUT/check-mtp.jsonl.gz" $S
run read "$IN/boxes.jsonl" --out "$OUT/reads-1x.jsonl.gz" $S
run read "$IN/boxes.jsonl" --out "$OUT/reads-2x.jsonl.gz" --scale 2 $S
run speed "$IN/speed.jsonl" $S
stop; sleep 10
serve plain
run read "$IN/check.jsonl" --out "$OUT/check-plain.jsonl.gz" $S
stop
run compare "$OUT/check-mtp.jsonl.gz" "$OUT/check-plain.jsonl.gz"
