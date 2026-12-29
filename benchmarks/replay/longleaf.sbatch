#!/bin/bash
# Record the 38 E15 and 47 Dangerous Press silver pages (replay.py) on one Longleaf L40S.
#
#   sbatch --export=ALL,REPO=<a checkout of its own>,OUT=<a new folder> --output=<OUT>.log longleaf.sbatch
#
# Reads the pages listed in $W/parity; writes only $OUT (and logs beside it).  vLLM and docTR share the GPU, each from
# its own environment, as the scheme's parity jobs ran them.
#SBATCH --job-name=nocr-replay
#SBATCH --partition=l40-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:00:00
set -euo pipefail
W=${WORK:-/work/users/${USER:0:1}/${USER:1:1}/$USER}
: "${REPO:?set REPO to a checkout of the code to record}" "${OUT:?set OUT to a new folder}"
[ ! -e "$OUT" ] || { echo "$OUT exists: give a new folder"; exit 1; }
[ "$(grep -c . "$W/parity/e15_pages.txt")" -eq 38 ] && [ "$(grep -c . "$W/parity/dp_pages.txt")" -eq 47 ] ||
  { echo "the page lists aren't 38 and 47 pages"; exit 1; }
mkdir -p "$OUT"
export PYTHONNOUSERSITE=1 HF_HOME=$W/hf_cache TMPDIR=$W/tmp VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=$W/vllm_cache
# module and conda's activate scripts trip -e/-u on harmless things
set +eu
module purge 2>/dev/null; module load anaconda/2024.02; eval "$(conda shell.bash hook)"
conda activate "$W/envs/as-reocr-glm12"
set -eu
PORT=$((20000 + SLURM_JOB_ID % 20000))
HF_HUB_OFFLINE=1 setsid vllm serve zai-org/GLM-OCR --served-model-name glm-ocr --port "$PORT" \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 2}' --gpu-memory-utilization 0.6 \
  --max-model-len 16384 --max-num-seqs 512 --limit-mm-per-prompt '{"image": 1}' > "$OUT/vllm.log" 2>&1 &
SERVER=$!
trap 'kill -TERM -- -"$SERVER" 2>/dev/null || true' EXIT
for _ in $(seq 180); do
  kill -0 "$SERVER" 2>/dev/null || { echo "vLLM died"; tail -20 "$OUT/vllm.log"; exit 1; }
  curl -sf "http://127.0.0.1:$PORT/health" > /dev/null && break
  sleep 5
done
curl -sf "http://127.0.0.1:$PORT/health" > /dev/null || { echo "vLLM never came up"; exit 1; }

export PYTHONPATH=$REPO/src DOCTR_CACHE_DIR=$W/nocr-test/doctr-cache
PY=$W/envs/doctr/bin/python
git -C "$REPO" rev-parse HEAD | tee "$OUT/commit.txt"
record() {   # name, page list, image folder, options
  local name=$1 list=$2 root=$3 pages; shift 3
  mapfile -t pages < "$list"
  "$PY" "$REPO/benchmarks/replay/replay.py" record "${pages[@]}" --input-root "$root" --out "$OUT/$name" \
    --server "http://127.0.0.1:$PORT/v1" --workers 6 "$@"
  "$PY" "$REPO/benchmarks/replay/replay.py" check "$OUT/$name" --requests
}
record e15 "$W/parity/e15_pages.txt" "$W/parity/e15"
record dp47 "$W/parity/dp_pages.txt" "$W/parity/dp" --scale 2 --duplicates off
# the part that travels: everything but the crops and the raw replies
tar -C "$OUT" --exclude=full.parquet --exclude=replies.json.gz -czf "$OUT/recordings.tar.gz" e15 dp47 commit.txt
ls -lh "$OUT" "$OUT"/*/
