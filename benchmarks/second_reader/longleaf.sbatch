#!/bin/bash
# The second reader on one Longleaf L40S: GLM-OCR over whole pages and transcribed boxes, then the second model over the
# doubtful ones, timed at several limits.
#
#   sbatch --export=ALL,REPO=<checkout>,IN=<folder>,OUT=<a new folder> longleaf.sbatch
#
# IN has boxes.jsonl (id, crop) and, for each group of pages (GROUPS), <group>.parquet: a shard made beforehand with
# `newspaper-ocr run PAGES --layout-only --no-crop-images --crops-out ... --input-root $SCANS`.
#SBATCH --job-name=nocr-second
#SBATCH --partition=l40-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=00:45:00
set -euo pipefail
W=${WORK:-/work/users/${USER:0:1}/${USER:1:1}/$USER}
: "${REPO:?}" "${IN:?}" "${OUT:?}" "${SCANS:?}"
GROUPS_=${PAGE_GROUPS:-ordinary damaged}
SECOND_ENV=${SECOND_ENV:-$W/newsbench-damage/venv} SECOND_HOME=${SECOND_HOME:-$W/newsbench-damage/hf}
[ ! -e "$OUT" ] || { echo "$OUT exists: give a new folder"; exit 1; }
mkdir -p "$OUT"
export PYTHONNOUSERSITE=1 HF_HOME=$W/hf_cache HF_HUB_OFFLINE=1 TMPDIR=$W/tmp VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=$W/vllm_cache
export PYTHONPATH=$REPO/src
PY=$W/envs/doctr/bin/python
PORT=$((20000 + SLURM_JOB_ID % 20000)); SERVER=; URL=http://127.0.0.1:$PORT/v1
stop() { [ -n "$SERVER" ] && { kill -TERM -- -"$SERVER" 2>/dev/null || true; wait "$SERVER" 2>/dev/null || true; }; SERVER=; }
trap stop EXIT
up() {      # log name, then the server's command
  local log=$OUT/$1.log t=$SECONDS; shift
  setsid "$@" --host 127.0.0.1 --port "$PORT" > "$log" 2>&1 &
  SERVER=$!
  for _ in $(seq 300); do
    kill -0 "$SERVER" 2>/dev/null || { echo "vLLM died"; tail -20 "$log"; exit 1; }
    curl -sf "http://127.0.0.1:$PORT/health" > /dev/null && { echo "== server up after $((SECONDS - t)) s"; return; }
    sleep 2
  done
  echo "vLLM never came up"; exit 1
}
mem() { nvidia-smi --query-gpu=memory.used --format=csv,noheader; }
cli() { "$PY" -c "from newspaper_ocr.cli import entry; entry()" "$@"; }

set +eu; module purge 2>/dev/null; module load anaconda/2024.02; eval "$(conda shell.bash hook)"; conda activate "$W/envs/as-reocr-glm12"; set -eu
up glm vllm serve zai-org/GLM-OCR --served-model-name glm-ocr --gpu-memory-utilization 0.7 --max-model-len 16384 \
   --max-num-seqs 512 --limit-mm-per-prompt '{"image": 1}' --speculative-config '{"method": "mtp", "num_speculative_tokens": 2}'
"$PY" "$REPO/benchmarks/second_reader/boxes.py" read "$IN/boxes.jsonl" "$OUT/glm.jsonl" --who glm --server "$URL"
for g in $GROUPS_; do
  t=$SECONDS
  cli run --from-crops "$IN/$g.parquet" --input-root "$SCANS" --outdir "$OUT/$g" --server "$URL" --unsure 0.75 \
      --doctr-workers 4 --doctr-gpu-fraction 0.06 --log "$OUT/$g.run.jsonl"
  echo "== $g: run took $((SECONDS - t)) s, start-up included; GPU memory $(mem)"
done
stop; sleep 5
"$PY" "$REPO/benchmarks/second_reader/boxes.py" read "$IN/boxes.jsonl" "$OUT/doctr.jsonl" --who doctr

set +eu; conda deactivate; set -eu
export HF_HOME=$SECOND_HOME PATH=$SECOND_ENV/bin:$PATH
up second vllm serve "${SECOND_MODEL:-lightonai/LightOnOCR-3-4B}" --served-model-name second-reader --gpu-memory-utilization 0.85 \
   --max-model-len 16384 --max-num-seqs 128 --limit-mm-per-prompt '{"image": 1}'
"$PY" "$REPO/benchmarks/second_reader/boxes.py" read "$IN/boxes.jsonl" "$OUT/second.jsonl" --who second --server "$URL"
for x in 0.5 0.75 1.0 1.5; do for g in $GROUPS_; do
  echo "== $g, doubt over $x:"
  cli reread "$OUT/$g" --images "$SCANS" --server "$URL" --unsure $x --dry-run
done; done
for g in $GROUPS_; do                                # and written, to look at
  cp -r "$OUT/$g" "$OUT/$g-reread"
  cli reread "$OUT/$g-reread" --images "$SCANS" --server "$URL" --unsure 0.5 --log "$OUT/$g.reread.jsonl"
done
echo "== GPU memory $(mem); done at $SECONDS s"
