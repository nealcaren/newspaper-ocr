#!/bin/bash
# One GPU's worker for `newspaper-ocr queue`: starts the OCR server, reads shards until none is left, stops the server.
# The same script on a Slurm cluster and on a plain machine (an Azure VM). Everything is set by variables:
#
#   Q       the queue (newspaper-ocr queue init)          IMAGES  the page images (the queue's paths are below it)
#   OUT     where the page files go                       CROPS   the crop shards the layout workers write
#   VLLM_BIN, NOCR_BIN   the bin/ folders of the environments that have vllm and newspaper-ocr (default: the PATH's)
#   VLLM_MEMORY (0.65), VLLM_SERVERS (1; use 2 on an L40S), DOCTR_WORKERS (3), DOCTR_FRACTION (0.07), CONCURRENCY (the profile's), STOP_AFTER (hours)
#
# Slurm, one job per GPU (as many as you like; add or cancel them at any time). STOP_AFTER leaves time to finish a shard:
#   sbatch --array=1-8 -p l40-gpu --qos=gpu_access --gres=gpu:nvidia_l40s:1 -c 8 --mem=96g -t 11:00:00 \
#       --signal=B:TERM@120 --export=ALL,Q=...,OUT=...,IMAGES=...,CROPS=...,VLLM_SERVERS=2,STOP_AFTER=9.5 queue_worker.sh
# A machine with 4 GPUs:
#   for g in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$g nohup ./queue_worker.sh > worker$g.log 2>&1 & done
# Layout, on CPU jobs or on the machine's spare cores (no GPU, no server):
#   newspaper-ocr queue layout $Q --input-root $IMAGES --crops $CROPS -- --workers 14
set -uo pipefail
: "${Q:?}" "${OUT:?}" "${IMAGES:?}" "${CROPS:?}"
NOCR=${NOCR_BIN:+$NOCR_BIN/}newspaper-ocr
export VLLM_USE_FLASHINFER_SAMPLER=0
LOGS=${LOGS:-$Q/server-logs}; mkdir -p "$LOGS" "$OUT"
LOG=$LOGS/${SLURM_JOB_ID:-$(hostname)-$$}.log
PORT=$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])') || exit 1

CMD=$("$NOCR" run --print-vllm-command --vllm-memory "${VLLM_MEMORY:-0.65}" ${VLLM_SERVERS:+--vllm-servers "$VLLM_SERVERS"}) || exit 1
CMD=${CMD/--port 8000/--port $PORT --host 127.0.0.1}
PATH=${VLLM_BIN:+$VLLM_BIN:}$PATH setsid bash -c "exec $CMD" > "$LOG" 2>&1 &
SERVER=$!; WORKER=
trap 'kill -TERM -- -"$SERVER" 2>/dev/null' EXIT
# told to stop: the worker lets go of its shard, so another can take it at once
trap '[[ -n $WORKER ]] && kill -TERM "$WORKER" 2>/dev/null || exit 143' TERM INT
for _ in $(seq 180); do
  kill -0 "$SERVER" 2>/dev/null || break
  curl -sf "http://127.0.0.1:$PORT/health" > /dev/null && UP=1 && break
  sleep 5
done
[[ ${UP:-} ]] || { echo "the OCR server didn't start:"; tail -20 "$LOG"; exit 1; }

"$NOCR" queue work "$Q" --input-root "$IMAGES" --crops "$CROPS" --outdir "$OUT" ${STOP_AFTER:+--stop-after "$STOP_AFTER"} -- \
    --server "http://127.0.0.1:$PORT/v1" --doctr-workers "${DOCTR_WORKERS:-3}" \
    --doctr-gpu-fraction "${DOCTR_FRACTION:-0.07}" ${CONCURRENCY:+--concurrency "$CONCURRENCY"} &
WORKER=$!
wait "$WORKER"; CODE=$?
while kill -0 "$WORKER" 2>/dev/null; do wait "$WORKER"; CODE=$?; done      # wait returns early on a signal
exit "$CODE"
