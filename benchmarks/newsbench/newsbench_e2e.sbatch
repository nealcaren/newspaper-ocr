#!/usr/bin/env bash
# Run one end-to-end model over NewsBench on a single GPU: start its vLLM
# server (if it has one), wait for it, run run_e2e.py, shut the server down.
#
#   mkdir -p logs     # SLURM opens --output before the script runs
#   sbatch --export=ALL,MODEL=ovisocr3,NEWSBENCH=$HOME/newsbench newsbench_e2e.sbatch
#
# Envs come from setup_envs.sh. Pages already in results/ are skipped, so a
# timed-out job can just be resubmitted.
#SBATCH --job-name=newsbench-e2e
#SBATCH --partition=l40-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p logs
module purge 2>/dev/null || true
# checkpoints are a few GB, so the job fetches them itself on first run
WORK=${WORK:-/work/users/${USER:0:1}/${USER:1:1}/$USER}
export HF_HOME=${HF_HOME:-$WORK/hf_cache}
export PADDLE_PDX_CACHE_HOME=${PADDLE_PDX_CACHE_HOME:-$WORK/paddlex_cache}
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$WORK/vllm_cache}
: "${MODEL:?set MODEL}" "${NEWSBENCH:?set NEWSBENCH to a newsbench checkout}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
# per-job port and served name, so two jobs sharing a node can't answer for each other
PORT=${PORT:-$((20000 + ${SLURM_JOB_ID:-$$} % 20000))}
SERVED=$MODEL
SERVER_PID=

serve() {   # serve <env> <vllm serve args...>
  local env=$1; shift
  "envs/$env/bin/vllm" serve "$@" --host 127.0.0.1 --port "$PORT" \
      --served-model-name "$SERVED" > "logs/vllm-$MODEL-${SLURM_JOB_ID:-local}.log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 180); do      # model download + load can take a while
    kill -0 "$SERVER_PID" 2>/dev/null || { echo "vLLM died; see logs/"; exit 1; }
    # capture first: with pipefail, grep -q exiting early can SIGPIPE curl and fail the match
    models=$(curl -sf "http://127.0.0.1:$PORT/v1/models" 2>/dev/null || true)
    [[ $models == *"\"$SERVED\""* ]] && return
    sleep 10
  done
  echo "vLLM never came up"; exit 1
}
trap '[ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null || true' EXIT

case "$MODEL" in
  ovisocr2|ovisocr3)
    ENV=ovis
    # FlashInfer's sampler JIT-compiles with nvcc, which the nodes lack; greedy
    # decoding doesn't need it
    export VLLM_USE_FLASHINFER_SAMPLER=0
    # card: LLM(..., gpu_memory_utilization=0.8, gdn_prefill_backend="triton"),
    # images 448^2 .. 2880^2 pixels
    serve ovis "ATH-MaaS/${MODEL/ovisocr/OvisOCR}" \
      --gpu-memory-utilization 0.8 --gdn-prefill-backend triton \
      --max-model-len 49152 --limit-mm-per-prompt '{"image":2}' \
      --mm-processor-kwargs '{"images_kwargs":{"min_pixels":200704,"max_pixels":8294400}}' ;;
  dots-mocr)
    ENV=dots
    serve dots rednote-hilab/dots.mocr --trust-remote-code \
      --gpu-memory-utilization 0.9 --chat-template-content-format string \
      --max-model-len 65536 ;;
  chandra2)
    ENV=chandra
    # chandra_vllm's flags, with max-model-len raised from 18000 for dense pages
    serve chandra datalab-to/chandra-ocr-2 --dtype bfloat16 \
      --max-model-len 40960 --gpu-memory-utilization 0.85 --enable-prefix-caching \
      --mm-processor-kwargs '{"min_pixels":3136,"max_pixels":6291456}' ;;
  glm-ocr|glm-ocr-8k)
    ENV=glm
    # whole-page GLM-OCR, no MTP; images up to its processor's 9.6 MP
    # (~12k tokens) plus 32768 output tokens
    serve glm zai-org/GLM-OCR --gpu-memory-utilization 0.85 \
      --max-model-len 49152 --limit-mm-per-prompt '{"image":1}' ;;
  minicpm-ocr)
    ENV=minicpm
    # tutorial command minus DSpark speculative decoding (speed only)
    serve minicpm-vllm openbmb/MiniCPM-OCR-1.0 \
      --max-model-len 40960 --max-num-batched-tokens 40960 --max-num-seqs 32 \
      --limit-mm-per-prompt '{"image":36,"video":0}' \
      --attention-backend FLASH_ATTN --mm-encoder-attn-backend FLASH_ATTN \
      --mm-processor-kwargs '{"downsample_mode":"4x"}' \
      --gpu-memory-utilization 0.85 --trust-request-mm-kwargs \
      --default-chat-template-kwargs '{"enable_thinking":false}' ;;
  paddleocr-vl-1.8)
    ENV=paddle ;;              # paddle-native, no server
  *) echo "unknown MODEL=$MODEL"; exit 2 ;;
esac

PATH="$PWD/envs/$ENV/bin:$PATH" "envs/$ENV/bin/python" run_e2e.py \
  --model "$MODEL" --newsbench "$NEWSBENCH" \
  --server "http://127.0.0.1:$PORT" --served-name "$SERVED" ${LIMIT:+--limit "$LIMIT"}
rc=$?
exit $rc
