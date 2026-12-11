#!/usr/bin/env bash
# Build one virtualenv per model under benchmarks/newsbench/envs/.
# The models pin incompatible vLLM versions, so they can't share one env.
#
#   bash setup_envs.sh ovisocr3          # one model
#   bash setup_envs.sh all               # everything except minicpm-ocr
#   bash setup_envs.sh minicpm-ocr       # source-builds vLLM: run on a compute node, ~1h
#
# Needs uv (UV=/path/to/uv if it isn't on PATH). Run on Linux in a CPU job with
# network access (Longleaf: setup_envs.sbatch on the general partition). PyPI's
# Linux torch wheels are CUDA builds; check_cuda fails the setup if one isn't.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p envs
PY=3.12
UV=${UV:-uv}

mk() { rm -rf "envs/$1"; "$UV" venv "envs/$1" --python "$PY" --seed -q; }
pipin() { local env=$1; shift; "$UV" pip install -q --python "envs/$env/bin/python" "$@"; }
check_cuda() { "envs/$1/bin/python" -c "import torch; assert torch.version.cuda, 'CPU-only torch'; print('$1 torch', torch.__version__)"; }

setup() {
  case "$1" in
    ovisocr2|ovisocr3)       # card: vllm==0.22.1 (both share one env)
      [ -f envs/ovis/.ok ] && return
      mk ovis; pipin ovis "vllm==0.22.1" pillow; check_cuda ovis; touch envs/ovis/.ok ;;
    dots-mocr)               # built into vLLM >= 0.11
      [ -f envs/dots/.ok ] && return
      mk dots; pipin dots "vllm>=0.11" pillow; check_cuda dots; touch envs/dots/.ok ;;
    chandra2)                # chandra_vllm runs the vllm/vllm-openai:v0.17.0 image; no docker here
      [ -f envs/chandra/.ok ] && return
      mk chandra; pipin chandra "vllm==0.17.0" "chandra-ocr==0.3.0"; check_cuda chandra; touch envs/chandra/.ok ;;
    paddleocr-vl-1.8)        # PaddleOCRVL(pipeline_version="v1.8"), paddle-native inference
      [ -f envs/paddle/.ok ] && return
      mk paddle
      pipin paddle "paddlepaddle-gpu==3.3.0" \
        --index-url https://www.paddlepaddle.org.cn/packages/stable/cu129/
      pipin paddle "paddleocr[doc-parser]>=3.8"
      # importing paddle needs libcuda, which CPU setup nodes lack; just confirm the GPU wheel
      "$UV" pip show -q --python envs/paddle/bin/python paddlepaddle-gpu paddleocr
      touch envs/paddle/.ok ;;
    minicpm-ocr)             # SDK env + the repo's source-built vLLM (scripts/install.sh)
      [ -f envs/minicpm/.ok ] && return
      mk minicpm
      pipin minicpm "minicpm-ocr[all]"
      pipin minicpm "paddlepaddle-gpu==3.3.0" \
        --index-url https://www.paddlepaddle.org.cn/packages/stable/cu129/
      [ -d envs/MiniCPM-OCR ] || git clone --depth 1 https://github.com/OpenBMB/MiniCPM-OCR envs/MiniCPM-OCR
      # needs gcc-13 (module load gcc/13.x on Longleaf) and NVIDIA driver >= 580
      (cd envs/MiniCPM-OCR && MAX_JOBS=${MAX_JOBS:-16} bash scripts/install.sh vllm)
      touch envs/minicpm/.ok ;;
    *) echo "unknown model: $1" >&2; exit 2 ;;
  esac
}

if [ "${1:-}" = all ]; then
  for m in ovisocr3 dots-mocr chandra2 paddleocr-vl-1.8; do setup "$m"; done
else
  setup "${1:?usage: setup_envs.sh <model>|all}"
fi
