#!/usr/bin/env bash
# CPU job that builds the model envs (installs need network, not a GPU).
#   mkdir -p logs     # SLURM opens --output before the script runs
#   sbatch --export=ALL,TARGET=all setup_envs.sbatch
#SBATCH --job-name=newsbench-setup
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
module purge 2>/dev/null || true
WORK=${WORK:-/work/users/${USER:0:1}/${USER:1:1}/$USER}
export UV_CACHE_DIR=${UV_CACHE_DIR:-$WORK/uv_cache}
export UV_LINK_MODE=copy
bash setup_envs.sh "${TARGET:-all}"
