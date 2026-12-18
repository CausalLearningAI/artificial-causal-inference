#!/bin/bash
#
# ECI v2 (PREDk16) pipeline figure (scripts/eci/v2/fig_pipeline_v2f.py). GPU: DINOv3-L on frame t per domain (identity
# check of the decoded frame against the token store) + the v2 SAE on the stored tokens of t-1..t+1; reads one column of
# each domain's stored frame codes (codes_max) to find the neuron's peak frame. readout (CPU): mean / bout rate / latency
# of the example video, verified against the v2 NES runner caches. Plot only: STAGE_ARG=plot.
# Usage: sbatch -p gpu --gres=gpu:1 --exclude=eta295,eta296 scripts/eci/v2/fig_pipeline_v2f.sh   (or CPU: -p defaultp, DINOv3 check in float32)
# Output: results/vision/eci_v2/fig_v2f/fig_pipeline_v2f.png, fig_pipeline_v2f_preview.png, crop_a..crop_d.png, cache/,
#         facts.json, readout.json
#
#SBATCH --job-name=eci_v2f_pipefig
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v2/logs/%x_%j.out
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
module load conda
conda activate crl
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_VERBOSITY=error
set -euo pipefail
cd /nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
export STAGE=/localhome/$USER/${SLURM_JOB_ID:-local}_pipefig
mkdir -p "$STAGE" 2>/dev/null || { export STAGE=${TMPDIR:-/tmp}/${USER}_${SLURM_JOB_ID:-local}; mkdir -p "$STAGE"; }
trap 'rm -rf "$STAGE"' EXIT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR=$STAGE/mpl
nvidia-smi -L 2>/dev/null || true
test -e /mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_nes/ants/layout.parquet || { echo "BeeGFS not visible on $(hostname)"; exit 3; }
python -u scripts/eci/v2/fig_pipeline_v2f.py ${STAGE_ARG:-all} ${EXTRA_ARGS:-}
