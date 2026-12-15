#!/bin/bash
# mice behaviour-alignment audit (align_audit_mice.py): CPU job, reads the cached clip columns + frame table.
#   sbatch scripts/eci/v2/align_audit_mice.sh
#SBATCH --job-name=align_audit
#SBATCH --partition=defaultp
#SBATCH --exclude=eta295,eta310,eta380
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_align_audit/logs/%x_%j.out
set -euo pipefail
module load conda
conda activate crl
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1 OMP_NUM_THREADS=8 MPLBACKEND=Agg
cd /nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
echo "$(date -Is) on $(hostname)"
python -u scripts/eci/v2/align_audit_mice.py
echo "done $(date -Is)"
