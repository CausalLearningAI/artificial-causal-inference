#!/bin/bash
# ECI v2.23 interpretation audit of mice v2 #67 / #122 / #119 (scripts/eci/v2/v223_interp.py). CPU only.
#   sbatch --array=0-15 --export=ALL,STEP=run scripts/eci/v2/v223_interp.sh ; STEP=annot (single) ; STEP=merge (single, after both)
#SBATCH --job-name=v223_interp
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v223_interp/logs/%x_%A_%a.out
#SBATCH --time=03:00:00
#SBATCH --partition=defaultp
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --exclude=eta295,eta296
module load conda
conda activate crl
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
set -euo pipefail
cd /nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
echo "host $(hostname) step ${STEP:?} task ${SLURM_ARRAY_TASK_ID:-0} (CPU only) $(date -Is)"
python -u scripts/eci/v2/v223_interp.py $STEP --task ${SLURM_ARRAY_TASK_ID:-0} --ntask 16
echo "done $(date -Is)"
