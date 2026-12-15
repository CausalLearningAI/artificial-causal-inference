#!/bin/bash
# v2.13 day-split codes (v213_daycodes.py; args passed through). CPU; reads only the needed token rows from BeeGFS.
#   sbatch --array=0-47 v213_daycodes.sh --ntask 48      (task = SLURM_ARRAY_TASK_ID)
#   sbatch v213_daycodes.sh --only obs1,obs2             (identity test)
#SBATCH --partition=defaultp
#SBATCH --exclude=eta295,eta310,eta380
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v213/logs/dc_%A_%a.out
set -euo pipefail
module load conda
conda activate crl
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1 OMP_NUM_THREADS=16 HF_HUB_OFFLINE=1
cd /nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
python -u scripts/eci/v2/v213_daycodes.py --task ${SLURM_ARRAY_TASK_ID:-0} "$@"
echo "done $(date -Is)"
