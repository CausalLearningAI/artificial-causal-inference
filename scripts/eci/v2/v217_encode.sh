#!/bin/bash
# ECI v2.17 contact-local + contact-pair codes on all scored frames, one video per array task (v217_encode.py).
#   test:  sbatch --array=0 scripts/eci/v2/v217_encode.sh --frames 400 --out /mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_17/test
#   full:  sbatch --array=0-137%24 scripts/eci/v2/v217_encode.sh
#SBATCH --partition=defaultp
#SBATCH --exclude=eta295,eta310,eta380
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v217/logs/enc_%A_%a.out
set -euo pipefail
module load conda
conda activate crl
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
REPO=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
cd $REPO
export LOCAL_DIR=/localhome/$USER/${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}_v217
mkdir -p $LOCAL_DIR
trap 'rm -rf $LOCAL_DIR' EXIT
echo "$(date -Is) on $(hostname): task $SLURM_ARRAY_TASK_ID $*"
python -u scripts/eci/v2/v217_encode.py --task $SLURM_ARRAY_TASK_ID "$@"
echo "done $(date -Is)"
