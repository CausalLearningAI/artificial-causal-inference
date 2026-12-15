#!/bin/bash
# v2.12d ants audit POST HOC checks (v212d_ants_posthoc.py; #33 vs double grooming, frame AUROC, time % meta).
# Reads the first-10-min rows of codes_max once (16 threads), keeps 10 columns -> ants_audit/window_cols.npz.
#SBATCH --partition=defaultp
#SBATCH --exclude=eta295,eta310,eta380
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v212d/logs/%x_%j.out
set -euo pipefail
module load conda
conda activate crl
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
REPO=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
cd $REPO
if [ -d /localhome ] && [ -w /localhome ]; then ROOT=/localhome/$USER/${SLURM_JOB_ID}_antsposthoc
else ROOT=/mnt/beegfs/locatgrp/shared/rcadei/tmp/${SLURM_JOB_ID}_antsposthoc; fi
mkdir -p $ROOT
trap 'rm -rf $ROOT' EXIT
df -h $ROOT | tail -1
python -u scripts/eci/v2/v212d_ants_posthoc.py
echo "done $(date -Is)"
