#!/bin/bash
# ECI v2.17 sheets (v217_sheets.py; arguments passed through). Inputs staged to $LOCAL_DIR, removed at exit.
#SBATCH --partition=defaultp
#SBATCH --exclude=eta295,eta310,eta380
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v217/logs/sheets_%j.out
set -euo pipefail
module load conda
conda activate crl
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1 NUMBA_NUM_THREADS=32 OMP_NUM_THREADS=32 MPLBACKEND=Agg
REPO=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
cd $REPO
export LOCAL_DIR=/localhome/$USER/${SLURM_JOB_ID}_v217sheets
mkdir -p $LOCAL_DIR
trap 'rm -rf $LOCAL_DIR' EXIT
echo "$(date -Is) on $(hostname): $*"
python -u scripts/eci/v2/v217_sheets.py "$@"
echo "done $(date -Is)"
