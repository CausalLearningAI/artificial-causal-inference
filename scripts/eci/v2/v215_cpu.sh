#!/bin/bash
# v2.15 CPU job: sbatch -J NAME scripts/eci/v2/v215_cpu.sh <script.py> <args...>   (staging dir on /localhome removed at exit)
#SBATCH --partition=defaultp
#SBATCH --exclude=eta295,eta300,eta310,eta380
#SBATCH --cpus-per-task=16
#SBATCH --mem=110G
#SBATCH --time=04:00:00
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v215/logs/%x_%j.out
set -euo pipefail
module load conda
conda activate crl
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1 NUMBA_NUM_THREADS=$SLURM_CPUS_PER_TASK OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MPLBACKEND=Agg HF_HUB_OFFLINE=1
cd /nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
export LOCAL_DIR=/localhome/$USER/${SLURM_JOB_ID}_v215
mkdir -p $LOCAL_DIR 2>/dev/null || { export LOCAL_DIR=${TMPDIR:-/tmp}/${SLURM_JOB_ID}_v215; mkdir -p $LOCAL_DIR; }
echo "LOCAL_DIR=$LOCAL_DIR"
trap 'rm -rf $LOCAL_DIR' EXIT
echo "$(date -Is) on $(hostname): $*"
python -u scripts/eci/v2/"$@"
echo "done $(date -Is)"
