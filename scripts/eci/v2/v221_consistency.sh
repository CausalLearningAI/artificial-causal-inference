#!/bin/bash
# ECI v2.21 consistency / NESS diagnosis (scripts/eci/v2/v221_consistency.py). CPU only; stages the mice frame-code arrays to /localhome.
#SBATCH --job-name=v221_cons
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v221/logs/%x_%j.out
#SBATCH --time=04:00:00
#SBATCH --partition=defaultp
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --exclude=eta295,eta296
module load conda
conda activate crl
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1 OMP_NUM_THREADS=8
set -euo pipefail
cd /nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
W=/localhome/$USER/${SLURM_JOB_ID}
mkdir -p $W
trap 'rm -rf $W' EXIT
df -h /localhome | tail -1
python -u scripts/eci/v2/v221_consistency.py --work $W
