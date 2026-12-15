#!/bin/bash
# v2.12d ants audit (plan: v212d_ants_audit_plan.md): colony contrasts C1-C5, human grooming audit, meta-analysis.
# The human-window rows of codes_max are copied to /localhome (16 threads) inside the python script, then removed.
#SBATCH --partition=defaultp
#SBATCH --exclude=eta295,eta310,eta380
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v212d/logs/%x_%j.out
set -euo pipefail
module load conda
conda activate crl
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
REPO=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
cd $REPO
if [ -d /localhome ] && [ -w /localhome ]; then ROOT=/localhome/$USER/${SLURM_JOB_ID}_antsaudit
else ROOT=/mnt/beegfs/locatgrp/shared/rcadei/tmp/${SLURM_JOB_ID}_antsaudit; fi
mkdir -p $ROOT
trap 'rm -rf $ROOT' EXIT
df -h $ROOT | tail -1
python -u scripts/eci/v2/v212d_ants_audit.py --local-dir $ROOT
echo "done $(date -Is)"
