#!/bin/bash
# v2.13 day split (v213_daysplit.py): stages v1 codes_max (5.3 GB) to /localhome, then scores.
#   sbatch --dependency=afterok:<daycodes array> v213_daysplit.sh
#SBATCH --partition=defaultp
#SBATCH --exclude=eta295,eta310,eta380
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v213/logs/daysplit_%j.out
set -euo pipefail
module load conda
conda activate crl
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1 OMP_NUM_THREADS=8
R=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
L=/localhome/$USER/$SLURM_JOB_ID
mkdir -p $L; trap 'rm -rf $L' EXIT
cp $R/dataset/mice/v1/eci/codes/matryoshka_btk_1024_k16_fg448al_s0/codes_max.npy $L/
cd $R
python -u scripts/eci/v2/v213_daysplit.py --v1codes $L/codes_max.npy "$@"
echo "done $(date -Is)"
