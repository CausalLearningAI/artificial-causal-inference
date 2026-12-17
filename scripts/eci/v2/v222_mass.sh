#!/bin/bash
# ECI v2.22 R13 activation mass of the frozen-v2 clip neurons (scripts/eci/v2/v222_mass.py), one array task per video shard.
# CPU only. DOM=mice NTASK=64 sbatch --array=0-63 scripts/eci/v2/v222_mass.sh ; STEP=merge DOM=mice NTASK=64 sbatch scripts/eci/v2/v222_mass.sh
#SBATCH --job-name=v222_mass
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v222/logs/%x_%A_%a.out
#SBATCH --time=04:00:00
#SBATCH --partition=defaultp
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --exclude=eta295,eta296
module load conda
conda activate crl
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
set -euo pipefail
cd /nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
echo "host $(hostname) step ${STEP:-run} dom ${DOM:?} task ${SLURM_ARRAY_TASK_ID:-0}/${NTASK:?} (CPU only) $(date -Is)"
python -u scripts/eci/v2/v222_mass.py ${STEP:-run} --dom $DOM --task ${SLURM_ARRAY_TASK_ID:-0} --ntask $NTASK
echo "done $(date -Is)"
