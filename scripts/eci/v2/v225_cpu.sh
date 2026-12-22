#!/bin/bash
# ECI v2.25 CPU step wrapper (score / r1 / report)
#SBATCH --partition=defaultp
#SBATCH --exclude=eta295,eta296,eta310,eta380
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v225/logs/%x_%j.out
set -euo pipefail
export NUMBA_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16} OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
mkdir -p /nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v225/logs
bash /nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/scripts/eci/v2/v22_run.sh "$@"
