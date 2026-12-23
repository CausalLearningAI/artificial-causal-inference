#!/bin/bash
# ECI v2.28 FOVEA GPU wrapper (extract + eval on 1 GPU of visualize)
#SBATCH --partition=visualize
#SBATCH --exclude=visualizehpc3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v228_fovea/logs/%x_%j.out
set -euo pipefail
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
mkdir -p /nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v228_fovea/logs
bash /nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/scripts/eci/v2/v22_run.sh "$@"
