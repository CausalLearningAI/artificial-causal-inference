#!/bin/bash
# v2.11 CPU steps: sbatch [-c N --mem M -t T --array ...] v211_cpu.sh <script.py> <args...>  (@TASK@ in args -> the array index)
#SBATCH --partition=defaultp
#SBATCH --exclude=eta310,eta380
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v2_11/logs/%x_%A_%a.out
set -euo pipefail
export NUMBA_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16} OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
args=("$@")
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then args=("${args[@]//@TASK@/$SLURM_ARRAY_TASK_ID}"); fi
bash /nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/scripts/eci/v2/v22_run.sh "${args[@]}"
