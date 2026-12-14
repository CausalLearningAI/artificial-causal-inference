#!/bin/bash
# array wrapper: line SLURM_ARRAY_TASK_ID+1 of results/vision/eci_v212a/labcheck/keys.txt = "KEY RAW" -> v212a_labcheck.sh
#SBATCH --partition=defaultp
#SBATCH --exclude=eta295,eta310,eta380
#SBATCH --cpus-per-task=16
#SBATCH --mem=110G
#SBATCH --time=04:00:00
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v212a/logs/l_%A_%a.out
set -euo pipefail
REPO=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
read KEY RAW < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $REPO/results/vision/eci_v212a/labcheck/keys.txt)
echo "task $SLURM_ARRAY_TASK_ID: $KEY $RAW"
bash $REPO/scripts/eci/v2/v212a_labcheck.sh $KEY $RAW
