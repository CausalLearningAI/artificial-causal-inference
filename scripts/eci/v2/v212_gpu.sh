#!/bin/bash
# v2.12 GPU steps (gpu100): sbatch [-t ...] v212_gpu.sh <script.py> <args...>
#SBATCH --partition=gpu100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v2_12/logs/%x_%j.out
set -euo pipefail
bash /nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/scripts/eci/v2/v22_run.sh "$@"
