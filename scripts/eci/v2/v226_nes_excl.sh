#!/bin/bash
#SBATCH --job-name=v226_nes_excl
#SBATCH --partition=defaultp
#SBATCH --exclude=eta295,eta296,eta310,eta380
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v226/logs/%x_%j.out
set -euo pipefail
mkdir -p /nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v226/logs
module load conda
conda activate crl
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
python -u scripts/eci/v2/v226_nes_excl.py
