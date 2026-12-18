#!/bin/bash
# Screenshots of the pipeline figure, before / after (atlas/draft_repr_page/shot_figure.py). CPU only.
#   sbatch -p defaultp --exclude=eta295,eta296 atlas/draft_repr_page/shot_figure.sh
#SBATCH --job-name=repr_shot
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v2/logs/%x_%j.out
module load conda
conda activate crl
set -euo pipefail
cd /nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
T=/localhome/$USER/${SLURM_JOB_ID:-local}_shot
mkdir -p $T 2>/dev/null || { T=${TMPDIR:-/tmp}/${USER}_${SLURM_JOB_ID:-local}_shot; mkdir -p $T; }
trap 'rm -rf $T' EXIT
python -u atlas/draft_repr_page/shot_figure.py $T
