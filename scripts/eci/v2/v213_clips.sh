#!/bin/bash
# ECI v2.13 clip gallery (v213_clips.py; all arguments passed through). CPU job; inputs staged to /localhome inside the
# python script (LOCAL_DIR), outputs copied once to results/vision/eci_v213_clips/<dom>/..., staging dir removed at exit.
#   sbatch -J clips_mice scripts/eci/v2/v213_clips.sh --dom mice --neurons nose_nose:PREDk16_s2903:471,nt:PREDk16_s2901:135
#   sbatch -J clips_ants scripts/eci/v2/v213_clips.sh --dom ants --neurons groom_any:PREDk_s2703:33
#SBATCH --partition=defaultp
#SBATCH --exclude=eta295,eta310,eta380
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v213_clips/logs/%x_%j.out
set -euo pipefail
module load conda
conda activate crl
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1 NUMBA_NUM_THREADS=16 OMP_NUM_THREADS=16 MPLBACKEND=Agg
REPO=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
cd $REPO
export LOCAL_DIR=/localhome/$USER/${SLURM_JOB_ID}_v213c
mkdir -p $LOCAL_DIR
trap 'rm -rf $LOCAL_DIR' EXIT
echo "$(date -Is) on $(hostname): $*"
python -u scripts/eci/v2/v213_clips.py "$@"
echo "done $(date -Is)"
