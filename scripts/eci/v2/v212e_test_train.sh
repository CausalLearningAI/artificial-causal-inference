#!/bin/bash
# v2.12e training test (small, ants):
#  1. identity: stage the windows the first MAX_STEPS steps of the full ants schedule read (default 1 step = chunk 0),
#     run v212_train.cmd_train PREDk16 seed 2901 for MAX_STEPS steps from the staged copy; the history must equal the
#     v2.9 ants PREDk16_s2901 history at every common step (step 0; also 5,000 if MAX_STEPS=5001);
#  2. subsample path end to end: stage a 2M-token subsample, train PREDk16 seed 9001 for 300 steps incl. threshold
#     calibration and checkpoint (outputs under eci_codes/v2_12e/ants/sae/PREDk16_s9001; test only).
#   sbatch [--export=ALL,MAX_STEPS=5001] scripts/eci/v2/v212e_test_train.sh
#SBATCH --job-name=v212e_test_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --exclude=eta295,eta310,eta380
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v212e/logs/%x_%j.out
set -euo pipefail
module load conda
conda activate crl
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TQDM_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
REPO=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
cd $REPO
MAX_STEPS=${MAX_STEPS:-1}
R1=/localhome/$USER/${SLURM_JOB_ID}_id
R2=/localhome/$USER/${SLURM_JOB_ID}_sub
trap 'rm -rf $R1 $R2' EXIT
nvidia-smi --query-gpu=name --format=csv,noheader
P="python -u scripts/eci/v2/v212e_train.py"
$P stage --dom ants --root $R1 --mode identity --max_steps $MAX_STEPS
$P train --dom ants --root $R1 --arm PREDk16 --seeds 2901 --max_steps $MAX_STEPS --tag idtest_$MAX_STEPS \
  --ref results/vision/eci_v2_9/train/ants_PREDk16_s2901.json
rm -rf $R1
$P stage --dom ants --root $R2 --mode subsample --budget 2000000
$P train --dom ants --root $R2 --subsample --steps 300 --arm PREDk16 --seeds 9001
echo "test done $(date -Is)"
