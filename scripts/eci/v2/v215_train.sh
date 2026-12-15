#!/bin/bash
# v2.15 VPk16 training, one domain per job: stage a 16M-token subsample of the domain's store to /localhome (v212e_train
# stage, 16 streams), [ants only: identity test V215_PLAIN=1 VPk16 == PREDk16 for 101 steps], a 300-step smoke run
# (seed 9, calibration + checkpoint), then 3 seeds x STEPS steps; GPU utilisation logged every 2 min; staging dir removed.
#   sbatch --export=ALL,DOM=ants scripts/eci/v2/v215_train.sh
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=150G
#SBATCH --time=08:00:00
#SBATCH --exclude=eta295,eta310,eta380,gpu242
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v215/logs/%x_%j.out
set -euo pipefail
module load conda
conda activate crl
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TQDM_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
REPO=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
cd $REPO
DOM=${DOM:?}; STEPS=${STEPS:-30000}; SEEDS=${SEEDS:-1501,1502,1503}; BUDGET=${BUDGET:-16000000}
R=/localhome/$USER/${SLURM_JOB_ID}_v215
trap 'kill $(jobs -p) 2>/dev/null; rm -rf $R' EXIT
echo "$(date -Is) $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader) DOM=$DOM STEPS=$STEPS SEEDS=$SEEDS"
df -h /localhome | tail -1
(nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 120 | sed -u "s/^/[gpu] /") &
P="python -u scripts/eci/v2/v215_train.py"
$P stage --dom $DOM --root $R --mode subsample --budget $BUDGET --streams 16
if [ "$DOM" = ants ]; then
  $P train --dom $DOM --root $R --subsample --steps $STEPS --arm PREDk16 --seeds 9 --max_steps 101 --hist_every 50 --tag idref
  V215_PLAIN=1 $P train --dom $DOM --root $R --subsample --steps $STEPS --arm VPk16 --seeds 9 --max_steps 101 --hist_every 50 --tag idplain \
    --ref results/vision/eci_v215/train/${DOM}_idref.json
fi
$P train --dom $DOM --root $R --subsample --steps 300 --arm VPk16 --seeds 9 --hist_every 100
$P train --dom $DOM --root $R --subsample --steps $STEPS --arm VPk16 --seeds $SEEDS --hist_every 2500
echo "done $(date -Is)"
