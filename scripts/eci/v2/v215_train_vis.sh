#!/bin/bash
# v2.15 VPk16 training on the 'visualize' partition (4 x RTX 2080 Ti per node; the gpu / gpu100 queues would start
# 2026-12-16/17): stage a 16M-token subsample to /localhome once (v212e_train stage, 16 streams), [ants: identity test
# V215_PLAIN=1 VPk16 == PREDk16, 101 steps], a 300-step smoke run (seed 9), then the 3 seeds as 3 parallel processes, one GPU
# each, reading the same staged copy. V25_CW (windows per loaded chunk) = 96 instead of 256 so that a chunk pair fits 11 GB.
#   sbatch --export=ALL,DOM=ants scripts/eci/v2/v215_train_vis.sh
#SBATCH --partition=visualize
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=36
#SBATCH --mem=230G
#SBATCH --time=10:00:00
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v215/logs/%x_%j.out
set -euo pipefail
module load conda
conda activate crl
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TQDM_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True V25_CW=${V25_CW:-96}
REPO=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
cd $REPO
DOM=${DOM:?}; STEPS=${STEPS:-30000}; BUDGET=${BUDGET:-16000000}
R=/localhome/$USER/${SLURM_JOB_ID}_v215
mkdir -p $R
trap 'kill $(jobs -p) 2>/dev/null; rm -rf $R' EXIT
echo "$(date -Is) $(hostname) GPUs: $(nvidia-smi --query-gpu=name --format=csv,noheader | tr '\n' ' ') DOM=$DOM STEPS=$STEPS CW=$V25_CW"
df -h /localhome | tail -1
(nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader -l 120 | sed -u "s/^/[gpu] /") &
P="python -u scripts/eci/v2/v215_train.py"
export SLURM_CPUS_PER_TASK=12
$P stage --dom $DOM --root $R --mode subsample --budget $BUDGET --streams 16
if [ "$DOM" = ants ] && [ "${SKIP_ID:-0}" != 1 ]; then
  CUDA_VISIBLE_DEVICES=0 $P train --dom $DOM --root $R --subsample --steps $STEPS --arm PREDk16 --seeds 9 --max_steps 101 --hist_every 50 --tag idref
  CUDA_VISIBLE_DEVICES=0 V215_PLAIN=1 $P train --dom $DOM --root $R --subsample --steps $STEPS --arm VPk16 --seeds 9 --max_steps 101 \
    --hist_every 50 --tag idplain --ref results/vision/eci_v215/train/${DOM}_idref.json
fi
CUDA_VISIBLE_DEVICES=0 $P train --dom $DOM --root $R --subsample --steps 300 --arm VPk16 --seeds 9 --hist_every 100
pids=""
for i in 0 1 2; do
  s=$((1501 + i))
  CUDA_VISIBLE_DEVICES=$i $P train --dom $DOM --root $R --subsample --steps $STEPS --arm VPk16 --seeds $s --hist_every 2500 \
    > results/vision/eci_v215/logs/train_${DOM}_VPk16_s${s}_${SLURM_JOB_ID}.log 2>&1 &
  pids="$pids $!"
done
fail=0; for p in $pids; do wait $p || fail=1; done
echo "seeds done (fail=$fail) $(date -Is)"; exit $fail
