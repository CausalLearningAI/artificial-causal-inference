#!/bin/bash
# v2.15 codes array (one task = one GPU): v215_codes.py encode (stages its videos to /localhome with P streams, encodes SAE=
# [and LATER= once trained]), then copies the task's shards to BeeGFS eci_codes/v2_15/<DOM>/shards once; staging dir removed.
# GPU utilisation is logged every 60 s; per-video staging MB/s and encode seconds are in the python log.
#   sbatch --array=0-15 --export=ALL,DOM=mice,PLAN=...,SAE=K=DIR+...[,LATER=K=DIR+...] scripts/eci/v2/v215_codes.sh
#SBATCH --partition=gpu,visualize
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v215/logs/%x_%A_%a.out
set -euo pipefail
module load conda
conda activate crl
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TQDM_DISABLE=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
REPO=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
cd $REPO
TASK=${SLURM_ARRAY_TASK_ID:-0}
ROOT=/localhome/$USER/${SLURM_JOB_ID}_${TASK}_v215c
mkdir -p $ROOT/work
trap 'kill $(jobs -p) 2>/dev/null; rm -rf $ROOT' EXIT
echo "$(date -Is) $(hostname) task $TASK DOM=$DOM"; df -h /localhome | tail -1
(nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used --format=csv,noheader -l 60 | sed -u "s/^/[gpu] /") &
python -u scripts/eci/v2/v215_codes.py encode --dom $DOM --plan $PLAN --task $TASK --root $ROOT --work $ROOT/work \
  --sae "${SAE//+/,}" --later "${LATER:+${LATER//+/,}}" --streams ${P:-6}
OUTSH=/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_15/$DOM/shards
mkdir -p $OUTSH
cp $ROOT/work/rows_t$TASK.npy $OUTSH/
for f in $ROOT/work/shards/*; do cp $f $OUTSH/$(basename $f).part && mv $OUTSH/$(basename $f).part $OUTSH/$(basename $f); done
echo "done $(date -Is)"
