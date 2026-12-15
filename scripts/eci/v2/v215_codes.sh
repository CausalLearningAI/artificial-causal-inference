#!/bin/bash
# v2.15 codes array (one task = one node): v215_codes.py encode (stages its videos to /localhome, encodes SAE= now and
# LATER= once trained), then copies the task's shards to BeeGFS eci_codes/v2_15/<DOM>/shards once; staging dir removed.
#   sbatch --array=0-23 --export=ALL,DOM=mice,PLAN=...,SAE=K=DIR+...,LATER=K=DIR+... scripts/eci/v2/v215_codes.sh
#SBATCH --partition=defaultp
#SBATCH --exclude=eta295,eta300,eta310,eta380
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=10:00:00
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
trap 'rm -rf $ROOT' EXIT
echo "$(date -Is) $(hostname) task $TASK DOM=$DOM"; df -h /localhome | tail -1
python -u scripts/eci/v2/v215_codes.py encode --dom $DOM --plan $PLAN --task $TASK --root $ROOT --work $ROOT/work \
  --sae "${SAE//+/,}" --later "${LATER//+/,}" --streams ${P:-3}
OUTSH=/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_15/$DOM/shards
mkdir -p $OUTSH
cp $ROOT/work/rows_t$TASK.npy $OUTSH/
for f in $ROOT/work/shards/*; do cp $f $OUTSH/$(basename $f).part && mv $OUTSH/$(basename $f).part $OUTSH/$(basename $f); done
echo "done $(date -Is)"
