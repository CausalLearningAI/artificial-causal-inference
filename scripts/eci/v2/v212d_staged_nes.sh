#!/bin/bash
# v212d_nes.sh with the domain's NES codes STAGED from BeeGFS to /localhome first (codes_max.npy with 16 parallel dd
# streams + n_fg.npy / config.json / DONE), then removed. BeeGFS read ~4 MB/s per stream on 2026-12-14.
#   sbatch --export=ALL,DOM=ants,KEY=PREDk_s2703,RES_ROOT=...,STEPS="latency ness" -J NAME v212d_staged_nes.sh
#SBATCH --partition=defaultp
#SBATCH --exclude=eta295,eta310,eta380
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=16:00:00
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v212d/logs/%x_%j.out
set -euo pipefail
REPO=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
cd $REPO
DOM=${DOM:?}; KEY=${KEY:?}
SRC=/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_nes/$DOM/nes_codes/v2tmp_$KEY
ROOT=/localhome/$USER/${SLURM_JOB_ID}_stagednes
D=$ROOT/nes_codes/v2tmp_$KEY
mkdir -p $D
trap 'rm -rf $ROOT' EXIT
df -h /localhome | tail -1
t0=$(date +%s)
for f in n_fg.npy config.json DONE; do cp $SRC/$f $D/; done
SZ=$(stat -c %s $SRC/codes_max.npy); BS=$((4 * 1024 * 1024)); NB=$(( (SZ + BS - 1) / BS )); PER=$(( (NB + 15) / 16 ))
truncate -s $SZ $D/codes_max.npy
for i in $(seq 0 15); do dd if=$SRC/codes_max.npy of=$D/codes_max.npy bs=$BS skip=$((i * PER)) seek=$((i * PER)) count=$PER conv=notrunc status=none & done
wait
cmp -n 1048576 $SRC/codes_max.npy $D/codes_max.npy && cmp -i $((SZ - 1048576)) $SRC/codes_max.npy $D/codes_max.npy
echo "staged $SRC ($SZ bytes) in $(( $(date +%s) - t0 )) s"
CODES_ROOT=$ROOT/nes_codes bash scripts/eci/v2/v212d_nes.sh
