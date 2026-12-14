#!/bin/bash
# v2.12 codes rescue (BeeGFS writes ~1 MB/s per process made the staged jobs' full 4,096-column codes very slow):
# copies the benchmark's SCORED videos once to /localhome (16 parallel cp streams), extracts the codes of all 4 trained arms
# keeping latents 0-511 only (what the Amendment-1 scorer reads), checks them against the original job's codes on the first
# 2 videos, and copies them to eci_codes/v2_12/<dom>/codes512/ in one sequential copy per file. The original job keeps running.
# usage: sbatch v212_gpu_rescue.sh <dom>
#SBATCH --partition=gpu100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=10:00:00
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v2_12/logs/%x_%j.out
set -euo pipefail
module load conda
conda activate crl
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TQDM_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
REPO=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
SRC=/mnt/beegfs/locatgrp/shared/rcadei/eci_tokens/v2_full
DOM=$1
ROOT=/localhome/$USER/${SLURM_JOB_ID}_stage
export LOCAL_DIR=/localhome/$USER/${SLURM_JOB_ID}_v22
VD=$ROOT/$DOM/v2.1_m5/videos
mkdir -p $VD $LOCAL_DIR
trap 'rm -rf $ROOT $LOCAL_DIR' EXIT
cd $REPO
(nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 120 2>/dev/null | sed -u "s/^/[gpu] /") &
df -h /localhome | tail -1
cp $SRC/$DOM/v2.1_m5/manifest.json $ROOT/$DOM/v2.1_m5/
python scripts/eci/v2/v212_bench.py lists --dom $DOM --scored > $LOCAL_DIR/lists.txt
t0=$(date +%s)
awk '{print $2}' $LOCAL_DIR/lists.txt | xargs -P 16 -I{} sh -c 'mkdir -p "$(dirname "$2/$0")" && cp -r "$1/$0" "$2/$0"' {} $SRC/$DOM/v2.1_m5/videos $VD
t1=$(date +%s); B=$(du -sb $ROOT | cut -f1)
echo "staged $DOM scored: $(wc -l < $LOCAL_DIR/lists.txt) videos, $B bytes in $((t1 - t0)) s = $((B / (t1 - t0 + 1) / 1000000)) MB/s"
python -u scripts/eci/v2/v212_bench.py codes512 --dom $DOM --arm PB,TSr03,TSr10,TSr30 --store_root $ROOT
echo "rescue done at $(date)"
