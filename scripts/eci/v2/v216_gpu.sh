#!/bin/bash
# v2.16 GPU job, ONE benchmark (pre-registration scripts/eci/v2/v216_bench_prereg.md), 'visualize' partition (RTX 2080 Ti):
# 1. copies the benchmark's TRAIN-role videos of the token store once from BeeGFS to /localhome (parallel cp streams), the
#    other videos in the background; 2. [mab] identity test T1 (101 steps: v216 loader with V215_PLAIN=1 == unchanged
#    v212_train); 3. trains VPk16 s3001-s3003 (one thread + GPU per seed); 4. codes 0-511 (T2 first) from the local copy,
#    copied once to BeeGFS; 5. deletes the copy. GPU utilisation logged every 2 min.
# usage: sbatch -J v216gpu_<dom> --gres=gpu:N -c C --mem M [--export=ALL,MODE=train|codes] scripts/eci/v2/v216_gpu.sh <dom>
# MODE=train: stage the train role only and train (for a node whose /localhome cannot hold the whole store);
# MODE=codes: stage everything and extract the codes of already trained dictionaries. Default: both.
#SBATCH --partition=visualize
#SBATCH --time=07:00:00
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v216/logs/%x_%j.out
set -euo pipefail
module load conda
conda activate crl
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TQDM_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
REPO=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
SRC=/mnt/beegfs/locatgrp/shared/rcadei/eci_tokens/v2_full
DOM=$1; MODE=${MODE:-all}
ROOT=/localhome/$USER/${SLURM_JOB_ID}_stage
export LOCAL_DIR=/localhome/$USER/${SLURM_JOB_ID}_v22
VD=$ROOT/$DOM/v2.1_m5/videos
mkdir -p $VD $LOCAL_DIR
trap 'kill $(jobs -p) 2>/dev/null; rm -rf $ROOT $LOCAL_DIR' EXIT
cd $REPO
echo "$(date -Is) $(hostname) DOM=$DOM GPUs: $(nvidia-smi --query-gpu=name --format=csv,noheader | tr '\n' ' ') CPUs $SLURM_CPUS_PER_TASK"
df -h /localhome | tail -1
(nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader -l 120 2>/dev/null | sed -u "s/^/[gpu] /") &
copy() {  # stdin: <series>/<obs> per line -> one cp -r per video, STREAMS in parallel
  xargs -P ${STREAMS:-24} -I{} sh -c 'mkdir -p "$(dirname "$2/$0")" && cp -r "$1/$0" "$2/$0"' {} $SRC/$DOM/v2.1_m5/videos $VD
}
cp $SRC/$DOM/v2.1_m5/manifest.json $ROOT/$DOM/v2.1_m5/
python scripts/eci/v2/v212_bench.py lists --dom $DOM > $LOCAL_DIR/lists.txt
t0=$(date +%s)
if [ "$MODE" = codes ]; then awk '{print $2}' $LOCAL_DIR/lists.txt | copy; else awk '$1 == "T" {print $2}' $LOCAL_DIR/lists.txt | copy; fi
t1=$(date +%s); B=$(du -sb $ROOT | cut -f1)
echo "staged $DOM train role: $(grep -c '^T' $LOCAL_DIR/lists.txt) videos, $B bytes in $((t1 - t0)) s = $((B / (t1 - t0 + 1) / 1000000)) MB/s"
if [ "$MODE" = all ]; then
  (awk '$1 == "R" {print $2}' $LOCAL_DIR/lists.txt | copy; echo "staged $DOM rest ($(grep -c '^R' $LOCAL_DIR/lists.txt) videos) at $(date)") &
  CP=$!
fi
P="python -u scripts/eci/v2/v216_train.py train --dom $DOM --store_root $ROOT"
if [ "$MODE" != codes ] && [ "$DOM" = mab ]; then
  CUDA_VISIBLE_DEVICES=0 $P --arm PREDk16 --orig --seeds 3001 --max_steps 101 --hist_every 50 --tag T1_ref
  CUDA_VISIBLE_DEVICES=0 V215_PLAIN=1 $P --arm VPk16 --seeds 3001 --max_steps 101 --hist_every 50 --tag T1_mine \
    --ref results/vision/eci_v216/train/mab_T1_ref.json
  echo "T1 PASS at $(date)"
fi
if [ "$MODE" != codes ]; then
  $P --arm VPk16 --hist_every 2500
  echo "training done at $(date)"
fi
[ "$MODE" = train ] && { echo "job done (train only) at $(date)"; exit 0; }
[ "$MODE" = all ] && wait $CP
B=$(du -sb $ROOT | cut -f1)
python - <<PYEOF
import json
m = json.load(open('$ROOT/$DOM/v2.1_m5/manifest.json'))
assert $B >= m['bytes'], ('staged copy smaller than the manifest', m['bytes'], $B)
print('manifest bytes', m['bytes'], 'staged bytes', $B, 'copy wall s', $(date +%s) - $t0)
PYEOF
CUDA_VISIBLE_DEVICES=0 python -u scripts/eci/v2/v216_bench.py codes --dom $DOM --store_root $ROOT
echo "job done at $(date)"
