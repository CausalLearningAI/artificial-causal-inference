#!/bin/bash
# ECI v2.25 GPU job, ONE public benchmark (cal | mab | crim):
#   1. stage TRAIN-role videos to /localhome (rest in background),
#   2. T0 ctxcheck (vectorized 5x5 ctx == pure-Python loop),
#   3. [mab] T1 training identity (v225_train PREDk16 == v212_train --orig, 101 steps),
#   4. train CBAL (3 seeds) and CTX (3 seeds) in parallel across allocated GPUs,
#   5. wait for full staging, run T2 codes identity + encode codes512 (max & mean) for CBAL and CTX.
#SBATCH --partition=visualize
#SBATCH --exclude=visualizehpc3
#SBATCH --time=08:00:00
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v225/logs/%x_%j.out
set -euo pipefail
module load conda
conda activate crl
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TQDM_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
REPO=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
SRC=/mnt/beegfs/locatgrp/shared/rcadei/eci_tokens/v2_full
DOM=$1
ARMS=${ARMS:-CBAL,CTX}
ROOT=/localhome/$USER/${SLURM_JOB_ID}_stage
export LOCAL_DIR=/localhome/$USER/${SLURM_JOB_ID}_v225
VD=$ROOT/$DOM/v2.1_m5/videos
mkdir -p $VD $LOCAL_DIR $REPO/results/vision/eci_v225/logs
trap 'kill $(jobs -p) 2>/dev/null || true; rm -rf $ROOT $LOCAL_DIR' EXIT
cd $REPO
echo "$(date -Is) $(hostname) DOM=$DOM ARMS=$ARMS GPUs: $(nvidia-smi --query-gpu=name --format=csv,noheader | tr '\n' ' ') CPUs $SLURM_CPUS_PER_TASK"
df -h /localhome | tail -1
(nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader -l 120 2>/dev/null | sed -u "s/^/[gpu] /") &

copy() {
  xargs -P ${STREAMS:-24} -I{} sh -c 'mkdir -p "$(dirname "$2/$0")" && cp -r "$1/$0" "$2/$0"' {} $SRC/$DOM/v2.1_m5/videos $VD
}
cp $SRC/$DOM/v2.1_m5/manifest.json $ROOT/$DOM/v2.1_m5/
python scripts/eci/v2/v212_bench.py lists --dom $DOM > $LOCAL_DIR/lists.txt
t0=$(date +%s)
awk '$1 == "T" {print $2}' $LOCAL_DIR/lists.txt | copy
t1=$(date +%s); B=$(du -sb $ROOT | cut -f1)
echo "staged $DOM train role: $(grep -c '^T' $LOCAL_DIR/lists.txt) videos, $B bytes in $((t1 - t0)) s = $((B / (t1 - t0 + 1) / 1000000)) MB/s"
(awk '$1 == "R" {print $2}' $LOCAL_DIR/lists.txt | copy; echo "staged $DOM rest ($(grep -c '^R' $LOCAL_DIR/lists.txt) videos) at $(date)") &
CP=$!

# T0: 5x5 local context vectorization check
python -u scripts/eci/v2/v225_train.py ctxcheck --dom $DOM --store_root $ROOT
echo "T0 PASS at $(date)"

# T1 (mab): training loader identity vs unchanged v212_train
if [ "$DOM" = mab ]; then
  CUDA_VISIBLE_DEVICES=0 python -u scripts/eci/v2/v225_train.py train --dom $DOM --arm PREDk16 --orig --seeds 3001 --max_steps 101 --hist_every 50 --tag T1_ref --store_root $ROOT
  CUDA_VISIBLE_DEVICES=0 python -u scripts/eci/v2/v225_train.py train --dom $DOM --arm PREDk16 --seeds 3001 --max_steps 101 --hist_every 50 --tag T1_mine --ref results/vision/eci_v225/train/mab_T1_ref.json --store_root $ROOT
  echo "T1 PASS at $(date)"
fi

IFS=',' read -ra ALIST <<< "$ARMS"
for arm in "${ALIST[@]}"; do
  python -u scripts/eci/v2/v225_train.py train --dom $DOM --arm $arm --hist_every 2500 --store_root $ROOT
  echo "train $DOM $arm done at $(date)"
done

wait $CP
B=$(du -sb $ROOT | cut -f1)
python - <<PYEOF
import json
m = json.load(open('$ROOT/$DOM/v2.1_m5/manifest.json'))
assert $B >= m['bytes'], ('staged copy smaller than manifest', m['bytes'], $B)
print('manifest bytes', m['bytes'], 'staged bytes', $B, 'copy wall s', $(date +%s) - $t0)
PYEOF

CUDA_VISIBLE_DEVICES=0 python -u scripts/eci/v2/v225_bench.py codes --dom $DOM --arms $ARMS --store_root $ROOT
echo "job done at $(date)"
