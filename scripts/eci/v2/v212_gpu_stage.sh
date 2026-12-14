#!/bin/bash
# v2.12 staged GPU job: ONE benchmark per job (BeeGFS was reading at ~4 MB/s per stream on 2026-12-14).
# 1. copies the benchmark's TRAIN-role videos of the token store once from BeeGFS to /localhome (16 parallel cp streams),
# 2. trains the given arms in parallel (one GPU each, 3 seeds per arm) from the local copy, while the remaining (scored)
#    videos are copied in the background,
# 3. extracts the codes of every arm from the local copy (one GPU each), 4. deletes the copy.
# usage: sbatch --gres=gpu:N [--export=ALL,IDCHECK=1] v212_gpu_stage.sh <dom> <arm1> ... <armN>
# IDCHECK=1 (cal only): the training identity runs on the local copy before the arms are trained and the codes identity
# before the codes are extracted (the standalone identity jobs timed out on the slow BeeGFS); a mismatch stops the job.
#SBATCH --partition=gpu100
#SBATCH --cpus-per-task=64
#SBATCH --mem=600G
#SBATCH --time=16:00:00
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v2_12/logs/%x_%j.out
set -euo pipefail
module load conda
conda activate crl
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TQDM_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
REPO=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
LOGS=$REPO/results/vision/eci_v2_12/logs
SRC=/mnt/beegfs/locatgrp/shared/rcadei/eci_tokens/v2_full
DOM=$1; shift; ARMS=("$@")
ROOT=/localhome/$USER/${SLURM_JOB_ID}_stage
export LOCAL_DIR=/localhome/$USER/${SLURM_JOB_ID}_v22
VD=$ROOT/$DOM/v2.1_m5/videos
mkdir -p $VD $LOCAL_DIR
trap 'rm -rf $ROOT $LOCAL_DIR' EXIT
cd $REPO
(nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader -l 120 2>/dev/null | sed -u "s/^/[gpu] /") &
df -h /localhome | tail -1

copy() {  # stdin: <series>/<obs> per line -> one cp -r per video, 16 in parallel
  xargs -P 16 -I{} sh -c 'mkdir -p "$(dirname "$2/$0")" && cp -r "$1/$0" "$2/$0"' {} $SRC/$DOM/v2.1_m5/videos $VD
}
cp $SRC/$DOM/v2.1_m5/manifest.json $ROOT/$DOM/v2.1_m5/
python scripts/eci/v2/v212_bench.py lists --dom $DOM > $LOCAL_DIR/lists.txt
t0=$(date +%s)
awk '$1 == "T" {print $2}' $LOCAL_DIR/lists.txt | copy
t1=$(date +%s); B=$(du -sb $ROOT | cut -f1)
echo "staged $DOM train role: $(grep -c '^T' $LOCAL_DIR/lists.txt) videos, $B bytes in $((t1 - t0)) s = $((B / (t1 - t0 + 1) / 1000000)) MB/s"
(awk '$1 == "R" {print $2}' $LOCAL_DIR/lists.txt | copy; echo "staged $DOM rest ($(grep -c '^R' $LOCAL_DIR/lists.txt) videos) at $(date)") &
CP=$!

if [ "${IDCHECK:-0}" = 1 ]; then
  python -u scripts/eci/v2/v212_train.py train --dom $DOM --arm PREDk16 --seeds 3001 --max_steps 5001 --idcheck --tag idcheck \
    --store_root $ROOT > $LOGS/v212id_${DOM}_${SLURM_JOB_ID}.out 2>&1 || { echo 'TRAINING IDENTITY FAILED'; exit 1; }
  echo "training identity PASS at $(date)"
fi

run_all() {  # $1 = train | codes: one process per arm on its own GPU; fails if any fails
  local pids=() i=0 bad=0
  for arm in "${ARMS[@]}"; do
    if [ "$1" = train ]; then
      CUDA_VISIBLE_DEVICES=$i python -u scripts/eci/v2/v212_train.py train --dom $DOM --arm $arm --store_root $ROOT \
        > $LOGS/v212train_${DOM}_${arm}_${SLURM_JOB_ID}.out 2>&1 &
    else
      CUDA_VISIBLE_DEVICES=$i python -u scripts/eci/v2/v212_bench.py codes --dom $DOM --arm $arm --store_root $ROOT \
        > $LOGS/v212codes_${DOM}_${arm}_${SLURM_JOB_ID}.out 2>&1 &
    fi
    pids+=($!); i=$((i + 1))
  done
  for p in "${pids[@]}"; do wait $p || bad=1; done
  [ $bad = 0 ] || { echo "$1 FAILED for at least one arm (see $LOGS/v212${1}_${DOM}_*_${SLURM_JOB_ID}.out)"; exit 1; }
  echo "$1 done: ${ARMS[*]} at $(date)"
}
run_all train
wait $CP
B=$(du -sb $ROOT | cut -f1)
python - <<PYEOF
import json
m = json.load(open('$ROOT/$DOM/v2.1_m5/manifest.json'))
assert $B >= m['bytes'], ('staged copy smaller than the manifest', m['bytes'], $B)
print('manifest bytes', m['bytes'], 'staged bytes', $B, 'copy wall s', $(date +%s) - $t0)
PYEOF
if [ "${IDCHECK:-0}" = 1 ]; then
  python -u scripts/eci/v2/v212_bench.py codes --dom $DOM --idcheck --store_root $ROOT > $LOGS/v212codesid_${DOM}_${SLURM_JOB_ID}.out 2>&1 \
    || { echo 'CODES IDENTITY FAILED'; exit 1; }
  echo "codes identity PASS at $(date)"
fi
run_all codes
