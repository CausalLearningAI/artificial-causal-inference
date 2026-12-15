#!/bin/bash
# v2.12s scoring, one dictionary per array task (line TASK+1 of results/vision/eci_v212s/keys.txt = "KEY RAW"):
# stage the raw eval cache to /localhome (16 parallel dd streams), keep only its first 512 columns (also copied once to
# BeeGFS eci_codes/v2_12s/first512/KEY.npy for the sheets), run v212s_score.py, remove the staging dir.
#   sbatch --array=0-6%3 v212s_score.sh
#SBATCH --partition=defaultp
#SBATCH --exclude=eta295,eta310,eta380
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v212s/logs/s_%A_%a.out
set -euo pipefail
module load conda
conda activate crl
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1 NUMBA_NUM_THREADS=16 OMP_NUM_THREADS=16
REPO=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
cd $REPO
read KEY SRC < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" results/vision/eci_v212s/keys.txt)
SRC=$(readlink -f $SRC)
echo "task $SLURM_ARRAY_TASK_ID: $KEY $SRC on $(hostname)"
ROOT=/localhome/$USER/${SLURM_JOB_ID}_v212s
mkdir -p $ROOT
trap 'rm -rf $ROOT' EXIT
df -h /localhome | tail -1
DST=$ROOT/$(basename $SRC)
SZ=$(stat -c %s $SRC); BS=$((4 * 1024 * 1024)); NB=$(( (SZ + BS - 1) / BS )); PER=$(( (NB + 15) / 16 ))
t0=$(date +%s)
truncate -s $SZ $DST
for i in $(seq 0 15); do dd if=$SRC of=$DST bs=$BS skip=$((i * PER)) seek=$((i * PER)) count=$PER conv=notrunc status=none & done
wait
t1=$(date +%s)
cmp -n 1048576 $SRC $DST && cmp -i $((SZ - 1048576)) $SRC $DST
echo "staged ($SZ bytes) in $((t1 - t0)) s = $((SZ / (t1 - t0 + 1) / 1000000)) MB/s"
python - <<EOF
import numpy as np
X = np.load('$DST', mmap_mode='r')
Y = np.lib.format.open_memmap('$ROOT/first512.npy', mode='w+', dtype=X.dtype, shape=(X.shape[0], 512))
for c in range(0, X.shape[0], 50000):
    Y[c:c + 50000] = X[c:c + 50000, :512]
Y.flush()
print('first512', Y.shape, Y.dtype)
EOF
rm -f $DST
FB=/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_12s/first512
mkdir -p $FB
[ -f $FB/$KEY.npy ] || cp $ROOT/first512.npy $FB/$KEY.npy
python -u scripts/eci/v2/v212s_score.py --key $KEY --raw $ROOT/first512.npy
echo "done $(date -Is)"
