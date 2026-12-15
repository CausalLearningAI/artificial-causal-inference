#!/bin/bash
# v2.13 scoring, one dictionary per array task (line TASK+1 of results/vision/eci_v213/keys.txt = "KEY RAW").
# If the 512-column extract eci_codes/v2_12s/first512/KEY.npy exists it is copied to /localhome (8 dd streams);
# otherwise the raw eval cache is staged (16 dd streams), its first 512 columns are kept and saved once to that folder.
# Then v213_score.py; the staging dir is removed.   sbatch --array=0-66%6 v213_score.sh
#SBATCH --partition=defaultp
#SBATCH --exclude=eta295,eta310,eta380
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=04:00:00
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v213/logs/s_%A_%a.out
set -euo pipefail
module load conda
conda activate crl
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1 NUMBA_NUM_THREADS=16 OMP_NUM_THREADS=16
REPO=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
cd $REPO
read KEY SRC < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" results/vision/eci_v213/keys.txt)
echo "task $SLURM_ARRAY_TASK_ID: $KEY on $(hostname)"
ROOT=/localhome/$USER/${SLURM_JOB_ID}_v213
mkdir -p $ROOT
trap 'rm -rf $ROOT' EXIT
FB=/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_12s/first512
stage() {  # stage SRC DST NSTREAMS
  local SZ BS NB PER; SZ=$(stat -c %s $1); BS=$((4 * 1024 * 1024)); NB=$(( (SZ + BS - 1) / BS )); PER=$(( (NB + $3 - 1) / $3 ))
  truncate -s $SZ $2
  for i in $(seq 0 $(($3 - 1))); do dd if=$1 of=$2 bs=$BS skip=$((i * PER)) seek=$((i * PER)) count=$PER conv=notrunc status=none & done
  wait
  cmp -n 1048576 $1 $2 && cmp -i $((SZ - 1048576)) $1 $2
}
t0=$(date +%s)
if [ -f $FB/$KEY.npy ]; then
  stage $FB/$KEY.npy $ROOT/first512.npy 8
else
  SRC=$(readlink -f $SRC); DST=$ROOT/raw.npy
  stage $SRC $DST 16
  python - <<PY
import numpy as np
X = np.load('$DST', mmap_mode='r')
Y = np.lib.format.open_memmap('$ROOT/first512.npy', mode='w+', dtype=X.dtype, shape=(X.shape[0], 512))
for c in range(0, X.shape[0], 50000):
    Y[c:c + 50000] = X[c:c + 50000, :512]
Y.flush()
PY
  rm -f $DST
  cp $ROOT/first512.npy $FB/$KEY.npy.tmp && mv $FB/$KEY.npy.tmp $FB/$KEY.npy
fi
echo "inputs ready in $(( $(date +%s) - t0 )) s"
python -u scripts/eci/v2/v213_score.py --key $KEY --raw $ROOT/first512.npy
echo "done $(date -Is)"
