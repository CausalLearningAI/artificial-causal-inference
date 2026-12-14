#!/bin/bash
# v2.8 sheets with the held-out raw-code cache STAGED to /localhome (16 parallel dd streams), then removed.
#   sbatch -J NAME v212d_sheets_staged.sh <v28_sheets.py args...>   (needs --ver, --dom, --key)
#SBATCH --partition=defaultp
#SBATCH --exclude=eta295,eta310,eta380
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v212d/logs/%x_%j.out
set -euo pipefail
module load conda
conda activate crl
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1 NUMBA_NUM_THREADS=16 OMP_NUM_THREADS=16
REPO=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
cd $REPO
ROOT=/localhome/$USER/${SLURM_JOB_ID}_sheets
export LOCAL_DIR=$ROOT/work
mkdir -p $LOCAL_DIR
trap 'rm -rf $ROOT' EXIT
df -h /localhome | tail -1
SRC=$(python scripts/eci/v2/v212d_sheets_staged.py --print-raw "$@")
DST=$ROOT/$(basename $SRC)
SZ=$(stat -c %s $SRC); BS=$((4 * 1024 * 1024)); NB=$(( (SZ + BS - 1) / BS )); PER=$(( (NB + 15) / 16 ))
t0=$(date +%s)
truncate -s $SZ $DST
for i in $(seq 0 15); do dd if=$SRC of=$DST bs=$BS skip=$((i * PER)) seek=$((i * PER)) count=$PER conv=notrunc status=none & done
wait
t1=$(date +%s)
cmp -n 1048576 $SRC $DST && cmp -i $((SZ - 1048576)) $SRC $DST
echo "staged $SRC ($SZ bytes) in $((t1 - t0)) s = $((SZ / (t1 - t0 + 1) / 1000000)) MB/s"
RAW_LOCAL=$DST python -u scripts/eci/v2/v212d_sheets_staged.py "$@"
echo "done $(date -Is)"
