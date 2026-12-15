#!/bin/bash
# v2.12s top-frame sheets for the picks of one dictionary: line TASK+1 of results/vision/eci_v212s/sheets.txt =
# "KEY NEURONS" (comma list, all < 512). The 512-column extract (eci_codes/v2_12s/first512/KEY.npy) is copied to
# /localhome and used as the raw cache (v212d_sheets_staged.py, RAW_LOCAL); selfcheck off (the extract has 512 of the
# 4096 latents; per-tile identity is still checked). Output: results/vision/eci_v2_9/sheets/mice/v212s_KEY/
#   sbatch --array=0-5%3 v212s_sheets.sh
#SBATCH --partition=defaultp
#SBATCH --exclude=eta295,eta310,eta380
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v212s/logs/sh_%A_%a.out
set -euo pipefail
module load conda
conda activate crl
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1 NUMBA_NUM_THREADS=16 OMP_NUM_THREADS=16
REPO=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
cd $REPO
read KEY NEU < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" results/vision/eci_v212s/sheets.txt)
echo "task $SLURM_ARRAY_TASK_ID: $KEY $NEU on $(hostname)"
ROOT=/localhome/$USER/${SLURM_JOB_ID}_v212s_sh
export LOCAL_DIR=$ROOT/work
mkdir -p $LOCAL_DIR
trap 'rm -rf $ROOT' EXIT
SRC=/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_12s/first512/$KEY.npy
SZ=$(stat -c %s $SRC); BS=$((4 * 1024 * 1024)); NB=$(( (SZ + BS - 1) / BS )); PER=$(( (NB + 7) / 8 ))
DST=$ROOT/$KEY.npy
truncate -s $SZ $DST
for i in $(seq 0 7); do dd if=$SRC of=$DST bs=$BS skip=$((i * PER)) seek=$((i * PER)) count=$PER conv=notrunc status=none & done
wait
cmp -n 1048576 $SRC $DST && cmp -i $((SZ - 1048576)) $SRC $DST
RAW_LOCAL=$DST python -u scripts/eci/v2/v212d_sheets_staged.py --ver 29 --dom mice --key $KEY --name v212s_$KEY \
    --neurons $NEU --selfcheck 0
echo "done $(date -Is)"
