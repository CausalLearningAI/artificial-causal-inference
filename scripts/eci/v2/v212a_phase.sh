#!/bin/bash
# v2.12a part B inputs for one dictionary: stage its full-layout codes_max.npy to /localhome (16 parallel dd streams),
# run v212a_phase.py, remove the staging dir.   sbatch -J p_NAME v212a_phase.sh NAME CODES_MAX.npy ALIGN_NPZ
#SBATCH --partition=defaultp
#SBATCH --exclude=eta295,eta310,eta380
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v212a/logs/%x_%j.out
set -euo pipefail
module load conda
conda activate crl
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1 OMP_NUM_THREADS=8
REPO=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
cd $REPO
NAME=$1; SRC=$(readlink -f $2); ALN=$3
ROOT=/localhome/$USER/${SLURM_JOB_ID}_v212a
mkdir -p $ROOT
trap 'rm -rf $ROOT' EXIT
df -h /localhome | tail -1
DST=$ROOT/codes_max.npy
SZ=$(stat -c %s $SRC); BS=$((4 * 1024 * 1024)); NB=$(( (SZ + BS - 1) / BS )); PER=$(( (NB + 15) / 16 ))
t0=$(date +%s)
truncate -s $SZ $DST
for i in $(seq 0 15); do dd if=$SRC of=$DST bs=$BS skip=$((i * PER)) seek=$((i * PER)) count=$PER conv=notrunc status=none & done
wait
t1=$(date +%s)
cmp -n 1048576 $SRC $DST && cmp -i $((SZ - 1048576)) $SRC $DST
echo "staged $SRC ($SZ bytes) in $((t1 - t0)) s = $((SZ / (t1 - t0 + 1) / 1000000)) MB/s"
python -u scripts/eci/v2/v212a_phase.py --name $NAME --codes $DST --align-npz $ALN
echo "done $(date -Is)"
