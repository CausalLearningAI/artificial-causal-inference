#!/bin/bash
# v2.12a lab check for one dictionary: stage its raw eval cache to /localhome (16 dd streams), run part A
# (v212a_align.py) if its outputs are missing, then v212a_labcheck.py; remove the staging dir.
#   sbatch -J l_KEY v212a_labcheck.sh KEY RAW.npy
#SBATCH --partition=defaultp
#SBATCH --exclude=eta295,eta310,eta380
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v212a/logs/%x_%j.out
set -euo pipefail
module load conda
conda activate crl
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1 NUMBA_NUM_THREADS=16 OMP_NUM_THREADS=16
REPO=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
cd $REPO
KEY=$1; SRC=$(readlink -f $2)
ROOT=/localhome/$USER/${SLURM_JOB_ID}_v212l
mkdir -p $ROOT
trap 'rm -rf $ROOT' EXIT
DST=$ROOT/$(basename $SRC)
SZ=$(stat -c %s $SRC); BS=$((4 * 1024 * 1024)); NB=$(( (SZ + BS - 1) / BS )); PER=$(( (NB + 15) / 16 ))
t0=$(date +%s)
truncate -s $SZ $DST
for i in $(seq 0 15); do dd if=$SRC of=$DST bs=$BS skip=$((i * PER)) seek=$((i * PER)) count=$PER conv=notrunc status=none & done
wait
t1=$(date +%s)
cmp -n 1048576 $SRC $DST && cmp -i $((SZ - 1048576)) $SRC $DST
echo "staged $SRC ($SZ bytes) in $((t1 - t0)) s = $((SZ / (t1 - t0 + 1) / 1000000)) MB/s"
A=results/vision/eci_v212a/align
[ -f $A/${KEY}.json ] && [ -f $A/${KEY}_neurons.npz ] || python -u scripts/eci/v2/v212a_align.py --key $KEY --raw $DST
python -u scripts/eci/v2/v212a_labcheck.py --key $KEY --raw $DST --nfg results/vision/eci_v212a/labcheck/nfg_eval.npy
echo "done $(date -Is)"
