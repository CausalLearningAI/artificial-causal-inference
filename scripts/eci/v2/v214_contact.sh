#!/bin/bash
# ECI v2.14 pilot (v214_contact.py; arguments passed through). CPU job. Token windows are staged to /localhome inside the
# python script (LOCAL_DIR, parallel pread); readouts copied once to BeeGFS eci_codes/v2_14; staging dir removed at exit.
#   sbatch -J v214_test scripts/eci/v2/v214_contact.sh run --test
#   sbatch -J v214_run  scripts/eci/v2/v214_contact.sh run
#SBATCH --partition=defaultp
#SBATCH --exclude=eta295,eta310,eta380
#SBATCH --cpus-per-task=32
#SBATCH --mem=180G
#SBATCH --time=10:00:00
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v214/logs/%x_%j.out
set -euo pipefail
module load conda
conda activate crl
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1 NUMBA_NUM_THREADS=32 OMP_NUM_THREADS=32 MPLBACKEND=Agg
REPO=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
cd $REPO
export LOCAL_DIR=/localhome/$USER/${SLURM_JOB_ID}_v214
mkdir -p $LOCAL_DIR
trap 'rm -rf $LOCAL_DIR' EXIT
echo "$(date -Is) on $(hostname): $*"; df -h /localhome | tail -1
if [ "${1:-}" = test ]; then
  python -u scripts/eci/v2/v214_contact.py viz --n 8
  python -u scripts/eci/v2/v214_contact.py run --test --keys PREDk16_s2903,PREDk16_s2901
elif [ "${1:-}" = vamend ]; then
  shift; python -u scripts/eci/v2/v214_vamend.py "$@"
else
  python -u scripts/eci/v2/v214_contact.py "$@"
fi
echo "done $(date -Is)"
