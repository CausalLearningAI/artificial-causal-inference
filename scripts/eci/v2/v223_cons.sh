#!/bin/bash
# ECI v2.23 consistency compute (scripts/eci/v2/v223_cons.py) for every SPEC, then the report (v223_cons_report.py).
# CPU only; reads the small per-video caches of the v2.20 page runs and a 200k-frame sample of codes_max (non-mice).
#   sbatch scripts/eci/v2/v223_cons.sh            (SPECS="v2f_mice" to restrict; REPORT_ONLY=1 to skip compute; SHARED=1 = pool-shared mice null, prereg A1)
#SBATCH --job-name=v223_cons
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v223_consistency/logs/%x_%j.out
#SBATCH --time=03:00:00
#SBATCH --partition=defaultp
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --exclude=eta295,eta296
module load conda
conda activate crl
command -v git >/dev/null 2>&1 || module load git/2.35.1
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
set -euo pipefail
REPO=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
cd $REPO
export CODE_COMMIT=$(git rev-parse HEAD)
L=/localhome/$USER/${SLURM_JOB_ID:-local}_v223
mkdir -p $L 2>/dev/null || { L=${TMPDIR:-/tmp}/${USER}_${SLURM_JOB_ID:-local}_v223; mkdir -p $L; }
trap 'rm -rf $L' EXIT
git archive $CODE_COMMIT src scripts/eci configs | tar -x -C $L
cp $REPO/scripts/eci/v2/v221_null.py $REPO/scripts/eci/v2/v223_cons*.py $L/scripts/eci/v2/
for d in data dataset results; do ln -s $REPO/$d $L/$d; done
export NES_CODE_ROOT=$L
OUT=$REPO/results/vision/eci_v223_consistency
if [ -z "${REPORT_ONLY:-}" ]; then
  for s in ${SPECS:-v2f_mice v1_mice v2f_ants v1_ants30 v2f_frogs v1_frogs v2f_tad}; do
    python -u $L/scripts/eci/v2/v223_cons.py --spec $s --out /mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v223 --workers 16 ${SHARED:+--shared-null} || echo "FAILED $s"
  done
fi
if [ -f $L/scripts/eci/v2/v223_cons_report.py ]; then
  python -u $L/scripts/eci/v2/v223_cons_report.py --raw /mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v223 --out $OUT
fi
echo "done $(date -Is)"
