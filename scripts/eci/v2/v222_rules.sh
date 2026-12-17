#!/bin/bash
# ECI v2.22 page rules (scripts/eci/v2/v222_rules.py) for every SPEC of the explorer. CPU only; reads the small per-video
# caches of the v2.20 page runs. Code = git archive of HEAD + the working-tree v221_null.py / v222_rules.py.
#   sbatch scripts/eci/v2/v222_rules.sh            (SPECS="v2f_mice" to restrict)
#SBATCH --job-name=v222_rules
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v222/logs/%x_%j.out
#SBATCH --time=02:00:00
#SBATCH --partition=defaultp
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --exclude=eta295,eta296
module load conda
conda activate crl
command -v git >/dev/null 2>&1 || module load git/2.35.1
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
set -euo pipefail
REPO=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
cd $REPO
export CODE_COMMIT=$(git rev-parse HEAD)
L=/localhome/$USER/${SLURM_JOB_ID:-local}_v222
mkdir -p $L 2>/dev/null || { L=${TMPDIR:-/tmp}/${USER}_${SLURM_JOB_ID:-local}_v222; mkdir -p $L; }
trap 'rm -rf $L' EXIT
git archive $CODE_COMMIT src scripts/eci configs | tar -x -C $L
cp $REPO/scripts/eci/v2/v221_null.py $REPO/scripts/eci/v2/v222_rules.py $L/scripts/eci/v2/
for d in data dataset results; do ln -s $REPO/$d $L/$d; done
export NES_CODE_ROOT=$L
for s in ${SPECS:-v2f_mice v1_mice v2f_ants v1_ants30 v2f_frogs v1_frogs v2f_tad}; do
  python -u $L/scripts/eci/v2/v222_rules.py --spec $s --out $REPO/results/vision/eci_v222/rules || echo "FAILED $s"
done
echo "done $(date -Is)"
