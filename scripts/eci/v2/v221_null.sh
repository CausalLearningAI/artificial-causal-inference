#!/bin/bash
#
# ECI v2.21 false-positive audit (scripts/eci/v2/v221_null.py) for one SPEC. CPU only; reads only the small per-video
# caches of the v2.20 page runs and the n_fg files. Code = git archive of HEAD + the working-tree v221_null.py.
#   SPEC=v2f_mice sbatch --export=ALL scripts/eci/v2/v221_null.sh        (EXTRA="--quick" for a test)
#SBATCH --job-name=v221_null
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v221/logs/%x_%j.out
#SBATCH --time=04:00:00
#SBATCH --partition=defaultp
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --exclude=eta[295-310]
module load conda
conda activate crl
command -v git >/dev/null 2>&1 || module load git/2.35.1
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
set -euo pipefail
REPO=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
cd $REPO
SPEC=${SPEC:?}
export CODE_COMMIT=$(git rev-parse HEAD)
L=/localhome/$USER/${SLURM_JOB_ID:-local}_v221
mkdir -p $L/out
trap 'rm -rf $L' EXIT
git archive $CODE_COMMIT src scripts/eci configs | tar -x -C $L
cp $REPO/scripts/eci/v2/v221_null.py $L/scripts/eci/v2/
for d in data dataset results; do ln -s $REPO/$d $L/$d; done
export NES_CODE_ROOT=$L
O=$REPO/results/vision/eci_v221/null/${SPEC}${TAG:-}
python -u $L/scripts/eci/v2/v221_null.py --spec $SPEC --out $L/out --workers ${SLURM_CPUS_PER_TASK:-1} ${EXTRA:-}
mkdir -p $O
cp $L/out/*.json $O/
echo "done $(date -Is) -> $O"
