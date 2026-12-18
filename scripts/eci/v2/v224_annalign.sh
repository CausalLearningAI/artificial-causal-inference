#!/bin/bash
# ECI v2.24 annotation-alignment audit (scripts/eci/v2/v224_annalign.py align): one array task per domain x model.
# CPU only; stages the annotated rows of the stored codes_max into RAM (no re-encoding).
#   sbatch scripts/eci/v2/v224_annalign.sh      (then, light: python scripts/eci/v2/v224_annalign.py contrast)
#SBATCH --job-name=v224_annalign
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v224_annalign/logs/%x_%A_%a.out
#SBATCH --time=06:00:00
#SBATCH --partition=defaultp
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=110G
#SBATCH --array=0-3
#SBATCH --exclude=eta295,eta296
module load conda
conda activate crl
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
set -euo pipefail
cd /nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
DOMS=(mice mice ants ants); MODS=(v1 v2 v1 v2)
i=${SLURM_ARRAY_TASK_ID:-0}
export V224_TAG=${DOMS[$i]}_${MODS[$i]}
python -u scripts/eci/v2/v224_annalign.py align --dom ${DOMS[$i]} --models ${MODS[$i]}
echo "done $(date -Is)"
