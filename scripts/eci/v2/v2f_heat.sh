#!/bin/bash
#
# Frozen v2 explorer heat / arena maps (scripts/eci/v2/v2f_heat.py), one array task per video shard. CPU only.
#   STEP=heat|arena DOM=mice KEY=PREDk16_s2901 PICKS=<picks.json> NTASK=8 sbatch --array=0-7 scripts/eci/v2/v2f_heat.sh
#   STEP=merge DOM=mice KEY=... PICKS=... NTASK=8 WORK=<build work dir> sbatch scripts/eci/v2/v2f_heat.sh
# Outputs (shards, check.json): /mnt/beegfs/locatgrp/shared/rcadei/eci_atlas_v2f/<dom>/
#SBATCH --job-name=v2f_heat
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_atlas_v2f/logs/%x_%A_%a.out
#SBATCH --time=06:00:00
#SBATCH --partition=defaultp
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --exclude=eta296
module load conda
conda activate crl
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
set -euo pipefail
cd /nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
OUTD=${OUTD:-/mnt/beegfs/locatgrp/shared/rcadei/eci_atlas_v2f/${DOM:?}}  # ECI v2.20: OUTD=<dir> (another build)
mkdir -p $OUTD
echo "host $(hostname) step ${STEP:?} dom $DOM key ${KEY:?} task ${SLURM_ARRAY_TASK_ID:-0}/${NTASK:?} (CPU only, no GPU used) $(date -Is)"
python -u scripts/eci/v2/v2f_heat.py $STEP --dom $DOM --key $KEY --picks "${PICKS:-}" --task ${SLURM_ARRAY_TASK_ID:-0} \
  --ntask $NTASK --out $OUTD --work "${WORK:-}" --block ${BLOCK:-20} --every ${EVERY:-2250}
echo "done $(date -Is)"
