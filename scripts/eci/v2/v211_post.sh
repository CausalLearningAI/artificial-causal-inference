#!/bin/bash
# v2.11 per-model scoring chain: DOM=mice KEY=ISAE_s2901 sbatch v211_post.sh -> cache (edge mode, HMM P(on) of all 8,192 split channels), fwdcheck
#SBATCH --partition=defaultp
#SBATCH --exclude=eta310,eta380
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=06:00:00
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v2_11/logs/%x_%j.out
set -euo pipefail
export NUMBA_NUM_THREADS=$SLURM_CPUS_PER_TASK OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
R=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/scripts/eci/v2/v22_run.sh
bash $R v211_eval.py cache --dom $DOM --key $KEY
bash $R v211_eval.py fwdcheck --dom $DOM --key $KEY
