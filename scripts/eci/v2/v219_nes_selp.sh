#!/bin/bash
# ECI v2.19 amendment A1: NES (v1 settings, primary setting only, mean activation) with the scale-free pick rule
# --select p, for v1 (fg448al) and the frozen v2 (PREDk16_s2901), mice. The runners' per-video summary caches are copied
# in (no codes re-read). Output results/vision/eci_v219/nes_selp/<sae>/.
#SBATCH --job-name=v219_selp
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v219/logs/%x_%j.out
#SBATCH --time=03:00:00
#SBATCH --partition=defaultp
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --exclude=eta296,eta310,eta380
module load conda
conda activate crl
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1 OMP_NUM_THREADS=8
set -euo pipefail
R=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
cd $R
O=$R/results/vision/eci_v219/nes_selp
for spec in "matryoshka_btk_1024_k16_fg448al_s0 $R/dataset/mice/v1/eci/codes $R/results/vision/mice/eci/nes 256,1024" \
            "v2tmp_PREDk16_s2901 /mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_nes/mice/nes_codes $R/results/vision/eci_v2_nes/mice/nes 256,4096"; do
  set -- $spec
  mkdir -p $O/$1/_cache
  cp -n $3/$1/_cache/video_summaries_max.npz $O/$1/_cache/
  python -u scripts/eci/run_nes.py --domain mice --sae $1 --codes-root $2 --out-root $O --nuisance none --select p \
    --prefixes $4 --primary-pooling max --poolings max --skip-frame --primary-only
done
echo done
