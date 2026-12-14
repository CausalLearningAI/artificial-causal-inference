#!/bin/bash
# v2.12 resubmission with staged stores (BeeGFS ~4 MB/s per stream): one 4-GPU job per benchmark trains PB, TSr03, TSr10,
# TSr30 (3 seeds each) and extracts their codes from a /localhome copy; then 3 score jobs per (benchmark, arm).
# usage: bash v212_submit_stage.sh <training identity job id> <codes identity job id>
set -euo pipefail
cd /nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
S=scripts/eci/v2
ID=$1; CID=$2
sb() { sbatch --parsable "$@"; }
res() { case $1 in cal) echo "-c 8 --mem 64G -t 02:00:00";; mab) echo "-c 32 --mem 160G -t 05:00:00";; crim) echo "-c 32 --mem 200G -t 08:00:00";; esac; }
for d in cal mab crim; do
  j=$(sb -J v212stage_$d --gres=gpu:4 --dependency=afterok:$ID:$CID $S/v212_gpu_stage.sh $d PB TSr03 TSr10 TSr30)
  echo -n "$d stage $j scores "
  for arm in PB TSr03 TSr10 TSr30; do
    for s in 3001 3002 3003; do
      echo -n "$(sb -J v212score_${d}_${arm}_s$s $(res $d) --dependency=afterok:$j $S/v212_cpu.sh v212_bench.py score --dom $d --key ${arm}_s$s --pool none) "
    done
  done; echo
done
