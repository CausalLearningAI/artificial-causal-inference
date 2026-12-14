#!/bin/bash
# v2.12 Amendment 1 scoring (latents 0-511 + VA): smoke job (cal PREDk16_s3001, pool none) -> per (benchmark, PREDk16 seed)
# one job scoring pool none + the 8 readout pools from ONE read of the codes; per (benchmark, trained arm, seed) one job
# after that benchmark's staged job.  usage: bash v212_submit_512.sh <stage cal> <stage mab> <stage crim>
set -euo pipefail
cd /nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
S=scripts/eci/v2; C=$S/v212_cpu.sh
declare -A ST=([cal]=$1 [mab]=$2 [crim]=$3)
sb() { sbatch --parsable "$@"; }
res() { case $1 in cal) echo "-c 16 --mem 64G";; mab) echo "-c 32 --mem 128G";; crim) echo "-c 32 --mem 160G";; esac; }
SM=$(sb -J v212s512_smoke $(res cal) -t 01:00:00 $C v212_bench.py score512 --dom cal --key PREDk16_s3001 --pools none)
echo "smoke $SM"
for d in cal mab crim; do
  echo -n "$d base+R: "
  for s in 3001 3002 3003; do
    echo -n "$(sb -J v212s512_${d}_PREDk16_s$s $(res $d) -t 10:00:00 --dependency=afterok:$SM $C v212_bench.py score512 --dom $d --key PREDk16_s$s \
      --pools none,mean3,mean5,mean11,mean21,max3,max5,max11,max21) "
  done
  echo -n "| trained: "
  for arm in PB TSr03 TSr10 TSr30; do
    for s in 3001 3002 3003; do
      echo -n "$(sb -J v212s512_${d}_${arm}_s$s $(res $d) -t 04:00:00 --dependency=afterok:$SM:${ST[$d]} $C v212_bench.py score512 --dom $d --key ${arm}_s$s --pools none) "
    done
  done; echo
done
