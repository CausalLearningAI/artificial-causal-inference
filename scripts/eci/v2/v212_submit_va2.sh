#!/bin/bash
# v2.12 Amendment 2: VA2 / VA2_excess / partial for score files written before the amendment (budget 512) and for the
# original 4,096 scores (budget 4096). Later score512 jobs write the budget-512 file inline.
# usage: bash v212_submit_va2.sh   (dependencies on the running score512 jobs and the HELD original-rule score jobs are
# hard-coded below from logs/submit.txt)
set -euo pipefail
cd /nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
S=scripts/eci/v2; C=$S/v212_cpu.sh
sb() { sbatch --parsable "$@"; }
res() { case $1 in cal) echo "-c 4 --mem 48G";; mab) echo "-c 4 --mem 96G";; crim) echo "-c 4 --mem 160G";; esac; }
P=none,mean3,mean5,mean11,mean21,max3,max5,max11,max21
declare -A NF
for d in cal mab crim; do NF[$d]=$(sb -J v212nfg_$d -c 2 --mem 16G -t 02:00:00 $C v212_bench.py nfg --dom $d); done
echo "nfg cal ${NF[cal]} mab ${NF[mab]} crim ${NF[crim]}"
declare -A S512=([mab_3001]=5560597 [mab_3002]=5560598 [mab_3003]=5560599 [crim_3001]=5560612 [crim_3002]=5560613 [crim_3003]=5560614)
for d in cal mab crim; do
  echo -n "$d base va2 512 / 4096: "
  for s in 3001 3002 3003; do
    dep=afterok:${NF[$d]}; [ $d != cal ] && dep=$dep:${S512[${d}_$s]}
    echo -n "$(sb -J v212va2_512_${d}_PREDk16_s$s $(res $d) -t 06:00:00 --dependency=$dep $C v212_bench.py va2 --dom $d --key PREDk16_s$s --budget 512 --pools $P) "
    echo -n "$(sb -J v212va2_4096_${d}_PREDk16_s$s $(res $d) -t 08:00:00 --dependency=afterok:${NF[$d]} $C v212_bench.py va2 --dom $d --key PREDk16_s$s --budget 4096 --pools $P) "
  done; echo
done
echo -n "cal trained va2 512 / 4096: "
for arm in PB TSr03 TSr10 TSr30; do for s in 3001 3002 3003; do
  for b in 512 4096; do echo -n "$(sb -J v212va2_${b}_cal_${arm}_s$s $(res cal) -t 02:00:00 --dependency=afterok:${NF[cal]} $C v212_bench.py va2 --dom cal --key ${arm}_s$s --budget $b --pools none) "; done
done; done; echo
# budget 4096 for the MABe22 / CRIM13 trained arms: after the HELD original-rule score jobs (released by the orchestrator)
declare -A ORIG=([mab]=5538147 [crim]=5538160)
for d in mab crim; do
  echo -n "$d trained va2 4096 (after held original-rule scores): "
  j=${ORIG[$d]}
  for arm in PB TSr03 TSr10 TSr30; do for s in 3001 3002 3003; do
    echo -n "$(sb -J v212va2_4096_${d}_${arm}_s$s $(res $d) -t 04:00:00 --dependency=afterok:${NF[$d]}:$j $C v212_bench.py va2 --dom $d --key ${arm}_s$s --budget 4096 --pools none) "
    j=$((j + 1))
  done; done; echo
done
