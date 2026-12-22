#!/bin/bash
# ECI v2.25 full public-benchmark chain:
#   - 3 parallel GPU jobs (cal, mab, crim): T0/T1 + train CBAL & CTX (3 seeds each) + T2 + encode codes512 (max & mean)
#   - CPU budget-256 scoring for PREDk16 (from stored v2.10 codes, starts immediately!), CBAL, and CTX
#   - CPU R0/R1 + paired video bootstrap per benchmark (budget 256 primary; also budget 512 + mean-pool secondary)
#   - Final pre-registered report
set -euo pipefail
cd /nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
mkdir -p results/vision/eci_v225/logs
S=scripts/eci/v2
sb() { sbatch --parsable "$@"; }
gpu_res() {
  case $1 in
    cal)  echo "--gres=gpu:3 -c 18 --mem 120G";;
    mab)  echo "--gres=gpu:3 -c 18 --mem 100G";;
    crim) echo "--gres=gpu:3 -c 20 --mem 140G";;
  esac
}
cpu_res() {
  case $1 in
    cal)  echo "-c 8 --mem 48G -t 01:30:00";;
    mab)  echo "-c 24 --mem 120G -t 04:00:00";;
    crim) echo "-c 24 --mem 150G -t 04:00:00";;
  esac
}

# T3 scorer identity check on cal PREDk16 at budget 512 vs stored v2.12t
t3s=$(sb -J v225_T3_sc512_cal $(cpu_res cal) $S/v225_cpu.sh v225_bench.py score --dom cal --arm PREDk16 --budget 512 --pool max)
t3r=$(sb -J v225_T3_r1_cal $(cpu_res cal) --dependency=afterok:$t3s $S/v225_cpu.sh v225_bench.py r1 --dom cal --budget 512 --pool max --arms PREDk16)
echo "T3 cal b512: sc=$t3s r1=$t3r"

R1_256=""
for d in cal mab crim; do
  g=$(sb -J v225gpu_$d $(gpu_res $d) $S/v225_gpu.sh $d)
  # PREDk16 budget-256 score uses existing v2.10 codes, can run immediately!
  sp=$(sb -J v225sc256_${d}_PREDk16 $(cpu_res $d) $S/v225_cpu.sh v225_bench.py score --dom $d --arm PREDk16 --budget 256 --pool max)
  sc1=$(sb -J v225sc256_${d}_CBAL $(cpu_res $d) --dependency=afterok:$g $S/v225_cpu.sh v225_bench.py score --dom $d --arm CBAL --budget 256 --pool max)
  sc2=$(sb -J v225sc256_${d}_CTX $(cpu_res $d) --dependency=afterok:$g $S/v225_cpu.sh v225_bench.py score --dom $d --arm CTX --budget 256 --pool max)
  r256=$(sb -J v225r1_256_$d $(cpu_res $d) --dependency=afterok:$sp:$sc1:$sc2 $S/v225_cpu.sh v225_bench.py r1 --dom $d --budget 256 --pool max --arms PREDk16,CBAL,CTX)
  R1_256="$R1_256:$r256"
  echo "$d: gpu=$g sc_pred=$sp sc_cbal=$sc1 sc_ctx=$sc2 r1_256=$r256"
done
rep=$(sb -J v225report -c 2 --mem 8G -t 00:20:00 --dependency=afterany$R1_256 $S/v225_cpu.sh v225_bench.py report --budget 256 --pool max)
echo "report_256=$rep"
