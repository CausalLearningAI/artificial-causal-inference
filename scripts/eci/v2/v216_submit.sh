#!/bin/bash
# v2.16 chain: one GPU job per benchmark (stage, [T1], train VPk16 x3, codes) -> score512 per key -> R1 + paired bootstrap per
# benchmark -> report. Resources = what the 2026-12-16 jobs ran with (visualize: gpu148 had 58 GB unallocated, gpu146 shared).
# usage: bash scripts/eci/v2/v216_submit.sh
set -euo pipefail
cd /nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
S=scripts/eci/v2
sb() { sbatch --parsable "$@"; }
gpu() { case $1 in cal) echo "--gres=gpu:2 -c 18 --mem 185G";; mab) echo "--gres=gpu:2 -c 20 --mem 50G";; crim) echo "--gres=gpu:2 -c 20 --mem 100G";; esac; }
res() { case $1 in cal) echo "-c 8 --mem 64G -t 02:00:00";; mab) echo "-c 32 --mem 160G -t 05:00:00";; crim) echo "-c 32 --mem 200G -t 06:00:00";; esac; }
R1S=""
for d in cal mab crim; do
  g=$(sb -J v216gpu_$d $(gpu $d) $S/v216_gpu.sh $d)
  sc=""
  for s in 3001 3002 3003; do
    sc="$sc:$(sb -J v216score_${d}_s$s $(res $d) --dependency=afterok:$g $S/v216_cpu.sh v216_bench.py score --dom $d --key VPk16_s$s)"
  done
  r=$(sb -J v216r1_$d $(res $d) --dependency=afterok$sc $S/v216_cpu.sh v216_bench.py r1 --dom $d)
  R1S="$R1S:$r"
  echo "$d gpu $g scores ${sc#:} r1 $r"
done
echo "report $(sb -J v216report -c 2 --mem 8G -t 00:20:00 --dependency=afterany$R1S $S/v216_cpu.sh v216_bench.py report)"
