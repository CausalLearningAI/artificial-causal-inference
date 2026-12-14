#!/bin/bash
# v2.12 chain (v212_prereg.md): identities -> trained arms (PB, TSr03/10/30) x (cal, mab, crim) -> codes -> scores;
# readout-only R arms (8 pools x 9 PREDk16 dictionaries) scored as soon as the scorer identity passes.  usage: bash v212_submit.sh
set -euo pipefail
cd /nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
S=scripts/eci/v2
G="$S/v212_gpu.sh"; C="$S/v212_cpu.sh"
sb() { sbatch --parsable "$@"; }
res() { case $1 in cal) echo "-c 8 --mem 64G -t 02:00:00";; mab) echo "-c 32 --mem 160G -t 05:00:00";; crim) echo "-c 32 --mem 200G -t 08:00:00";; esac; }
ID=$(sb -J v212id -t 00:40:00 $G v212_train.py train --dom cal --arm PREDk16 --seeds 3001 --max_steps 5001 --idcheck --tag idcheck)
CID=$(sb -J v212codesid -t 00:30:00 $G v212_bench.py codes --dom cal --idcheck)
SID=$(sb -J v212scoreid $(res cal) $C v212_bench.py score --dom cal --key PREDk16_s3001 --pool none)
echo "identity train $ID codes $CID scorer $SID"
for d in cal mab crim; do
  for p in mean3 mean5 mean11 mean21 max3 max5 max11 max21; do
    for s in 3001 3002 3003; do
      j=$(sb -J v212R_${d}_${p}_s$s $(res $d) --dependency=afterok:$SID $C v212_bench.py score --dom $d --key PREDk16_s$s --pool $p)
      echo -n "$j "
    done
  done
done; echo " <- R scores"
for d in cal mab crim; do
  for arm in PB TSr03 TSr10 TSr30; do
    t=$(sb -J v212train_${d}_$arm -t 05:00:00 --dependency=afterok:$ID $G v212_train.py train --dom $d --arm $arm)
    c=$(sb -J v212codes_${d}_$arm -t 03:00:00 --dependency=afterok:$t:$CID $G v212_bench.py codes --dom $d --arm $arm)
    echo -n "$d $arm train $t codes $c scores "
    for s in 3001 3002 3003; do
      echo -n "$(sb -J v212score_${d}_${arm}_s$s $(res $d) --dependency=afterok:$c:$SID $C v212_bench.py score --dom $d --key ${arm}_s$s --pool none) "
    done; echo
  done
done
