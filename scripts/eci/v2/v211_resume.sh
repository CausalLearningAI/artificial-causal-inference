#!/bin/bash
# v2.11 resume (2026-12-14): codes tasks mice 5,6,7 and ants 42,43,44 failed with FileNotFoundError on sae_theta.pt
# (files exist; both failures were on node delta214 right after training -> stale BeeGFS metadata, not a code bug).
# Re-runs ONLY those tasks (same command lines / resources as v211_submit.sh stage B) and re-chains merge/post/sgap/clean/summary.
# Stability jobs already COMPLETED (mice ISAE 3517231, mice ISAEME 3517232, ants ISAE 3517262) -> no dependency on them.
set -euo pipefail
cd /nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
S=scripts/eci/v2; C=$S/v211_cpu.sh
sb() { sbatch --parsable "$@"; }
ks() { local a=$1; shift; local o=""; for s in "$@"; do o="$o,${a}_s$s"; done; echo ${o#,}; }
# cancel the stuck (never satisfiable) v2.11 downstream jobs of the original chain
squeue -u $USER -h -t PD -o "%i %j" | awk '$2 ~ /^v211(merge|post|sgap|clean|summary)/ {print $1}' | xargs -r scancel
SEEDS="2901 2902 2903 2904 2905 2906"; ME_SEEDS="2901 2902 2903"
# (stab dependency dropped: those jobs are COMPLETED and purged from slurmctld, so afterok on them is rejected)
EXC="--exclude=delta214,eta310,eta380"
SG=""
for dom in mice ants; do
  if [ $dom == mice ]; then NT=72; FAIL=5,6,7; SGM="-c 16 --mem 180G -t 04:00:00"; KEYS=$(ks ISAE $SEEDS),$(ks ISAEME $ME_SEEDS)
  else NT=48; FAIL=42,43,44; SGM="-c 16 --mem 64G -t 01:00:00"; KEYS=$(ks ISAE $SEEDS); fi
  CO=$(sb -J v211codes_$dom --array=$FAIL -c 8 --mem 64G -t 06:00:00 $EXC $C v211_eval.py codes --dom $dom --task @TASK@ --ntask $NT --keys $KEYS)
  ME=$(sb -J v211merge_$dom -c 4 --mem 160G -t 03:00:00 --dependency=afterok:$CO $C v211_eval.py merge --dom $dom --ntask $NT --keys $KEYS)
  echo "$dom codes $CO merge $ME"
  for k in ${KEYS//,/ }; do
    arm=${k%_s*}
    P=$(DOM=$dom KEY=$k sb --export=ALL -J v211post_${dom}_$k --dependency=afterok:$ME $S/v211_post.sh)
    Q=$(sb -J v211sgap_${dom}_$k $SGM --dependency=afterok:$P $C v211_sgap.py $dom --key $k)
    CL=$(sb -J v211clean_${dom}_$k -c 1 --mem 2G -t 00:10:00 --dependency=afterok:$Q $C v211_clean.py --dom $dom --key $k)
    SG="$SG:$Q"; echo -n "$k post $P sgap $Q clean $CL; "
  done; echo
done
SM=$(sb -J v211summary -c 2 --mem 8G -t 00:30:00 --dependency=afterok$SG $C v211_summary.py)
echo "summary $SM"
