#!/bin/bash
# v2.11 full chain (v211_prereg.md). Stage A (run first): bash v211_submit.sh A  -> setup + unit tests + identity / speed check.
# Stage B (after reading the identity job's steps/s): ME_SEEDS="2901 2902 2903" ME_TIME=HH:MM:SS bash v211_submit.sh B <idjob>
#   -> training (mice ISAE s2901-2906 + ISAE-ME, ants ISAE s2901-2906) -> codes (CPU array) -> merge -> per model cache + fwdcheck
#   -> sgap; stability per arm; cache cleanup per model after its sgap + stability; summary.
set -euo pipefail
cd /nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
S=scripts/eci/v2; G=$S/v211_gpu.sh; C=$S/v211_cpu.sh
sb() { sbatch --parsable "$@"; }
cf() { local a=$1; shift; local o=""; for s in "$@"; do o="$o,$a:$s"; done; echo ${o#,}; }
ks() { local a=$1; shift; local o=""; for s in "$@"; do o="$o,${a}_s$s"; done; echo ${o#,}; }
SEEDS="2901 2902 2903 2904 2905 2906"
if [ "$1" == A ]; then
  SU=$(sb -J v211setup -c 2 --mem 8G -t 00:20:00 $C v211_eval.py setup)
  ID=$(sb -J v211id -t 01:00:00 $G v211_train.py train --dom mice --cfgs PREDk16:2901,ISAE:2901,ISAEME:2901 --max_steps 5001 --hist_every 1000 --idcheck --tag idcheck)
  echo "setup $SU idcheck $ID"; exit 0
fi
ID=$2; ME_SEEDS=${ME_SEEDS:-"2901 2902 2903"}; ME_TIME=${ME_TIME:-12:00:00}
TM1=$(sb -J v211train_mice_ISAE -t 10:00:00 --dependency=afterok:$ID $G v211_train.py train --dom mice --cfgs $(cf ISAE $SEEDS) --hist_every 2000)
TM2=$(sb -J v211train_mice_ISAEME -t $ME_TIME --dependency=afterok:$ID $G v211_train.py train --dom mice --cfgs $(cf ISAEME $ME_SEEDS) --hist_every 2000)
TA=$(sb -J v211train_ants_ISAE -t 04:00:00 --dependency=afterok:$ID $G v211_train.py train --dom ants --cfgs $(cf ISAE $SEEDS) --hist_every 1000)
echo "train mice ISAE $TM1 mice ISAEME $TM2 ants ISAE $TA"
SG=""
for dom in mice ants; do
  if [ $dom == mice ]; then NT=72; DEP=$TM1:$TM2; SGM="-c 16 --mem 180G -t 04:00:00"; KEYS=$(ks ISAE $SEEDS),$(ks ISAEME $ME_SEEDS)
  else NT=48; DEP=$TA; SGM="-c 16 --mem 64G -t 01:00:00"; KEYS=$(ks ISAE $SEEDS); fi
  CO=$(sb -J v211codes_$dom --array=0-$((NT-1)) -c 8 --mem 64G -t 06:00:00 --dependency=afterok:$DEP $C v211_eval.py codes --dom $dom --task @TASK@ --ntask $NT --keys $KEYS)
  ME=$(sb -J v211merge_$dom -c 4 --mem 160G -t 03:00:00 --dependency=afterok:$CO $C v211_eval.py merge --dom $dom --ntask $NT --keys $KEYS)
  echo "$dom codes $CO merge $ME"
  declare -A STB
  for arm in ISAE ISAEME; do
    [ $dom == ants ] && [ $arm == ISAEME ] && continue
    if [ $arm == ISAE ] && [ $dom == mice ]; then TD=$TM1; AS=$SEEDS; elif [ $dom == mice ]; then TD=$TM2; AS=$ME_SEEDS; else TD=$TA; AS=$SEEDS; fi
    STB[$arm]=$(sb -J v211stab_${dom}_$arm -c 16 --mem 64G -t 02:00:00 --dependency=afterok:$TD $C v211_stab.py stab --dom $dom --keys $(ks $arm $AS) --tag $arm)
    SG="$SG:${STB[$arm]}"; echo "$dom stab $arm ${STB[$arm]}"
  done
  for k in ${KEYS//,/ }; do
    arm=${k%_s*}
    P=$(DOM=$dom KEY=$k sb --export=ALL -J v211post_${dom}_$k --dependency=afterok:$ME $S/v211_post.sh)
    Q=$(sb -J v211sgap_${dom}_$k $SGM --dependency=afterok:$P $C v211_sgap.py $dom --key $k)
    CL=$(sb -J v211clean_${dom}_$k -c 1 --mem 2G -t 00:10:00 --dependency=afterok:$Q:${STB[$arm]} $C v211_clean.py --dom $dom --key $k)
    SG="$SG:$Q"; echo -n "$k post $P sgap $Q clean $CL; "
  done; echo
done
SM=$(sb -J v211summary -c 2 --mem 8G -t 00:30:00 --dependency=afterok$SG $C v211_summary.py)
echo "summary $SM"
