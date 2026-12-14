#!/bin/bash
# ECI v2.12d (discoveries): the whole chain for ONE pair of v2 dictionaries (mice + ants), submitted in one go.
#   codes (v212d_codes.py, CPU array) -> layout -> NES mean / bouts / latency (v212d_nes.sh, 3 parallel jobs per domain)
#   -> NESS -> mice odour difference-in-differences (v212d_odour_did.py) -> collect (v212d_collect.py).
# Sheets and the proposal text are NOT automatic: sheets need the version's sheet support (v28_sheets.py --ver 26/27/29;
# frogs: v212d_frog_sheets.py), and every by-eye name / interpretation must be redone by a person for a new dictionary
# (v212d_proposal.py prints references whose neuron is no longer selected).
# Usage (login node; submits only):
#   MICE_KEY=PREDk16_s2901 ANTS_KEY=PREDk_s2703 bash scripts/eci/v2/v212d_submit.sh                  (frozen v2.9 / v2.7)
#   MICE_KEY=ISAE_s2901 ANTS_KEY=ISAE_s2901 EVAL_MODULE=v211_eval \
#     MICE_SAE_SRC=/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_11/mice/sae \
#     ANTS_SAE_SRC=/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_11/ants/sae PREFIXES=8192 bash scripts/eci/v2/v212d_submit.sh
# Existing codes (<BEE>/<dom>/nes_codes/v2tmp_<key>/DONE) and NES results are reused, not recomputed.
set -euo pipefail
REPO=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
cd $REPO
MICE_KEY=${MICE_KEY:?}; ANTS_KEY=${ANTS_KEY:?}
EVAL_MODULE=${EVAL_MODULE:-v29_eval}
BEEN=/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_nes
LOGD=$REPO/results/vision/eci_v212d/logs
mkdir -p $LOGD
EXCL=eta295,eta310,eta380
SB="sbatch --parsable --exclude=$EXCL"
declare -A NT=([mice]=108 [ants]=58) KEY=([mice]=$MICE_KEY [ants]=$ANTS_KEY) SRC=([mice]=${MICE_SAE_SRC:-} [ants]=${ANTS_SAE_SRC:-})
declare -A NESS_J
for dom in mice ants; do
  k=${KEY[$dom]}
  SA=""; [ -n "${SRC[$dom]}" ] && SA="--sae-src ${SRC[$dom]}"
  C="--dom $dom --key $k --eval-module $EVAL_MODULE $SA"
  DEP=""
  if [ ! -f $BEEN/$dom/nes_codes/v2tmp_$k/DONE ]; then
    [ -f $BEEN/$dom/codes/rows.parquet ] || { echo "missing $BEEN/$dom/codes/rows.parquet: run v212d_codes.py rows first"; exit 1; }
    CO=$($SB -J v212d_codes_$dom --array=0-$((NT[$dom] - 1)) -c 8 --mem 32G -t 04:00:00 -o $LOGD/%x_%A_%a.out \
         scripts/eci/v2/v2nes_cpu.sh v212d_codes.py codes $C --task @TASK@ --ntask ${NT[$dom]})
    LA=$($SB -J v212d_layout_$dom --dependency=afterok:$CO -c 4 --mem 48G -t 02:00:00 -o $LOGD/%x_%j.out \
         scripts/eci/v2/v2nes_cpu.sh v212d_codes.py layout $C --ntask ${NT[$dom]})
    DEP="--dependency=afterok:$LA"; echo "$dom codes $CO layout $LA"
  fi
  JS=""
  for s in mean bouts latency; do
    j=$($SB -J v212d_${s}_$dom $DEP --export=ALL,DOM=$dom,KEY=$k,STEPS=$s scripts/eci/v2/v212d_nes.sh)
    JS="$JS:$j"
  done
  NESS_J[$dom]=$($SB -J v212d_ness_$dom --dependency=afterok$JS --export=ALL,DOM=$dom,KEY=$k,STEPS=ness -t 04:00:00 scripts/eci/v2/v212d_nes.sh)
  echo "$dom NES $JS NESS ${NESS_J[$dom]}"
done
DID=$($SB -J v212d_did --dependency=afterok:${NESS_J[mice]} -c 4 --mem 32G -t 01:00:00 -o $LOGD/%x_%j.out \
      scripts/eci/v2/v2nes_cpu.sh v212d_odour_did.py --res results/vision/eci_v212d/mice/nes/v2tmp_$MICE_KEY)
COL=$($SB -J v212d_collect --dependency=afterok:$DID:${NESS_J[ants]} -c 2 --mem 8G -t 00:30:00 -o $LOGD/%x_%j.out \
      scripts/eci/v2/v2nes_cpu.sh v212d_collect.py --mice-key $MICE_KEY --ants-key $ANTS_KEY \
      --out results/vision/eci_v212d/runs/${MICE_KEY}__${ANTS_KEY})
echo "odour DiD $DID collect $COL -> results/vision/eci_v212d/runs/${MICE_KEY}__${ANTS_KEY}"
