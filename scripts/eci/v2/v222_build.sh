#!/bin/bash
# ECI v2.22 explorer build chain (scripts/eci/v2/v222_prereg.md), submitted from a login node (only sbatch here):
#   bash scripts/eci/v2/v222_build.sh            -> results/vision/eci_atlas_v222/site (then v222_page.py, v2f_explorer_page.py)
# Same steps as the v2.20 build (results/vision/eci_atlas_v220/logs) with the v2.22 rules / window / clip options.
set -euo pipefail
cd /nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
O=results/vision/eci_atlas_v222
BEE=/mnt/beegfs/locatgrp/shared/rcadei/eci_atlas_v222
mkdir -p $O/logs $BEE/mice $BEE/ants
for d in mice ants; do for f in /mnt/beegfs/locatgrp/shared/rcadei/eci_atlas_v220/$d/arena_t*.npz; do ln -sfn $f $BEE/$d/$(basename $f); done; done
export ATLAS_V2F=1 ATLAS_OUT=$O ATLAS_V2F_NES=results/vision/eci_v220/nes ATLAS_V1_NES=results/vision/eci_v220/nes \
  ATLAS_V222_RULES=results/vision/eci_v222/rules ATLAS_V1_WINDOW=full ATLAS_ALIGN=results/vision/eci_atlas_v2f/align \
  ATLAS_V2F_MASS=/mnt/beegfs/locatgrp/shared/rcadei/eci_v222/mass ATLAS_V2F_CROP=mice:320:224,ants:320:320 \
  ATLAS_CROP_LENGTHS=frame,1s ATLAS_CROP_MASSFRAC=0.8 ATLAS_OUTLINE_ACTIVE=1
SB="sbatch --parsable --export=ALL --exclude=eta295,eta296"
B=scripts/eci/build_atlas_v37.sh
LOG="--output=$O/logs/%x_%j.out"
dm=$(ARGS="--dom v2f_mice --model new --variant raw --steps prep,data" $SB -J v222_data_mice $LOG $B)
da=$(ARGS="--dom v2f_ants --model new --variant raw --steps prep,data" $SB -J v222_data_ants $LOG $B)
fr=$(ARGS="--dom v2f_frogs --model new --variant raw --steps noclip" $SB -J v222_frogs $LOG $B)
td=$(ARGS="--dom v2f_frogs_tad --model new --variant raw --steps tad" $SB -J v222_tad $LOG $B)
on=""
for d in mice ants frogs; do on="$on:$(ARGS="--dom $d --model online --steps prep,dump" $SB -J v222_online_$d $LOG $B)"; done
rend=""
for d in mice ants; do
  if [ $d = mice ]; then K=PREDk16_s2901; dep=$dm; else K=PREDk16_s2903; dep=$da; fi
  W=$O/res/v2f_${d}_raw/v2tmp_$K/_cache/explorer
  h=$(STEP=heat DOM=$d KEY=$K PICKS=$W/picks.json NTASK=8 OUTD=$BEE/$d $SB --dependency=afterok:$dep --array=0-7 -J v222_heat_$d --output=$O/logs/%x_%A_%a.out scripts/eci/v2/v2f_heat.sh)
  m=$(STEP=merge DOM=$d KEY=$K PICKS=$W/picks.json NTASK=8 OUTD=$BEE/$d WORK=$W $SB --dependency=afterok:$h -J v222_merge_$d $LOG scripts/eci/v2/v2f_heat.sh)
  r=$(ARGS="--dom v2f_$d --model new --variant raw --steps arena,render,dump --pack-mb 9" $SB --dependency=afterok:$m -J v222_render_$d $LOG $B)
  rend="$rend:$r"
done
as=$(ARGS="--steps assemble --asset-map $PWD/atlas/asset_map.json" $SB --dependency=afterok$rend:$fr:$td$on -J v222_assemble $LOG $B)
echo "data $dm $da frogs $fr tad $td online $on render $rend assemble $as"
