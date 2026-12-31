#!/bin/bash
# ECI v2.31 Step 2: Render clips, patch heatmaps, arena maps, and neuron cards for all p4096 discoveries (mice & ants).
# Reuses exact v222_build.sh pipeline (CPU only, ~15 min wall-clock) into results/vision/eci_atlas_v231.
set -euo pipefail
cd /nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
O=results/vision/eci_atlas_v231
BEE=/mnt/beegfs/locatgrp/shared/rcadei/eci_atlas_v231
mkdir -p $O/logs $BEE/mice $BEE/ants
for d in mice ants; do
  for f in /mnt/beegfs/locatgrp/shared/rcadei/eci_atlas_v220/$d/arena_t*.npz; do
    ln -sfn "$f" "$BEE/$d/$(basename "$f")"
  done
done

export ATLAS_V2F=1 ATLAS_OUT=$O ATLAS_V2F_NES=results/vision/eci_v220/nes ATLAS_V1_NES=results/vision/eci_v220/nes \
  ATLAS_V222_RULES=results/vision/eci_v222/rules ATLAS_V1_WINDOW=full ATLAS_ALIGN=results/vision/eci_atlas_v2f/align \
  ATLAS_V2F_CROP=mice:320:224,ants:320:320 ATLAS_CROP_LENGTHS=frame,1s ATLAS_CROP_MASSFRAC=0.8 \
  ATLAS_OUTLINE_ACTIVE=1 ATLAS_CROP_WHOLE=1 \
  ATLAS_EXTRA_NEURONS=$PWD/results/vision/eci_atlas_v231/extra_neurons.json

SB="sbatch --parsable --export=ALL --exclude=eta295,eta296,eta310,eta380"
B=scripts/eci/build_atlas_v37.sh
LOG="--output=$O/logs/%x_%j.out"

dm=$(ARGS="--dom v2f_mice --model new --variant raw --steps prep,data" $SB -J v231_data_mice $LOG $B)
da=$(ARGS="--dom v2f_ants --model new --variant raw --steps prep,data" $SB -J v231_data_ants $LOG $B)

rend=""
for d in mice ants; do
  if [ "$d" = mice ]; then K=PREDk16_s2901; dep=$dm; else K=PREDk16_s2903; dep=$da; fi
  W=$O/res/v2f_${d}_raw/v2tmp_$K/_cache/explorer
  h=$(STEP=heat DOM=$d KEY=$K PICKS=$W/picks.json NTASK=8 OUTD=$BEE/$d $SB --dependency=afterok:$dep --array=0-7 -J v231_heat_$d --output=$O/logs/%x_%A_%a.out scripts/eci/v2/v2f_heat.sh)
  m=$(STEP=merge DOM=$d KEY=$K PICKS=$W/picks.json NTASK=8 OUTD=$BEE/$d WORK=$W $SB --dependency=afterok:$h -J v231_merge_$d $LOG scripts/eci/v2/v2f_heat.sh)
  r=$(ARGS="--dom v2f_$d --model new --variant raw --steps arena,render,dump --pack-mb 9" $SB --dependency=afterok:$m -J v231_render_$d $LOG $B)
  rend="${rend}:${r}"
done
echo "RENDER_DEPS=${rend#:}"
