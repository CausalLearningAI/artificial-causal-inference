#!/bin/bash
# ECI v2.23 explorer build (presentation only), submitted from a login node (only sbatch here):
#   bash scripts/eci/v2/v223_build.sh   -> results/vision/eci_atlas_v223/site, then atlas/draft_v223_explorer (no publish)
# = the v2.22 build (scripts/eci/v2/v222_build.sh, same env, same search outputs) with ATLAS_CROP_WHOLE=1: the frozen-v2
# mice / ants clip pages also hold whole-frame copies of their cropped top clips (the page's Zoom switch). Only the
# v2f mice / ants render + dump and the assemble are re-run; every other build of v2.22 is copied (build/) or linked
# (res/) read-only. Then the page layers (v222_page.py, v223_page.py), the draft, the explorer check and the browser test.
set -euo pipefail
cd /nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
O=results/vision/eci_atlas_v223
V=results/vision/eci_atlas_v222
BEE=/mnt/beegfs/locatgrp/shared/rcadei/eci_atlas_v222
mkdir -p $O/logs
export ATLAS_V2F=1 ATLAS_OUT=$O ATLAS_V2F_NES=results/vision/eci_v220/nes ATLAS_V1_NES=results/vision/eci_v220/nes \
  ATLAS_V222_RULES=results/vision/eci_v222/rules ATLAS_V1_WINDOW=full ATLAS_ALIGN=results/vision/eci_atlas_v2f/align \
  ATLAS_V2F_MASS=/mnt/beegfs/locatgrp/shared/rcadei/eci_v222/mass ATLAS_V2F_CROP=mice:320:224,ants:320:320 \
  ATLAS_CROP_LENGTHS=frame,1s ATLAS_CROP_MASSFRAC=0.8 ATLAS_OUTLINE_ACTIVE=1 ATLAS_CROP_WHOLE=1
SB="sbatch --parsable --export=ALL --exclude=eta295,eta296"
B=scripts/eci/build_atlas_v37.sh
LOG="--output=$O/logs/%x_%j.out"
COMMIT=$(git rev-parse HEAD)
setup=$($SB -J v223_setup $LOG -c 2 --mem 4G -t 00:30:00 --wrap "set -e; cd $PWD; mkdir -p $O/res $O/build; \
  cp -a $V/build/. $O/build/; \
  for r in online_ants online_frogs online_mice v2f_frogs_raw v2f_frogs_tad_raw; do ln -sfn \$(readlink -f $V/res/\$r) $O/res/\$r; done; \
  for r in v2f_mice_raw v2f_ants_raw; do rsync -a $V/res/\$r/ $O/res/\$r/; done; rsync -a $V/webm/ $O/webm/; echo setup done")
rend=""
for d in mice ants; do
  r=$(ARGS="--dom v2f_$d --model new --variant raw --steps arena,render,dump --pack-mb 9" $SB --dependency=afterok:$setup -J v223_render_$d $LOG $B)
  rend="$rend:$r"
done
as=$(ARGS="--steps assemble --asset-map $PWD/atlas/asset_map.json" $SB --dependency=afterok$rend -J v223_assemble $LOG $B)
fin=$(ATLAS_COMMIT=$COMMIT MODE=page $SB --dependency=afterok:$as $LOG scripts/eci/v2/v223_finish.sh)
tst=$(MODE=test $SB --dependency=afterok:$fin -t 01:30:00 $LOG scripts/eci/v2/v223_finish.sh)
echo "setup $setup render $rend assemble $as finish $fin test $tst"
