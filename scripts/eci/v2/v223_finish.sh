#!/bin/bash
#SBATCH --job-name=v223_finish
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=results/vision/eci_atlas_v223/logs/%x_%j.out
# ECI v2.23: draft explorer page from the assembled site + checks (as scripts/eci/v2/v222_finish.sh). Does NOT publish.
# MODE=page (page layers v2.22 + v2.23, draft, explorer check) or MODE=test (browser test of the draft).
# The live version is v2.22 (1797556913-6206): its files are results/vision/eci_atlas_v222/site (ATLAS_LIVE_SITE).
set -euo pipefail
cd /nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
S=results/vision/eci_atlas_v223/site
D=atlas/draft_v223_explorer
if [ "${MODE:-page}" = page ]; then
  if [ "${LAYERS:-1}" = 1 ]; then  # in place, count-asserted: LAYERS=0 when the site already holds them (a re-run)
    python scripts/eci/v2/v222_page.py --site $S
    python scripts/eci/v2/v223_page.py --site $S
  fi
  rm -rf $D
  ATLAS_SITE=$S ATLAS_LIVE_SITE=results/vision/eci_atlas_v222/site ATLAS_DRAFT=$D \
  ATLAS_V222_BOX=$S/v222_box.json ATLAS_COMMIT=${ATLAS_COMMIT:?pass ATLAS_COMMIT at submission} python scripts/eci/v2/v2f_explorer_page.py
  ATLAS_V2F_NES=results/vision/eci_v220/nes ATLAS_V1_NES=results/vision/eci_v220/nes \
  ATLAS_V1_RES=results/vision/eci_atlas_v223/res ATLAS_V222_RULES=results/vision/eci_v222/rules \
  python scripts/eci/v2/v2f_explorer_check.py --site $S
else
  T=/localhome/$USER/${SLURM_JOB_ID}_v223test; [ -w /localhome/$USER ] || T=$TMPDIR/v223test
  mkdir -p $T && cp -r $S/. $T/ && cp $D/index.html $T/index.html
  mkdir -p $T/v2f && cp atlas/draft_v2_frozen/v2f/*.webp $T/v2f/
  python scripts/eci/atlas_v37_pagetest.py --site $T --shots results/vision/eci_atlas_v223/pagetest --port 8762 ${PT_ARGS:-}
  rm -rf $T
fi
