#!/bin/bash
#SBATCH --job-name=v222_finish
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=results/vision/eci_atlas_v222/logs/%x_%j.out
# ECI v2.22: draft explorer page from the assembled site + checks (scripts/eci/v2/v222_prereg.md). Does NOT publish.
# MODE=page (page + node check + explorer check) or MODE=test (browser test of the draft).
set -euo pipefail
cd /nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
S=results/vision/eci_atlas_v222/site
if [ "${MODE:-page}" = page ]; then
  [ "${PAGE_LAYER:-0}" = 1 ] && python scripts/eci/v2/v222_page.py --site $S  # fresh assemble only (edits are count-asserted)
  rm -rf atlas/draft_v222_explorer
  ATLAS_SITE=$S ATLAS_LIVE_SITE=results/vision/eci_atlas_v220/site ATLAS_DRAFT=atlas/draft_v222_explorer \
  ATLAS_V222_BOX=$S/v222_box.json ATLAS_COMMIT=${ATLAS_COMMIT:?pass ATLAS_COMMIT at submission} python scripts/eci/v2/v2f_explorer_page.py
  ATLAS_V2F_NES=results/vision/eci_v220/nes ATLAS_V1_NES=results/vision/eci_v220/nes \
  ATLAS_V1_RES=results/vision/eci_atlas_v222/res ATLAS_V222_RULES=results/vision/eci_v222/rules \
  python scripts/eci/v2/v2f_explorer_check.py --site $S
else
  # the version = the assembled site + the draft index.html + the frozen-v2 box images kept from the live build
  T=/localhome/$USER/${SLURM_JOB_ID}_v222test; [ -w /localhome/$USER ] || T=$TMPDIR/v222test
  mkdir -p $T && cp -r $S/. $T/ && cp atlas/draft_v222_explorer/index.html $T/index.html
  mkdir -p $T/v2f && cp atlas/draft_v2_frozen/v2f/*.webp $T/v2f/
  python scripts/eci/atlas_v37_pagetest.py --site $T --shots results/vision/eci_atlas_v222/pagetest --port 8761
  rm -rf $T
fi
