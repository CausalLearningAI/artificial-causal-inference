#!/bin/bash
# v2.12d ants audit sheets: neurons of results/vision/eci_v212d/ants_audit/hits.txt (written by v212d_ants_audit.py)
# that have no ants sheet yet (eci_v2_8/sheets/ants/*), at most 15, rendered by v212d_sheets_staged.sh (v28_sheets,
# --ver 27 ants PREDk_s2703 = held-out half-B frames of v3 / v4; staged raw cache, removed at the end).
#SBATCH --partition=defaultp
#SBATCH --exclude=eta295,eta310,eta380
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v212d/logs/%x_%j.out
set -euo pipefail
REPO=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
cd $REPO
HITS=$(cat results/vision/eci_v212d/ants_audit/hits.txt | tr -d '\n')
NEW=$(python3 - "$HITS" <<'P'
import sys
from pathlib import Path
have = {p.stem[1:] for d in Path('results/vision/eci_v2_8/sheets/ants').iterdir() if d.is_dir() for p in d.glob('n*.png')}
hits = [h for h in sys.argv[1].split(',') if h]
print(','.join([h for h in hits if h not in have][:15]))
P
)
echo "hits: $HITS; new (no sheet yet): $NEW"
if [ -z "$NEW" ]; then echo "nothing to render"; exit 0; fi
bash scripts/eci/v2/v212d_sheets_staged.sh --ver 27 --dom ants --key PREDk_s2703 --neurons $NEW --name v212d_ants_audit --selfcheck 0
