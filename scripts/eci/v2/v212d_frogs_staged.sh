#!/bin/bash
# ECI v2.12d frogs, ONE staged job per dictionary (BeeGFS read ~4 MB/s per stream on 2026-12-14; the unstaged codes job
# 5537347_0 timed out after 3 h):
#   1. stage the v2.10 codes <key>.npy (21.5 GB) + rows.parquet to /localhome with 16 parallel dd streams;
#   2. v212d_frogs_codes.py -> layout codes for frogs (juveniles) and tadpoles on /localhome;
#   3. v212d_nes.sh (NES mean / bouts / latency + NESS) for frogs, then tadpoles, codes read from /localhome;
#   4. top-frame sheets (v212d_frog_sheets.py, --per-arm WT,<mutant>) of every neuron NES selects at the full dictionary
#      (mean or bouts) in each contrast;
#   5. copy the layout codes to the BeeGFS v2_nes tree (16 dd streams each) for later use; rm -rf the staging dir.
#   sbatch --export=ALL,KEY=PREDk16_s3001 -J v212d_frogs_s3001 scripts/eci/v2/v212d_frogs_staged.sh
#SBATCH --partition=defaultp
#SBATCH --exclude=eta295,eta310,eta380
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v212d/logs/%x_%j.out
set -euo pipefail
module load conda
conda activate crl
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1
REPO=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
cd $REPO
KEY=${KEY:?}
SRC=/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_10/frogs/codes
BEEN=/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_nes
ROOT=/localhome/$USER/${SLURM_JOB_ID}_frogs
mkdir -p $ROOT/src $ROOT/v2_nes
trap 'rm -rf $ROOT' EXIT
df -h /localhome | tail -1
pdd() {  # pdd <src> <dst>: 16 parallel dd streams
  local S=$1 D=$2 SZ BS=$((4 * 1024 * 1024)) NB PER
  SZ=$(stat -c %s $S); NB=$(( (SZ + BS - 1) / BS )); PER=$(( (NB + 15) / 16 ))
  truncate -s $SZ $D
  for i in $(seq 0 15); do dd if=$S of=$D bs=$BS skip=$((i * PER)) seek=$((i * PER)) count=$PER conv=notrunc status=none & done
  wait
  cmp -n 1048576 $S $D && cmp -i $((SZ - 1048576)) $S $D
}
t0=$(date +%s)
cp $SRC/rows.parquet $ROOT/src/
pdd $SRC/$KEY.npy $ROOT/src/$KEY.npy
echo "staged $KEY codes in $(( $(date +%s) - t0 )) s"
export OMP_NUM_THREADS=8
LOCAL_DIR=$ROOT/work python -u scripts/eci/v2/v212d_frogs_codes.py --key $KEY --src $ROOT/src --out-base $ROOT/v2_nes
rm -f $ROOT/src/$KEY.npy
for DOM in frogs tadpoles; do
  DOM=$DOM KEY=$KEY CODES_ROOT=$ROOT/v2_nes/$DOM/nes_codes bash scripts/eci/v2/v212d_nes.sh
done
for DOM in frogs tadpoles; do
  python - $DOM $KEY > $ROOT/sel_$DOM.txt <<'EOF'
import sys, pandas as pd
dom, key = sys.argv[1:]
base = f'results/vision/eci_v212d/{dom}/nes/v2tmp_{key}'
out = {}
for sub in ('summary.csv', 'maxpool_bouts/summary.csv'):
    d = pd.read_csv(f'{base}/{sub}')
    d = d[(d.prefix == d.prefix.max()) & (d.window == 'full') & (d.correction == 'bonferroni') & (d.test == 't') & (d['round'] > 0)]
    for r in d.itertuples():
        out.setdefault(r.analysis_id, set()).add(int(r.neuron))
for aid, js in out.items():
    print(aid.split('_vs_')[0], ','.join(str(j) for j in sorted(js)))
EOF
  cat $ROOT/sel_$DOM.txt
  while read MUT JS; do
    V212D_BEEN=$ROOT/v2_nes python -u scripts/eci/v2/v212d_frog_sheets.py --dom $DOM --key $KEY --neurons $JS \
      --per-arm WT,$MUT --name v212d_${KEY}_WT_vs_$MUT || echo "sheets $DOM $MUT FAILED"
  done < $ROOT/sel_$DOM.txt
done
for DOM in frogs tadpoles; do
  D=$BEEN/$DOM/nes_codes/v2tmp_$KEY; mkdir -p $D.tmp
  for f in n_fg.npy config.json; do cp $ROOT/v2_nes/$DOM/nes_codes/v2tmp_$KEY/$f $D.tmp/; done
  pdd $ROOT/v2_nes/$DOM/nes_codes/v2tmp_$KEY/codes_max.npy $D.tmp/codes_max.npy
  rm -rf $D; mv $D.tmp $D; touch $D/DONE
  echo "copied $DOM codes -> $D"
done
echo "done $(date -Is)"
