#!/bin/bash
# v2.12a day-stability codes (copy of v212e_codes.sh calling v212a_daycodes.py: selected columns only, env COLS). ONE array task = one node: stage this task's videos from BeeGFS to /localhome (P parallel streams,
# in plan order) while v212e_codes.py encode works through them (waits per video for the .staged marker, deletes each
# staged tok.f16 after use); then copies the task's shards (latents 0..cap-1 of every dictionary + n_fg) to BeeGFS.
# Environment (lists use '+', sbatch --export splits on commas): DOM PLAN SAE (KEY=DIR+KEY=DIR...) [LATER (same form)] DEVICE (cpu|cuda) OUTSH (BeeGFS shard folder) [P=8] [CAP=512] [ONLY=ser/obs+ser/obs...]
#   sbatch --array=0-47 -p defaultp -c 16 --mem 48G -t 06:00:00 \
#     --export=ALL,DOM=mice,PLAN=results/vision/eci_v212e/plan/mice_n48.json,SAE=K1=D1+K2=D2,DEVICE=cpu,OUTSH=... v212e_codes.sh
#SBATCH --job-name=v212a_daycodes
#SBATCH --exclude=eta295,eta310,eta380
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v212a/logs/%x_%A_%a.out
set -euo pipefail
module load conda
conda activate crl
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TQDM_DISABLE=1
REPO=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
SRC=/mnt/beegfs/locatgrp/shared/rcadei/eci_tokens/v2_full
cd $REPO
DOM=${DOM:?}; SAE=${SAE:-}; DEVICE=${DEVICE:-cpu}; OUTSH=${OUTSH:?}; P=${P:-8}; CAP=${CAP:-512}
TASK=${SLURM_ARRAY_TASK_ID:-0}
ROOT=/localhome/$USER/${SLURM_JOB_ID}_v212a
WORK=$ROOT/work
mkdir -p $ROOT/$DOM/v2.1_m5/videos $WORK
trap 'kill $(jobs -p) 2>/dev/null; rm -rf $ROOT' EXIT
echo "host $(hostname) task $TASK dom $DOM device $DEVICE P $P cap $CAP start $(date -Is)"
df -h /localhome | tail -1
[ "$DEVICE" = cuda ] && (nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 120 2>/dev/null | sed -u "s/^/[gpu] /") &
cp $SRC/$DOM/v2.1_m5/manifest.json $ROOT/$DOM/v2.1_m5/
if [ -n "${ONLY:-}" ]; then
  echo "$ONLY" | tr '+' '\n' > $ROOT/list.txt; SEL="--only ${ONLY//+/,}"
else
  python -c "import json,sys; [print(f'{s}/{o}') for s, o, _, _ in json.load(open('${PLAN:?}'))['tasks'][$TASK]]" > $ROOT/list.txt
  SEL="--plan $PLAN --task $TASK"
fi
echo "videos: $(wc -l < $ROOT/list.txt)"
stage_one() {  # $1 = ser/obs: index + tok -> local, marker .staged (or .failed)
  local v=$1 d=$ROOT/$DOM/v2.1_m5/videos/$1 s=$SRC/$DOM/v2.1_m5/videos/$1 t0 t1 b
  mkdir -p $d; t0=$(date +%s.%N)
  if cp $s/index.npz $d/ && dd if=$s/tok.f16 of=$d/tok.f16 bs=16M status=none; then
    t1=$(date +%s.%N); b=$(stat -c %s $d/tok.f16)
    echo "STAGED $v $b bytes $(python -c "print(f'{$t1 - $t0:.1f} s = {$b / 1e6 / ($t1 - $t0):.1f} MB/s')")"
    touch $d/.staged
  else
    echo "STAGE FAILED $v"; touch $d/.failed
  fi
}
export -f stage_one; export ROOT DOM SRC
T0=$(date +%s)
(xargs -P $P -I{} bash -c 'stage_one {}' < $ROOT/list.txt; echo "staging done in $(( $(date +%s) - T0 )) s") &
enc() {  # enc <KEY=DIR+...> <extra args>: encode this task's videos with these dictionaries, copy the shards to BeeGFS
  OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} python -u scripts/eci/v2/v212a_daycodes.py --cols "$COLS" --dom $DOM $SEL --sae ${1//+/,} \
    --device $DEVICE --store_root $ROOT --wait --work $WORK "${@:2}"
  [ -d $WORK/shards ] || { echo "no shards for $1 (SKIP_LATER)"; return 0; }
  mkdir -p $OUTSH
  for f in $WORK/shards/*; do cp $f $OUTSH/$(basename $f).part && mv $OUTSH/$(basename $f).part $OUTSH/$(basename $f); done
  rm -rf $WORK/shards
}
# SAE: dictionaries that exist now; LATER: dictionaries still training (encoded from the kept local copy once their
# train.json appears, e.g. the v2.12 winner trained on the lab data while this array is already reading the store)
COLS=$(cat ${COLSFILE:?}); [ -n "$SAE" ] && enc "$SAE" ${LATER:+--keep}
[ -n "${LATER:-}" ] && enc "$LATER" --wait_sae
echo "shards -> $OUTSH; task wall $(( $(date +%s) - T0 )) s; end $(date -Is)"
