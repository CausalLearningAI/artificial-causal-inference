#!/bin/bash
# ECI v2.12e: submit lab codes for one domain and a set of dictionaries (login node; submits only).
#   1. plan (login node, reads the manifest + layout only): videos split into NTASK tasks of equal bytes;
#   2. v212e_codes.sh array (one node per task: stage own videos to /localhome, encode all dictionaries in one read);
#   3. per dictionary, one layout job (afterok): shards -> NES layout codes (latents 0..CAP-1) under
#      $OUT/<nesdom>/nes_codes/v2tmp_<key>/ ; NES then runs with
#      CODES_ROOT=$OUT/<nesdom>/nes_codes PREFIXES=128,256,512 scripts/eci/v2/v212d_nes.sh
# usage: DOM=mice NTASK=24 SAE="K1=DIR1+K2=DIR2+K3=DIR3" [LATER="K4=DIR4+..." (still training; encoded when their
#        train.json appears, from the kept local copy; touch <their parent>/SKIP_LATER to drop them)] [DEVICE=cpu] [P=2 streams per task] [CAP=512] [PART=defaultp] bash v212e_submit_codes.sh
set -euo pipefail
REPO=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
cd $REPO
DOM=${DOM:?}; NTASK=${NTASK:?}; SAE=${SAE:-}; LATER=${LATER:-}; DEVICE=${DEVICE:-cpu}; P=${P:-2}; CAP=${CAP:-512}
OUT=${OUT:-/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_12e}
TAG=$(date +%Y%m%d_%H%M%S)
OUTSH=$OUT/$DOM/shards/$TAG
PLAN=results/vision/eci_v212e/plan/${DOM}_n${NTASK}.json
mkdir -p results/vision/eci_v212e/logs
python scripts/eci/v2/v212e_codes.py plan --dom $DOM --ntask $NTASK
if [ "$DEVICE" = cuda ]; then RES="-p ${PART:-gpu} --gres=gpu:1 -c 8 --mem 64G"; else RES="-p ${PART:-defaultp} -c 16 --mem 48G"; fi
A=$(sbatch --parsable --array=0-$((NTASK - 1)) $RES -t ${TIME:-08:00:00} \
    --export=ALL,DOM=$DOM,PLAN=$PLAN,SAE=$SAE,LATER=$LATER,DEVICE=$DEVICE,OUTSH=$OUTSH,P=$P,CAP=$CAP scripts/eci/v2/v212e_codes.sh)
echo "codes array $A ($NTASK tasks, $DEVICE) -> shards $OUTSH"
for kv in ${SAE//+/ } ${LATER//+/ }; do
  k=${kv%%=*}
  L=$(sbatch --parsable -J v212e_layout_${DOM}_$k --dependency=afterok:$A -p defaultp -c 4 --mem 32G -t 02:00:00 \
      -o results/vision/eci_v212e/logs/%x_%j.out --wrap "module load conda; conda activate crl; cd $REPO; \
      python -u scripts/eci/v2/v212e_codes.py layout --dom $DOM --key $k --plan $PLAN --shards $OUTSH --out $OUT --local /localhome/\$USER/\${SLURM_JOB_ID}_lay; rm -rf /localhome/\$USER/\${SLURM_JOB_ID}_lay")
  echo "layout $k: $L"
done
