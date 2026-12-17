#!/bin/bash
#
# ECI v2.20: NES with the scale-free pick rule (--select p, PI-approved 2026-12-17) for EVERY NES result set the do-pilot
# explorer shows, v1 (fg448al / antsfg / frogsfg) and the frozen v2 (PREDk16 s2901 / s2903 / s3001), page budgets
# 128 / 256. Same runners and arguments as the published runs except --select p (and --n-shuffles 0, --skip-frame: the
# page shows neither); per-video summary caches are symlinked from the published runs (no codes re-read except where a
# cache is missing). Code = `git archive` of HEAD at submission (other sessions edit the checkout). CPU only.
#   SPEC=v1_mice sbatch --export=ALL scripts/eci/v2/v220_nes.sh      (SPEC: v1_mice v1_ants30 v1_antsv4 v1_frogs
#                                                                    v2f_mice v2f_ants v2f_frogs v2f_tad)
# Output: results/vision/eci_v220/nes/<SPEC>/<sae>/...
#SBATCH --job-name=v220_nes
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v220/logs/%x_%j.out
#SBATCH --time=06:00:00
#SBATCH --partition=defaultp
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --exclude=eta296,eta310,eta380
module load conda
conda activate crl
command -v git >/dev/null 2>&1 || module load git/2.35.1
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
set -euo pipefail
REPO=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
cd $REPO
RV=$REPO/results/vision
BEE=/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_nes
SPEC=${SPEC:?}
CODE_COMMIT=${CODE_COMMIT:-$(git rev-parse HEAD)}
L=/localhome/$USER/${SLURM_JOB_ID:-local}_v220
mkdir -p $L
trap 'rm -rf $L' EXIT
git archive $CODE_COMMIT src scripts/eci configs | tar -x -C $L
for d in data dataset results; do ln -s $REPO/$d $L/$d; done
export NES_CODE_ROOT=$L
O=$RV/eci_v220/nes/$SPEC
P="--prefixes 128,256 --select p --nuisance none"
WRAP=""
case $SPEC in
  v1_mice)   SAE=matryoshka_btk_1024_k16_fg448al_s0; SRC=$RV/mice/eci/nes/$SAE; DOM=mice; CR=""; SETS="core" ;;
  v1_ants30) SAE=matryoshka_btk_1024_k16_antsfg_s0; SRC=$RV/ants/eci30/nes/$SAE; DOM=ants; CR=""; SETS="pairs"; export ANTS_ECI=eci30 ;;
  v1_antsv4) SAE=matryoshka_btk_1024_k16_antsfg_s0; SRC=$RV/ants/eci_c1v4_noday/nes/$SAE; DOM=ants; CR=""; SETS="pairs"; export ANTS_ECI=eci_c1v4_noday ;;
  v1_frogs)  SAE=matryoshka_btk_1024_k16_frogsfg_s0; SRC=$RV/frogs/eci/nes/$SAE; DOM=frogs; CR=""; SETS="core" ;;
  v2f_mice)  SAE=v2tmp_PREDk16_s2901; SRC=$RV/eci_v2_nes/mice/nes/$SAE; DOM=mice; CR="--codes-root $BEE/mice/nes_codes"; SETS="core" ;;
  v2f_ants)  SAE=v2tmp_PREDk16_s2903; SRC=$RV/eci_v212d/ants/nes/$SAE; DOM=ants; CR="--codes-root $BEE/ants/nes_codes"; SETS="core"; export ANTS_ECI=eci30 ;;
  v2f_frogs) SAE=v2tmp_PREDk16_s3001; SRC=$RV/eci_v212d/frogs/nes/$SAE; DOM=frogs; CR="--codes-root $BEE/frogs/nes_codes"; SETS="core" ;;
  v2f_tad)   SAE=v2tmp_PREDk16_s3001; SRC=$RV/eci_v212d/tadpoles/nes/$SAE; DOM=tadpoles; CR="--codes-root $BEE/tadpoles/nes_codes"; SETS="core"
             WRAP="$L/scripts/eci/tadpole_r4_nes.py" ;;
  *) echo "unknown SPEC $SPEC"; exit 1 ;;
esac
mkdir -p $O/$SAE/_cache $O/code
for f in $SRC/_cache/*.npz; do ln -sfn $(readlink -f $f) $O/$SAE/_cache/$(basename $f); done
ls -la $O/$SAE/_cache
printf '{"commit": "%s", "spec": "%s", "sae": "%s", "src": "%s", "args": "%s %s", "host": "%s", "time": "%s"}\n' \
  "$CODE_COMMIT" "$SPEC" "$SAE" "$SRC" "$P" "$CR" "$(hostname)" "$(date -Is)" > $O/code/${SLURM_JOB_ID:-local}.json
run() {  # run <runner.py> <args...>
  if [ -n "$WRAP" ]; then python -u $WRAP "$@"; else (cd $L && python -u scripts/eci/"$@"); fi
}
A="--domain $DOM --sae $SAE $CR --out-root $O $P"
for set in $SETS; do
  echo "=== $SPEC set $set: mean $(date -Is)"
  run run_nes.py $A --analysis-set $set --primary-pooling max --poolings max --skip-frame --n-shuffles 0
  echo "=== $SPEC set $set: bouts $(date -Is)"
  run run_nes_bouts.py $A --analysis-set $set --compare-pooling max --frame-pooling max --n-shuffles 0
  echo "=== $SPEC set $set: latency $(date -Is)"
  run run_nes_latency.py $A --analysis-set $set --frame-pooling max --n-shuffles 0
done
if [ "$SPEC" = "v1_mice" ]; then  # the v1 page's line / sex strata (mean activation and bout rate; the page has no latency strata)
  for ls_ in all:f all:m ash1l:all ash1l:f ash1l:m kdm6b:all kdm6b:f kdm6b:m kmt5b:all kmt5b:f kmt5b:m; do
    l=${ls_%:*}; s=${ls_#*:}
    echo "=== stratum $l $s $(date -Is)"
    run run_nes.py $A --line $l --sex $s --primary-pooling max --poolings max --skip-frame --n-shuffles 0
    run run_nes_bouts.py $A --line $l --sex $s --compare-pooling max --frame-pooling max --n-shuffles 0
  done
fi
echo "done $(date -Is)"
