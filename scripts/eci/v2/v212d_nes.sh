#!/bin/bash
#
# ECI v2.12d (discoveries): NES with the v1 atlas settings + NESS on ONE v2 dictionary's NES codes, one domain. CPU only.
# Runs the unchanged runners from a `git archive` of CODE_COMMIT (default HEAD at submission), as scripts/eci/v2/v2nes_nes.sh:
#   NES   run_nes.py / run_nes_bouts.py / run_nes_latency.py, v1 settings (codes_max, per-video mean, t-test, Bonferroni
#         0.05, nuisance none, select tau, no day covariate, core set), prefixes = the v2 Matryoshka levels.
#         Frogs: the frame-level family C is skipped (--skip-frame; not a discovery target). Tadpoles go through
#         scripts/eci/tadpole_r4_nes.py (TADPOLE_TAG=_r4, WT vs FoxP1 / En1, r4 QC exclusion).
#   NESS  scripts/eci/v2/v212d_ness.py (= atlas_v37_methods.py with path patches): DINES, alpha 0.05, delta 0, ridge,
#         W = per-video mean n_fg; prefixes NESS_PREFIXES (default 128,256,4096); mice family C off.
# Environment:
#   DOM=mice|ants|frogs|tadpoles KEY=<dictionary key> (codes at <BEE>/<DOM>/nes_codes/v2tmp_<KEY>)
#   RES_ROOT  default results/vision/eci_v212d/<DOM>/nes  (existing v2nes results: results/vision/eci_v2_nes/<DOM>/nes)
#   STEPS     default "mean bouts latency ness"; a NES step whose result already exists is skipped (SKIP_EXISTING=1)
#   sbatch --export=ALL,DOM=frogs,KEY=PREDk16_s3001 -J v212d_frogs scripts/eci/v2/v212d_nes.sh
#SBATCH --job-name=v212d_nes
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v212d/logs/%x_%j.out
#SBATCH --time=16:00:00
#SBATCH --partition=defaultp
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --exclude=eta310,eta380
module load conda
conda activate crl
command -v git >/dev/null 2>&1 || module load git/2.35.1
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1
set -euo pipefail
REPO=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
cd $REPO
DOM=${DOM:?}; KEY=${KEY:?}
SAE=v2tmp_$KEY
STEPS=${STEPS:-mean bouts latency ness}
SKIP_EXISTING=${SKIP_EXISTING:-1}
CODE_COMMIT=${CODE_COMMIT:-$(git rev-parse HEAD)}
OUT=${RES_ROOT:-$REPO/results/vision/eci_v212d/$DOM/nes}
CR=${CODES_ROOT:-/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_nes/$DOM/nes_codes}
NESS_OUT=${NESS_OUT:-$REPO/results/vision/eci_v212d/ness}
L=/localhome/$USER/${SLURM_JOB_ID:-local}_v212d
mkdir -p $L 2>/dev/null || { L=/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2/tmp/$(basename $L); mkdir -p $L; }  # nodes without /localhome
trap 'rm -rf $L' EXIT
git archive $CODE_COMMIT src scripts/eci configs | tar -x -C $L
for d in data dataset results; do ln -s $REPO/$d $L/$d; done
export NES_CODE_ROOT=$L
[ "$DOM" = "ants" ] && export ANTS_ECI=eci30
[ -f $CR/$SAE/DONE ] || { echo "codes missing: $CR/$SAE/DONE"; exit 1; }
W=$(python -c "import numpy as np; print(np.load('$CR/$SAE/codes_max.npy', mmap_mode='r').shape[1])")
case $W in 4096) DEFP=128,256,512,2048,4096 ;; 2048) DEFP=128,256,512,2048 ;; 1024) DEFP=128,256,1024 ;; *) DEFP=$W ;; esac
PREFIXES=${PREFIXES:-$DEFP}  # = the Matryoshka levels of the v2 / v1 dictionaries
mkdir -p $OUT/code
ARGS="--domain $DOM --sae $SAE --codes-root $CR --out-root $OUT --nuisance none --select tau --prefixes $PREFIXES"
EXTRA=""; { [ "$DOM" = "frogs" ] || [ "$DOM" = "tadpoles" ]; } && EXTRA="--skip-frame"
run() {  # run <runner.py> <args...>
  if [ "$DOM" = "tadpoles" ]; then python -u $L/scripts/eci/tadpole_r4_nes.py "$@"; else (cd $L && python -u scripts/eci/"$@"); fi
}
printf '{"commit": "%s", "dom": "%s", "sae": "%s", "codes_root": "%s", "args": "%s", "steps": "%s", "host": "%s", "time": "%s"}\n' \
  "$CODE_COMMIT" "$DOM" "$SAE" "$CR" "$ARGS" "$STEPS" "$(hostname)" "$(date -Is)" > $OUT/code/v212d_${SAE}_${SLURM_JOB_ID:-local}.json
echo "code $CODE_COMMIT -> $L; $DOM $SAE; $ARGS; steps $STEPS"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
for s in $STEPS; do
  case $s in
    mean)    f=$OUT/$SAE/sanity.json ;;
    bouts)   f=$OUT/$SAE/maxpool_bouts/sanity.json ;;
    latency) f=$OUT/$SAE/maxpool_latency/sanity.json ;;
    ness)    f="" ;;
  esac
  if [ -n "$f" ] && [ "$SKIP_EXISTING" = "1" ] && [ -f "$f" ]; then echo "=== $s: exists ($f), skipped"; continue; fi
  echo "=== $s $(date -Is)"
  case $s in
    mean)    run run_nes.py $ARGS $EXTRA --primary-pooling max --poolings max ;;
    bouts)   run run_nes_bouts.py $ARGS --compare-pooling max --frame-pooling max ;;
    latency) run run_nes_latency.py $ARGS --frame-pooling max ;;
    ness)
      export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ATLAS_V37_HEAD=$CODE_COMMIT
      NP=${NESS_PREFIXES:-128,256,$W}
      FC=""; [ "$DOM" = "mice" ] && FC="--no-family-c"
      python -u $L/scripts/eci/v2/v212d_ness.py --dom $DOM --codes-root $CR -- --res $OUT/$SAE --prefixes $NP $FC \
        --workers ${SLURM_CPUS_PER_TASK:-1} --out-root $NESS_OUT ;;
  esac
done
echo "done $(date -Is)"
