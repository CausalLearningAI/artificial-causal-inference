#!/bin/bash
# v2.12e codes test (small): 2 mice v1 videos + 2 frogs videos staged to /localhome, encoded with v212e_codes.py on CPU
# (8 threads, as the v2nes mice codes job) and on GPU, compared with the existing codes, latents 0-511:
#   mice  PREDk16_s2901 vs eci_codes/v2_nes/mice/nes_codes/v2tmp_PREDk16_s2901 (v2nes_codes.py, CPU)
#   frogs PREDk16_s3001 vs eci_codes/v2_10/frogs/codes/PREDk16_s3001.npy      (v210_bench.py codes, GPU)
# The CPU mice run encodes 3 dictionaries (s2901-2903) in one pass to time the per-token encode cost.
# PARTS selects the runs (default all four). CPU float results depend on the CPU kernels: the mice reference ran on zeta248
# (AMD EPYC, 8 threads), the frogs reference on gpu266 (H100).
#   sbatch scripts/eci/v2/v212e_test_codes.sh
#   sbatch -p defaultp --gres=none --constraint=amdepyc --export=ALL,PARTS="mice_cpu frogs_cpu" scripts/eci/v2/v212e_test_codes.sh
#SBATCH --job-name=v212e_test_codes
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --exclude=eta295,eta310,eta380
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v212e/logs/%x_%j.out
set -euo pipefail
module load conda
conda activate crl
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TQDM_DISABLE=1
REPO=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
SRC=/mnt/beegfs/locatgrp/shared/rcadei/eci_tokens/v2_full
C=/mnt/beegfs/locatgrp/shared/rcadei/eci_codes
cd $REPO
ROOT=/localhome/$USER/${SLURM_JOB_ID}_v212e_test
trap 'rm -rf $ROOT' EXIT
PARTS=${PARTS:-mice_cpu mice_gpu frogs_gpu frogs_cpu}
hostname; nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || true
MICE="v1/wt_kdm6b_f_5_F_P,v1/het_kdm6b_m_4_F_P"
FROGS="tad/FoxP1_170_2,juv/FoxP1_261_1"
t0=$(date +%s)
SEL=""; case "$PARTS" in *mice*) SEL="$SEL $(echo $MICE | tr ',' '\n' | sed 's/^/mice:/')";; esac
case "$PARTS" in *frogs*) SEL="$SEL $(echo $FROGS | tr ',' '\n' | sed 's/^/frogs:/')";; esac
for dv in $SEL; do
  d=${dv%%:*}; v=${dv#*:}
  mkdir -p $ROOT/$d/v2.1_m5/videos/$v; cp $SRC/$d/v2.1_m5/manifest.json $ROOT/$d/v2.1_m5/
  (cp $SRC/$d/v2.1_m5/videos/$v/index.npz $ROOT/$d/v2.1_m5/videos/$v/ && dd if=$SRC/$d/v2.1_m5/videos/$v/tok.f16 of=$ROOT/$d/v2.1_m5/videos/$v/tok.f16 bs=16M status=none) &
done
wait
B=$(du -sb $ROOT | cut -f1); t1=$(date +%s)
echo "staged $(echo $SEL | wc -w) videos (parallel streams): $B bytes in $((t1 - t0)) s = $((B / (t1 - t0 + 1) / 1000000)) MB/s"
E="python -u scripts/eci/v2/v212e_codes.py"
M=$C/v2_9/mice/sae
F=$C/v2_10/frogs
MREF=$C/v2_nes/mice/nes_codes/v2tmp_PREDk16_s2901
for part in $PARTS; do
  case $part in
    mice_cpu) $E encode --dom mice --only $MICE --device cpu --store_root $ROOT --work $ROOT/w_$part \
                --sae PREDk16_s2901=$M/PREDk16_s2901,PREDk16_s2902=$M/PREDk16_s2902,PREDk16_s2903=$M/PREDk16_s2903
              $E check --dom mice --key PREDk16_s2901 --work $ROOT/w_$part --ref $MREF --tag cpu_$(hostname) ;;
    mice_gpu) $E encode --dom mice --only $MICE --device cuda --store_root $ROOT --work $ROOT/w_$part --sae PREDk16_s2901=$M/PREDk16_s2901
              $E check --dom mice --key PREDk16_s2901 --work $ROOT/w_$part --ref $MREF --tag cuda_$(hostname) ;;
    frogs_gpu) $E encode --dom frogs --only $FROGS --device cuda --store_root $ROOT --work $ROOT/w_$part --sae PREDk16_s3001=$F/sae/PREDk16_s3001
               $E check --dom frogs --key PREDk16_s3001 --work $ROOT/w_$part --ref $F/codes --tag cuda_$(hostname) ;;
    frogs_cpu) $E encode --dom frogs --only $FROGS --device cpu --store_root $ROOT --work $ROOT/w_$part --sae PREDk16_s3001=$F/sae/PREDk16_s3001
               $E check --dom frogs --key PREDk16_s3001 --work $ROOT/w_$part --ref $F/codes --tag cpu_$(hostname) ;;
  esac
done
echo "test done $(date -Is)"
