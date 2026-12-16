# ECI v2.16 - does the motion input help PREDk16 on the public benchmarks? (pre-registration)

Written 2026-12-16 ~13:30, before any v2.16 dictionary was trained or scored. Story: public data (CalMS21, MABe22,
CRIM13) decides the design (how time enters, top-k, architecture); lab data only picks seed / neuron and tests.

## Question
PREDk16 (Matryoshka BatchTopK, 4,096 latents, k 16, decoder 1 predicts x_{t+2}, contact-proxy token weights) won the
v2.12 benchmark comparison. VPk16 = PREDk16 with ONE change: the encoder input (and decoder-0 target) is the v2.1 V input
x_t + c_t, c_t = (x_{t+1} - x_{t-1}) / 2 at the same patch (scripts/eci/v2/v215_train.py, v2.15 P2). Does VPk16 beat, or at
least match, PREDk16 on the benchmarks?

## Arms
- Baseline: PREDk16_s3001-s3003 per benchmark (the v2.10 dictionaries used by v2.12 / v2.12t; codes and R1 results reused,
  not retrained).
- New: VPk16_s3001-s3003 per benchmark. Same training videos (v210_bench roles "train"), same windows, chunks (256
  windows), passes, steps (cal 28,608 / mab 26,662 / crim 30,448), batch 4,096, W_C, init, LR schedule, threshold
  calibration as the PREDk16 seeds (v212_train.cmd_train). Training input = v215_train.load_v (fp16 x_t + c_t, decoder-1
  target the raw x_{t+2}); code-time input = x_t + c_t in float32 with the v2.1 code-time edge rule (one-sided difference
  when one neighbour is missing, zero when both are; v21_train.raw_feats), i.e. how V was coded on these benchmarks in v2.10.
- Optional, reported only, NOT part of the decision: plain V (v2.10 V_s2001-2003 on mab / crim, v2.1 bench V on cal),
  only if time remains after the VPk16 results (codes exist, CPU scoring only).

## Known deviations from the baseline (stated before any result)
- Hardware: the gpu / gpu100 queues are full today; VPk16 trains on the 'visualize' partition (RTX 2080 Ti, FP32 matmul,
  no TF32) while PREDk16 was trained on H100 with TF32 matmul. This changes floating-point rounding only.
- Loader: a CalMS21 / CRIM13 chunk does not fit an 11 GB GPU, so the chunk stays in host memory and each seed's batch
  rows are gathered on the host and copied to its GPU; seeds run in parallel threads, one GPU each where available.
  Chunks, permutations (CUDA generators seeded as before), batch rows and order are unchanged; identity test T1 below.

## Pipeline (all v2.12 / v2.12t code, imported; new code only where stated)
1. Train (scripts/eci/v2/v216_train.py) -> /mnt/beegfs/.../eci_codes/v2_16/<dom>/sae/VPk16_s300x.
2. Codes, latents 0-511 (primary neuron budget 512; v216_bench.py codes = v212_bench.cmd_codes512 loop with the V input),
   written on local disk, copied once to eci_codes/v2_16/<dom>/codes512/.
3. Score (v212_bench.cmd_score512 unchanged, pool none): HMM P(on) per latent, the same halves / directions / pick rule
   -> AUROC, AP, precision@top3/video, VA2, VA2_excess, the picks.
4. R1 readout (v2.12t definition: centred 5-frame mean of the picked neuron's raw code, threshold at the selection-half
   prevalence quantile; event F1 with +-0.5 s tolerance; VA2 / VA2_excess on the R1 events) for each VPk16 direction, with
   the v212t direction code restricted to R0 and R1.
5. Comparison vs PREDk16 R1 (stored per-direction results in results/vision/eci_v2_12t/<dom>.json).

## Primary metrics and decision rule
delta = (mean over the 3 VPk16 seeds) - (mean over the 3 PREDk16 seeds), each seed's value = mean over behaviours of the
mean over directions (as v2.12t `agg`). Benchmark-equal mean = mean over the 3 benchmarks. 95% CI = paired video
bootstrap: B = 1,000 replicates of video counts (seed 2120, multinomial over all videos of the benchmark, exactly the
v2.12t draws), the SAME replicate counts applied to VPk16 and PREDk16; benchmark-equal replicate = mean of the 3
benchmarks' replicate deltas; CI = 2.5 / 97.5 percentiles.

Primary: d VA2_excess (R1) and d event F1 (R1).
- **HELPS** iff the benchmark-equal 95% CI lower bound is > 0 for BOTH d VA2_excess and d event F1.
- **NON-INFERIOR** iff not HELPS and both lower bounds are > -0.03. (v2.12 has no CI margin on these two metrics - its C5
  is a best-of-seeds test on AUROC / AP / top3 cells - so the margin is the v2.15 P1 / D3 event-F1 margin, -0.03, used for
  both metrics.)
- **WORSE / NOT SHOWN NON-INFERIOR** otherwise.
Reported alongside (not in the rule): per-benchmark deltas with CIs, per-seed values, d AUROC / d AP (P(on)), d
precision@top3/video, absolute values, training health (eval FVE, L0, dead latents, median ||c_t|| / ||x_t||), GPU
utilisation and steps/s.

## Checks (fail loud; no score is reported if one fails)
- T1 (loader + V switch): on MABe22 (its chunk fits the GPU), seed 3001, 101 steps, history every 50 steps: v216_train
  with arm VPk16 and V215_PLAIN=1 (input x_t) == the unchanged v212_train.cmd_train with arm PREDk16 on the same GPU, bit
  for bit (loss, L0, L1, aux, n_dead, fve, l0). Run inside each training job before the seeds start on the first benchmark
  job that reaches it; failure stops that job.
- T2 (codes): per benchmark, v216_bench codes in plain mode (x_t) for the v2.10 PREDk16_s3001 checkpoint on the first 2
  scored videos == the stored v2.10 codes, columns 0-511, bit for bit.
- T3 (scorer): the R1 step recomputes R0 for every VPk16 direction and must equal VPk16's own score512 / va2 jsons exactly
  (precision@top3/video, VA2, null VA2 mean, threshold, pick), as v2.12t did for PREDk16; the PREDk16 R1 bootstrap values
  are recomputed from the stored per-direction counts and their point values must equal the stored ones.
- A seed whose training diverges (non-finite loss) fails the job; nothing is dropped silently.

## Caveats stated now
3 seeds per arm; seed noise on these benchmarks is large (v2.10 ranges 0.01-0.12 AP). CalMS21 has ~9-10 held-out videos
per direction, so its VA terms are low-powered. One candidate is tested (no winner's curse from screening). Anything not
listed above is POST HOC and will be labelled so.

## Paths
Big files /mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_16/; results results/vision/eci_v216/; code v216_train.py,
v216_bench.py, v216_gpu.sh, v216_cpu.sh, v216_submit.sh.
