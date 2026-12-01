# ECI v2.11 pre-registration: do identifiable SAEs (iSAE) stabilise PRED-contact across seeds, and at what cost?

Written 2026-12-01 ~08:20, BEFORE any v2.11 SAE was trained. Seen before writing: all v2.5-v2.10 results, the paper, and
the v2.11 baseline stability / matching analysis of the EXISTING dictionaries (`results/vision/eci_v2_11/stab/baseline.md`,
summarised below). No iSAE model has been trained or scored.

## Question (from the co-author professor)
Nelson, Karaletsos, Locatello, "Toward Identifiable Sparse Autoencoders" (arXiv 2605.31245 v2; code github.com/wjn0/isaes).
Does their recipe stabilise our sparse autoencoder across seeds, and does it cost behaviour alignment?

## What the paper prescribes (read in full) and how it is grafted
- iSAE = (1) AbsTopK: keep the k largest |pre-activations| with their sign (bidirectional features); (2) aRIP regulariser,
  weight 0.1: S = top-2k |pre| per token, Gaussian values on S, R = mean||D_S^T D_S n||^2 / (mean||D_S n||^2)^2 * 2k - 1.
- iSAE-ME = iSAE + 5-step encoder z_t = AbsTopK(pre0 + z_{t-1}(I - F)), F full 4096 x 4096, init W_dec W_dec^T / (1.1 lambda_max).
- Everything else of our recipe is unchanged: Matryoshka prefixes 128/256/512/2048/4096, second decoder predicting x_{t+2},
  contact weights W_C (mice 10.43, ants 5.01), k = 16 (BatchTopK), TokenNorm, b_dec geometric median, b_enc, W_enc = W_dec^T
  init, AuxK, Adam 5e-4, 500 warm-up, cosine to 10%, clip 1.0, data stream, per-seed batches, mice 120,000 / ants 25,561 steps.
  (The paper's own shared recipe - unit-norm inputs, tied bias - applies to all their models incl. the TopK baseline, so it
  is not part of the treatment.)
- Choices where the paper is ambiguous or incompatible (code `v211_model.py`):
  - BatchTopK: AbsTopK is applied batch-wide (n x k largest |pre|), at EVERY encoder step for iSAE-ME (their code uses
    BatchTopK only at step 1). Inference: |pre| > theta at every step; theta calibrated so mean L0 = 16 on 1.5M tokens
    (exact rule for iSAE, bisection for iSAE-ME).
  - aRIP weight: their loss = mean over levels of MSE / variance; ours = sum over 5 levels of squared error. Weight =
    0.1 x 5 x V, V = mean squared centred token norm on the init sample (label-free). aRIP on the reconstruction decoder only.
  - AuxK keeps the top |pre| of dead latents with sign. Dead = no nonzero code for 2M tokens.
  - NOT taken: an L1 penalty (0.01) present in their released iSAE configs but absent from the paper.

## Readout (non-negative scoring code)
A signed latent i is exposed as two channels, 2i = relu(z_i) and 2i+1 = relu(-z_i): 8,192 channels; Matryoshka level of
channel c = level of latent c // 2. For iSAE this equals a plain 8,192-latent SAE exactly (unit test T4). Codes, P(on),
eligibility, rule sgap, criteria = the frozen v2.9 code.
**Disclosure:** the sgap candidate pool is doubled (8,192 vs 4,096) - a mild selection advantage. **Secondary readout
(pre-registered):** `sgap_pos` = rule sgap restricted to the positive channels (even ids, 4,096 candidates); its acceptance
count is reported next to the primary one.

## Arms, seeds, budget
- BASE = the stored v2.9 PREDk16 s2901-2906 (not retrained). Its mice / ants results are the v2.9 files.
- **ISAE** (main arm): seeds 2901-2906, mice AND ants.
- **ISAE-ME**: seeds 2901-2903, mice only (the paper reports iSAE-ME LESS stable than TopK on DINOv2 tokens; included so
  both variants were tried). Compared with BASE3 = BASE s2901-2903. If the identity job's measured speed implies > 12
  GPU-hours for 3 ISAE-ME seeds, it is cut to 2 seeds (2901-2902) and that is reported; its rules then use 1 pair / 2 dicts.
- Identity check before training: `v211_train.py` with the switches off (PREDk16, seed 2901, mice, 5,001 steps) must
  reproduce the stored v2.9 PREDk16_s2901 history bit for bit (steps 0 and 5,000; loss, L0, L1, aux, dead, FVE, L0/token).
  The same job trains ISAE and ISAE-ME seed 2901 for 5,001 steps (speed, no NaN). Unit tests `v211_test.py` (toy problems
  with a known dictionary) must pass.
- Partition gpu100 (H100); expected GPU use: identity 0.3 h, mice ISAE ~2.5 h, mice ISAE-ME <= 12 h, ants ISAE ~0.6 h.
- Big files under `/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_11/`; each model's P(on) / raw caches are deleted after
  its sgap and stability outputs are verified (`v211_clean.py`); checkpoints and frame-max codes are kept.

## Baseline (measured before this pre-registration; `stab/baseline.md`)
- Mice, BASE s2901-2906 (15 pairs, median [range]): paper DCS 0.541 [0.536, 0.555]; per-atom best signed cosine median
  0.566; code IoU 0.431 [0.404, 0.456]; aRIP R_S 0.334-0.350. Ants: DCS 0.478; best cosine median 0.475; code IoU 0.333.
- Mice accepted (v2.9 rule): 1/6 (s2901); ants accepted: 3/6 (s2903, s2904, s2906). BASE3: mice 1/3, ants not used.
- Matching (POST HOC analysis of existing dictionaries): the nose-tail direction is present in 8/9 dictionaries (best cosine
  0.83-0.92 to #1780, held-out AP 0.23-0.26); the nose-nose direction of s2901 #3461 has a close match (cos 0.84) only in
  s2902 (#2193, held-out AP 0.236, rejected by the SG discrimination filter: 0.431 > 0.4) and a weaker one in s2905
  (cos 0.70, #3124); s2904, s2906, s2701 have no match above cos 0.57.

## Unit tests (run before this pre-registration; `results/vision/eci_v2_11/tests.json`, job 3517204)
T1-T6 pass (AbsBatchTopK, aRIP estimator == exact value and lowered by its gradient, base == SAE27 bit for bit, split
readout == plain 8,192-latent SAE exactly, multistep encoder == iterative hard thresholding with code error 0.85 -> 0.46 ->
0.006 at 1 / 5 / 50 steps, save / load). T7 (toy end-to-end training, known 128-atom dictionary, signed 4-sparse codes,
3,000 steps, 2 seeds) FAILED my stated expectation "isae recovers the true atoms better than base by > 0.05": mean best
|cos| to true atoms base 0.776, isae 0.788, isae-me 0.863; cross-seed DCS base 0.675, isae 0.586, isae-me 0.752. Not a
correctness failure (training runs, FVE base 0.68 / isae 0.76 / isae-me 0.87); recorded as is, nothing tuned.

## Outcomes and decision rules (applied literally by `v211_summary.py`)
Per domain, for ISAE vs BASE (6 seeds, 15 pairs) and ISAE-ME vs BASE3 (3 seeds, 3 pairs, mice only):
1. **Stability (paper sense), D1 "stabilises the dictionary"**: median over seed pairs of paper DCS gain >= +0.005 AND median
   code IoU gain >= +0.03 (about half the paper's own iSAE gains on DINOv2: +0.010 DCS, +0.066 IoU). Same token sample
   (50,000 tokens, 500 from each of 100 windows, rng 211) and the same code (`v211_stab.py`) for all arms. Also reported:
   max-|cos| median, fraction > 0.7 / 0.9, per Matryoshka level, aRIP R_S.
2. **D2 "stabilises behaviour neurons"** (the decision that matters): number of dictionaries with an ACCEPTED pair under the
   frozen v2.9 sgap rule + criteria: mice ISAE >= 3/6 (BASE 1/6); ants ISAE >= 5/6 (BASE 3/6, v2.9 ants criteria);
   mice ISAE-ME >= 2/3 (BASE3 1/3). n is small: 1/6 vs 3/6 is not statistically significant; reported as indicative.
   Also reported: decoder cosine between the picked neurons of every pair of dictionaries (behaviour-level stability).
3. **D3 "costs quality"** if ANY of: mice median (over the arm's dictionaries; no pair = chance: AUROC 0.5, AP = held-out
   prevalence, precision@top3/video = chance) held-out AP drops by > 0.03 (nose-nose or nose-tail) or precision@top3/video
   drops by > 0.05; ants median grooming-to-focal (any) held-out AUROC (both directions pooled) drops by > 0.02 or
   precision@top3/video by > 0.05; median eval FVE drops by > 0.01.
4. Health reported (not decisive): eval FVE, L0, dead latents at end, never-firing latents and split channels on eval.
- Answer to the professor: "stabilises" iff D2 holds; "stabilises the dictionary only" iff D1 and not D2; "trade-off" iff
  a stabilising arm also has D3. Anything else is labelled POST HOC.
