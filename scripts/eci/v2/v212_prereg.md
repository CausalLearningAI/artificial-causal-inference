# ECI v2.12 pre-registration: a stronger temporal representation than PRED-contact (PREDk16), selected on public benchmarks only

Written 2026-12-14 ~13:30, BEFORE any v2.12 SAE was trained, any v2.12 code was extracted and any v2.12 score existed.
Seen before writing: all v2.4-v2.11 results (lab and benchmark), in particular the v2.10 benchmark tables
(`results/vision/eci_v2_10/tables.md`: PREDk16 s3001-3003 and recipe V s2001-2003 on CalMS21 / MABe22 mouse / CRIM13).
Literature input (forwarded by the orchestrator's scout): T-SAE (Bhalla et al., ICLR 2026, arXiv 2511.05541; video version
Dokme & Vishwanath, arXiv 2604.03919), BAMS multi-horizon prediction (Azabou et al., arXiv 2303.08811), multi-window readout
(Chen, arXiv 2611.24792).

## Question and deadline
Is there a temporal variant of PREDk16 that aligns single neurons with behaviour BETTER on the public benchmarks?
A winner (or "none, keep PREDk16") is chosen by the rule below by Tue 2026-12-15 ~14:00, then retrained on lab data.
**Selection uses CalMS21, MABe22 mouse triplets and CRIM13 only.** Lab data (mice nose-nose / nose-tail, ants grooming) is one
check afterwards and is never used to pick an arm, a window or a weight.

## Fixed from v2.10 (unchanged)
Token store v2.1_m5 (DINOv3-L/16 block 20, 5 fps, mask v5), pool train roles, steps rule (cal 28,608 / mab 26,662 /
crim 30,448 steps), contact weights W_C (cal 30, mab 16.53, crim 22.72), init, Adam 5e-4, warm-up 500, cosine, batch 4,096,
per-seed batch order, theta* calibration, codes = frame max over M_t tokens of the threshold-mode code of x_t (static input,
every arm), scored frames, halves / directions, P(on) 3-state HMM, eligibility, metrics (`v210_bench.score_model`).
Baseline = the stored v2.10 PREDk16 s3001-s3003 dictionaries and scores (not retrained).

## Arms (3 seeds each: 3001, 3002, 3003; all three benchmarks)
Trained (all = PREDk16 + one change; `v212_train.py`):
- **PB (bidirectional PRED)**: a third decoder on the same code z_t reconstructs x_{t-2} (same patch), weight 1, Matryoshka
  prefix sum, contact weights as the other terms. Loss = L(x_t) + L(x_{t+2}) + L(x_{t-2}). The code must carry where the
  patch came from and where it goes (direction of motion) without seeing any neighbour frame at the input.
- **TSr03 / TSr10 / TSr30 (T-SAE temporal contrastive on the coarse prefix, PRED kept)**: symmetric InfoNCE between the
  codes of x_t and x_{t+2} of the same patch (positive) vs the other 4,095 tokens of the batch (negatives), cosine / tau 0.1,
  on the first 512 latents only (Matryoshka levels 128/256/512 = 12.5% of the dictionary: the largest prefix boundary not
  above the paper's 20%; the fine levels stay free for fast contact features). Anchors whose 512-prefix code is all zero
  at t or t+2 are left out. Weight: our loss is a sum of squared errors over 1,024 dims and 5 levels x 2 decoders (~4,600 at
  step 5,000 on CalMS21) while InfoNCE is ~log 4096, so the paper's lambda (0.03 / 0.1 / 0.3) cannot be copied. It is
  translated as a label-free SHARE: during steps 400-499 the term is only measured; at step 500
  lam_nce = share x mean(L0 + L1) / mean(InfoNCE) over those steps, fixed afterwards; share in {0.03, 0.1, 0.3}.
  The measured lam_nce is reported per dictionary.

Readout only (no retraining; the 9 existing PREDk16 benchmark dictionaries; `v212_bench.py score --pool`):
- **R-<stat><w>**: the raw frame code is pooled over a centred window of w 5 fps frames inside each video (truncated at the
  video ends) BEFORE the HMM and before precision@top3/video; stat in {mean, max}, w in {3, 5, 11, 21} frames
  (0.6 / 1.0 / 2.2 / 4.2 s; 5 fps cannot do 0.25 s). 8 variants. ONE global (stat, w) is chosen by the rule below (not
  per behaviour), so the lab check gets a single fixed window.

Dropped, with reasons (before any result):
- Horizons beyond +-2 frames (BAMS-style +4 / +8 / +16): the store keeps a patch's token only at t-2..t+2 (U_t = union of
  M_s, |s - t| <= 2); a longer same-patch target exists only where the animal stays put, so the loss would be biased to
  static tokens. +-1 adds little over +-2 (0.2 s at 5 fps). PB is the feasible multi-horizon arm.
- Temporal crosscoder (window input): the v2.4/v2.5 window-input arms (+-0.4 s) failed and the scout found no concrete recipe.
- L1 slowness (v2.6 SMOOTH): measured on mice in v2.6, level with static N0w-c; replaced by the T-SAE prefix-only version.
- Video encoder (V-JEPA 2): needs new encoding + masks + store for 3 benchmarks AND the mice / ants lab stores (the v2_full
  store was ~3 TB and took days); not feasible before the Wednesday deliverable. Revisit only if every arm here is flat.
- Temporal Feature Analysis (Lubana et al.): 8-12 h of new code, no vision evidence.

## Metrics (per dictionary, behaviour; = v2.10)
AUROC (P(on), chance 0.5), AP (P(on), chance = held-out prevalence), precision@top3/video (raw code - pooled code for R
arms - of the AP pick; chance = mean per-video prevalence). 19 behaviours: CalMS21 3, MABe22 5, CRIM13 11.

## Decision rule (applied literally by `v212_bench.py report`)
For an arm A and each behaviour b and metric m: delta = mean over A's 3 dictionaries - mean over the 3 PREDk16 dictionaries.
Benchmark-equal mean D_m = mean over the 3 benchmarks of the mean over that benchmark's behaviours.
A is **STRONGER** than PREDk16 iff all of:
- C1: D_AP > 0 and D_top3 > 0.
- C2: D_AUROC >= -0.005.
- C3: for AP and for precision@top3/video separately, the per-benchmark mean delta is > 0 on >= 2 of the 3 benchmarks.
- C4: >= 24 of the 38 (behaviour x {AP, precision@top3/video}) deltas are > 0 (one-sided sign test p ~ 0.07).
- C5: the v2.10 non-inferiority test (best of A >= best of PREDk16 - the larger seed range) fails in <= 2 of the
  57 (behaviour x metric) cells.
**Winner** = the STRONGER arm with the largest D_top3 (the lab-facing metric); separately reported: the best trained arm and
the best readout arm. If no arm is STRONGER: keep PREDk16 (answer "no stronger representation found").
Combination (only if a trained arm AND a readout arm are both STRONGER and time allows): the winning readout is applied to
the winning trained arm's codes; adopted iff that combination is STRONGER and its D_top3 exceeds the trained winner's.
Caveats stated now: 12 candidates (4 trained + 8 readout) are screened, so the winner's gain is optimistically biased
(winner's curse); the lab check is the confirmation. Seed noise on the benchmarks is large (v2.10 seed ranges 0.01-0.12 AP,
0.02-0.17 precision@top3/video), which is why C3-C5 require consistency, not one big number. Anything else is POST HOC.

## Checks (fail loud; nothing is reported if one fails)
- Unit tests `v212_test.py` (T1-T6): SAE212 with every switch off == SAE27 bit for bit (3 Adam steps); the copied loss body
  (InfoNCE measured only) == SAE27 bit for bit; PB term == an independent recomputation; InfoNCE == a per-row loop; pooling ==
  a naive loop without crossing videos; lag rows are the same patch at t -/+ 2.
- Training identity: `v212_train.py` with the arm PREDk16 (all switches off, CPU-side loader), CalMS21, seed 3001,
  5,001 steps must reproduce the stored v2.10 cal_PREDk16_s3001 history at steps 0 and 5,000 exactly (loss, L0, L1, aux,
  n_dead, fve, l0). Training jobs depend on it.
- Codes identity: `v212_bench.py codes --idcheck` (v2.10 PREDk16_s3001 checkpoint, CalMS21, first 3 scored videos) == the
  stored v2.10 codes bit for bit.
- Scorer identity: `v212_bench.py score` for cal PREDk16_s3001 with pool none == the stored v2.10 score json exactly.
  All score jobs depend on it.

## Budget and paths
gpu100 (H100), one job per (benchmark, trained arm) with its 3 seeds (12 jobs, ~1 h each) + 12 codes jobs (~0.5 h) +
identity (~0.3 h): ~20 GPU-hours. CPU: 36 + 72 score jobs (0.2-2.5 h each). Steps/s and GPU utilisation logged.
Big files `/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_12/`; results `results/vision/eci_v2_12/`.
Code: `v212_train.py`, `v212_bench.py`, `v212_test.py`, wrappers `v212_gpu.sh` / `v212_cpu.sh`, chain `v212_submit.sh`.

## Amendment 1, written before any v2.12 score was read (2026-12-14 ~14:10, approved by the user)
State of knowledge when written: v2.12 score files exist on disk for some CalMS21 / readout jobs; NONE of their contents has
been opened or summarised. The only v2.12 score output seen is the scorer identity log line (CalMS21 PREDk16_s3001, pool
none), which equals the already-known v2.10 baseline numbers.

**Why.** Discovery compares per-video summaries of a neuron between conditions. On lab mice, the v2 neurons selected from
4,096 by AP / precision had ~5x v1's held-out AP but disagreed in sign with the human phase effects on the social odour,
while v1's neuron agreed 4/4. Rare precise detectors picked from a large pool do not track how much behaviour a video
contains. The behaviours are temporally local events that discovery aggregates per video as TOTAL TIME, NUMBER OF EVENTS,
LATENCY (to the first event) and DURATION (mean event length). Selection must reward that.

1. **Neuron budget.** For every arm, the PREDk16 baseline and the readout-only arms R, candidate neurons are restricted to
   the first 512 latents (Matryoshka levels 128/256/512). Selection is otherwise unchanged (same halves / directions, same
   picks: AUROC pick for AUROC, AP pick for AP and precision@top3/video, eligibility as before). The P(on) HMM is fitted per
   latent independently, so fitting only latents 0-511 gives the same P(on) for them as the full fit.
2. **Video-level agreement VA** (per behaviour, per direction, then mean over directions), for the AP-picked neuron:
   - Neuron events: the neuron's per-frame raw code (pooled code for R arms) is thresholded at the (1 - p) quantile of its
     values on the SELECTION-half frames, p = human prevalence on the selection-half frames (rate matching; no held-out label
     used); frames with code > threshold are on (ties at the threshold count as off). Events = maximal runs of consecutive
     on-frames inside a video (consecutive scored rows). Human bouts = maximal runs of positive labelled frames. The
     benchmarks define no minimum gap / minimum length in our pipeline, so gap 0 / length 1 for both sides.
   - Per held-out video (ALL held-out videos, including those without human events), for neuron and humans: total time =
     fraction of frames on; events per minute = number of events / (frames / 5 / 60); latency = frame of the first event / 5
     (seconds), censored at the video length (frames / 5) when that side has no event; duration = mean event length in
     seconds, the video dropped for this summary when either side has no event (count reported).
   - Per summary: Spearman correlation across held-out videos (neuron vs humans); undefined (constant side or < 8 videos)
     -> left out. VA = mean of the defined summaries. A behaviour / direction with < 8 held-out videos gets no VA (reported).
     Each summary is also reported separately.
3. **Decision rule.** An arm is STRONGER iff (a) C1-C5, recomputed under the 512 cap, all hold, AND (b) C6: the
   benchmark-equal mean delta of VA > 0 and the per-benchmark mean delta of VA > 0 on >= 2 of 3 benchmarks (delta = seed-mean
   arm - seed-mean PREDk16, both capped). **Winner = the STRONGER arm with the largest benchmark-equal delta VA** (replaces
   "largest D_top3"). None STRONGER: keep PREDk16.
4. **Transparency.** The original rule (4,096 candidates, winner by D_top3) is still computed and reported next to the
   amended one, labelled "original rule (superseded by Amendment 1)".
Implementation: `v212_bench.py score512` (one job computes the capped scores + VA; the HMM is fitted on latents 0-511
only), unit test T7 in `v212_test.py` (synthetic videos with a known answer).

## Amendment 2, written before any v2.12 score was read (2026-12-14 ~18:20, requested by the user after an independent protocol review)
State of knowledge: v2.12 score files exist on disk (names listed, contents NOT opened); I have still read no v2.12 score.
1. **Rate matching, threshold 0.** Rule made explicit: threshold = max(quantile, 0) and a frame is on iff code > threshold,
   so frames with code 0 are always off. (The Amendment 1 code already compared code > threshold with a threshold >= 0, so
   its on-frames are identical; what it lacked is the report.) When a neuron is non-zero on fewer selection frames than the
   human prevalence, its rate cannot be matched: the achieved selection-half on-fraction is reported next to the target per
   neuron, and the Amendment 1 computation is kept as the column "Amendment 1 as written".
2. **Latency.** Videos where NEITHER side has an event are dropped from the latency summary (both censored at the video
   length would agree for free when lengths differ, e.g. CRIM13); single-side censoring at the video length is kept.
   Duration unchanged (dropped when either side has no event); the number of videos with an event is reported per side.
3. **Null-subtracted VA.** For each dictionary, behaviour and direction: VA_excess = VA of the AP-picked neuron minus the
   mean held-out VA of 50 random eligible neurons from the same 512 latents (eligible = raw code > 0 on >= 0.2% of the
   scored frames, the pick excluded, rng seeded by (212, behaviour index, direction index)), same threshold rule.
4. **Partial agreement** (reported, not in the rule): per summary, Spearman partial correlation (ranks regressed on the
   ranks of the per-video mean visible-animal tokens per frame, n_fg = M_t tokens of the frame, and the video length in
   scored frames; correlation of residuals).
5. **Rule.** C6 now requires BOTH (a) raw VA (Amendment 1 VA with fixes 1-2) and (b) VA_excess to improve: for each,
   benchmark-equal mean delta > 0 and per-benchmark mean delta > 0 on >= 2 of 3 benchmarks. **Winner = the STRONGER arm
   with the largest benchmark-equal delta VA_excess.** CalMS21 has ~9-10 held-out videos per direction (Spearman SE ~0.35):
   its VA is reported as low-powered but kept in the rule as written.
6. The superseded tables (original rule; Amendment 1 rule) remain reported.
Implementation: `v212_bench.py` functions `va2_direction`, `va2_block`, step `va2` (recomputes VA2 from the stored picks
and the raw codes, no HMM refit) for score512 outputs written before this amendment; later score512 jobs write it inline.
Unit test T8 (synthetic, known answers incl. the threshold-0 case and the doubly-censored latency case).
7. **Two neuron budgets, both pre-registered (addition, still before any score was read).** The v1-vs-v2 lab audit found
   v2's alignment gain over v1 almost entirely beyond latent 512 (rare neurons, 1.5-5% of frames, beating a time-shift
   null), so the 512 cap may discard real signal. Every Amendment 1/2 metric and the full rule C1-C6 (C6 with VA_excess)
   is computed at (a) the 512 cap and (b) the full dictionary (4,096 latents; the AUROC / AP picks of the original 4,096
   scoring, VA_excess null = 50 random eligible neurons from all 4,096). Both decisions are reported side by side, labelled.
   **The choice of the primary budget is deferred to the user and is made BEFORE the report is read.**
   (b) needs the full 4,096-column codes and the 4,096 HMM scores: for the baseline and readout arms and the CalMS21 trained
   arms these exist / are produced by the original-rule score jobs; for the MABe22 / CRIM13 trained arms they need the
   original staged jobs' codes (the rescue keeps only latents 0-511) and the currently held original-rule score jobs.

## Primary budget decision (2026-12-15 09:06, user, made BEFORE the v2.12 report was read)
**Primary = budget (a), latents 0-511.** Reason (lab evidence only, no v2.12 score): the lab audit (results/vision/eci_v212a)
found v2's full-budget nose-nose pick #3461 day-sensitive, while the 512 pick #241 is day-stable and matches all human signs;
the lab check found no v2 dictionary different from v1 beyond seed noise at either budget. Budget (b) is reported as
INCOMPLETE where inputs are missing (the CRIM13 staged job timed out at 05:36 before writing full 4,096-column codes).
