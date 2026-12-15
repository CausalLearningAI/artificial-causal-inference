# ECI v2.12t: does local temporal context AT READOUT beat frame independence? (pre-registration)

Written and committed 2026-12-15, BEFORE any v2.12t score was computed. User approved "option A" on 2026-12-15.
Public benchmarks only (CalMS21, MABe22, CRIM13). No lab data and no SAE training. Only the readout of
existing codes changes.

## Question
v2.12 kept PREDk16. Its per-frame code treats every frame independently. Can a simple temporal readout of the
SAME code, for the SAME neuron, recover human behaviour events better? This means smoothing, or turning frames
on and off with memory.

## Fixed inputs (nothing is re-selected)
- **Dictionaries:** PREDk16, the 3 benchmark seeds 3001, 3002, 3003 (the v2.10 checkpoints and codes at
  `eci_codes/v2_10/<dom>/codes/PREDk16_s300x.npy`). Only budget-512 columns (latents 0-511) are read, via
  `v212_bench.read_codes` (parallel copy to the job's local disk).
- **Picks:** frozen from v2.12 budget 512, `results/vision/eci_v2_12/bench/<dom>_score512_PREDk16_s300x__none.json`
  (`pon[b]['picks']` = (split, selection half h, AUROC pick qa, AP pick qn)). The held-out half is 1 - h.
  - AUROC is scored on qa.
  - AP, precision@top3/video, events, VA2 and the summaries are scored on qn, exactly as in v2.12.
- **Frames, labels, halves:** `v210_bench.frame_table`, unchanged. CalMS21 has 10 directions, MABe22 10, CRIM13 2.
- **Rate and threshold:**
  - The rate-matched threshold of a readout s on a direction is th = max(q, 0). Here q is the (1 - p) quantile of s
    on the selection-half frames, and p is the selection-half label rate. This is Amendment 2 item 1 of
    v212_prereg.md.
  - on = s > th.

## Readouts
All readouts start from the same per-frame max code c of the neuron. They are computed per video on all code rows in
`rows.parquet` order, and then restricted to the scored frames. This is the order `v212_bench.pool` uses.
- **R0, independent frames (the baseline):** s = c.
- **R1, centred moving mean over 5 frames:** ±2 frames = ±0.4 s at 5 fps, the closest odd window to ±0.5 s. It is
  truncated at the video ends, using `v212_bench.pool(..., 'mean5')`. No parameter.
- **R2, causal exponential smoothing:** s_t = a·s_{t-1} + (1 - a)·c_t, restarted at each video start with s_0 = c_0.
  - Grid a ∈ {0.5, 0.7, 0.85}, which are time constants of about 0.4, 0.7 and 1.3 s.
- **R3, two-threshold hysteresis on c:**
  - A frame turns on when c > th_hi and stays on while c > th_lo. Here th_hi = the R0 rate-matched threshold and
    th_lo = r·th_hi.
  - After that, on-runs shorter than m frames are removed.
  - Grid r ∈ {0.25, 0.5, 0.75} and m ∈ {1, 2, 3}.
  - The binary output is used as it is for events, VA2 and summaries. Its achieved rate is reported, and it is
    allowed to differ from the target.
  - For frame metrics (AUROC, AP, top3), R3 ranks frames first by the hysteresis state and then by c. The score is
    on + c / (1 + max c).
- **R4, centred median filter over 5 frames:** reported only, never chosen as R*.
- **H, the v2.12 HMM P(on):**
  - Secondary, reported only, never chosen as R*.
  - It is refitted on the picked columns only. The HMM is fitted label-free and per latent, so this gives the same
    values as v2.12.

**Parameter choice and R\* (selection half only, held-out labels never used):**
- For every (seed, behaviour, direction):
  - The R2 parameter and the R3 parameters are the ones with the best event F1 (defined below) of the AP pick qn
    on the SELECTION-half videos.
  - R* is the best of R1, R2 (at its chosen a) and R3 (at its chosen r, m) on the same criterion.
- Ties go to the simpler readout, in the order R1 < R2 < R3. Inside a grid, ties go to the first grid value.
- The parameters and readout chosen for qn are also applied to qa (AUROC) and to the null neurons (VA2_excess).

## Metrics (all on the HELD-OUT half of each direction)
- **Frame AUROC (on qa) and AP (on qn):**
  - Computed with `analysis.metrics_cols`, so it is the v2.12 scorer.
  - AP = nAP·(1 - π) + π, where π is the held-out label rate.
- **precision@top3/video (on qn):** `v210_bench.top3_video` on the readout score.
- **Event F1, ±0.5 s tolerance (on qn):**
  - Predicted events are the on-runs of the readout at its rate-matched threshold, or the hysteresis output for R3.
  - Human bouts are the label runs. Runs are cut at video boundaries.
  - A predicted event [s_p, e_p) and a human bout [s_h, e_h) (in frames, end exclusive) are compatible when
    s_p/5 < e_h/5 + 0.5 and e_p/5 > s_h/5 - 0.5.
  - Matching is one-to-one and greedy. Human bouts are taken in time order, and each takes the earliest unmatched
    compatible predicted event.
  - TP, FP and FN are summed over the held-out videos of the direction. F1 = 2TP / (2TP + FP + FN). If
    2TP + FP + FN = 0, the direction is undefined.
- **VA2 and VA2_excess (on qn):**
  - The v2.12 Amendment 2 definitions (`v212_bench.va2_direction`, `va2_block`), applied to the readout.
  - The null is the same 50 random eligible neurons per direction: raw-code eligibility, rng [212, behaviour index,
    direction index], pick excluded. They are transformed by the same readout.
- **Per-video bias and MAE of the 4 summaries (total time, events/min, latency, duration; on qn):**
  - Bias = mean over held-out videos of (neuron - human). MAE = the mean of the absolute difference.
  - Latency drops videos with no event on either side, and duration drops videos with an event missing on one side.
    This is the VA2 convention.
  - Total time is a fraction of frames. Events are per minute, and latency and duration are in seconds.
- **Aggregation:** mean over directions, then over behaviours and seeds within a benchmark, then the benchmark-equal
  mean over the 3 benchmarks. This is the v2.12 aggregation.

## Primary claim and decision rule
Δ = R* - R0, paired on the same picks, directions and videos.
- **Uncertainty:** a paired bootstrap over videos, B = 1000, seed 2120.
  - In each replicate, every benchmark's videos are resampled with replacement.
  - The SAME video weights are used for every seed, behaviour, direction and readout.
  - Event F1 is recomputed from the weighted TP, FP and FN. VA2 is recomputed with each video repeated by its weight.
  - The null means of VA2_excess are held at their full-sample values. This is a declared simplification.
  - The R* choices are fixed. They depend only on selection-half labels, so they are not re-chosen inside the
    bootstrap.
  - CI = the 2.5 and 97.5 percentiles of the benchmark-equal mean Δ.
- **WIN** for temporal readout requires two things:
  1. The 95% CI of the benchmark-equal mean Δ excludes 0 on the positive side for held-out event F1 OR for held-out
     VA2_excess.
  2. The benchmark-equal mean ΔAP ≥ -0.01 (the AP drop is at most 0.01).
- Otherwise the result is **NO WIN** (frame independence stands).
- Also reported:
  - Per benchmark and per seed deltas.
  - Every readout separately (R1, R2, R3, R4, H vs R0).
  - The chosen parameters.
  - ΔAUROC and Δtop3.

## Checks before trusting the numbers
- **R0 reproduction (must hold exactly, or the run fails loudly):**
  - Per direction, the R0 precision@top3/video must equal v2.12 score512 `per_dir['top3vid']`.
  - Per direction, the R0 VA2, null_VA2_mean and threshold must equal `<dom>_va2_512_PREDk16_s300x__none.json`.
  - The H AUROC and AP per direction must equal score512 `per_dir['AUROC']` and `per_dir['AP']`.
- **Hand check:** the job dumps one held-out video, the first held-out video of the first direction of the first
  behaviour of s3001, for each benchmark. The dump holds the frame-level R0 code, the labels, the threshold, the
  predicted events, the human bouts, the matches and the top-3 frames. This lets a person verify the event count
  and top3 by eye.
- **Unit tests on synthetic data:**
  - Event matching: tolerance edges and one-to-one matching.
  - Hysteresis and minimum duration.
  - EMA reset at video starts.
  - The R3 score ordering.
  - Bootstrap with identity weights reproduces the point estimate.

## Declared deviations from the brief
- **The static/no-PRED arm is not run.** No benchmark codes of a no-PRED dictionary exist from v2.10/v2.12. Making
  them needs SAE training, which this test excludes.
- **The R-mean5 arm is not run as a separate dictionary row.** R-mean5 in v2.12 is the same PREDk16 code with a
  centred mean over 5 frames, but its picks were re-selected on the pooled code. Here R1 is the same transform with
  the R0 picks frozen. That is the question asked.
- **The window is ±0.4 s, not ±0.5 s.** At 5 fps a centred window is an odd number of frames: 5 frames is ±0.4 s and
  7 frames is ±0.6 s. The closer one was taken.
- **Only budget 512 is tested** (the v2.12 primary budget).

## Outputs
- `results/vision/eci_v2_12t/<dom>_PREDk16_s300x.json`: per direction, every readout's metrics, parameters and
  per-video bootstrap inputs.
- `<dom>_handcheck.json`.
- `tables.md` and `summary.json`.

Code: `scripts/eci/v2/v212t.py` (imports v210_bench and v212_bench, and modifies neither); tests in
`scripts/eci/v2/v212t_test.py`.

## Amendment 1 (2026-12-15 ~14:20, after the MABe22 / CRIM13 jobs ended, before any MABe22 / CRIM13 delta was read): tolerance for H only
- What happened: the exact reproduction check failed on 5 of 150 MABe22 directions and 1 of 66 CRIM13 directions. Every failure
  is on H (the HMM P(on) readout): H_AUROC in 5 cases, H_AP in 1 case. The largest absolute difference is 3.9e-9 (MABe22
  s3002 approaches direction 6: 0.7930681426 vs 0.7930681387). There are no failures on R0 (precision@top3/video, VA2, null
  VA2 mean, threshold, pick): R0 reproduces exactly in all 90 + 150 + 66 directions.
- Reason: the HMM is refitted in a multiprocessing pool, and its float results are not bit-for-bit deterministic run to run.
  Differences at the 1e-9 level change the rank order of a few near-tied P(on) frames.
- Rule: H matches when |difference| <= 1e-6. R0 must stay exact. Any R0 difference, or any H difference above 1e-6, still
  fails the run.
- H is a reported-only readout. It is neither R0 nor R*, so this tolerance cannot change the pre-registered verdict.
- Salvage: the per-direction results had already been saved in `<dom>.FAILED.json`. The new `finish` step re-checks the stored
  mismatches against this rule and then runs the unchanged bootstrap, which writes `<dom>.json`. No scoring is rerun.
