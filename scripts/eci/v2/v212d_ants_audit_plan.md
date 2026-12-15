# v2.12d ants audit plan: infested vs normal colony, human grooming audit, pre-declared meta-analysis

Written 2026-12-15, BEFORE any of the analyses below were computed. The user asked for it through the coordinator.
Representation: ants v2.7 PREDk_s2703, 4096 latents, grooming-to-focal neuron #33.
Code: scripts/eci/v2/v212d_ants_audit.py (one CPU Slurm job). Output: results/vision/eci_v212d/ants_audit/.

What is already known before this plan (from the 2026-12-14 proposal):
- Human grooming-to-focal (or) differences in bouts/min: v2 +0.18 (p 0.12); v3 2v6 +0.14 (p 0.15); v4 2v6 +0.20
  (p 0.14), where single grooming is +0.46 (p 0.03); v4_infested 2v6 -0.28 (p 0.04).
- The colony contrasts infested_vs_healthy_t2 / _t6 / _t2_6 (pooled with no covariate) were already run by the NES
  runner. Their round-1 tables are on disk, but I have not read or interpreted them for this task.
The meta-analysis was added because the human effects point the same way (coordinator request). It is declared here
as a way to gain power, not as a search.

## 0. Data and windows

- Videos: dataset/ants/eci30/experiment.csv.
  - v2: 44 videos, 10 min each.
  - v3: 107 videos, t = 2 / 6 / 8, 30 min each.
  - v4: 40 videos, t = 2 / 6, colony "C", recording days D and F.
  - v4_infested: 41 videos, t = 2 / 6, colony "INFESTED", recording days E and F.
- Codes: <beegfs>/eci_codes/v2_nes/ants/nes_codes/v2tmp_PREDk_s2703/codes_max.npy, float16, 1,824,000 frames x 4096
  latents, rows in layout.parquet order. The job copies this file to /localhome with 16 parallel streams.
- NES per-video summaries (the runner's caches, full window, v1 settings):
  - mean: results/vision/eci_v2_nes/ants/nes/v2tmp_PREDk_s2703/_cache/video_summaries_max.npz
  - bout rate: bout_summaries_max.npz, threshold at the 0.95 quantile, divided by the video length in minutes
  - latency: latency.npz at the 0.95 quantile
  - NES-f: nes_elig/v2tmp_PREDk_s2703/_cache (ineligible neurons zeroed)
  - Identity check: the job must reproduce the runner's round-1 tau for #33 on v4_2_vs_6 (mean, bouts, latency) and
    the round-1 table of infested_vs_healthy_t2. If either fails, it stops.
- Human annotated window. Annotated frames are the rows with both Y_Y2F and Y_B2F non-missing. Expected: all of each
  v2 video (10 min), and the first 10 min of v3 / v4 / v4_infested (frames 0-2999 at 5 fps). The job measures and
  reports the actual annotated frame range per experiment. If any video is annotated beyond 10 min, all its
  annotated frames are used.
- Grooming columns in the annotations: Y_Y2F (yellow / orange nestmate grooms the focal ant) and Y_B2F (blue nestmate
  grooms the focal ant). The other label columns, FOL / YOL / BOL, are "on lid" (focal / orange / blue ant on the
  lid), not grooming. They are listed once as non-grooming and not tested. The annotations have no self-grooming and
  no nestmate-to-nestmate grooming column.

## 1. Part 1: infested vs normal colony (neurons)

Design facts, reported verbatim in the output:
- Colony and infestation are one and the same variable. There is one colony per arm (C vs INFESTED), so any
  colony-specific difference (genetics, size, history, nest box) is indistinguishable from infestation.
- Recording days: v4 on D (26 videos) and F (14); v4_infested on E (26) and F (15). Only day F is shared.
- Batches: v4 and v4_infested have no batch in common (the job checks this).

Analyses. Unit = video. tau > 0 means higher in the infested colony.
- C1 colony_t2: v4_infested t=2 vs v4 t=2.
- C2 colony_t6: v4_infested t=6 vs v4 t=6.
- C3 colony_pooled_armcov: t = 2 and 6 pooled, with the arm (t = 6 indicator) as a covariate from round 0 (NES
  `nuisance`). tau = the arm-weighted within-arm colony difference.
- C4 colony_did: difference-in-differences (infested t6 - infested t2) - (normal t6 - normal t2). This is the
  interaction coefficient in OLS Z_j ~ 1 + colony + arm + colony x arm, with a classical OLS t-test.
  NES recursion is the same as Algorithm 1: Bonferroni over the remaining neurons, select by largest |tau|, then add
  the selected neurons' outcomes as linear covariates (shared slopes). There are no strata, because the 2 x 2 design
  is already saturated. This is a custom function, run with the same settings.
- C5 colony_dayF_armcov (sensitivity): day F only (v4 14 videos, v4_infested 15), arm as covariate. This is the only
  day-matched colony comparison.

Searches:
- NES with the v1 atlas settings is primary: alpha 0.05, Bonferroni over all tested neurons, select by |tau|, OLS
  residualisation, min_active 0.01, full dictionary.
- NES-f is the same search on the eligibility-filtered cache.
- NESS: the existing DINES results for infested_vs_healthy_t2 / _t6 / _t2_6 (no covariate). DINES has no
  interaction or covariate design, so C3 / C4 / C5 have no NESS column. This is stated in the output, not hidden.

Outcomes: per-video mean activation (primary), bout rate in bouts/min, and latency in seconds (secondary).

Every hit is reported with:
- tau with 95% CI, p, NES round, and rank by p among the tested neurons;
- the top-frame sheet. New sheets are rendered by a second job, scripts/eci/v2/v212d_sheets_staged.sh, for hits
  that have no sheet yet;
- a by-eye name from one observer, flagged as such.

#33 is reported in all readouts for C1-C5, whether it is selected or not:
- mean activation, bout rate (0.95 quantile), and latency, all over the full window;
- in the first 10 min (the human window), mean activation plus RATE-MATCHED total time (%), events/min, mean event
  duration (s) and latency (s). Rate-matched means one scalar threshold, chosen so that #33's firing fraction over
  all human-annotated frames equals the human grooming-to-focal (or) fraction on the same frames. Events use the
  human bout rule: maximal runs of positive frames at 5 fps.

## 2. Part 2: human grooming audit (all contrasts)

Contrasts:
- v2 1 vs 2
- v3 2 vs 6
- v3 2 vs 8 (fully confounded with recording day)
- v4 2 vs 6
- v4_infested 2 vs 6
- the colony contrasts: C1, C2, C3 (pooled, arm covariate), C4 (DiD), C5 (day F)

Behaviours (5):
- Y2F
- B2F
- grooming-to-focal single (Y2F xor B2F)
- double (Y2F and B2F)
- or (Y2F or B2F)

Per-video summaries over the annotated frames (4):
- bouts/min (bout = maximal run of positive frames);
- total time (% of annotated frames);
- mean bout duration (s; a video with no bout is excluded from this summary, and n is reported);
- latency to the first bout (s from the window start; a video with no bout is set to the window length, i.e.
  censored, and the number of censored videos is reported).

Tests (5 x 4 = 20 per contrast):
- Two-arm contrasts:
  - Welch t-test, with the difference in means and its 95% Welch CI;
  - Mann-Whitney U (two-sided), with the Hodges-Lehmann shift and its 95% CI (normal approximation of the U critical
    value).
- C3 (pooled with arm covariate): OLS with the arm covariate (difference and 95% CI), and a stratified permutation
  test (colony labels permuted within arm, 20,000 permutations) as the rank-free check. Mann-Whitney is not defined
  here.
- C4 (DiD): OLS interaction (difference and 95% CI), and the same within-arm permutation of colony as the
  permutation check.

Multiplicity:
- Holm across the 20 tests within each contrast, separately for the parametric and the rank / permutation test.
- Every uncorrected p < 0.1 is listed, with the per-video n of each arm.

Matching #33 comparison: for every human test with uncorrected p < 0.1, report
- #33's effect in the same window (the annotated frames), the same summary and the same test (rate-matched; #33's
  behaviour = its thresholded firing, no Y2F / B2F split);
- the per-video Spearman correlation between #33's summary and the human summary, over the annotated videos of that
  contrast.
For every contrast, also the Spearman over ALL annotated videos (all experiments) for the or-behaviour, for each of
the 4 summaries.

## 3. Pre-declared meta-analysis (added 2026-12-15 by coordinator request, before computing)

Studies:
- Main pool: v2 1 vs 2, v3 2 vs 6, v4 2 vs 6. These are the three unconfounded treatment contrasts of the normal
  colonies.
- With v4_infested: v4_infested 2 vs 6 is added as a fourth study. It is a SEPARATE colony, infested with a parasite.
  Its inclusion is a pre-declared sensitivity analysis, and so is the decision to report it separately: a
  parasite-loaded colony may respond to treatment differently.
- v3 2 vs 8 is excluded from both pools (fully day-confounded).

Effect per study: the Welch difference treated minus control and its Welch SE.

Pooling:
- Fixed effect (inverse variance): w_i = 1 / se_i^2, pooled = sum(w d) / sum(w), se = sqrt(1 / sum(w)), two-sided
  normal p.
- Random effects (DerSimonian-Laird): tau^2 = max(0, (Q - (k - 1)) / (sum w - sum w^2 / sum w)), weights
  1 / (se_i^2 + tau^2).
- Heterogeneity: Cochran's Q with its p (chi-square, k - 1 df) and I^2 = max(0, (Q - (k - 1)) / Q).
- Every pooled effect gets a 95% CI.

Human side:
- Primary: grooming-to-focal (or) bouts/min.
- Secondary: single, double, Y2F and B2F bouts/min, and or total time (%).
- Each is reported with and without v4_infested.

Neuron side:
- Primary: per-video mean activation in the NES full window (v2 10 min, v3 / v4 30 min).
- Secondary: per-video mean activation in the first 10 min (the human window).
- Every neuron with non-zero variance in every pooled study is tested.
- Neurons are ranked by the fixed-effect pooled-z p-value, with Bonferroni over all tested neurons (alpha 0.05).
- Reported: the number passing; the top 10 with FE and DL effect, CI, p, Q, I^2; and the full table on disk.
- Done for the main pool and for the pool with v4_infested.
- Named neurons, always reported with FE and DL and heterogeneity whether they pass or not:
  - #33;
  - every neuron that is a NES hit (round 1 or later, mean activation, full dictionary) in ANY single contrast:
    v3 2 vs 8 (#256, #3922) and any C1-C5 hit.
- #33 is also pooled in the human window, in the human units (rate-matched or-events/min).

## 4. What counts as a finding

- A human grooming effect is "supported" if it passes Holm within its contrast, or if the fixed-effect meta-analysis
  p < 0.05 with I^2 < 50% in the main pool. Otherwise it is reported as a trend (p < 0.1) or as null.
- The neuron side mirrors the human side. A neuron is "supported" if it passes Bonferroni in NES or in the pooled-z
  ranking.
- No other test is added after seeing the data. Any extra look is labelled post hoc.
