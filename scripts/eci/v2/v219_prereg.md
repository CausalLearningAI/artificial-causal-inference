# ECI v2.19 pre-registration: are frozen-v2 discoveries as consistent and interpretable as v1? (+ the budget puzzle)

Written 2026-12-17 ~01:15, BEFORE any of the comparisons below were computed. Already seen when writing: the per-budget
NES hit counts (results/vision/eci_v219/budget.md, scripts/eci/v2/v219_budget.py) and the atlas page data files; no
consistency or interpretability number of any model.

## Models and discovery sets (fixed now)
- v1 = matryoshka_btk_1024_k16_fg448al_s0 (mice), matryoshka_btk_1024_k16_antsfg_s0 (ants; v4 from eci_c1v4_noday).
- v2 = frozen PREDk16: mice PREDk16_s2901, ants PREDk16_s2903 (tag eci-v2.0, decisions.md D11).
- v2.0 (superseded, v2_mice_c0_w2048_s7) only for the budget puzzle.
- NES = the existing v1-settings runs (frame-max code, per-video mean activation or bout rate q0.95, t-test, Bonferroni
  0.05, select largest |tau|, greedy rounds). No NES is re-run here.
- PRIMARY budget = the first 256 neurons for both models (the page's primary search, user decision 2026-10-22; v1 and v2
  then face the same Bonferroni divisor). Secondary = full dictionary (v1 1024, v2 4096).
- Pick set P(model, budget) = every neuron selected (any round) in the 8 mice phase transitions (wt / het x social 1->2,
  2->3, fear 4->5, 5->6), outcome mean activation (primary) and bout rate (secondary).
- Mice windows as the runners: habituation = its last 15 min ('last'), odour / post = whole ('full'); 5 fps.

## (a) Consistency metrics
Computed from the runners' own per-video summaries (<res>/_cache/video_summaries_max.npz, bout_summaries_max.npz).
Identity check first: the recomputed full-data round-1 t of every neuron must equal result.json first_round t
(max |diff| < 1e-6), else stop.
- C1 matched-contrast replication (mice): for each pick j of contrast X and each matched contrast Y (same transition,
  other genotype; same position, other odour: 1->2 <-> 4->5, 2->3 <-> 5->6): (i) j significant in Y's round 1 at the same
  Bonferroni threshold with the same sign; (ii) j in Y's NES top 5 (largest |tau| among Y's Bonferroni-significant).
  Rate over (pick, Y) pairs.
- C2 day-split replication (mice, PRIMARY consistency): genotypes pooled (72 pools), 4 transitions. Select on the 48
  other-day pools (round-1 NES rule at budget B), test on the 24 annotated-day pools. Replication of a neuron = same sign
  and p < 0.05 on annotated-day pools. Report: NES first pick replicates (4 transitions) and top-10 (by |tau| among
  significant) replication rate.
- C3 bootstrap pick stability (mice, PRIMARY consistency): 500 resamples of pools (with replacement) per contrast (8),
  round-1 NES pick recomputed; stability = share of resamples whose pick equals the full-data pick; plus mean Jaccard of
  the resample top-5 vs the full-data top-5 (top-5 = largest |tau| among significant).
- C4 profile agreement (mice and ants): Spearman correlation of the round-1 t vectors (over the B neurons) between
  matched contrasts (mice: wt vs het per transition, social vs fear per position; ants: v3 2v6 vs v4 2v6 vs v4_infested
  2v6, the same treatment contrast in three experiments). Ants: also top-10 (by p) of one experiment replicating (same
  sign, p < 0.05) in the other two.
- C5 v1 <-> v2 content match (mice, descriptive): for each pick, the most correlated neuron of the other model
  (Pearson over a fixed sample of 200,000 analysed frames of the frame-max code), its r, and whether that neuron moves
  the same way (same sign, Bonferroni-significant) in the same contrast.

## (b) Interpretability metrics (no human), per pick, summarised by the median over the pick set
Top frames = the K = 16 frames with the highest frame code, at most one per video, in the analysed windows (the
explorer rule). v1 per-patch maps: the explorer's cached maps of these frames (32 x 32 grid; patch cache of the
published v1 page). v2 per-token maps: recomputed from the stored DINOv3 tokens through the frozen SAE (v2f_heat Enc,
identity: map max = stored frame code), max-pooled 2 x 2 to the same 32 x 32 grid.
- S1 effective area (PRIMARY interpretability, lower = more localised): exp(entropy) of the map mass / 1024 cells.
- S2 single-blob share (PRIMARY interpretability, higher = one place): share of the map mass in the largest 8-connected
  component of cells >= 20% of the map max.
- Not computed (cannot be without new labels): share on a single animal and on contact zones (no per-mouse identity /
  pose for mice v1); share inside the animal mask is ~1 by construction for both (both encode mask tokens only).
- T1 temporal locality (descriptive): duty cycle (share of analysed frames with code > 0) and mean active-run length (s).
- P1 top-frame purity (descriptive; BIASED towards v2 because DINOv3 is v2's own input): mean pairwise cosine of the K top
  frames' mask-mean DINOv3 tokens minus the same for K random analysed frames (mean of 20 draws).
- P2 behaviour purity (descriptive): among annotated frames (Y_nn / Y_np / Y_nt not missing), top 1% by code: share
  with nose-nose (nn or np) and with nose-tail (nt), and lift = share / base rate.
- By-eye naming of top sheets / maps by ONE observer (this agent), stated as such.

## (c) Comparison rule
For each PRIMARY metric (C2 top-10 replication, C3 pick stability, S1, S2) the v2 - v1 difference with a 95% bootstrap CI
(resampling transitions for C2 / C3, picks for S1 / S2). v2 is WORSE on a metric if the CI excludes 0 in v1's favour;
'at least as good' = not worse on any primary metric. Descriptive metrics are reported, not voted. Low n (4-8
transitions, ~5-15 picks) is stated next to each number.
If v2 is worse on a primary metric: diagnose from the maps / sheets, write an amendment here (dated, before scoring),
then test the fix.

## Budget puzzle (task 3), measured before this file from result.json and the page data only
To report: hits per budget for v1 / v2.0 / frozen v2 per contrast, and the page mechanism. No change of the NES test
scheme is proposed unless the measurements show a real budget effect in the result files themselves.
