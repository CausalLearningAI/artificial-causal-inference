# ECI v2.21 pre-registration: why NESS misses the odour corner, cross-contrast consistency, concept-level fixes

Written 2026-12-17 BEFORE any number of sections 2-4 was computed. Already seen when writing (and therefore not a
test of anything): the page rows of draft_v220_explorer; the NES p-rule first picks of every mice A transition
(v2 mean: #67 in 15 of 16 transition x budget cells, wt 4->5 at 256 = #203; v1 mean at 256: 8 different neurons);
the hidden v2 NESS family A run (results/vision/eci_v212d/ness/mice/v2tmp_PREDk16_s2901/dines): forward round 1 has an
"ess" of 2.4-12 of 72 rows, best p 3e-4..3e-2 in 6 of 8 transitions, het/wt 1->2 = 30 set-aside "undetermined" atoms;
the page blocks NESS family A (build_atlas_v37.py DINES_A_BLOCK). v1 page rows use the whole-habituation window (hwhole),
the v2 rows the last 15 min ('full').

## 0. Fixed inputs
- Models: v1 = fg448al (1024 latents, results/vision/mice/eci/nes/<v1>/_cache); v2 = frozen PREDk16 s2901 (4096,
  results/vision/eci_v2_nes/mice/nes/v2tmp_PREDk16_s2901/_cache). Per-video mean activation of codes_max (PRIMARY
  outcome), window 'full' for BOTH models (habituation = its last 15 min). Budgets 256 (PRIMARY) and 128 = first k
  latents, as on the page.
- Contrasts: family A = 8 paired transitions (wt/het x 1->2, 2->3, 4->5, 5->6; 36 pools each); family B = het vs wt
  at each of 6 stages (72 pools).
- Frame sample: the v2.20 200,000-frame sample (v219_interp.layout analysed rows, rng seed 220), codes of every latent
  of both models. "Mouse at the odour corner" = >= 1 stored v2 animal token in the top-right 12 x 12 cells of the
  64 x 64 grid (v2.20 B2 definition), computed on ALL stages (no stage information).

## 1. Diagnosis of NESS on family A (descriptive; no threshold to tune)
- D1 the size covariate: per transition, share of pools whose mean n_fg goes up, paired t of the n_fg change, and the
  in-sample AUROC of the within-pool-centred n_fg for the stage label (1.0 = n_fg alone reveals which video is which).
- D2 rerun NESS (src/eci/dines.py, page settings: alpha 0.05, Bonferroni, ridge, seed 0, clusters = pool) on family
  A, mean, budgets 128 / 256, in two arms: W = centred n_fg (page/hidden run, must reproduce the stored selected sets
  exactly: identity check) and W = none. Report per transition: round-1 atom and p, round-1 p and rank of v2 #67 /
  v1 #49, reported set, kept / undetermined / set-aside counts.
- D3 NES round-1 (paired t, no nuisance) p and rank of v2 #67 and v1 #49 per transition, and the same with the n_fg
  change as a linear nuisance (NES nuisance=(Na, Nb)).

## 2. Consistency (measure)
- Concept groups (fixed now): per model, average-linkage agglomerative clustering of the first 256 latents on
  distance 1 - r, r = Pearson r of the frame codes on the frame sample, cut at distance 0.5 (members' average r >=
  0.5). Latents silent on the sample are singletons. One clustering per model, used for every method below.
- K1 first-pick agreement over the 8 transitions (and over the 6 B stages): (a) neuron level: size of the largest set
  of contrasts sharing the same first pick, and the share of contrast pairs with the same first pick; (b) concept
  level: the same with "same concept group" instead of "same neuron". For: NES p rule (current code) and NESS (page
  settings) x v1 / v2 x budgets 256 / 128; NESS uses the first REPORTED atom (kept or undetermined).
- K2 splitting test (v2 and v1, mean, budget 256 and full width): per transition, the number of latents that are
  Bonferroni-significant at round 1 (NES paired t) AND in the concept group of the corner neuron (v2 #67, v1 #49);
  the round-1 p of the concept sum (sum of the members' per-video mean activations) vs the best member's p.
- K3 the odour-corner neurons: per model, latents with frame-sample AUROC >= 0.70 for "mouse at the odour corner"
  (all stages); their frame r with #67 / #49; which of them NES picks first anywhere.
- K4 bootstrap first-pick stability (v2.19 C3 definition: 200 pool resamples, round-1 argmin p over the budget):
  mean over the 8 transitions, at neuron and at concept level (concept of the first pick).

## 3. Fixes (declared now; scored on the 8 transitions, both models, budget 256 PRIMARY)
- F1 concept-level NES: the units tested are the concept groups of section 2 (within the budget prefix); outcome =
  sum of the members' per-video mean activations (linear in the codes, so equal to the per-video mean of the summed
  code); NES paired, p rule, Bonferroni over the number of concepts tested.
- F2 shared-effect pooled NES (meta-contrast): onset = {1->2, 4->5}, removal = {2->3, 5->6}; per pool (all 72 pools,
  wt and het), Za = mean of the pool's two "before" videos, Zb = mean of its two "after" videos (both odours);
  NES paired p rule, Bonferroni; at neuron and at concept level (F1 units). Replication criterion: a pooled pick is
  "replicated" if it has p < 0.05 with the same sign in each of the 4 component transitions (wt/het x social/fear).
  Leave-one-odour-out: pool social only (1->2 / 2->3, 72 pools) and fear only (4->5 / 5->6); agreement of first picks.
- F3 NESS on family A without the post-treatment covariate (W = none), as D2's second arm.
- Scored after (no other criterion): K1 (a) and (b) and K4 for F1 vs neuron-level NES; F2 replication of the pooled
  picks; F3 reported / kept counts; plus a null check for F1 and F2: 20 random sign flips of the pool differences per
  search, number of searches with >= 1 selection (expected about 1 of 20 at alpha 0.05).
- Reading (declared): a fix "makes discoveries consistent" if, at budget 256 on both models, concept-level first-pick
  agreement (K1 b) over the 8 transitions is >= 6 of 8 and the sign-flip null selects in <= 2 of 20 shuffles per
  search on average.

## 4. Family B false-positive check (descriptive)
- For every family B pick (NES and NESS, v1 / v2, mean, budgets 128 / 256): genotype p under a permutation of the
  genotype labels WITHIN recording month (pool's modal month in experiment.csv; 10,000 permutations) vs the plain
  Welch p. Flag "month-confounded" when the within-month permutation p > 0.05.
