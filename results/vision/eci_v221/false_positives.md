# ECI v2.21: are the v2 do-pilot discoveries false positives? (adversarial audit, 2026-12-17)

Question (from the PI): several frozen-v2 discoveries on the do-pilot page look like false positives. Are the NES / NESS
p-values and discovery counts trustworthy?

Short answer. The p-values themselves are honest: under label-permutation and sign-flip nulls NES makes a false pick in
1-3% of searches (nominal 5%), NESS in 3-8% (slightly too many). What is NOT trustworthy is what the discoveries *mean*:
(1) a mouse phase transition changes 32-74% of all neurons at once, and the same happens in a no-stimulus placebo, so the
single neuron NES reports is one arbitrary member of a global shift; (2) every ants, frog and tadpole discovery sits in a
contrast that is confounded with recording day / colony / date, and permutations that keep that confound reproduce the
discoveries; (3) a handful of page rows are plain false positives: NES "conditional-only" picks and NESS "undetermined"
atoms whose own marginal effect is null.

Code: scripts/eci/v2/v221_null.py (+ .sh, Slurm, CPU, ~10 s per model), scripts/eci/v2/v221_report.py.
Data: the per-video caches of the v2.20 page runs (results/vision/eci_v220/nes/<spec>/<sae>/_cache) and n_fg.
Outputs: results/vision/eci_v221/null/ (tables.md, null_counts.csv, rows_*.csv, v2_mice_rows.md, <spec>/*.json).
Reproduction: the recomputed NES and NESS selections match the page in 120/120 settings for v2 mice, 108/108 v2 ants,
24/24 v2 frogs, 24/24 v2 tadpoles (v1: see "page issues").

## 1. What the test is, and its weak points

NES (src/eci/nes.py), per contrast x readout (mean activation, bout rate, latency) x budget (first 128 / 256 neurons):
- Unit of analysis = the video. Mice transitions (family A): one change per pool, Zb - Za, 36 pools per genotype; round 1
  = one-sample t on the 36 changes. Mice genotype (family B): one video per pool at one stage, 36 het vs 36 wt, round 1 =
  Welch t. Ants / frogs: one video = one unit, Welch t.
- Rounds >= 2: OLS on the already-picked neurons (shared slope + median-split strata), "effect not explained by the
  picks". Bonferroni at 0.05 / (neurons active in >= 1% of units still in play), separately for each of the 84 mice
  searches on the page (no correction across contrasts, readouts or budgets).
- Pick = smallest p (since v2.20). Page NES runs use no covariate (--nuisance none).

NESS (src/eci/dines.py): forward selection on a linear GCM statistic with a normal reference (no small-sample
correction), W = per-video animal size n_fg, then a backward subset check; it REPORTS "kept" and "undetermined" atoms,
and undetermined atoms carry no p-value requirement.

Weak points found (measured below):
- W1 Mice transitions are not a clean contrast. Odour order is fixed and every phase is its own video that begins after the odour bag is placed or removed
  (handling), so "transition" = odour + handling + time-in-session. 32-74% of neurons pass Bonferroni in round 1
  (v2, mean activation, budget 256: 83-190 of 256 per transition). NES then stops after ONE pick in almost every
  transition ("round 2: no overlap": the picked neuron moved in 36/36 pools), so the reported neuron is the
  lowest-noise member of a global shift. This explains the "inconsistent across similar contrasts" impression: the
  top t-values are near-ties (e.g. placebo het stage 1: #67 t -16.6, #58 -15.9, #42 +14.5).
- W2 Conditioning on picked neurons, which are themselves affected by the treatment, can manufacture an effect in a
  neuron whose marginal effect is zero ("conditional-only" picks, rounds >= 2). Global nulls cannot detect this,
  because under a global null there is no round 1.
- W3 NESS reports "undetermined" atoms whatever their p-value (page rows with p 0.003-0.10 at levels of 2e-4 / 4e-4).
- W4 NESS uses a normal reference for the GCM statistic at n = 27-81: slightly anti-conservative (section 2).
- W5 Confounding by design: ants contrasts with day / colony, frogs and tadpoles with recording date, mice genotype with
  camera period (BL 14 het / 7 wt, BR 2 / 0, TR 20 / 29). NES tests the contrast it is given; it cannot see a confound.
- Not a problem in practice (measured): heavy tails / zeros / censored latency. Per-video readouts average 4500+ frames,
  so the t-tests are close to their permutation versions (perm p and t p agree; FWER below nominal). Pools repeating
  across stages: within one family-B search each pool appears once; family A uses one change per pool.

## 2. Null and placebo checks: realized false-positive rate

Nulls, same code and settings as the page: B-free = labels permuted across units (200 per search for NES, 50 for NESS);
B-strat = labels permuted WITHIN camera period (mice) / recording day (ants) / date (frogs, tadpoles), which keeps the
arm-by-stratum imbalance, i.e. keeps the confound; A-signflip = each pool's change sign-flipped at random (200 per
transition). "Realized FWER" = share of searches with >= 1 pick (nominal 5%). Expected false picks = mean picks per
null search x number of page contrasts, summed over readouts (mean, bouts, latency) and budgets (128, 256).

| model / domain | method | page picks | expected false picks, exchangeable null | realized FWER per search (range) | expected picks, confound-keeping null |
|---|---|---|---|---|---|
| v2 mice | NES | 72 | 1.5 | 1.2-2.9% | B only: 1.3 (FWER 1.9-5.1%) |
| v2 mice | NESS | 12 | 1.9 | 4.3-6.0% | 2.4 (5.0-8.3%) |
| v1 mice | NES | 67 | 1.5 | 0.8-2.7% | B only: 2.0 (2.9-7.2%) |
| v1 mice | NESS | 23 | 2.2 | 4.0-7.0% | 4.0 (8.3-12.7%) |
| v2 ants | NES | 29 | 1.2 | 0.9-3.0% | 25.6 (14-48%) |
| v2 ants | NESS | 14 | 2.9 | 2.9-7.6% | 13.6 (3-35%) |
| v1 ants | NES | 30 | 1.1 | 0.6-3.4% | 23.4 (3-49%) |
| v2 frogs | NES | 8 | 0.2 | 0.8-2.8% | 8.0 (50-100%) |
| v2 frogs | NESS | 2 | 0.9 | 4-13% | 2.6 |
| v1 frogs | NES | 6 | 0.2 | 0.5-2.8% | 6.5 |
| v2 tadpoles | NES | 13 | 0.2 | 0.8-2.8% | 13.0 (50-100%) |
| v2 tadpoles | NESS | 7 | 0.4 | 0-7% | 7.0 |

Reading:
- NES is conservative under exchangeable nulls in every domain (realized FWER <= 3.4% at nominal 5%). NESS is close to
  nominal for mice and slightly above it elsewhere (up to 8% ants, 13% v2 frogs bout rate at budget 128, n = 27).
- Mice: page counts are far above the null (72 vs 1.5 for v2 NES). The camera period alone adds little: the
  period-keeping null gives 1.3 expected genotype picks vs 19 on the page. So mice discoveries are not statistical
  noise.
- Ants: on the unconfounded contrasts (v2 1 vs 2, v3 2 vs 6, v4 2 vs 6, v4_infested 2 vs 6) the day-keeping null gives
  FWER 1-4% (NES) and NOTHING is on the page there. On the confounded contrasts (v3 2 vs 8, v3 2 vs 6+8, infested vs
  healthy t2 / t6 / t2+6) the day / colony-keeping null re-finds a pick in 28-100% of searches (NES, mean activation).
  The 25.6 expected picks vs 29 on the page say: every ants discovery is explained by day / colony.
- Frogs and tadpoles: genotype is (almost) perfectly confounded with recording date. Juvenile FoxP1 vs WT: 1 of 11
  dates holds both genotypes (6 of 27 frogs); juvenile En1 vs WT and both tadpole contrasts: no date holds both. The
  date-keeping "null" is then (nearly) the real labelling and returns the page discoveries; there is no data to separate
  genotype from batch.

Placebo, mice (no stimulus change): habituation first 15 min -> last 15 min, paired NES, v2, budget 256: 77-146 of 256
neurons pass Bonferroni (mean activation 111-146, bout rate 77-127). v2 #67 (the page's main transition neuron) is the
top pick of the het social-habituation placebo (t -16.6); at the odour onset it moves by t +17.8 (het 1->2). Over the 32
round-1 mean / bout-rate transition picks, |t transition| / |t placebo| (same neuron, genotype, odour block) has median
1.76; only 9 / 32 exceed 2x. v1 is similar (median 2.31, 18 / 32 above 2x). So most of a transition pick's effect is of the
size of the drift that happens with no odour at all.

## 3. Every v2 mice discovery on the page

84 page rows = 65 distinct (method, contrast, readout, neuron); full table with every column in
results/vision/eci_v221/null/v2_mice_rows.md (rows_v2f_mice.csv). Columns there: tau (code units / bouts per min / s),
page p, Bonferroni level, share of videos with readout > 0, median per-video share of frames where the neuron fires,
marginal permutation p (100k sign flips or label permutations; floor 1e-5), Westfall-Young maxT FWER-adjusted p over
every tested neuron of that setting (10k; floor 1e-4), the same with labels permuted within camera period (B), n_fg
(animal size) adjusted p, half-split replication (share of 200 random halves of the pools where the held-out half gives
p < 0.05 with the same sign).

Summary (rows, out of NES-A 53 / NES-B 19 / NESS-B 12):
- Marginal permutation p < 0.05: 52 / 18 / 12. maxT FWER p < 0.05: 51 / 17 / 11.
- Fail outright (false positives as reported): NES B_stage2 bout rate #141 (round 2, budget 256: marginal t -0.95, perm p
  0.35, half-split replication 0.03); NES B_stage2 bout rate #17 (round 2, budget 128: perm p 0.018, maxT 0.67);
  NES A_wt_1to2 latency #248 (round 2: perm p 0.16, replication 0.00); NES A_wt_5to6 latency #108 (round 2: maxT 0.80);
  NESS B_stage2 mean #29 (maxT 0.055, period-stratified maxT 0.082, replication 0.67). All four NES ones are
  conditional-only picks (W2).
- Near-silent neurons (fire in < 1% of frames of the median video): #220 (NES A_het_1to2 latency, budget 256: 0.2% of
  frames; NESS B_stage6 bout rate: 0.16%) and #178 (NES A_wt_1to2 latency, 0.22%). These are the "almost no
  activation" maps; their effects are real (perm p 1e-5) but rest on rare events.
- Camera period (B only): 16 / 19 NES and 11 / 12 NESS rows keep maxT p < 0.05 when labels are permuted within period;
  extra failures: NES B_stage4 latency #163 (0.058).
- Animal size: with n_fg as a covariate, only 6 / 19 NES-B and 4 / 12 NESS-B rows stay below their Bonferroni level (A:
  40 / 53). n_fg may sit on the causal path (genotype -> body size; odour -> spreading out), so this is a sensitivity,
  not a verdict, but most genotype hits are "het mice take more / less space".
- The transitions (NES-A round 1) are statistically rock solid (perm p 1e-5, maxT 1e-4, replication 1.00 in every row);
  their problem is specificity (section 2 placebo), not significance.

## 4. Fixes, and how many v2 mice rows survive each (cumulative; NES-A / NES-B / NESS-B, of 53 / 19 / 12)

| step | rule (declare a priori) | survive |
|---|---|---|
| 0 | current page | 53 / 19 / 12 (84) |
| F1 | permutation inference: Westfall-Young maxT FWER p < 0.05 (sign flips for transitions, label permutation for genotype) on the round-1 statistic; a later-round pick is kept only if its own marginal effect also passes; NESS reports only atoms with p <= level (drop "undetermined" above the level) | 51 / 17 / 11 (79) |
| F2 | + activity floor: neuron fires in >= 1% of frames in the median analysed video; + half-split replication >= 0.8 | 49 / 17 / 10 (76) |
| F3 | + genotype labels permuted within camera period (maxT p < 0.05) | 49 / 16 / 10 (75) |
| F4 | + n_fg (size) adjusted p below the Bonferroni level (sensitivity) | 38 / 6 / 4 (48) |
| F5 | transitions only: |t| at least 2x the same neuron's no-stimulus habituation drift (mean / bout rate rows) | 9 of 32 |

Recommended (principled, cheap, a few seconds per model):
1. F1 + F2 + F3 as the page rule. It removes the 4 conditional-only picks, NESS #29 and the 2 near-silent neurons
   (#220, #178), plus NES #163 latency on the period check: 84 -> 75 rows. Elsewhere: ants v2 NESS #156
   (infested vs healthy t2+6, mean and bout rate, budget 256: page p 0.006 / 0.009 at level 2e-4, marginal perm p
   0.52 / 0.64) and tadpole NESS En1 #9 / #39 (p 0.005-0.10 at level 4e-4) are removed by the NESS p <= level rule.
2. Report a transition neuron together with the number of neurons that changed (e.g. "#67, 1 of 179 / 256 changing")
   and its drift-placebo ratio; better, replace the raw transition by a contrast against a no-stimulus control window
   (habituation early -> late), since otherwise NES picks the lowest-noise neuron of a global state change.
3. Show ants, frog and tadpole contrasts whose arms share no recording day / date as "confounded: not interpretable"
   instead of listing discoveries (today: all 29 v2 ants NES rows, all frog and tadpole rows).
4. For NESS: use a t / permutation reference for the GCM statistic at n < 100 and require p <= level for every
   reported atom; do not run it on the mice paired family as configured (the v2.12d NESS output for A_het_1to2 mean
   reports 30 "undetermined" atoms with p 0.13-0.95; the page correctly hides family A NESS).
5. Holdout replication as the confirmation step: select on half of the pools, test the picks on the other half (the
   half-split rate above is an estimate of what that would give: 79 / 84 rows replicate in >= 80% of splits).

## Page issues found on the way
- v1 mice rows on the page are NOT the declared v2.20 setting: for transitions 1->2, 4->5 and stages 1, 4 they use the
  WHOLE 30-min habituation (runner window "hwhole"), while v2 uses its last 15 min; 18 of 120 v1 settings differ from
  the "full" window (e.g. A_het_1to2 mean 128: page #62 = hwhole, full window gives #53). So v1 and v2 are not compared
  on the same windows there. The v1 per-row checks in rows_v1_mice.csv used the last-15 window and do not describe the
  v1 page rows of those contrasts.
- v1 ants NESS selections exist (recomputed) but are not on the page (12 settings with picks, page none).

## Caveats
- Permutation p-values have floors (1e-5 marginal, 1e-4 maxT); NESS nulls use 50 permutations per search, so their
  FWER has a binomial SD of about 1-3 points per cell.
- maxT is computed on round-1 (marginal) statistics; it does not validate the conditional meaning of later rounds.
- Bout counts in the placebo's first half count a bout crossing minute 15 in both halves (approximation; mean
  activation is exact).
- The within-stratum null for frogs / tadpoles / some ants contrasts is (nearly) the identity because strata hold one
  arm; it shows confounding, not calibration.
