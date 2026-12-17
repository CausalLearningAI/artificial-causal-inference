# ECI v2.22 declaration: page rules for the do-pilot explorer (what counts as a discovery, what is shown, how maps are drawn)

Written 2026-12-17, BEFORE any v2.22 number is computed. **These rules are post hoc**: they were chosen after reading the four
v2.21 reviews of the v2.20 page (results/vision/eci_v221/page_review.md, interpretability.md, false_positives.md and their
null / activity outputs). They are clean-up rules, not a confirmatory test; every number they produce must be read with that
in mind. The fourth v2.21 review (concept-level testing, scripts/eci/v2/v221_prereg.md) is still running and is NOT part of
v2.22; the page keeps a hook for it (a per-row `concept_test` field the template shows when present; v2.22 writes none).

Inputs that do not change: the v2.20 search outputs (NES p rule, results/vision/eci_v220/nes/<spec>/<sae>; frozen-v2 NESS
results/vision/eci_v212d/ness; v1 NESS / family C results/vision/eci_atlas_v37/methods), the v2.20 per-video caches, the
frozen dictionaries (v2 = PREDk16 mice s2901 / ants s2903 / frogs + tadpoles s3001; v1 = fg448al / antsfg / frogsfg).
No search is re-run with different settings; the rules below hide rows of the existing outputs, add measured columns, or
change presentation. Budgets 128 and 256, readouts mean activation, bout rate, latency.

## A. What counts as a discovery (v1 and frozen v2 alike unless stated)

R1 activity floor. A neuron is eligible only if BOTH
  (a) its median over ALL videos of the domain (the model's per-video cache, window 'full') of the per-video share of
      frames with frame code > 0 is >= 0.01, and
  (b) its 0.95-quantile bout threshold (the bout runner's cached threshold, bout_thresholds_n2000000.npz) is > 0.
  Rows of an ineligible neuron are hidden in every contrast, readout, budget and method. The search is NOT re-run without
  it (the next neuron is not promoted). Known to remove (v2.21 reviews): mice v2 #178 (A_wt_1to2 latency) and #220
  (A_het_1to2 latency; NESS B_stage6 bout rate). Expected to remove nothing else; measured and reported.

R2 later-round NES picks. A pick of round >= 2 (NES, every family incl. v1 family C) is shown only if its own marginal
  test passes Bonferroni: the round-1 statistic of that neuron in the same search (paired one-sample t on the per-pool
  changes for family A; Welch t for two-sample contrasts, incl. family C = het vs wt per-pool changes), two-sided p from
  the t distribution, p <= the round-1 Bonferroni level of that search (0.05 / number of neurons tested in round 1, as
  NES). Otherwise hidden.
  Reported corrected p: for every shown NES and NESS row, the Westfall-Young maxT FWER p of its round-1 statistic
  (10,000 sign flips for paired, 10,000 label permutations for two-sample, maximum |t| over every neuron tested in round 1
  of that search; floor 1e-4), shown next to the page p as "maxT p". This is the multiple-testing-corrected p.
  Known to remove (v2.21 false_positives.md): v2 mice NES B_stage2 bout rate #141 (256) and #17 (128), A_wt_1to2 latency
  #248, A_wt_5to6 latency #108 (all conditional-only picks). Other later-round picks may also fail; measured.

R3 NESS. A NESS row is shown only if its status is 'kept' AND p <= its threshold. 'undetermined' atoms are never shown
  as discoveries. Known to remove: ants v2 #156 (infested vs healthy t2+6, both readouts), tadpole En1 #9 and #39; the v1
  NESS 'undetermined' rows. NESS stays unshown for paired mice transitions (as v2.20).

R4 v1 window. v1 mice NES rows use the runners' 'full' window (habituation = its LAST 15 min, as v2) for transitions
  1->2, 4->5 and stages 1, 4 (v2.20 relabelled the whole-30-min 'hwhole' rows instead). The v2.20 v1 runs already hold the
  'full' rows from the same runner call, so no rerun is needed: the build reads them. v1 per-video values of mice use the
  'full' window too. v1 NESS (DINES) and v1 family C exist only on the whole 30 min (hab_window whole30): their rows of
  B_stage1, B_stage4, C_1to2, C_4to5 are hidden ("not recomputed on the last-15-min window").

R5 confound labels (presentation of A). Every contrast carrying the page's confound flag (ants v3 t=2 vs 8: day;
  infested vs healthy t2 / t6 / t2+6: day and colony; every frogs and tadpole genotype contrast: recording session)
  gets a visible banner "Confounded: not interpretable as a treatment effect" above its discovery list. Mice het vs wt
  gets a one-line note with the v2.21 camera-period permutation result (false_positives.md section 2-3) and each of its
  rows shows its camera-period-stratified maxT p (labels permuted within camera period, 10,000).

R6 mice transitions (presentation of A). Next to each family-A pick: n_sig = number of neurons of that search whose round-1
  p passes the round-1 Bonferroni level ("k of m searched neurons changed"), and the drift ratio = |t transition| /
  |t placebo| of the same neuron, genotype, readout and budget, where the placebo is that genotype's habituation of the
  same odour block (1->2, 2->3: stage 1; 4->5, 5->6: stage 4), first 15 min vs last 15 min, paired t (the v2.21 placebo
  definition; bout rate of the first half counts a bout crossing minute 15 in both halves). Mean activation and bout rate
  only (latency: not defined). Display only; no row is hidden by R6.

R7 latency and data hygiene. Latency rows are hidden when > 50% of the units of either arm are censored (no bout before
  the window cap). Remaining latency rows are shown only behind an "exploratory readouts" toggle (off by default). The
  tadpole censoring counts are fixed (they read "0/0"). The pooled ants contrast v3_2_vs_6_8 is removed from the data files.

## B. Presentation
R8 NESS view note: "NESS is not defined for paired phase transitions (animal size changes with phase); use NES."
R9 the "Discoveries on the frozen v2" box is labelled "Superseded: an older search over all 4,096 neurons with the
  largest-|tau| rule; it does not match the explorer". Above it, an auto-generated summary from the explorer's own shown
  lists (budget 256, NES, mean activation and bout rate): mice first-pick recurrence over the 8 transitions per readout,
  and per domain the shown pick count. No text beyond counts taken from the data.
R10 names shown as "unreviewed label: <text>" where a by-eye name exists (the frozen-v2 box names for the same neuron id
  and model), never "interpretation: tbd" next to them. Dead controls removed: SOMP / average pooling options, "NESS
  coming", subgroup chips of models with no subgroup runs (frozen v2), the per-neuron "active" share (replaced by token
  coverage: median number of active tokens in a frame where the neuron fires, from the v2.22 activation-mass pass, v2
  mice and ants).
Default view: model v2 (frozen), mean activation, budget 256, NES.

## C. Maps and clips (frozen v2 mice and ants; v1 assets unchanged)
R11 crop: top clips (single frame and 1 s) are cut to a 320 px square of the source frame around the clip's activation peak
  (mice shown at 224 px, ants at 320 px). A clip stays whole-frame when any of its frames keeps < 80% of its activation
  mass (sum of positive token codes) inside the crop. Reported: share of clips cropped / whole, and the honesty check that
  the outlined per-frame max token is inside the shown tile.
R12 outline: every active token (code > 0) is enclosed by a thin white contour (the boundary of the union of active
  token cells, ~1 tile px with a dark edge), on top of the heat, on top clips.
R13 ranking: top clips are ranked by activation mass (sum of the neuron's token codes over the frame's tokens, averaged
  over the clip's frames) instead of the frame max. Mass is computed for EVERY frame of every video of the domain for the
  neurons that get clips, by re-encoding the stored DINOv3 tokens (eci_tokens/v2_full; never re-extracted) through the
  frozen SAE, restricted to the needed latents (threshold mode is per latent, so the codes are identical). Identity check:
  the max over tokens of the recomputed codes == the stored frame code (codes_max). Least clips, histograms, firing rates
  and bar traces keep the frame code.

## D. Measured and reported (before = v2.20 page, after = v2.22 draft)
- Shown discoveries per model x domain x method at budget 256 (and 128), and which rule removed each removed row.
- Mice first-pick consistency over the 8 transitions (distinct first picks, most frequent pick and its count), mean
  activation and bout rate, v1 and v2.
- Hard-to-see tile share: share of rendered top tiles whose hot area (cells >= 0.2 x tile max, in tile px) < 100 px^2,
  v2 mice and ants, frame and 1 s clips.
- Checks: v2f_explorer_check.py (page == filtered outputs, 0 mismatches), filtered outputs == raw outputs minus the
  declared drop list (exact), browser test atlas_v37_pagetest.py.

## Amendment A1 (2026-12-18, coordinator request after the v2.21 consistency review; written before any v2.22 page number)
Source: results/vision/eci_v221/consistency_ness.md / .json (commit b1c087c; rules declared in scripts/eci/v2/v221_prereg.md,
c701c3b). R8's wording is replaced by R16.
R14 pooled onset / removal rows (mice, v1 and v2). The v2.21 F2 pooled shared-effect NES (onset = 1->2 + 4->5, removal =
  2->3 + 5->6; all 72 pools, wt and het; both odours, social only, fear only; budgets 128 / 256; mean activation) is shown
  as the headline block at the top of the mice transitions view, above the per-transition NES rows (which stay). Values are
  copied from consistency_ness.json (F2_pooled: neuron picks with tau and paired-t p; replication; sign-flip null), not
  recomputed. A pooled pick is marked "replicated" only if it passes the review's 4-of-4 rule (p < 0.05, same sign in each
  of the 4 component transitions); the rule is evaluated there only for the both-odour searches, so single-odour rows show
  "replication not evaluated". The null line (searches with >= 1 pick out of 20 sign flips) is shown per both-odour search.
  Known content: v2 #67 in 6/6 pooled searches at both budgets, null 0/20; v1 #175 (onset) and #150 (removal) replicate
  4/4 at 256, social vs fear disagree. These rows are outside the NES result files and are not part of the budget check.
R15 every family B (mice het vs wt per stage) row carries an "unconfirmed" label: no neuron recurs across the 6 stages,
  none of the 12 v2 picks reaches Bonferroni after stratifying by recording month (descriptive), many shrink after the
  animal-size adjustment (v2.21 false_positives.md). Rows are not hidden.
R16 the NESS block text for paired transitions reads: "NESS not shown for paired phase transitions: its animal-size
  covariate is itself changed by the phase (it separates the two phases with AUROC up to 0.997), leaving almost no
  information; see NES and the pooled rows."
