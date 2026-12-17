# ECI v2.20 pre-registration: redundant / irrelevant hits, cross-contrast consistency, map readability (+ p-rule explorer)

Written 2026-12-17 BEFORE any number below was computed. Already seen when writing: v2.19 results (summary.md,
amend_a1.md, interp.md: v2 maps more localised, S1 0.015 vs 0.030), the published page data, and one sheet by eye
(v1 #49, interp/sheets/fg448al_n49.png: heat at the top-right corner where the odour bag sits, a mouse often there;
silent on some odour-stage frames with the bag visible and no mouse at the corner). Also seen: the v1 page rows were made
by the NES code BEFORE the 2026-10-04 overlap fix (they hold rounds 2-4 that the current code stops before).

## 0. Fixed inputs
- Pick rule: NES greedy pick = smallest p (scale-free), PI-approved 2026-12-17; applied to every v1 and frozen-v2 NES
  set on the page (scripts/eci/v2/v220_nes.sh, results/vision/eci_v220/nes/). v0 (the original-paper replication) keeps
  the paper's |tau| rule (it is a replication; stated on the page). NESS already orders by p (unchanged).
- Models: v1 = fg448al / antsfg / frogsfg (1024); v2 = frozen PREDk16 s2901 / s2903 / s3001 (4096).
- Analysis set for sections 1-3 (both models on equal terms): current NES code, p rule, window 'full' (mice habituation =
  its last 15 min), outcomes mean activation (PRIMARY), bout rate, latency; budget 256 PRIMARY, 128 secondary.
  Mice: families A (8 transitions), B (6 stages), C (4 genotype x transition); ants: the 8 page contrasts; frogs /
  tadpoles: 2 contrasts each.
- Frame sample for code correlations: mice = the v2.19 200,000-frame sample (BeeGFS eci_codes/v219); ants / frogs: a
  fixed random sample of 100,000 analysed frames (seed 220).

## 1. Redundancy and irrelevance (measure)
- R1 within-list duplicates: for every list (model x contrast x outcome x budget) with >= 2 picks, every pair: Pearson r
  of the frame codes on the frame sample. Near-duplicate pair := r >= 0.8 (the v2.19 concept threshold). Report share
  of lists with >= 1 near-duplicate pair, and share of pairs. Secondary, descriptive: r of the per-unit outcome values
  the search tests; SAE decoder cosine.
- R2 page-level duplicates: union of the picks a model lists in one domain (every contrast, outcome, budget 128 / 256):
  number listed vs number of concept groups (greedy: neurons in ascending best-p order; a neuron joins the first group
  whose representative has frame r >= 0.8 with it, else starts a group). Duplicate share = 1 - groups / listed.
- I1 off-animal share (mice; the only domain where v1 and v2 maps share a geometry): for each pick with maps, over its
  16 top frames (one per video), the share of positive map mass on 32 x 32 cells that hold NO stored v2 token of that
  frame (stored tokens = mask v5 tokens of frames t-2..t+2: a dilated animal mask). Off-animal pick := share > 0.5.
  Sanity gate BEFORE reading any off-animal number: v1 #123 (tails) must have share < 0.3, else the geometry is wrong
  and I1 is not reported.
- I2 size proxy: round-1 pick does not survive the per-video foreground-size covariate (runner's size_adjusted.csv).
- I3 confounded contrasts: hits in contrasts flagged confounded (ants analyses.json 'confound'; v3 2 vs 8 = day).
- Why NES lets them through (diagnosis, descriptive): for near-duplicate pairs inside one list, the round of each and
  the conditioning in force (NET adjusts linearly on the selected neurons with <= 2 strata per neuron, so a neuron
  correlated r ~ 0.8 at frame level can still carry an effect "not predicted" by the first at video level); for
  page-level duplicates, how many come from the same concept found in different lists (contrast / outcome / budget).

## 2. Fixes (declared now; applied to the page)
- F1 default view = the NES-selected set only (already the case for rows; the page's 'top-by-p when nothing selected'
  lists for ants stay but are labelled "not selected").
- F2 concept grouping: on the page every listed neuron gets its concept group (R2 rule, r >= 0.8, per model x domain);
  "All discovered neurons" shows one row per group (representative = best p) with the members named; per-contrast lists
  mark a pick "same concept as #k" when an earlier pick of the SAME list is in its group.
- F3 off-animal flag (mice): a neuron with I1 share > 0.5 gets the flag "fires mostly off the animals (x% of its map
  mass)". No neuron is hidden.
- F4 confound flag: unchanged (already shown per contrast).
- Scored after: R1 / R2 counts as shown by default (groups instead of neurons); no other criterion.

## 3. Consistency across contrasts (measure; mice, mean activation, budget 256, p rule)
- K1 recurrence: for each selected neuron (any round) over the 18 contrasts (A 8, B 6, C 4): number of contrasts.
  Report per model: max recurrence, neurons selected in >= 3 contrasts, share of all picks that are such recurrent
  neurons; the same at concept level (R2 groups); first-pick agreement over the 8 transitions.
- K2 sign coherence of recurrent A neurons: opposite sign at onset (1->2, 4->5) vs removal (2->3, 5->6), same sign in wt
  and het.
- K3 what the PI saw: the same K1 on the PUBLISHED v1 rows (old NES code, |tau| rule, whole habituation) vs v1 current
  code |tau| vs v1 current code p; isolates code version vs pick rule.
- B (the bag): v1 #49 and v1 #169 (heads at the top wall near the odour) vs v2 #67. B1 = I1 off-animal share of their
  top-frame maps. B2 frame-level, odour stages (2, 5), analysed windows: "mouse at the odour corner" := >= 1 stored v2
  token in the top-right 12 x 12 cells of the 64 x 64 canonical grid (odour corner top right). Report P(code > 0) and
  mean code with vs without a mouse there, AUROC of the code for that indicator, and the same in non-odour stages.
  Reading (declared): #49 = stimulus (bag) detector if P(code > 0 | no mouse at corner, odour stage) >= 0.5; = mouse at
  the bag if that probability < 0.2 and AUROC >= 0.8; otherwise mixed.
- If v2 lacks a v1 behaviour effect: content match (frame r over the sample) of the v1 neuron to every v2 neuron, and the
  best match's NES status in the same contrasts.

## 4. Map readability (measure, then the rendering fix)
- M1 on the native grid of the 16 top-frame maps of every listed v2 mice / ants pick (and v1 mice picks with maps, on
  32 x 32): single-small-patch map := after thresholding at 0.2 x the map max, ONE connected component (8-connectivity)
  of <= 2 cells. Report the share of maps and of neurons (median over its maps).
- M2 rendered visibility: hot area (cells >= 0.2 x max) in tile pixels as rendered; hard-to-see tile := < 100 px^2.
  Before = the published whole-frame tiles (mice 224 px tile of the whole frame; ants 320 px); after = the fix.
- Fix R (rendering): the top clips (raw and heat) are cut to a square around each clip's activation peak (the existing
  build_explorer crop rule: argmax of the clip's summed, unblurred patch codes) - mice 192 px of the 512 px frame shown
  at 224 px, ants 256 px at full resolution - so the animal around the hot patch is visible; heat stays nearest-
  neighbour at patch resolution (no smoothing: every coloured square is a value the model computed) with the max
  patch outlined; least clips and arena maps stay whole-frame (location context). Honesty check (must be 100%): the
  outlined max patch of every rendered top tile is inside the crop.
- Scored after: M2 hard-to-see share before vs after (same tiles).

## 5. Explorer
Rebuild with the p-rule NES sets: v2 (frozen) through the build pipeline (clips + per-token heat for every newly listed
neuron); v1 rows replaced by the p-rule rows of the same settings, new v1 neurons without a v1 clip get the existing
no-clip entry (arena map, per-video values). Checks: explorer counts == NES output files per budget (v1 and v2),
browser render test, publish file list. Not published.

## Amendment A1 (2026-12-17, AFTER scoring the declared fix R; labelled post hoc)
- Result that triggered it: the declared honesty check (must be 100%) passed on the single-frame top clips (mice 336/336,
  ants 1456/1456 tiles) but FAILED on the 1 s top clips: the per-frame max patch was outside the crop in mice 166/1680 and
  ants 188/7277 frames (the crop follows the clip's summed peak; the outlined max moves within 5 frames).
- Change: the crop applies to the single-frame top clips only (build_explorer ATLAS_CROP_LENGTHS=frame); 1 s clips stay
  whole-frame exactly as published. Ants crop 320 px of the 512 px frame shown at 320 px (was declared 256 at 256) so both
  lengths keep the published 320 px tile. Mice unchanged (192 px at 224 px).
- Scored after: M2 on the frame tiles (the only cropped ones) and the honesty check on every cropped tile (must be 100%).
