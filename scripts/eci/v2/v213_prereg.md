# v2.13 pre-registration (mice): choose dictionary, readout and two DISTINCT behaviour neurons on SG; test vs v1

Written 2026-12-15 (~13:30), BEFORE any v2.13 statistic was computed; committed before the scoring array was submitted.
User goal (2026-12-15): much better alignment for nose-nose and nose-tail, two DISTINCT neurons, clearly better than v1.
Seed stability may be imperfect as long as a pre-declared rule on validation data (SG pools) picks the model. No SAE is
trained; free choices = dictionary (66 existing v2 dictionaries), budget, READOUT.

POST HOC with respect to (seen before writing): v2.12a audit + lab check (per-dictionary picks and held-out PC of the max-SG-AP
picks), v2.12s (results/vision/eci_v212s/tables.md: per-neuron rank correlations; event F1 at +-1 s was the only metric whose
SG value predicts held-out phase agreement better than AP; the stratified-AUROC + discrimination rule lost; n_fg activity
baseline reaches nose-tail PC +0.48), v2.12t benchmark summary (temporal readouts raise event F1 on CalMS21 by +0.28).
Held-out per-neuron values of the 59 dictionaries not in v2.12s have never been computed.

Scripts: scripts/eci/v2/v213_score.py (per dictionary, all readouts, SG and held-out statistics in one pass),
v213_score.sh (Slurm array over results/vision/eci_v213/keys.txt), v213_report.py (rules, selection, held-out tests).

## Candidates
- The 66 v2 dictionaries of the v2.12a lab check (results/vision/eci_v212a/labcheck/keys.txt: V x6, N0 / W1 / Wh / C1 / M2 /
  N0w / Whw / N0wc / PRED / SMOOTH / RW / N0x / PREDc / PREDd / PREDh / PREDk / PREDk8 / PREDk32 x3, PREDk16 x6) and v1_s0
  (same treatment, for the comparison only; v1 is not a selection candidate).
- Budget: first 512 latents only. The full budget is NOT run: the 4096 / 8192 codes are not local (413 GB on BeeGFS at
  ~30 MB/s), and full-budget picks were the ones flagged as day-sensitive in the v2.12a day-stability audit (risk stated,
  not tested here).
- Eligible neurons, R0 thresholds, frames, labels (nose-nose = mutual | passive; nose-tail), SG = annotator SG's 11 pools,
  held-out = the 12 non-SG pools: exactly v2.12a / v2.12s.

## Readouts (reusing v212t.py functions; per video on the eval rows, which are consecutive frames)
R0 raw code; R1 centred mean over 5 frames; R2 causal EMA, a in {0.5, 0.7, 0.85}; R3 hysteresis on the raw code
(on when c > th_hi = R0 rate-matched threshold of the behaviour, stays on while c > r th_hi, r in {0.25, 0.5, 0.75}; then
on-runs shorter than m frames removed, m in {1, 2, 3}). 14 readout settings. R0-R2: positive = score >= thr_b, thr_b
rate-matched on SG frames to the human SG prevalence (v212a rule; R0 = the v2.12a thresholds). R3: the hysteresis output
(rate allowed to differ, reported); frame score for AUROC-type metrics = on + c / (1 + max c) (v212t).
Difference to v212t, declared: thresholds use the v212a rate-matching rule (>= kth value), not v212t's (1 - p) quantile;
event F1 uses the v2.12s definition below (the one validated on mice), not v212t's one-to-one +-0.5 s matching.

## Metric suite (per readout, neuron, behaviour; SG and held-out)
1. event F1 at +-1 s (v2.12s): human bout HIT if a positive frame lies within [start - 5, end + 5] frames; neuron event
   CORRECT if a labelled frame lies within the same tolerance; recall = hits / bouts, precision = correct / events, F1 =
   2PR / (P + R); counts summed over the set's videos. PRIMARY alignment metric.
2. activity-stratified AUROC (5 x 5 quintiles of n_fg x mask motion, v2.12s), continuous readouts; for R3 picks the R0
   value of the same neuron is reported, labelled.
3. nose-nose vs nose-tail discrimination AUROC (frames with exactly one behaviour; the pick's own direction) of the readout
   score.
4. VA2 (v212_bench Amendment-2 convention on mice videos) and VA2_excess = VA2 - mean VA2 of 50 random eligible neurons of
   the same dictionary under the same readout (rng seeded per dictionary and behaviour; pick excluded).
5. held-out PC (within-pool phase-difference correlation with the humans, events/min, decided window, the lab-check
   significant cells: nose-nose 4, nose-tail 2) and signs /4.
6. controls: n_fg activity baseline (oriented by R0 SG AUROC; its readout = the setting with its best SG event F1) and the
   matched-null neuron (eligible neurons in the pick's firing-rate decile, same readout: mean held-out value).

## Joint pick rule per dictionary (SG only)
For every readout setting rho (the SAME setting for both neurons of the pair):
- candidates for behaviour b: eligible AND SG disc_b(rho) > 0.60 AND SG event F1_b(rho) > F_nfg_b, where F_nfg_b = the best
  SG event F1 of the oriented n_fg baseline over the 14 settings (the strongest activity baseline).
- the pair (j_nn, j_nt), j_nn != j_nt, maximising SG event F1_nn(rho) + SG event F1_nt(rho) (if the two best coincide: the
  better of (best nn, 2nd nt) and (2nd nn, best nt)).
Dictionary SG score = the best pair sum over the 14 settings (ties: the earlier setting in the order above). A dictionary
with no valid pair at any setting has score 0 (invalid). The disc threshold 0.60 is fixed now, before any SG value of the
new readouts is seen; it is the user-facing requirement "the nose-tail neuron is not a nose-nose neuron" (and vice versa).

## Model selection across the 66 v2 dictionaries (SG only)
- PRIMARY (robust): arm score = median over the arm's seeds of the dictionary SG score; the best arm; within it the seed with
  the best SG score.
- SECONDARY: the single dictionary with the best SG score.
- v1_s0 gets the same per-dictionary rule.

## Held-out evaluation (12 non-SG pools)
Every metric above for the selected model(s) and v1 under the same rule. Uncertainty:
- PRIMARY: paired bootstrap over the 12 held-out pools, the lab-check draws (2,000 resamples, rng 20261214); event F1
  recomputed from the resampled per-video counts; PC as in the lab check.
- SECONDARY: paired bootstrap over the 72 held-out videos (2,000 resamples, rng 2013).
- Day split (reported, not part of the win): the selected neurons' within-pool phase effects on annotated-day vs other-day
  pools, as v212d_readouts.py (needs the neurons' codes on all 432 videos; run after selection).
- Exploratory, labelled: functional distinctness = held-out disc > 0.5 for both neurons (each prefers its own behaviour on
  frames where exactly one occurs).

## Win (decided on the PRIMARY selector)
WIN iff (i) held-out event F1 of the selected model > v1 (same rule) for BOTH behaviours (point estimates) AND the pool-
bootstrap 95% CI of the difference has lower bound > 0 for at least one behaviour; (ii) the two neurons are distinct;
(iii) each neuron's held-out event F1 > the n_fg baseline's held-out event F1 for its behaviour. Otherwise NO WIN. The
SECONDARY selector and the video bootstrap are reported alongside and do not decide.

## Checks
- R0 of the 7 dictionaries scored in v2.12s (v1_s0, PREDk16 s2901-s2906) must reproduce the v2.12s arrays exactly (frame
  AP / AUROC / sAUROC / disc, event counts, phase differences; asserted in the job, the job fails otherwise).
- Top-frame sheets (v28_sheets via the 512-column extracts) for the selected neurons; v1's picks: v28_sheets cannot encode
  v1 tokens, so v1's existing atlas sheets are pointed to if present (stated).

## Honesty
Only measured numbers; every number reported with its metric; nothing re-tuned after held-out statistics are seen; any change
after the array starts is logged below with a reason.

## Change log
- Amendment 1 (2026-12-15 ~16:45), AFTER the pre-declared report ran (results/vision/eci_v213/tables_unamended.md). What
  was seen: SG scores of all dictionaries; the held-out metrics of the two degenerate picks (RW_s2601 #66 / #47 and
  PREDd_s2702 #7 / #54); v1 had no valid pair, so the win test could not run. Diagnosis: every valid pair used R3 with
  r = 0.25, m = 1, whose readout is ON on 90-97% of frames; the overlap event F1 of v2.12s is then ~1 (one long event hits
  every bout and contains a labelled frame). The rule as written rewards an always-on readout; it violates the
  rate-matching principle every other readout obeys. Changes (SG-only information used: an SG-only diagnostic of validity
  under rate bounds and gates, scripts/eci/v2/v213_sgdiag.py, rate bounds [0.5, 2] then fixed tighter below):
  A1 rate validity: a readout setting is admissible for a neuron and behaviour only if its achieved SG positive rate is
     within [0.5, 1.25] x the human SG prevalence (R0-R2 are ~1.0 by construction; binds R3, so R3 cannot buy recall
     with extra on-time). The n_fg baseline's best SG F1 is taken over admissible settings only.
  A2 disc gate: the highest of {0.60, 0.55, 0.50} at which v1 has a valid pair under A1 (so the same-rule comparison
     exists; decided on SG only). The 0.60 SG scores are reported alongside.
  Everything else (selectors, PRIMARY = robust arm median, win test, bootstraps) is unchanged. The unamended outcome is
  kept and reported: no valid comparison (v1 invalid), picks degenerate.
- Amendment 2 (2026-12-15 ~17:30), SECONDARY analyses, written BEFORE they were computed. Context: a label audit (user /
  coordinator) found nose-tail labelling strongly annotator-dependent in the non-SG pools (prevalence MB 0.019, MF 0.0029,
  SD 0.0053; 9 of 72 held-out videos have no nose-tail frame); nose-nose is stable. The user decided SG (the most reliable
  annotator) should judge. Already seen: the Amendment-1 held-out result (V_s1001 #222 / #453 vs v1 #164 / #414). The
  pre-registered held-out result stays the PRIMARY result as written. Script: scripts/eci/v2/v213_secondary.py.
  S1 SG-only 2-fold cross-fit: SG's 11 pools sorted by pool id, alternating into fold A (positions 0, 2, 4, ...) and fold
     B (1, 3, ...). Direction A->B: the whole Amendment-1 pipeline (per-dictionary joint pick, gate = highest of
     0.60 / 0.55 / 0.50 where v1 is valid, PRIMARY robust arm-median selector, same for v1) using event F1 computed on
     fold-A videos only; tested on fold-B videos; and B->A. Declared leak: the disc gate, the rate validity and the R0-R2
     rate-matched thresholds use full-SG statistics (they were computed per frame set sg / held-out, not per fold; the
     thresholds use only SG prevalence; disc uses SG labels of both folds). Event F1 (the selection objective and the
     outcome) is fold-clean. Outcome per behaviour: cross-fit event F1 = F1 of the summed counts of both test folds (each
     SG pool tested once, by the pick made without it), selected vs v1; paired bootstrap over the 11 SG pools (2,000,
     rng 2014, counts resampled by pool within each test fold). Also per-direction values.
  S2 non-SG per annotator: the Amendment-1 picks (V_s1001 #222 / #453, v1 #164 / #414) scored on the held-out videos of
     each non-SG annotator separately (event F1 per behaviour; pool bootstrap within annotator, 2,000, rng 2015; human
     prevalence per annotator).
  S3 SG per-pool nose-tail (and nose-nose) prevalence (frame fraction, eval frames).
  These do not change the pre-declared verdict; they are reported as SECONDARY.
