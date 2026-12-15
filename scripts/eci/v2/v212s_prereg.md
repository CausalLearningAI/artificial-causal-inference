# v2.12s pre-registration: specificity-aware neuron SELECTION and event-level alignment MEASUREMENT (mice v1)

Written 2026-12-15, BEFORE any v2.12s statistic was computed. Committed before the scoring jobs were submitted.
POST HOC with respect to: the v2.12a audit (results/vision/eci_v212a/tables.md), the lab check v2
(results/vision/eci_v212a/labcheck/tables.md: picks, per-behaviour held-out PC of the CURRENT picks, e.g. s2901 #241
nose-nose PC +0.57 / #135 nose-tail PC +0.05), and the v2.12d proposal (#135 tracks general activity at social-odour
onset / offset). Those numbers were seen; the per-neuron held-out PC of every other neuron (lab check "pct" inputs) was
not looked at neuron by neuron. No SAE is retrained. Representation frozen: PREDk16 s2901-s2906 (+ v1_s0 for comparison).

Scripts: scripts/eci/v2/v212s_activity.py (activity proxies), v212s_score.py (per-neuron statistics; SG and held-out in
one pass), v212s_report.py (rules, outcomes, win test, validation), v212s_score.sh (Slurm array).

## Data (identical to v2.12a)
- Edge-excluded mice eval table, 863,424 frames, 144 annotated videos (24 pools x 2 odours x 3 phases), raw per-frame
  max code, FIRST 512 LATENTS only (v1: first 512 of its 1024).
- Labels: nose-nose = mutual (nn) | passive (np); nose-tail = nt.
- Selection set = annotator SG's 11 pools. Held-out = the 12 non-SG annotated pools. rd41_3 in neither.
- Eligible neurons and rate-matched thresholds thr_b = the v2.12a part-A values (re-computed and asserted equal).

## Activity proxies (dictionary-independent, from the mask-v5 token store)
- n_fg = animal-mask tokens per frame (asserted identical to labcheck/nfg_eval.npy).
- motion = mask frame difference = tokens in the symmetric difference of the frame's mask and the mask 2 frames (0.4 s)
  earlier.
- Strata = 5 x 5 grid of quintiles (edges on SG frames) of n_fg x motion.

## Candidate SG metrics (per neuron j, behaviour b; SG frames / SG pools only)
1. ap: frame AP (the CURRENT rule's metric).
2. sauc: activity-stratified AUROC = AUROC computed within each of the 25 strata, pooled with weights P_s * N_s
   (= probability that a b-frame outranks a non-b frame of the same activity stratum). Removes the activity confound.
3. disc: nose-nose vs nose-tail discrimination AUROC on frames with exactly one of the two behaviours (positive = b only,
   negative = other behaviour only).
4. spec = (sauc + disc) / 2.
5. evf1: event-level bout F1 at +-1 s (5 frames) tolerance: neuron thresholded at thr_b; events = maximal runs; a human bout
   is hit if a neuron-positive frame lies within [start - 1 s, end + 1 s]; a neuron event is correct if a labelled frame
   lies within the same tolerance. evf1s = the same at +-0.4 s (2 frames).
6. sgpc: within-pool phase-difference PC on the 11 SG pools (same definition as the primary outcome, SG pools).
7. va: the v2.12a per-video VA (reference only).

## Pick rules (first 512 eligible latents; SG statistics only)
- `ap` (CURRENT): per behaviour independently, max SG AP. Must reproduce the lab check exactly (s2901 #241 / #135).
- `spec` (NEW, PRIMARY - the only rule that decides): candidates = eligible with SG sauc > 0.5 AND SG disc > 0.5;
  JOINT distinct assignment (j_nn, j_nt), j_nn != j_nt, maximising spec_nn(j_nn) + spec_nt(j_nt) (if the two argmaxes
  coincide: the better of (best nn, 2nd nt) and (2nd nn, best nt)).
- Exploratory (reported, do not decide; leads for a later pre-declared round): `ap_joint` (SG AP + the joint distinct
  constraint only), `sauc`, `evf1`, `sgpc` (each joint distinct, eligible), `spec_pc` (joint distinct on the mean of the
  within-candidate ranks of spec and sgpc, candidates as `spec`).
- The same rules are applied unchanged to v1_s0.

## Outcomes (held-out = 12 non-SG pools)
PRIMARY (per behaviour, per dictionary):
- PC_b = mean over behaviour b's significant human cells (lab-check set: nose-nose social H->O, social O->P, fear H->O,
  fear O->P; nose-tail social O->P, fear H->O) of the Pearson r across the 12 held-out pools between the neuron's and the
  human's within-pool phase difference; readout = rate-matched events/min (thr_b), decided window (habituation = last
  15 min), exactly as v212a_labcheck.py. 95% CI: the lab check's 2,000 pool resamples (rng 20261214).
- signs /4: of the 4 cells (social / fear x H->O / O->P) of behaviour b, the number where the neuron's mean held-out phase
  change has the sign of the human effect (24 pools). Nose-tail social H->O (p = 0.43) and fear O->P (p = 0.24) are noise
  cells for the humans; this is stated next to the number.
- Distinctness: different neurons, and held-out disc of each pick > 0.5 in its own direction ("functionally distinct").
Secondary (measurement): held-out AP (with prevalence), AUROC, sAUROC, event F1 (+-1 s; recall / precision) and +-0.4 s.
Negative controls: (i) matched random-neuron null = eligible neurons of the same dictionary in the pick's firing-rate
decile: their mean held-out PC / event F1 and the pick's percentile among them; (ii) activity-only baselines n_fg and
motion (orientation chosen by SG AUROC), scored identically (rate-matched on SG). A pick "beats activity" on a measure iff
it exceeds BOTH baselines on that measure (held-out PC; held-out event F1). A pick that does not beat activity on PC is
reported as activity-like.

## What counts as a win (rule `spec` vs rule `ap`, PREDk16 seeds s2901-s2906)
- W1: nose-tail: seed-median PC_nt(spec) - seed-median PC_nt(ap) > 0; "credible" iff the paired pool-bootstrap 95% CI
  (same resamples for both rules and every seed; median over seeds within each resample) has lower bound > 0.
- W2: no nose-nose loss: seed-median PC_nn difference >= -0.05 AND its CI upper bound > 0.
- W3: functionally distinct picks in >= 5/6 seeds.
- WIN = W1 credible + W2 + W3. "BETTER, NOT RESOLVED" = W1 point + W2 + W3. Otherwise NO WIN.
- v2 vs v1 (same rule `spec` on v1_s0): seed-median PC_b(v2) - PC_b(v1) per behaviour with the paired bootstrap CI;
  "v2 credibly better" iff the lower bound > 0, "credibly worse" iff the upper bound < 0, else not resolved. Also reported
  against v1's current pick.
- With 12 pools a CI spanning 0 is expected for small differences and is reported as "not resolved", not "equal".

## C-input validation (does the new metric predict causal agreement better?)
Per dictionary and behaviour, across all eligible first-512 neurons: Spearman between each SG metric and (a) the neuron's
held-out PC_b, (b) its held-out signs /4. Also the held-out metrics vs held-out PC_b (measurement validity: is event F1 /
sAUROC a better alignment measurement than AP?). Criterion, stated now: an SG metric "predicts causal agreement better
than AP" iff its seed-median rho vs held-out PC is higher than AP's for BOTH behaviours AND higher in >= 4/6 seeds for
each behaviour. Reported for every candidate; top-10 mean held-out PC per metric alongside.

## Interpretability
Top-frame sheets (v28_sheets.py via v212d_sheets_staged.sh, held-out frames, from the 512-column extract) for every NEW
pick of rule `spec` (and of any exploratory rule the report highlights), for the user to judge by eye. No number is
derived from the sheets.

## Honesty rules
Only measured numbers; every number reported with its metric; nothing re-tuned after the held-out statistics are seen.
Any change to this file after the scoring jobs start is logged below with a reason.

## Change log
- 2026-12-15 12:25, after scoring: the reproduction check's tolerance in v212s_report.py was raised from 1e-9 to 1e-6
  because the phase differences are stored as float32 here (float64 in the lab check); observed max abs difference ~1e-8,
  picks identical. No metric, rule or outcome changed.
- Sheets: rendered for the new `spec` picks and for the new picks of the exploratory rules `evf1` and `spec_pc`
  (the report highlights `evf1` as the only metric passing the C-input criterion).
