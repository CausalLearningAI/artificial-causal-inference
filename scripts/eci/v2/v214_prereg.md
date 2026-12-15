# v2.14 pre-registration (mice): contact-local readouts of existing dictionaries, pilot

Written 2026-12-15 (17:40-18:00), BEFORE any statistic of the new readouts was computed (SG or held-out; the pipeline test
ran with labels circularly shifted by one window and its numbers were not read). Committed before the scoring job
(scripts/eci/v2/v214_contact.sh run) is submitted. No SAE or encoder is trained.
Decisions folded in before commit: coordinator label audit (nose-tail annotator spread, 17:30) and the USER decision
(~17:35): "SG is the most reliable annotator, so judge and evaluate on SG" -> the PRIMARY evaluation is an SG-only
cross-fit; the non-SG pools are SECONDARY.
Goal: substantially better alignment of a nose-nose and a nose-tail neuron, two DISTINCT neurons, by changing only the
READOUT (where in the frame a neuron is read), on dictionaries that already exist.

Seen before writing (post hoc with respect to): v2.12s tables (contact-like nose-nose neuron #471 of PREDk16_s2903; AP picks
fire more on nose-tail than nose-nose in 5/6 seeds; n_fg activity baseline matches nose-tail phase effects); v2.13 SG
scores and its unamended/amended rules; v2.13 galleries; the coordinator's label audit (2026-12-15: nose-tail prevalence
differs 6.5x between annotators, MB 0.019 / MF 0.0029 / SD 0.0053; 9 of 72 held-out videos have no nose-tail frame;
nose-nose stable 0.015-0.019; no timing or mapping bug).

Script: scripts/eci/v2/v214_contact.py (`run` = stage + encode + readouts + identity + score in one job; `score`; `gallery`).

## Feasibility (measured before writing)
- Per-patch codes are not stored. Tokens: eci_tokens/v2_full/mice/v2.1_m5 (BeeGFS); the 144 annotated videos = 510 GB
  (249 M tokens, ~292 stored tokens per frame, ~196 of them mask tokens). BeeGFS: 19-26 MB/s with 16 streams (2026-12-14
  logs), ~5.5 MB/s single-file 16-thread staging today -> a full read is 6-26 h: not feasible for the pilot.
- Mask v5 per patch IS stored: index.npz per video holds the grid position (64 x 64 grid, 16 px patches at S = 1024) and
  flag bit0 = M_t of every stored token. Contact geometry needs no video decoding.

## Frames (label-blind, fixed now)
Windows of 300 consecutive rows of the edge-excluded eval table (60 s at 5 fps), centred at rows (i+1) n / (W+1), i < W, of
each video's n rows: W = 4 for the 66 videos of the 11 SG pools (V214_NW_SG=4), W = 2 for the 72 videos of the 12 non-SG
pools -> 408 windows, 122,400 frames (SG 79,200, non-SG 43,200), ~73 GB of tokens (~1 h at the 19.7 MB/s measured in the
test job, 32 threads). Each window is a separate run (events, R1). Pool rd41_3
(annotator unknown) is in neither set, as in v2.12a. Labels: nose-nose = mutual | passive; nose-tail.
All numbers are on these windows; whole-cage and v1 are recomputed on the SAME frames (not comparable to v2.12s/v2.13
full-video values).

## Dictionaries
v2.9 arms with token-only input: PREDk16 s2901-s2906, PREDk8 s2901-s2903, PREDk32 s2901-s2903 (12); first 512 latents
(threshold encode is per latent). v1_s0: whole-cage stored codes only (its pipeline cannot be read per patch here).

## Contact definition (per frame, mask grid only)
M = M_t patches. core = M eroded e times (3x3), e in {0, 1}; cores = 8-connected components of core with >= 3 patches.
Contact patch (e, r): a mask patch whose (2r+1) x (2r+1) neighbourhood contains patches of >= 2 distinct cores, r in {1,2,3}.
e = 0 detects near-contact between separate blobs; e = 1 also cuts necks between touching animals. 6 variants; the variant
is chosen on SG only (as part of the readout setting below). No head/tail probe in this pilot (not attempted, stated).
SOC (added after the visual check of 8 SG frames, before any statistic): touching mice often merge into ONE wide blob with
no neck (seen in 3 of the 5 labelled check frames: huddles, nose at the other mouse's rear), which no (e, r) variant
detects. SOC = patches of raw components with area >= 1.5 x n_fg / 4 (a blob that holds >= ~2 of the 4 mice) UNION the
C02 and C12 contact patches.

## Readouts (per latent, per frame)
Spatial: WC = max over all M_t tokens (= the stored frame code); TOP3 = mean of the 3 largest token codes (zero-padded);
Cer = max over the contact patches of (e, r) (0 if none); SOC = max over the SOC patches. Temporal: raw or R1 (centred
5-frame mean, truncated at run ends). Setting = (spatial, temporal): 9 x 2 = 18. Families: NEW = the 16 non-WC settings;
WC = WC/raw, WC/R1.
Thresholds: rate-matched to the SG human prevalence (v212a rule, on the pilot SG frames).

## Metrics
PRIMARY: event F1 at +-1 s (v2.12s definition: bout hit if a positive frame within [start-5, end+5]; event correct if a
labelled frame within the same tolerance), counts summed over runs. Also recall, precision, rate, disc = nose-nose vs
nose-tail AUROC on frames with exactly one behaviour, in the pick's own direction.
Activity baselines: n_fg, n_contact(e, r) and n_SOC (8), oriented by SG AUROC, the same 2 temporal settings; F_base_b = the best SG
event F1 among the admissible baseline settings.

## Nose-tail label quality (coordinator audit, added before any statistic)
- Nose-tail SELECTION (SG event F1 of nose-tail, for neurons and baselines) uses only SG pools whose full-pool nose-tail
  prevalence (all annotated frames of the pool) is >= 0.002. The thresholds still use all SG frames.
- Held-out nose-tail metrics are reported per annotator (event F1 and bout count) and, as a pre-declared SENSITIVITY
  analysis, on the held-out pools with nose-tail prevalence >= 0.002 only (pool bootstrap over those pools). The win test
  uses the main analysis; the sensitivity result is reported next to it and a disagreement is stated in the verdict.
- Nose-nose is unchanged.

## Pick rule (SG only, as v2.13 Amendment 1)
Per dictionary and setting: candidates for behaviour b = eligible (v2.12a) AND SG rate within [0.5, 1.25] x SG prevalence AND
SG disc_b > gate AND SG event F1_b > F_base_b. Pair (j_nn != j_nt) maximising SG F1_nn + SG F1_nt (if the two best coincide:
the better of (best nn, 2nd nt) and (2nd nn, best nt)). Dictionary score = best pair sum over the family's settings.
Gate = 0.60; if the selected model of a family has no valid pair at 0.60, 0.55, then 0.50 (applied to the whole family; v1
and the comparator get their own fallback; the gate used is reported).

## Selection and comparators
- PRIMARY (NEW family): arm score = median over the arm's seeds of the dictionary score (invalid = 0); best arm; best seed.
- Comparator A (decides): the SAME dictionary, WC family, same rule.
- Comparator B (decides): v1_s0, WC family, same rule.
- Reported: the WC-family selection by the same selector; per-dictionary NEW vs WC picks; fixed neurons (s2903 #471,
  s2901 #135, s2903 #463) under every readout.

## Evaluation (user decision: SG primary)
SG per-pool prevalence (nose-nose, nose-tail; pilot frames and full pool) is reported FIRST (full-pool values, seen before
writing: nose-nose 0.016-0.053, nose-tail 0.0026-0.034; no SG pool is below the 0.002 nose-tail cut).
PRIMARY = SG 2-fold cross-fit. Halves fixed now (sorted SG pool ids, alternating; each half has one wt pool):
  A = het_ash1l_f_3, het_ash1l_m_2, het_kdm6b_f_1, het_kdm6b_m_3, het_kmt5b_f_2, wt_kmt5b_f_1
  B = het_ash1l_m_1, het_ash1l_m_3, het_kdm6b_m_2, het_kmt5b_f_1, wt_ash1l_f_1
Direction A2B: everything (thresholds, baselines, eligibility is fixed, gate, pick, selector) on A, test on B; B2A the
reverse. Reported: both directions and their MEAN test event F1 per behaviour, for NEW, comparator A, comparator B (v1), the
WC-family selection and the activity baseline. CI of the mean: pools resampled within each test half (2,000, rng 20261216).
ALSO (reported, does not decide): leave-one-SG-pool-out (11 folds; selection on 10 pools, test counts of the 11 left-out
pools pooled; pool bootstrap).
SECONDARY: pick on all 11 SG pools, test on the 12 non-SG pools: pooled event F1 with pool-bootstrap CI, per annotator, and
the nose-tail sensitivity without pools of full-pool nose-tail prevalence < 0.002.

## Win (decided on the PRIMARY 2-fold mean)
WIN iff (i) mean test event F1 of NEW > comparator A and > comparator B (v1) for BOTH behaviours AND the 95% CI of
NEW - A has lower bound > 0 for at least one behaviour; (ii) functionally distinct in BOTH directions: test disc > 0.5 for
both neurons in their own direction (j_nn != j_nt by construction); (iii) mean test event F1 of NEW > that of the
fold-chosen activity baseline for both behaviours. Otherwise NO WIN. LOPO and the non-SG result are reported next to it;
a disagreement is stated in the verdict.

## Checks
- Identity: WC recomputed from per-token codes == the stored first-512 frame codes (eci_codes/v2_12s/first512) on every pilot
  frame and latent of all 12 dictionaries (entries differing by > 1e-2 must be <= 1e-5 of all; reported: max abs diff,
  zero/non-zero flips). The job stops before scoring if it fails.
- Contact visual check: 8 SG frames (seeded, 3 nose-nose, 2 nose-tail, 3 neither) rendered with components, contact and
  SOC patches (results/vision/eci_v214/contact_check/), inspected before the full job. Mask-to-image alignment checked;
  SOC covers merged multi-mouse blobs and excludes lone mice; known false positive: mice linked only by touching tails.
- Pipeline test (job 5607351): one window per pool, 2 dictionaries, labels shifted by one window; output under
  results/vision/eci_v214/test_shuffled/ is a code test only.
- Galleries of the picks (top-8 peaks of the pick's own readout in the pilot windows of its TEST set, 1 per video; precision
  = share with a human bout within +-1 s, vs the base rate over all frames of that test set). Same for comparator A and v1
  where the gallery code supports them (v1: not supported here, stated).

## Honesty
Only measured numbers; nothing re-tuned after held-out statistics are seen; any change is logged below with a reason.

## Change log
- Amendment 1 (2026-12-15 ~18:00, coordinator request; written BEFORE any V statistic of these readouts and before any
  result of the main v2.14 job 5607533 was seen): AMENDMENT V. Same readouts (WC, TOP3, C01-C13, SOC x raw / R1), same
  activity baselines, same SG 2-fold cross-fit (halves A / B above), LOPO and SG -> non-SG secondary, same pick rule,
  selector (arm median over seeds, then best seed; here one arm, V) and win rule, for the v2.1 arm V dictionaries
  V_s1001-V_s1006 (input x_t + (x_{t+1} - x_{t-1}) / 2 at the same grid position, v21_freeze.feats_np; first 512 latents;
  SAE eci_codes/v2_1/mice/sae). Comparators: the same V dictionary under the WC family, and v1_s0.
  Frames: the pilot windows with the FIRST and LAST frame of every window dropped (their motion difference would be
  one-sided inside a window) = 298 frames per window; v1 and the activity baselines are scored on the same frames.
  Identity FIRST (job stops if it fails): V whole-cage readout recomputed from per-patch codes == the stored V first-512
  frame codes on the interior frames of the SG windows (all 512 latents; same tolerance as above).
  Main question (stated before scoring): does the contact / SOC readout give V a nose-tail neuron (gallery hits, test event
  F1 vs v1) while keeping nose-nose? Reported as AMENDMENT V, separate from the main v2.14 result (which stays decided by
  the 12 v2.9 dictionaries). Context seen: v2.13 secondary picked V_s1001 (whole-cage nose-nose #222, held-out event F1
  0.305 vs v1 0.136; nose-tail #453 described as a tail detector). Script: scripts/eci/v2/v214_vamend.py.
