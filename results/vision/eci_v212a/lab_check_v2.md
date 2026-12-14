# v2.12a lab check v2: pre-declaration (written 2026-12-14 ~19:00, BEFORE any of the numbers below were computed)

POST HOC with respect to the v2.12a audit (tables.md, report.json): those results were seen first. This file fixes the
check before any of its numbers exist. Script: scripts/eci/v2/v212a_labcheck.py (it reuses v212a_align.py kernels).

## Data
- Frames: the edge-excluded mice eval table (863,424 frames, 144 annotated videos = 24 pools x 2 odours x 3 phases).
  Per-dictionary raw max codes from the existing eval caches (eci_codes/v2_*/mice/cache/<key>_raw.npy), staged to
  /localhome.
- Labels: nose-nose = union of mutual (nn) + passive (np); nose-tail = nt.
- Selection pools: annotator SG's 11 pools. Evaluation pools (PRIMARY): the 12 non-SG annotated pools (no overlap
  with selection). Pool rd41_3 (annotator unknown) is in neither set.
- Window: decided (habituation = its last 15 min = last 4,500 rows of the video; odour and post = all rows). Whole
  30-min habituation is secondary.

## Neuron pick (per dictionary, per behaviour, per budget)
- Budget: the first 512 latents AND the full dictionary (v1 1024, v2 4096; other dictionaries their size).
- Rule: max SG AP of the raw code among eligible neurons (raw code > 0 on >= 0.2% of all frames).
- Chance guard: the pick's held-out AP must exceed the 95th percentile of the time-shift null (labels circularly shifted
  within each video, 50 draws, rule re-applied; v212a_align.py). Picks that fail are reported as "chance pick".

## Readouts (per video, decided window), side by side
1. mean activation of the per-frame max code;
2. rate-matched total time (% of frames above the threshold that gives the human SG prevalence on SG frames);
3. rate-matched events/min (runs of frames above that threshold, min 1 frame, no merging).
Humans: total time and events/min of the union label in the same windows.

## Human cells used
Only the human phase-transition effects (events/min, 24 pools, paired t-test) with p < 0.05 in BOTH windows
(decided and whole 30 min), as measured in tables.md: nose-nose social H->O, social O->P, fear H->O, fear O->P;
nose-tail social O->P, fear H->O. Excluded: nose-tail social H->O (decided p = 0.43), nose-tail fear O->P (p = 0.24).
= 6 cells. For each cell the human comparator uses the SAME summary as the readout (events/min for readouts 1 and 3,
total time for readout 2).

## Metrics
- PRIMARY: within-pool agreement PC = mean over the 6 cells of the Pearson r, across the 12 non-SG pools, between the
  neuron's per-pool phase difference and the human's per-pool phase difference (readout 3, events/min, vs human
  events/min). Readouts 1 and 2 reported alongside.
- Pool bootstrap: 2,000 resamples of the 12 non-SG pools (rng 20261214, same resamples for every dictionary) -> 95%
  CI of PC; paired bootstrap of the difference (v2 - v1).
- Percentile: the pick's PC among all eligible neurons of its own dictionary within the same budget.
- Signs: number of the 6 cells where the neuron's mean phase difference on the 12 non-SG pools has the sign of the
  human effect (24 pools).
- Secondary: the same on all 24 annotated pools (the "cheap part B"); null-subtracted VA = held-out VA of the pick minus
  the mean held-out VA of 50 random eligible neurons within the budget (rng 0).
- Baselines (pseudo-neurons, same three readouts and metrics): n_fg = number of animal-mask tokens per frame (v2.1_m5
  mask, dictionary-independent); L2 norm of the frame's code vector (per dictionary).

## Inequality stated in advance
- v2 >= v1 at a budget iff the MEDIAN over the PREDk16 seeds s2901-s2906 of the primary PC is >= v1's primary PC
  (point estimates). "v2 credibly better" iff the paired pool-bootstrap 95% CI of (v2 seed-median PC - v1 PC) has
  lower bound > 0. "v2 credibly worse" iff its upper bound < 0. The best seed is reported too but does not decide.
- With 12 pools, a CI that spans 0 is the expected outcome for small differences; it will be reported as
  "not resolved", not as "equal".
