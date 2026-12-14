# ECI v2 discoveries proposal (DRAFT, 2026-12-14; not approved)

Representation (frozen for this proposal): mice = v2.9 PREDk16_s2901 (4096 latents; nose-nose #3461, nose-tail #1780); ants = v2.7 PREDk_s2703 (4096 latents; grooming-to-focal #33); frogs = v2.10 PREDk16 trained on the frogs videos (see the frogs section for the seed choice).
Search: NES with the published v1 atlas settings (per-video summary of the frame max code, t-test, Bonferroni 0.05 over all tested neurons, selection by |effect|, no covariate), full dictionary. NES-f = the same after the POST HOC eligibility filter (neuron fires on >= 0.2% of frames). NESS (= DINES, direct-effect set, alpha 0.05, delta 0, size covariate n_fg) is a secondary column.
Effects: 'per-video mean activation' is in each dictionary's own code units (not comparable across dictionaries); 'bout rate' is bouts/min of the neuron crossing its 95% quantile; dz = paired standardized effect (mean within-pool change / its SD). CI = 95%. Names are by eye from 12-frame top sheets, single observer.
Mice phase transitions are within pool (36 wt pools, 36 het pools); habituation = its last 15 min, odour and post = their full 15 min. The odour order is FIXED (social first in every pool), so any fear-versus-social difference is also a first-versus-second-session difference.

## Ranked candidates

| rank | id | contrast | neuron | headline effect | confidence |
|---|---|---|---|---|---|
| 1 | M1 | mice, fear-minus-social change at odour onset (within pool), both genotypes | broad (about 500 neurons per genotype); largest: #14, #6 (tails) | fear-minus-social change at odour onset (wt 36 pools), per-video mean activation (code units): 521 of 4095 neurons pass Bonferroni at round 1 (410 larger under  | medium that the fear onset response is larger; low on what it means (order confound, broad shift) |
| 2 | M2 | mice, habituation -> odour and odour -> post, both odours, both genotypes | #66, #24, #73 and others | 66 (mouse rearing against the top (odour-side) wall) +11.9 [+9.08, +14.8], p = 4.8e-10, dz = +1.42; round-1 rank 756 by p of 4093 (Bonferroni passed); NES round | high that activity changes with phase; low that it is odour-specific |
| 3 | M3 | mice, habituation -> odour, social odour (wt and het) | #50 (resting huddle) | 50 (mice resting in a huddle in the nesting material) -5.67 [-7.13, -4.22], p = 2.5e-09, dz = -1.32; round-1 rank 431 by p of 4093 (Bonferroni passed); NES roun | medium for 'huddle breaks at onset'; low for any odour specificity |
| 5 | A1 | ants treatment: v2 1 vs 2; v3 t=2 vs 6; v4 t=2 vs 6; v4_infested t=2 vs 6 | none | 33 (grooming-to-focal (behaviour neuron, v2.7 pick)) +0.283 [-0.235, +0.801], p = 2.8e-01; round-1 rank 1319 by p of 4082 (Bonferroni NOT passed); NES: not sele | high that there is no large video-level effect |
| 6 | A2 | ants v3 t=2 vs t=8 (FULLY confounded with recording day) | #256, #3922, #3652, #99 | 256 (two ants in body contact) +0.358 [+0.227, +0.489], p = 1.4e-06; round-1 rank 2 by p of 4096 (Bonferroni passed); NES round 1; NES-f: selected; NESS: pendin | not interpretable as a treatment effect |

## 1. M1: The fear-odour onset changes the representation far more than the social-odour onset (both genotypes); the largest changes are visible tails

**Contrast:** mice, fear-minus-social change at odour onset (within pool), both genotypes

**Measured effects:**

- fear-minus-social change at odour onset (wt 36 pools), per-video mean activation (code units): 521 of 4095 neurons pass Bonferroni at round 1 (410 larger under fear, 111 smaller)
- fear-minus-social change at odour onset (het 36 pools), per-video mean activation (code units): 490 of 4095 neurons pass Bonferroni at round 1 (392 larger under fear, 98 smaller)
- fear-minus-social change at odour onset (all 72 pools), bout rate (bouts/min): 1356 of 4095 neurons pass Bonferroni at round 1 (1125 larger under fear, 231 smaller)
- fear-minus-social change at odour onset (wt 36 pools), per-video mean activation (code units): #14 (tail lying on the bedding (any visible tail segment; fires on 98% of frames)) +9.45 [+6.87, +12], p = 1.0e-08, dz = +1.24; rank 120 by p of 4095; NES round 1
- fear-minus-social change at odour onset (het 36 pools), per-video mean activation (code units): #14 (tail lying on the bedding (any visible tail segment; fires on 98% of frames)) +8.13 [+5.93, +10.3], p = 8.8e-09, dz = +1.25; rank 90 by p of 4095; NES round 1
- fear-minus-social change at odour onset (all 72 pools), per-video mean activation (code units): #6 (tails (tips crossing)) +5.8 [+4.82, +6.78], p = 2.6e-18, dz = +1.39; rank 30 by p of 4095; NES: not selected
- mice het, fear odour: habituation -> odour (n = 36), per-video mean activation (code units): #14 (tail lying on the bedding (any visible tail segment; fires on 98% of frames)) +9.13 [+7.04, +11.2], p = 1.7e-10, dz = +1.48; round-1 rank 536 by p of 4092 (Bonferroni passed); NES round 1; NES-f: selected; NESS: not reported
- mice het, social odour: habituation -> odour (n = 36), per-video mean activation (code units): #14 (tail lying on the bedding (any visible tail segment; fires on 98% of frames)) +0.995 [+0.604, +1.39], p = 9.8e-06, dz = +0.86; round-1 rank 948 by p of 4090 (Bonferroni passed); NES: not selected; NES-f: not selected; NESS: not reported
- mice wt, fear odour: odour -> post (n = 36), per-video mean activation (code units): #14 (tail lying on the bedding (any visible tail segment; fires on 98% of frames)) -3.98 [-5.21, -2.74], p = 1.5e-07, dz = -1.09; round-1 rank 326 by p of 4093 (Bonferroni passed); NES round 1; NES-f: selected; NESS: not reported

**Interpretation:** Within the same pools, the change from habituation to odour is larger under the fear odour than under the social odour for hundreds of neurons, mostly in the direction of 'more active, more spread out' (the same direction as the generic onset response, candidate M2). The neurons with the largest absolute difference, which NES selects, are two tail neurons (#14 'tail lying on the bedding', fires on 98% of frames; #6 'tails, tips crossing'); the wt and het pools are independent and give the same result. Plain reading: the fear-odour onset produces a stronger arousal / dispersal response than the social-odour onset, with the mice spread out and tails stretched on the bedding. Because the change is broad, the tail neurons are the most visible part of a global shift, not a specific act.

**Confounds and caveats:**

- Odour order is fixed (social first): the contrast is also session 2 minus session 1 (time of day, repeated handling, second habituation).
- Tail visibility scales with how spread out the mice are: after adjusting for the visible animal area (n_fg, itself changed by the odour) the fear-onset effect of #14 is no longer significant (size check of the NES runner), so this may be 'more spread out' rather than a tail-specific posture.
- NESS (with the n_fg covariate) keeps no neuron on any phase transition.
- Two seeds / dictionaries not yet compared; one dictionary only.

**What would confirm it:**

- Counterbalanced odour order (fear first in half the pools) or a sham-odour session.
- Per-mouse pose tracking: tail extension and body elongation (stretch-attend posture) per minute, fear vs social onset.
- Human scoring of stretched / risk-assessment postures on a blinded subset of onset clips.

**Confidence:** medium that the fear onset response is larger; low on what it means (order confound, broad shift); artefact check: none seen on the sheets (real tails on bedding); no lighting / edge pattern

**Top-frame sheets:** `results/vision/eci_v2_9/sheets/mice/v2nes_PREDk16_s2901_c0/n14.png`

## 2. M2: Odour exposure raises activity and rearing at the odour-side wall; removal reverses it (both odours, both genotypes)

**Contrast:** mice, habituation -> odour and odour -> post, both odours, both genotypes

**Measured effects:**

- mice wt, fear odour: habituation -> odour (n = 36), per-video mean activation (code units): #66 (mouse rearing against the top (odour-side) wall) +11.9 [+9.08, +14.8], p = 4.8e-10, dz = +1.42; round-1 rank 756 by p of 4093 (Bonferroni passed); NES round 1; NES-f: selected; NESS: not reported
- mice het, social odour: habituation -> odour (n = 36), per-video mean activation (code units): #66 (mouse rearing against the top (odour-side) wall) +3.42 [+2.57, +4.28], p = 1.4e-09, dz = +1.35; round-1 rank 450 by p of 4090 (Bonferroni passed); NES: not selected; NES-f: not selected; NESS: not reported
- mice het, social odour: habituation -> odour (n = 36), bout rate (bouts/min): #24 (backs of active, spread-out mice) +20.9 [+18.1, +23.8], p = 1.1e-16, dz = +2.48; round-1 rank 43 by p of 4090 (Bonferroni passed); NES round 1; NES-f: selected; NESS: not reported
- mice het, social odour: odour -> post (n = 36), bout rate (bouts/min): #24 (backs of active, spread-out mice) -22.2 [-25.7, -18.7], p = 7.3e-15, dz = -2.15; round-1 rank 135 by p of 4091 (Bonferroni passed); NES round 1; NES-f: selected; NESS: not reported
- mice het, social odour: odour -> post (n = 36), per-video mean activation (code units): #73 (mid back of a lone mouse (shave-mark area)) -4.21 [-4.88, -3.53], p = 1.1e-14, dz = -2.12; round-1 rank 82 by p of 4092 (Bonferroni passed); NES round 1; NES-f: selected; NESS: not reported
- mice wt, social odour: habituation -> odour (n = 36), per-video mean activation (code units): #70 (mouse at the top-right (odour) corner wall) +3.08 [+2.69, +3.48], p = 1.5e-17, dz = +2.64; round-1 rank 17 by p of 4093 (Bonferroni passed); NES round 2; NES-f: selected; NESS: undetermined

**Interpretation:** At every odour onset the neurons of active, spread-out mice go up (e.g. #24 'backs of active, spread-out mice', #66 'mouse rearing against the top, odour-side wall', #70 'mouse at the odour corner wall') and at every odour removal they go down (#73 'mid back of a lone mouse', #24). The direction is the same for both odours and both genotypes. Plain reading: the odour presentation makes the mice more active and draws rearing to the wall where the odour is; removing it lets them settle. Rearing at the odour-side wall is the most specific piece (odour-source investigation).

**Confounds and caveats:**

- Not separable from the disturbance of placing / removing the odour (no sham session).
- Within-phase decay: rates fall over each recording; habituation uses its last 15 min (settled) while odour starts fresh.
- The visible animal area (n_fg) changes with phase; most of these neurons lose significance after adjusting for it (the size-adjusted check keeps only #50 among the selected phase neurons).
- #66 / #70 depend on the odour corner being at the top right after rotation; location, not only behaviour.

**What would confirm it:**

- Sham-odour presentation (same handling, no odour).
- Tracking: distance to the odour corner and rearing counts per mouse.
- Compare rearing at the odour wall with rearing at the opposite wall.

**Confidence:** high that activity changes with phase; low that it is odour-specific; artefact check: #66 / #70 are location-bound (odour-side wall); otherwise real mouse body parts

**Top-frame sheets:** `results/vision/eci_v2_9/sheets/mice/v2nes_PREDk16_s2901_c1/n66.png`, `results/vision/eci_v2_9/sheets/mice/v2nes_PREDk16_s2901_c0/n24.png`, `results/vision/eci_v2_9/sheets/mice/v2nes_PREDk16_s2901_c1/n73.png`, `results/vision/eci_v2_9/sheets/mice/v2nes_PREDk16_s2901_c1/n70.png`

## 3. M3: The social-odour onset breaks up the resting huddle (survives the size adjustment in wt); the fear-versus-social difference is NOT significant

**Contrast:** mice, habituation -> odour, social odour (wt and het)

**Measured effects:**

- mice wt, social odour: habituation -> odour (n = 36), per-video mean activation (code units): #50 (mice resting in a huddle in the nesting material) -5.67 [-7.13, -4.22], p = 2.5e-09, dz = -1.32; round-1 rank 431 by p of 4093 (Bonferroni passed); NES round 1; NES-f: selected; NESS: not reported
- mice het, social odour: habituation -> odour (n = 36), per-video mean activation (code units): #50 (mice resting in a huddle in the nesting material) -3.81 [-4.94, -2.68], p = 6.4e-08, dz = -1.14; round-1 rank 595 by p of 4090 (Bonferroni passed); NES round 1; NES-f: selected; NESS: not reported
- mice wt, fear odour: habituation -> odour (n = 36), per-video mean activation (code units): #50 (mice resting in a huddle in the nesting material) -5.1 [-7.53, -2.66], p = 1.5e-04, dz = -0.71; round-1 rank 1398 by p of 4093 (Bonferroni NOT passed); NES: not selected; NES-f: not selected; NESS: not reported
- fear-minus-social change at odour onset (all 72 pools), per-video mean activation (code units): #50 (mice resting in a huddle in the nesting material) +0.848 [-0.776, +2.47], p = 3.0e-01, dz = +0.12; rank 3328 by p of 4095; NES: not selected

**Interpretation:** #50 ('mice resting in a huddle in the nesting material', confirmed by eye) drops when the social odour arrives, in both genotypes, and it is the only selected phase neuron whose effect survives the visible-area adjustment (wt). At the fear onset it also drops, but not significantly, and the direct fear-minus-social test is not significant: the data do NOT show that the huddle response is social-specific.

**Confounds and caveats:**

- Session order: the social session is the first of the day; mice may huddle more during the first habituation.
- Any disturbance at odour placement can wake a huddle.

**What would confirm it:**

- Sham session; counterbalanced order.
- Human or tracker scoring of huddle size per minute.

**Confidence:** medium for 'huddle breaks at onset'; low for any odour specificity; artefact check: none (real huddles in the nest)

**Top-frame sheets:** `results/vision/eci_v2_9/sheets/mice/v2nes_PREDk16_s2901_c1/n50.png`

## 5. A1: No neuron changes with treatment in any unconfounded ants contrast (null result, consistent with the human labels)

**Contrast:** ants treatment: v2 1 vs 2; v3 t=2 vs 6; v4 t=2 vs 6; v4_infested t=2 vs 6

**Measured effects:**

- ants v2 (ISTAnt) treatment 1 vs 2 (proof of concept) (n = 44), per-video mean activation (code units): #33 (grooming-to-focal (behaviour neuron, v2.7 pick)) +0.283 [-0.235, +0.801], p = 2.8e-01; round-1 rank 1319 by p of 4082 (Bonferroni NOT passed); NES: not selected; NES-f: not selected; NESS: pending
- ants v3 t=2 vs t=6 (n = 72), per-video mean activation (code units): #33 (grooming-to-focal (behaviour neuron, v2.7 pick)) +0.343 [-0.13, +0.816], p = 1.5e-01; round-1 rank 655 by p of 4096 (Bonferroni NOT passed); NES: not selected; NES-f: not selected; NESS: pending
- ants v4 t=2 vs t=6 (n = 40), per-video mean activation (code units): #33 (grooming-to-focal (behaviour neuron, v2.7 pick)) -0.26 [-0.846, +0.327], p = 3.8e-01; round-1 rank 1712 by p of 4091 (Bonferroni NOT passed); NES: not selected; NES-f: not selected; NESS: pending
- ants v4_infested t=2 vs t=6 (n = 41), per-video mean activation (code units): #33 (grooming-to-focal (behaviour neuron, v2.7 pick)) -0.226 [-0.755, +0.303], p = 3.9e-01; round-1 rank 1525 by p of 4095 (Bonferroni NOT passed); NES: not selected; NES-f: not selected; NESS: pending
- ants v3 t=2 vs t=6 (n = 72), bout rate (bouts/min): #33 (grooming-to-focal (behaviour neuron, v2.7 pick)) +1.02 [-0.53, +2.58], p = 1.9e-01; round-1 rank 983 by p of 4096 (Bonferroni NOT passed); NES: not selected; NES-f: not selected; NESS: pending

**Interpretation:** NES selects nothing (no neuron passes Bonferroni at round 1) in v2 (ISTAnt), v3 t=2 vs 6, v4 t=2 vs 6 and v4_infested t=2 vs 6, with or without the eligibility filter. The grooming-to-focal neuron #33 does not move either. This agrees with the human annotations: annotated grooming-to-focal does not differ between arms in any of these contrasts (see the positive-control section). The v2 proof of concept therefore reproduces the null at the video level; the SAEnce paper's grooming hit used frames as units and no correction.

**Confounds and caveats:**

- n = 40-73 videos per contrast: effects below roughly 0.7 SD are not detectable.
- Human labels cover only the first 10 min of v3 / v4 and 21 of 41 v4_infested videos.

**What would confirm it:**

- Pool v3 + v4 t=2 vs 6 in a pre-registered meta-analysis (same direction?).
- Frame-level or bout-level human grooming rates on all 30 min.

**Confidence:** high that there is no large video-level effect; artefact check: not applicable

**Top-frame sheets:** `results/vision/eci_v2_8/sheets/ants/PREDk_s2703/n33.png`

## 6. A2: v3 t=2 vs t=8: neurons are found, but they cannot be attributed to treatment (t=8 was filmed only on day C)

**Contrast:** ants v3 t=2 vs t=8 (FULLY confounded with recording day)

**Measured effects:**

- ants v3 t=2 vs t=8 (FULLY confounded with recording day) (n = 73), per-video mean activation (code units): #256 (two ants in body contact) +0.358 [+0.227, +0.489], p = 1.4e-06; round-1 rank 2 by p of 4096 (Bonferroni passed); NES round 1; NES-f: selected; NESS: pending
- ants v3 t=2 vs t=8 (FULLY confounded with recording day) (n = 73), per-video mean activation (code units): #3922 (ant at the arena rim) +0.182 [+0.0635, +0.301], p = 3.3e-03; round-1 rank 122 by p of 4096 (Bonferroni NOT passed); NES round 2; NES-f: selected; NESS: pending
- ants v3 t=2 vs t=8 (FULLY confounded with recording day) (n = 73), bout rate (bouts/min): #3652 +8.56 [+5.9, +11.2], p = 3.4e-08; round-1 rank 1 by p of 4096 (Bonferroni passed); NES round 1; NES-f: selected; NESS: pending
- ants v3 t=2 vs t=8 (FULLY confounded with recording day) (n = 73), bout rate (bouts/min): #99 (leg / antenna tip of an ant near another) -3.68 [-6.1, -1.26], p = 3.4e-03; round-1 rank 215 by p of 4096 (Bonferroni NOT passed); NES round 2; NES-f: selected; NESS: pending

**Interpretation:** #256 'two ants in body contact' and #3922 'ant at the arena rim' are higher in t=8, but t=2 was filmed on days A/B and t=8 only on day C, so every difference here is also a day difference (lighting, colony batch, arena placement). The arena-rim neuron is a typical setup / position signal.

**Confounds and caveats:**

- Treatment and recording day are identical partitions: no covariate can separate them.
- #3922 is an edge / position neuron (artefact class).

**What would confirm it:**

- A new t=8 recording on the same days as t=2 controls.

**Confidence:** not interpretable as a treatment effect; artefact check: #3922 arena rim (edge / position); day confound for all

**Top-frame sheets:** `results/vision/eci_v2_8/sheets/ants/v2nes_PREDk_s2703_c1/n256.png`, `results/vision/eci_v2_8/sheets/ants/v2nes_PREDk_s2703_c2/n3922.png`, `results/vision/eci_v2_8/sheets/ants/v2nes_PREDk_s2703_c2/n3652.png`, `results/vision/eci_v2_8/sheets/ants/v2nes_PREDk_s2703_c1/n99.png`

## Positive control, ants: grooming-to-focal (#33) versus the human labels

- HUMAN labels, v2_1_vs_2 (annotated videos 24 control / 20 treated), grooming-to-focal: or 0.38 -> 0.55 bouts/min, diff +0.18 [-0.0499, +0.41], p = 1.2e-01; single 0.44 -> 0.67 bouts/min, diff +0.228 [-0.0589, +0.516], p = 1.2e-01; double 0.07 -> 0.12 bouts/min, diff +0.0442 [-0.0443, +0.133], p = 3.2e-01
- HUMAN labels, v3_2_vs_6 (annotated videos 38 control / 34 treated), grooming-to-focal: or 0.49 -> 0.63 bouts/min, diff +0.143 [-0.0552, +0.341], p = 1.5e-01; single 0.64 -> 0.82 bouts/min, diff +0.181 [-0.088, +0.45], p = 1.8e-01; double 0.16 -> 0.20 bouts/min, diff +0.0421 [-0.0907, +0.175], p = 5.3e-01
- HUMAN labels, v3_2_vs_8 (annotated videos 38 control / 35 treated), grooming-to-focal: or 0.49 -> 0.57 bouts/min, diff +0.0848 [-0.127, +0.296], p = 4.3e-01; single 0.64 -> 0.70 bouts/min, diff +0.0577 [-0.211, +0.326], p = 6.7e-01; double 0.16 -> 0.13 bouts/min, diff -0.0265 [-0.142, +0.0887], p = 6.5e-01
- HUMAN labels, v4_2_vs_6 (annotated videos 20 control / 20 treated), grooming-to-focal: or 0.67 -> 0.87 bouts/min, diff +0.2 [-0.0688, +0.469], p = 1.4e-01; single 0.96 -> 1.42 bouts/min, diff +0.46 [+0.0484, +0.872], p = 2.9e-02; double 0.30 -> 0.57 bouts/min, diff +0.275 [-0.0331, +0.583], p = 7.8e-02
- HUMAN labels, v4_infested_2_vs_6 (annotated videos 8 control / 13 treated), grooming-to-focal: or 0.60 -> 0.32 bouts/min, diff -0.277 [-0.545, -0.00917], p = 4.4e-02; single 0.75 -> 0.47 bouts/min, diff -0.281 [-0.654, +0.0926], p = 1.3e-01; double 0.16 -> 0.15 bouts/min, diff -0.00865 [-0.205, +0.188], p = 9.3e-01
- ants v2 (ISTAnt) treatment 1 vs 2 (proof of concept) (n = 44), bout rate (bouts/min): #33 (grooming-to-focal (behaviour neuron, v2.7 pick)) +0.442 [-1.4, +2.29], p = 6.3e-01; round-1 rank 2798 by p of 4082 (Bonferroni NOT passed); NES: not selected; NES-f: not selected; NESS: pending
- ants v3 t=2 vs t=6 (n = 72), bout rate (bouts/min): #33 (grooming-to-focal (behaviour neuron, v2.7 pick)) +1.02 [-0.53, +2.58], p = 1.9e-01; round-1 rank 983 by p of 4096 (Bonferroni NOT passed); NES: not selected; NES-f: not selected; NESS: pending
- ants v4 t=2 vs t=6 (n = 40), bout rate (bouts/min): #33 (grooming-to-focal (behaviour neuron, v2.7 pick)) -1.4 [-3.83, +1.04], p = 2.5e-01; round-1 rank 1033 by p of 4091 (Bonferroni NOT passed); NES: not selected; NES-f: not selected; NESS: pending
- ants v4_infested t=2 vs t=6 (n = 41), bout rate (bouts/min): #33 (grooming-to-focal (behaviour neuron, v2.7 pick)) -0.499 [-1.82, +0.818], p = 4.5e-01; round-1 rank 1583 by p of 4095 (Bonferroni NOT passed); NES: not selected; NES-f: not selected; NESS: pending

Reading: the human labels show no Bonferroni-level treatment effect on grooming-to-focal (the only uncorrected p < 0.05 is v4_infested, lower in t=6, 8 vs 13 annotated videos), so #33 not moving is the expected outcome, not a failure of the neuron. It also means the ants data cannot test whether the representation would detect a real grooming change.

## Positive control, mice: do the behaviour neurons move with phase?

- mice wt, social odour: habituation -> odour (n = 36), bout rate (bouts/min): #3461 (nose-nose (behaviour neuron, v2.9 pick)) -1.5 [-2.37, -0.623], p = 1.4e-03, dz = -0.58; round-1 rank 1625 by p of 4093 (Bonferroni NOT passed); NES: not selected; NES-f: not selected; NESS: not reported
- mice wt, fear odour: habituation -> odour (n = 36), bout rate (bouts/min): #3461 (nose-nose (behaviour neuron, v2.9 pick)) +3.47 [+2.64, +4.3], p = 5.2e-10, dz = +1.41; round-1 rank 872 by p of 4093 (Bonferroni passed); NES: not selected; NES-f: not selected; NESS: not reported
- mice wt, social odour: odour -> post (n = 36), bout rate (bouts/min): #3461 (nose-nose (behaviour neuron, v2.9 pick)) +0.515 [-0.203, +1.23], p = 1.5e-01, dz = +0.24; round-1 rank 3407 by p of 4090 (Bonferroni NOT passed); NES: not selected; NES-f: not selected; NESS: not reported
- mice wt, fear odour: odour -> post (n = 36), bout rate (bouts/min): #3461 (nose-nose (behaviour neuron, v2.9 pick)) -1.13 [-2.03, -0.223], p = 1.6e-02, dz = -0.42; round-1 rank 1639 by p of 4093 (Bonferroni NOT passed); NES: not selected; NES-f: not selected; NESS: not reported
- mice wt, social odour: habituation -> odour (n = 36), bout rate (bouts/min): #1780 (nose-tail (behaviour neuron, v2.9 pick)) +4.93 [+3.42, +6.44], p = 1.1e-07, dz = +1.11; round-1 rank 668 by p of 4093 (Bonferroni passed); NES: not selected; NES-f: not selected; NESS: not reported
- mice wt, fear odour: habituation -> odour (n = 36), bout rate (bouts/min): #1780 (nose-tail (behaviour neuron, v2.9 pick)) +5.11 [+4.16, +6.06], p = 7.8e-13, dz = +1.82; round-1 rank 565 by p of 4093 (Bonferroni passed); NES: not selected; NES-f: not selected; NESS: not reported
- mice wt, social odour: odour -> post (n = 36), bout rate (bouts/min): #1780 (nose-tail (behaviour neuron, v2.9 pick)) -7.72 [-9.47, -5.98], p = 1.3e-10, dz = -1.50; round-1 rank 631 by p of 4090 (Bonferroni passed); NES: not selected; NES-f: not selected; NESS: not reported
- mice wt, fear odour: odour -> post (n = 36), bout rate (bouts/min): #1780 (nose-tail (behaviour neuron, v2.9 pick)) -2.36 [-3.24, -1.49], p = 3.9e-06, dz = -0.91; round-1 rank 576 by p of 4093 (Bonferroni passed); NES: not selected; NES-f: not selected; NESS: not reported
- fear-minus-social change at odour onset (all 72 pools), bout rate (bouts/min): #3461 (nose-nose (behaviour neuron, v2.9 pick)) +4.11 [+3.27, +4.95], p = 1.1e-14, dz = +1.15; rank 193 by p of 4095; NES: not selected

Human-label reference (earlier analysis, memory note project_mice_phase_ate: 24 annotated pools, bouts/min, habituation last 15 min): nose-nose fear onset +0.86 and social onset +0.98 (both significant); nose-tail fear onset +0.49 (significant) and social onset -0.07 (not significant). Offsets were measured only on the full window there (nose-nose fear -0.28, social -0.70; nose-tail fear -0.11, social +0.27).
Reading (wt shown; het in discoveries.json): both behaviour neurons rise at the fear onset, as the human labels do. At the social onset they disagree with the humans: the nose-nose neuron does not rise (it falls slightly, not Bonferroni-significant) where the human nose-nose rate rises, and the nose-tail neuron rises where the human nose-tail rate does not change; at the social offset the nose-tail neuron falls where the human rate rises. So the behaviour neurons agree with the humans on the fear onset only; part of their phase response is probably the general activity change (candidate M2), not the behaviour itself. Their effects rank > 500 by p and NES, which ranks by |effect|, never selects them.
