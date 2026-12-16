# ECI v2 discoveries proposal (frozen v2 = git tag eci-v2.0; all rows on the frozen dictionaries, ants updated 2026-12-17)

Representation per row (v2 frozen 2026-12-16, docs/eci/decisions.md D11): M1-M3 = frozen mice dictionary PREDk16_s2901 (4096 latents); F1 = frozen frogs dictionary PREDk16_s3001 (trained on the frogs videos, pre-declared primary seed; seeds s3002 / s3003 are the replication and are on hold); A1-A3 and the ants positive control = frozen ants dictionary PREDk16_s2903 (grooming-to-focal #49), NES / NESS rerun with the same scripts and settings (Slurm 5744736-5744742, 2026-12-17); ants names by eye from new held-out sheets (results/vision/eci_v2_9/sheets/ants/v212d_PREDk16_s2903/). Behaviour neurons: the frozen mice picks are nose-nose #127 and nose-tail #287 (v2.18, results/vision/eci_v218/tables.md). The mice positive-control section below still uses the earlier picks on the SAME dictionary (v2.9 full-budget nose-nose #3461 / nose-tail #1780, 512-budget #241 / #135); it has not been rerun for #127 / #287.
Search: NES with the published v1 atlas settings (per-video summary of the frame max code, t-test, Bonferroni 0.05 over all tested neurons, selection by |effect|, no covariate), full dictionary. NES-f = the same after the POST HOC eligibility filter (neuron fires on >= 0.2% of frames). NESS (= DINES, direct-effect set, alpha 0.05, delta 0, size covariate n_fg) is a secondary column.
Effects: 'per-video mean activation' is in each dictionary's own code units (not comparable across dictionaries); 'bout rate' is bouts/min of the neuron crossing its 95% quantile; dz = paired standardized effect (mean within-pool change / its SD). CI = 95%. Names are by eye from 12-frame top sheets, single observer.
Mice phase transitions are within pool (36 wt pools, 36 het pools); habituation = its last 15 min, odour and post = their full 15 min. The odour order is FIXED (social first in every pool), so any fear-versus-social difference is also a first-versus-second-session difference.
Readouts (added 2026-12-14 after the v1-vs-v2 audit, results/vision/eci_v212a/labcheck/tables.md): every mice candidate and behaviour neuron is also reported as RATE-MATCHED total time (% of frames) and events/min, next to mean activation. Rate-matched = the neuron is thresholded so that its firing rate on SG's annotated pools equals the human nose-nose rate (the nose-tail rate for the nose-tail picks); events are counted with the human bout rule. Mean activation can be carried by a frequent low-level response, so it can mislead, especially for neurons that rarely fire strongly. Rate-matched readouts are mice only (no matching human rate for frogs; the ants grooming control is in its own section).
Day split (added 2026-12-14): the 24 annotated pools and the 48 other pools share no recording date. Each mice candidate is checked on both pool sets (both genotypes pooled). FLIP = opposite signs with p < 0.05 in both sets. No mice candidate below flips in any cell or readout.
Nose-nose neuron caveat: the full-budget nose-nose pick #3461 is day-sensitive. At the social onset its events/min change is +0.28 (p = 0.6) on the annotated-day pools and -1.47 (p = 2e-5) on the other-day pools, against the human +1.09. The 512-budget pick #241 is day-stable and has the human sign in all 4 nose-nose cells on both pool sets. No candidate below rests on #3461; it appears only in the mice positive-control section, next to #241.

## Ranked candidates

| rank | id | contrast | neuron | headline effect | confidence |
|---|---|---|---|---|---|
| 1 | M1 | mice, fear-minus-social change at odour onset (within pool), both genotypes [representation: frozen PREDk16_s2901] | #6, #15 (tails; robust in all readouts); #14 (tails, mean activation only); activity neurons #24, #5, #3584 go the other way in events/min | fear-minus-social change at odour onset (wt 36 pools), per-video mean activation (code units): 521 of 4095 neurons pass Bonferroni at round 1 (410 larger under  | medium that the two onsets differ (tail neuron #15 holds in every readout on both day sets, #6 nearly so); low that the fear onset is 'larger' overall (depends on the readout); low on cause (fixed odour order) |
| 2 | M2 | mice, habituation -> odour and odour -> post, both odours, both genotypes [representation: frozen PREDk16_s2901] | #66, #24, #73 and others | 66 (mouse rearing against the top (odour-side) wall) +11.9 [+9.08, +14.8], p = 4.8e-10, dz = +1.42; round-1 rank 756 by p of 4093 (Bonferroni passed); NES round | high that activity changes with phase; low that it is odour-specific |
| 3 | M3 | mice, habituation -> odour, social odour (wt and het) [representation: frozen PREDk16_s2901] | #50 (resting huddle) | 50 (mice resting in a huddle in the nesting material) -5.67 [-7.13, -4.22], p = 2.5e-09, dz = -1.32; round-1 rank 431 by p of 4093 (Bonferroni passed); NES roun | medium-high for 'huddle breaks at the social onset' (all readouts, both day sets); low for odour specificity (depends on the readout and on the neuron) |
| 4 | F1 | frogs juveniles (unilateral crispants, mutant side mirrored to the frog right) FoxP1 vs WT, hour 1 [representation: frozen PREDk16_s3001 (frogs)] | #122 (hind-limb region) | 122 (hind limb region of the juvenile frog; fires on 100% of FoxP1 frames vs 30% of WT (likely the FoxP1 extended hind-leg phenotype; side not yet checked on th | high that #122 separates FoxP1 from WT and En1 frogs; medium that it is the extended hind-leg phenotype (side and kinematics not yet checked on this dictionary) |
| 5 | A1 | ants treatment: v2 1 vs 2; v3 t=2 vs 6; v4 t=2 vs 6; v4_infested t=2 vs 6 [representation: frozen PREDk16_s2903] | none | 49 (two ants in body contact, one grooming the other (grooming-to-focal pick; 12 of 12 top held-out frames labelled)) +0.16 [-0.421, +0.741], p = 5.8e-01; round | high that there is no large video-level effect |
| 6 | A2 | ants v3 t=2 vs t=8 (FULLY confounded with recording day) [representation: frozen PREDk16_s2903] | #75, #778, #2532 | 75 (empty floor just ahead of a walking ant's antenna tips (antenna sweep area; fires on 92% of frames)) +1.74 [+1.04, +2.44], p = 4.9e-06; round-1 rank 4 by p  | not interpretable as a treatment effect |
| 7 | A3 | ants infested vs healthy colony, t=2 and t=6 videos separately (one colony per arm; colony and recording day confounded except day F) [representation: frozen PREDk16_s2903] | #84, #13, #244, #5; grooming #49 | 84 (tight cluster of all three ants in contact (fires on 93% of frames)) -4.03 [-5.05, -3.02], p = 1.1e-09; round-1 rank 50 by p of 4094 (Bonferroni passed); NE | high that the infested-colony videos differ (day-matched check holds); low on cause (one colony per arm) |

## 1. M1: Fear and social odour onsets change different neurons (both genotypes, both day sets): tail neurons rise more at the fear onset; whether the fear onset is 'larger' overall depends on the readout

**Contrast:** mice, fear-minus-social change at odour onset (within pool), both genotypes [representation: frozen PREDk16_s2901]

**Measured effects:**

- fear-minus-social change at odour onset (wt 36 pools), per-video mean activation (code units): 521 of 4095 neurons pass Bonferroni at round 1 (410 larger under fear, 111 smaller)
- fear-minus-social change at odour onset (het 36 pools), per-video mean activation (code units): 490 of 4095 neurons pass Bonferroni at round 1 (392 larger under fear, 98 smaller)
- fear-minus-social change at odour onset (all 72 pools), bout rate (bouts/min): 1356 of 4095 neurons pass Bonferroni at round 1 (1125 larger under fear, 231 smaller)
- fear-minus-social change at odour onset (wt 36 pools), per-video mean activation (code units): #14 (tail lying on the bedding (any visible tail segment; fires on 98% of frames)) +9.45 [+6.87, +12], p = 1.0e-08, dz = +1.24; rank 120 by p of 4095; NES round 1
- fear-minus-social change at odour onset (het 36 pools), per-video mean activation (code units): #14 (tail lying on the bedding (any visible tail segment; fires on 98% of frames)) +8.13 [+5.93, +10.3], p = 8.8e-09, dz = +1.25; rank 90 by p of 4095; NES round 1
- fear-minus-social change at odour onset (all 72 pools), per-video mean activation (code units): #6 (tails (tips crossing)) +5.8 [+4.82, +6.78], p = 2.6e-18, dz = +1.39; rank 30 by p of 4095; NES: not selected
- mice het, fear odour: habituation -> odour (n = 36), per-video mean activation (code units): #14 (tail lying on the bedding (any visible tail segment; fires on 98% of frames)) +9.13 [+7.04, +11.2], p = 1.7e-10, dz = +1.48; round-1 rank 536 by p of 4092 (Bonferroni passed); NES round 1; NES-f: selected; NESS: not reported
- mice wt, fear odour: odour -> post (n = 36), per-video mean activation (code units): #14 (tail lying on the bedding (any visible tail segment; fires on 98% of frames)) -3.98 [-5.21, -2.74], p = 1.5e-07, dz = -1.09; round-1 rank 326 by p of 4093 (Bonferroni passed); NES round 1; NES-f: selected; NESS: not reported
- fear-minus-social change at odour onset (all 72 pools): #6 (tails (tips crossing)) mean activation +5.8 [+4.82, +6.78], p = 2.6e-18; rate-matched total time (%) +3.12 [+1.85, +4.39], p = 5.8e-06; rate-matched events/min +2.31 [+1.43, +3.2], p = 1.8e-06 [threshold rate-matched to human nose-nose]. Day split, annotated-day (24) / other-day (48) pools (both genotypes): mean +4.03 (p = 0.0005) / +6.68 (p = 3e-17); time +2.99 (p = 0.07) / +3.18 (p = 3e-07); events/min +1.86 (p = 0.1) / +2.54 (p = 6e-09)
- fear-minus-social change at odour onset (all 72 pools): #15 (tail of a mouse on the bedding near the left wall (wall-grate side)) mean activation +6.49 [+5.55, +7.42], p = 8.5e-22; rate-matched total time (%) +3.16 [+2.23, +4.1], p = 3.8e-09; rate-matched events/min +3.34 [+2.58, +4.1], p = 6.2e-13 [threshold rate-matched to human nose-nose]. Day split, annotated-day (24) / other-day (48) pools (both genotypes): mean +4.9 (p = 2e-05) / +7.28 (p = 9e-19); time +4.23 (p = 0.0004) / +2.63 (p = 2e-06); events/min +3.97 (p = 2e-05) / +3.03 (p = 7e-09)
- fear-minus-social change at odour onset (all 72 pools): #14 (tail lying on the bedding (any visible tail segment; fires on 98% of frames)) mean activation +8.79 [+7.13, +10.5], p = 3.4e-16; rate-matched total time (%) +0.182 [-0.381, +0.744], p = 5.2e-01; rate-matched events/min -0.0574 [-1.16, +1.04], p = 9.2e-01 [threshold rate-matched to human nose-nose]. Day split, annotated-day (24) / other-day (48) pools (both genotypes): mean +5.38 (p = 0.002) / +10.5 (p = 2e-15); time -0.698 (p = 0.1) / +0.622 (p = 0.07) (sign differs); events/min -1.81 (p = 0.08) / +0.819 (p = 0.2) (sign differs)
- fear-minus-social change at odour onset (all 72 pools): #24 (backs of active, spread-out mice (fires on 97% of frames)) mean activation +2.71 [+2.17, +3.24], p = 1.9e-15; rate-matched total time (%) -4.05 [-4.68, -3.41], p = 4.4e-20; rate-matched events/min -8.73 [-10.2, -7.32], p = 3.0e-19 [threshold rate-matched to human nose-nose]. Day split, annotated-day (24) / other-day (48) pools (both genotypes): mean +1.41 (p = 0.01) / +3.36 (p = 9e-17); time -4.49 (p = 6e-08) / -3.82 (p = 2e-13); events/min -9.79 (p = 2e-07) / -8.21 (p = 5e-13)
- fear-minus-social change at odour onset (all 72 pools): #5 (whole stretched body of a lone walking mouse) mean activation -0.401 [-0.704, -0.0986], p = 1.0e-02; rate-matched total time (%) -4.45 [-5.22, -3.68], p = 6.8e-18; rate-matched events/min -7.49 [-8.89, -6.09], p = 2.2e-16 [threshold rate-matched to human nose-nose]. Day split, annotated-day (24) / other-day (48) pools (both genotypes): mean -0.919 (p = 0.01) / -0.142 (p = 0.3); time -5.08 (p = 4e-08) / -4.14 (p = 4e-11); events/min -9.24 (p = 4e-08) / -6.62 (p = 8e-10)

**Interpretation:** Within the same pools, the change from habituation to odour differs between the fear and the social odour for hundreds of neurons. In MEAN ACTIVATION it is mostly larger under fear (about 500 neurons per genotype pass Bonferroni, about 80% of them larger under fear), and NES picks the tail neuron #14 ('tail lying on the bedding', fires on 98% of frames). The rate-matched readouts change this picture. #14's difference is in mean activation only: in rate-matched time and events/min it is not significant and its sign differs between the day sets, so it is a change in how much tail is visible, not in tail 'events'. Two other tail neurons, #6 ('tails, tips crossing') and #15 ('tail on the bedding near the left wall'), rise more at the fear onset with the same sign in all three readouts on both day sets (#15: significant everywhere; #6: significant everywhere on the other-day pools, on the annotated-day pools only in mean activation, p = 0.07 for time and 0.1 for events/min). The generic activity neurons go the other way in events/min: #24 ('backs of active, spread-out mice') and #5 ('stretched body of a lone walking mouse') gain more events at the SOCIAL onset. Plain reading: the two onsets produce different responses: more visible tails under fear, more bursts of locomotion under the social odour. 'The fear onset is larger' is true only in mean activation.

**Confounds and caveats:**

- Odour order is fixed (social first): the contrast is also session 2 minus session 1 (time of day, repeated handling, second habituation).
- Tail visibility scales with how spread out the mice are: after adjusting for the visible animal area (n_fg, itself changed by the odour) the fear-onset effect of #14 is no longer significant (size check of the NES runner), so this may be 'more spread out' rather than a tail-specific posture.
- The direction of the fear-versus-social difference depends on the readout for the activity neurons (mean activation versus rate-matched events/min); only the tail neurons #6 and #15 agree across all readouts.
- NESS (with the n_fg covariate) keeps no neuron on any phase transition.
- One dictionary only (PREDk16_s2901); the other v2.9 seeds have not been run through this search.

**What would confirm it:**

- Counterbalanced odour order (fear first in half the pools) or a sham-odour session.
- Per-mouse pose tracking: tail extension and body elongation (stretch-attend posture) per minute, fear vs social onset.
- Human scoring of stretched / risk-assessment postures on a blinded subset of onset clips.

**Confidence:** medium that the two onsets differ (tail neuron #15 holds in every readout on both day sets, #6 nearly so); low that the fear onset is 'larger' overall (depends on the readout); low on cause (fixed odour order); artefact check: none seen on the sheets (real tails on bedding); #15 tends to fire near the left-wall grate (location component)

**Top-frame sheets:** `results/vision/eci_v2_9/sheets/mice/v2nes_PREDk16_s2901_c0/n14.png`

## 2. M2: Odour exposure raises activity and rearing at the odour-side wall; removal reverses it (both odours, both genotypes)

**Contrast:** mice, habituation -> odour and odour -> post, both odours, both genotypes [representation: frozen PREDk16_s2901]

**Measured effects:**

- mice wt, fear odour: habituation -> odour (n = 36), per-video mean activation (code units): #66 (mouse rearing against the top (odour-side) wall) +11.9 [+9.08, +14.8], p = 4.8e-10, dz = +1.42; round-1 rank 756 by p of 4093 (Bonferroni passed); NES round 1; NES-f: selected; NESS: not reported
- mice het, social odour: habituation -> odour (n = 36), per-video mean activation (code units): #66 (mouse rearing against the top (odour-side) wall) +3.42 [+2.57, +4.28], p = 1.4e-09, dz = +1.35; round-1 rank 450 by p of 4090 (Bonferroni passed); NES: not selected; NES-f: not selected; NESS: not reported
- mice het, social odour: habituation -> odour (n = 36), bout rate (bouts/min): #24 (backs of active, spread-out mice (fires on 97% of frames)) +20.9 [+18.1, +23.8], p = 1.1e-16, dz = +2.48; round-1 rank 43 by p of 4090 (Bonferroni passed); NES round 1; NES-f: selected; NESS: not reported
- mice het, social odour: odour -> post (n = 36), bout rate (bouts/min): #24 (backs of active, spread-out mice (fires on 97% of frames)) -22.2 [-25.7, -18.7], p = 7.3e-15, dz = -2.15; round-1 rank 135 by p of 4091 (Bonferroni passed); NES round 1; NES-f: selected; NESS: not reported
- mice het, social odour: odour -> post (n = 36), per-video mean activation (code units): #73 (mid back of a lone mouse (shave-mark area)) -4.21 [-4.88, -3.53], p = 1.1e-14, dz = -2.12; round-1 rank 82 by p of 4092 (Bonferroni passed); NES round 1; NES-f: selected; NESS: not reported
- mice wt, social odour: habituation -> odour (n = 36), per-video mean activation (code units): #70 (mouse at the top-right (odour) corner wall) +3.08 [+2.69, +3.48], p = 1.5e-17, dz = +2.64; round-1 rank 17 by p of 4093 (Bonferroni passed); NES round 2; NES-f: selected; NESS: undetermined
- het social H->O (36 pools): #24 (backs of active, spread-out mice (fires on 97% of frames)) mean activation +1.42 [+1.15, +1.7], p = 2.5e-12; rate-matched total time (%) +6.29 [+5.23, +7.35], p = 5.7e-14; rate-matched events/min +14.3 [+12, +16.5], p = 8.0e-15 [threshold rate-matched to human nose-nose]. Day split, annotated-day (24) / other-day (48) pools (both genotypes): mean +1.94 (p = 4e-06) / +1.4 (p = 1e-13); time +6.55 (p = 3e-10) / +5.98 (p = 6e-17); events/min +15.1 (p = 1e-10) / +13.7 (p = 5e-18)
- wt fear H->O (36 pools): #66 (mouse rearing against the top (odour-side) wall) mean activation +11.9 [+9.08, +14.8], p = 4.8e-10; rate-matched total time (%) +0.514 [-1.74, +2.77], p = 6.5e-01; rate-matched events/min +2.01 [+0.802, +3.21], p = 1.8e-03 [threshold rate-matched to human nose-nose]. Day split, annotated-day (24) / other-day (48) pools (both genotypes): mean +6.02 (p = 0.002) / +12.1 (p = 2e-12); time +1.58 (p = 0.07) / +0.698 (p = 0.4); events/min +1.78 (p = 0.001) / +2.25 (p = 1e-05)
- het social O->P (36 pools): #73 (mid back of a lone mouse (shave-mark area)) mean activation -4.21 [-4.88, -3.53], p = 1.1e-14; rate-matched total time (%) -6.3 [-7.45, -5.15], p = 4.8e-13; rate-matched events/min -12.7 [-14.8, -10.5], p = 4.4e-14 [threshold rate-matched to human nose-nose]. Day split, annotated-day (24) / other-day (48) pools (both genotypes): mean -4.09 (p = 3e-10) / -4.48 (p = 1e-21); time -6.1 (p = 1e-09) / -6.75 (p = 2e-17); events/min -12.6 (p = 2e-10) / -13 (p = 2e-19)

**Interpretation:** At every odour onset the neurons of active, spread-out mice go up (e.g. #24 'backs of active, spread-out mice', #66 'mouse rearing against the top, odour-side wall', #70 'mouse at the odour corner wall') and at every odour removal they go down (#73 'mid back of a lone mouse', #24). The direction is the same for both odours and both genotypes. Plain reading: the odour presentation makes the mice more active and draws rearing to the wall where the odour is; removing it lets them settle. Rearing at the odour-side wall is the most specific piece (odour-source investigation). For the activity neurons (#24, #73, #17, #5, #255, #2150, #1537, #271, #3584, #2082) the onset rise and offset fall hold with the same sign in all three readouts (mean activation, rate-matched time, rate-matched events/min) and on both day sets. #66 (rearing at the odour-side wall) is less clean: its fear-onset rise is significant in mean activation and events/min on both day sets, but not in rate-matched time (+1.58 %, p = 0.07; +0.70 %, p = 0.4), and at the fear offset its time and events go UP while its mean activation goes down.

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

**Top-frame sheets:** `results/vision/eci_v2_9/sheets/mice/v2nes_PREDk16_s2901_c1/n66.png`, `results/vision/eci_v2_9/sheets/mice/v212d_PREDk16_s2901_m0/n24.png`, `results/vision/eci_v2_9/sheets/mice/v2nes_PREDk16_s2901_c1/n73.png`, `results/vision/eci_v2_9/sheets/mice/v2nes_PREDk16_s2901_c1/n70.png`

## 3. M3: The social-odour onset breaks up the resting huddle (both genotypes, both day sets). In rate-matched events/min the drop is larger at the social onset than at the fear onset; in mean activation it is not

**Contrast:** mice, habituation -> odour, social odour (wt and het) [representation: frozen PREDk16_s2901]

**Measured effects:**

- mice wt, social odour: habituation -> odour (n = 36), per-video mean activation (code units): #50 (mice resting in a huddle in the nesting material) -5.67 [-7.13, -4.22], p = 2.5e-09, dz = -1.32; round-1 rank 431 by p of 4093 (Bonferroni passed); NES round 1; NES-f: selected; NESS: not reported
- mice het, social odour: habituation -> odour (n = 36), per-video mean activation (code units): #50 (mice resting in a huddle in the nesting material) -3.81 [-4.94, -2.68], p = 6.4e-08, dz = -1.14; round-1 rank 595 by p of 4090 (Bonferroni passed); NES round 1; NES-f: selected; NESS: not reported
- mice wt, fear odour: habituation -> odour (n = 36), per-video mean activation (code units): #50 (mice resting in a huddle in the nesting material) -5.1 [-7.53, -2.66], p = 1.5e-04, dz = -0.71; round-1 rank 1398 by p of 4093 (Bonferroni NOT passed); NES: not selected; NES-f: not selected; NESS: not reported
- fear-minus-social change at odour onset (all 72 pools), per-video mean activation (code units): #50 (mice resting in a huddle in the nesting material) +0.848 [-0.776, +2.47], p = 3.0e-01, dz = +0.12; rank 3328 by p of 4095; NES: not selected
- wt social H->O (36 pools): #50 (mice resting in a huddle in the nesting material) mean activation -5.67 [-7.13, -4.22], p = 2.5e-09; rate-matched total time (%) -9.67 [-13.6, -5.74], p = 1.6e-05; rate-matched events/min -8.04 [-10.9, -5.15], p = 2.2e-06 [threshold rate-matched to human nose-nose]. Day split, annotated-day (24) / other-day (48) pools (both genotypes): mean -4.19 (p = 1e-05) / -5.02 (p = 4e-11); time -5.13 (p = 0.03) / -8.24 (p = 7e-07); events/min -4.67 (p = 0.005) / -7.41 (p = 2e-07)
- het social H->O (36 pools): #50 (mice resting in a huddle in the nesting material) mean activation -3.81 [-4.94, -2.68], p = 6.4e-08; rate-matched total time (%) -4.74 [-7.47, -2.02], p = 1.2e-03; rate-matched events/min -4.95 [-7.46, -2.44], p = 3.1e-04 [threshold rate-matched to human nose-nose]. Day split, annotated-day (24) / other-day (48) pools (both genotypes): mean -4.19 (p = 1e-05) / -5.02 (p = 4e-11); time -5.13 (p = 0.03) / -8.24 (p = 7e-07); events/min -4.67 (p = 0.005) / -7.41 (p = 2e-07)
- fear-minus-social change at odour onset (all 72 pools): #50 (mice resting in a huddle in the nesting material) mean activation +0.848 [-0.776, +2.47], p = 3.0e-01; rate-matched total time (%) -0.636 [-5.62, +4.35], p = 8.0e-01; rate-matched events/min +4.75 [+2.66, +6.83], p = 2.3e-05 [threshold rate-matched to human nose-nose]. Day split, annotated-day (24) / other-day (48) pools (both genotypes): mean +1.01 (p = 0.4) / +0.769 (p = 0.5); time -1.72 (p = 0.6) / -0.0968 (p = 1); events/min +3.16 (p = 0.05) / +5.54 (p = 0.0002)
- fear-minus-social change at odour onset (all 72 pools): #120 (outer edge of a resting huddle of mice) mean activation -3.98 [-5.3, -2.65], p = 7.7e-08; rate-matched total time (%) -13.7 [-18, -9.38], p = 2.0e-08; rate-matched events/min -2.62 [-4.09, -1.16], p = 6.4e-04 [threshold rate-matched to human nose-nose]. Day split, annotated-day (24) / other-day (48) pools (both genotypes): mean -3.74 (p = 0.002) / -4.1 (p = 2e-05); time -12 (p = 0.002) / -14.6 (p = 4e-06); events/min -2.33 (p = 0.1) / -2.77 (p = 0.002)

**Interpretation:** #50 ('mice resting in a huddle in the nesting material', confirmed by eye) drops when the social odour arrives, in both genotypes, in all three readouts and on both day sets. It is the only selected phase neuron whose effect survives the visible-area adjustment (wt). Is the drop specific to the social odour? In mean activation the fear-minus-social test is not significant. In rate-matched events/min it is (all 72 pools +4.75 events/min, p = 2e-5: fewer huddle events lost at the fear onset). This holds on the other-day pools (p = 2e-4) and is borderline on the annotated-day pools (p = 0.05); rate-matched time shows no difference. So the answer depends on the readout. A second huddle neuron, #120 ('outer edge of a resting huddle'), points the other way: it drops more at the FEAR onset. So 'huddle breaks more for the social odour' is not settled.

**Confounds and caveats:**

- Session order: the social session is the first of the day; mice may huddle more during the first habituation.
- Any disturbance at odour placement can wake a huddle.
- The two huddle neurons disagree on which onset breaks the huddle more (#50: social; #120: fear).

**What would confirm it:**

- Sham session; counterbalanced order.
- Human or tracker scoring of huddle size per minute.

**Confidence:** medium-high for 'huddle breaks at the social onset' (all readouts, both day sets); low for odour specificity (depends on the readout and on the neuron); artefact check: none (real huddles in the nest)

**Top-frame sheets:** `results/vision/eci_v2_9/sheets/mice/v2nes_PREDk16_s2901_c1/n50.png`

## 4. F1: FoxP1 juvenile frogs: one neuron, firing on the hind-limb region, separates every FoxP1 frog from every WT and En1 frog

**Contrast:** frogs juveniles (unilateral crispants, mutant side mirrored to the frog right) FoxP1 vs WT, hour 1 [representation: frozen PREDk16_s3001 (frogs)]

**Measured effects:**

- frogs FoxP1_vs_WT (n = 27), per-video mean activation (code units): #122 (hind limb region of the juvenile frog; fires on 100% of FoxP1 frames vs 30% of WT (likely the FoxP1 extended hind-leg phenotype; side not yet checked on this dictionary)) +12.5 [+11.5, +13.5], p = 2.8e-15; round-1 rank 1 by p of 3730 (Bonferroni passed); NES round 1; NESS: not reported
- frogs FoxP1_vs_WT (n = 27), bout rate (bouts/min): #1069 (hind foot / toes of a frog near the dish wall) -22.1 [-29.2, -15], p = 8.9e-06; round-1 rank 29 by p of 3730 (Bonferroni passed); NES round 1; NESS: not reported
- Per-video mean activation of #122 (measured, frogs NES cache): all 14 FoxP1 frogs 9.97 to 16.06; all 13 WT frogs 0.22 to 2.86; the 8 En1 juveniles (also unilateral crispants, mirrored the same way) 0.34 to 2.62. Firing rate on all frames: FoxP1 100%, WT 29.5%, En1 40.4%.
- Recording sessions: the 14 FoxP1 frogs come from 9 sessions on 9 dates (2022-12-30 to 2023-07-29), the 13 WT frogs from 3 sessions (2023-01-17, 2023-01-18, 2023-10-14); no session holds both groups (chi-square on session, p = 0.0046). One date (2023-01-17) has 5 WT frogs and 1 FoxP1 frog in different sessions: the FoxP1 frog is high and the 5 WT are low there too. The separation holds in every FoxP1 session.

**Interpretation:** #122 fires on the hind-limb region of the juvenile frog. It is high in every FoxP1 frog and low in every WT and En1 frog. This matches the main FoxP1 juvenile phenotype in the paper (Vijatovic et al., Cell Reports 2026: mutant-side hind leg held extended, with reduced range) and the earlier v2 finding (#52, 'extended, immobile mutant-side hind limb', checked side by side). A second neuron, #1069 ('hind foot / toes near the dish wall'), has fewer bouts in FoxP1 (-22 bouts/min), which fits a less mobile foot. Naming confidence for #1069 is low.

**Confounds and caveats:**

- Genotype is fully confounded with the recording session (no session holds two groups). The separation holding across 9 FoxP1 sessions and the En1 juveniles staying low argue against a single-session or mirroring artefact, but they do not remove the confound.
- The SIDE has not been checked on this dictionary: the claim 'mutant-side hind limb' needs the right-versus-left share of #122's peak tokens (as scripts/eci/v2/frog_neuron_check.py did for v2 #52).
- One seed (s3001); the replication seeds s3002 / s3003 are on hold (slow storage).
- NESS (frogs juveniles) keeps no neuron on any outcome; n = 27 frogs.

**What would confirm it:**

- Side check: share of #122's peak tokens on the mutant (right) side versus the WT left / right split.
- Correlate #122 with the lab's per-frog knee angle and knee range (paper Fig 7F-H) within FoxP1.
- Replicate on seeds s3002 / s3003 (jobs ready, on hold).

**Confidence:** high that #122 separates FoxP1 from WT and En1 frogs; medium that it is the extended hind-leg phenotype (side and kinematics not yet checked on this dictionary); artefact check: no edge / lighting pattern on the sheet (tokens on the frog's hind limb); FoxP1 dishes look brighter in some tiles, so lighting should be checked with the side test

**Top-frame sheets:** `results/vision/eci_v212d/sheets/frogs/v212d_PREDk16_s3001_WT_vs_FoxP1/n122.png`, `results/vision/eci_v212d/sheets/frogs/v212d_PREDk16_s3001_WT_vs_FoxP1/n1069.png`

## 5. A1: No neuron changes with treatment in any unconfounded ants contrast (null result, consistent with the human labels)

**Contrast:** ants treatment: v2 1 vs 2; v3 t=2 vs 6; v4 t=2 vs 6; v4_infested t=2 vs 6 [representation: frozen PREDk16_s2903]

**Measured effects:**

- ants v2 (ISTAnt) treatment 1 vs 2 (proof of concept) (n = 44), per-video mean activation (code units): #49 (two ants in body contact, one grooming the other (grooming-to-focal pick; 12 of 12 top held-out frames labelled)) +0.16 [-0.421, +0.741], p = 5.8e-01; round-1 rank 2595 by p of 4086 (Bonferroni NOT passed); NES: not selected; NESS: not reported
- ants v3 t=2 vs t=6 (n = 72), per-video mean activation (code units): #49 (two ants in body contact, one grooming the other (grooming-to-focal pick; 12 of 12 top held-out frames labelled)) +0.535 [+0.0297, +1.04], p = 3.8e-02; round-1 rank 125 by p of 4095 (Bonferroni NOT passed); NES: not selected; NESS: not reported
- ants v4 t=2 vs t=6 (n = 40), per-video mean activation (code units): #49 (two ants in body contact, one grooming the other (grooming-to-focal pick; 12 of 12 top held-out frames labelled)) -0.0783 [-0.75, +0.593], p = 8.1e-01; round-1 rank 3469 by p of 4095 (Bonferroni NOT passed); NES: not selected; NESS: not reported
- ants v4_infested t=2 vs t=6 (n = 41), per-video mean activation (code units): #49 (two ants in body contact, one grooming the other (grooming-to-focal pick; 12 of 12 top held-out frames labelled)) -0.311 [-0.967, +0.346], p = 3.4e-01; round-1 rank 1269 by p of 4094 (Bonferroni NOT passed); NES: not selected; NESS: not reported
- ants v3 t=2 vs t=6 (n = 72), bout rate (bouts/min): #49 (two ants in body contact, one grooming the other (grooming-to-focal pick; 12 of 12 top held-out frames labelled)) +1.47 [-0.198, +3.14], p = 8.3e-02; round-1 rank 375 by p of 4095 (Bonferroni NOT passed); NES: not selected; NESS: not reported

**Interpretation:** On the frozen ants dictionary, NES selects nothing (no neuron passes Bonferroni at round 1) in v2 (ISTAnt), v3 t=2 vs 6, v4 t=2 vs 6 and v4_infested t=2 vs 6, on mean activation, bout rate and latency, at every neuron budget (128 to 4096). NESS keeps nothing in these four contrasts either. The grooming-to-focal neuron #49 does not move beyond chance level (largest: v3 t=2 vs 6 mean activation +0.535, uncorrected p = 0.038, rank 125 of 4095). This agrees with the human annotations: annotated grooming-to-focal does not differ between arms in these contrasts (see the positive-control section). Same conclusion as on the pre-freeze dictionary PREDk_s2703.

**Confounds and caveats:**

- n = 40-73 videos per contrast: effects below roughly 0.7 SD are not detectable.
- Human labels cover only the first 10 min of v3 / v4 and 21 of 41 v4_infested videos.

**What would confirm it:**

- Pool v3 + v4 t=2 vs 6 in a pre-registered meta-analysis (same direction?).
- Frame-level or bout-level human grooming rates on all 30 min.

**Confidence:** high that there is no large video-level effect; artefact check: not applicable

**Top-frame sheets:** `results/vision/eci_v2_9/sheets/ants/v212d_PREDk16_s2903/n49.png`

## 6. A2: v3 t=2 vs t=8: neurons are found, but they cannot be attributed to treatment (t=8 was filmed only on day C)

**Contrast:** ants v3 t=2 vs t=8 (FULLY confounded with recording day) [representation: frozen PREDk16_s2903]

**Measured effects:**

- ants v3 t=2 vs t=8 (FULLY confounded with recording day) (n = 73), per-video mean activation (code units): #75 (empty floor just ahead of a walking ant's antenna tips (antenna sweep area; fires on 92% of frames)) +1.74 [+1.04, +2.44], p = 4.9e-06; round-1 rank 4 by p of 4095 (Bonferroni passed); NES round 1; NESS: not reported
- ants v3 t=2 vs t=8 (FULLY confounded with recording day) (n = 73), bout rate (bouts/min): #778 (floor at the antenna tip of an ant, often near another ant) +9.88 [+6.12, +13.6], p = 2.9e-06; round-1 rank 11 by p of 4095 (Bonferroni passed); NES round 1; NESS: not reported
- ants v3 t=2 vs t=8 (FULLY confounded with recording day) (n = 73), bout rate (bouts/min): #2532 (base of a painted gaster (the colour-marked nestmate's rear), often with another ant's head near it) -2.51 [-3.53, -1.49], p = 5.7e-06; round-1 rank 16 by p of 4095 (Bonferroni passed); NES round 2; NESS: not reported

**Interpretation:** Higher in t=8: #75 ('empty floor just ahead of a walking ant's antenna tips'; also kept by NESS at 128 / 256 neurons) and the bout rate of #778 ('floor at the antenna tip of an ant'). Lower in t=8: the bout rate of #2532 ('base of a painted gaster'). The round-2 neuron #415 ('floor at the antenna / leg tips around ants') is selected only after conditioning on #75 (its unconditional difference is -0.114, p = 0.18) and is not shown. Two of the three fire on floor patches next to the ants, which is where a brighter arena or a different floor shows. t=2 was filmed on days A / B and t=8 only on day C (brighter arena), so every difference is also a day difference.

**Confounds and caveats:**

- Treatment and recording day are identical partitions: no covariate can separate them.
- #75 and #778 respond to floor patches near the ants (lighting / floor texture class).

**What would confirm it:**

- A new t=8 recording on the same days as t=2 controls.

**Confidence:** not interpretable as a treatment effect; artefact check: floor-patch neurons (#75, #778); day confound for all

**Top-frame sheets:** `results/vision/eci_v2_9/sheets/ants/v212d_PREDk16_s2903/n75.png`, `results/vision/eci_v2_9/sheets/ants/v212d_PREDk16_s2903/n778.png`, `results/vision/eci_v2_9/sheets/ants/v212d_PREDk16_s2903/n2532.png`

## 7. A3: The infested colony is more spread out: fewer three-ant clusters, more lone walking, lower grooming-neuron activity (holds on the shared recording day)

**Contrast:** ants infested vs healthy colony, t=2 and t=6 videos separately (one colony per arm; colony and recording day confounded except day F) [representation: frozen PREDk16_s2903]

**Measured effects:**

- ants infested vs healthy colony, t=6 videos (colony and recording day confounded) (n = 43), per-video mean activation (code units): #84 (tight cluster of all three ants in contact (fires on 93% of frames)) -4.03 [-5.05, -3.02], p = 1.1e-09; round-1 rank 50 by p of 4094 (Bonferroni passed); NES round 1; NESS: not reported
- ants infested vs healthy colony, t=2 videos (colony and recording day confounded) (n = 38), per-video mean activation (code units): #84 (tight cluster of all three ants in contact (fires on 93% of frames)) -2.91 [-4.11, -1.71], p = 2.1e-05; round-1 rank 122 by p of 4095 (Bonferroni NOT passed); NES: not selected; NESS: not reported
- ants infested vs healthy colony, t=2 videos (colony and recording day confounded) (n = 38), per-video mean activation (code units): #13 (lone ant in stride, legs spread (walking alone)) +2.57 [+1.71, +3.43], p = 1.2e-06; round-1 rank 40 by p of 4095 (Bonferroni passed); NES round 1; NESS: not reported
- ants infested vs healthy colony, t=2 videos (colony and recording day confounded) (n = 38), bout rate (bouts/min): #244 (rear end (gaster tip) of a single walking ant) +10.4 [+7.44, +13.3], p = 5.0e-08; round-1 rank 10 by p of 4095 (Bonferroni passed); NES round 1; NESS: not reported
- ants infested vs healthy colony, t=6 videos (colony and recording day confounded) (n = 43), bout rate (bouts/min): #244 (rear end (gaster tip) of a single walking ant) +12.1 [+9.46, +14.7], p = 1.2e-11; round-1 rank 7 by p of 4094 (Bonferroni passed); NES: not selected; NESS: not reported
- ants infested vs healthy colony, t=2 videos (colony and recording day confounded) (n = 38), per-video mean activation (code units): #49 (two ants in body contact, one grooming the other (grooming-to-focal pick; 12 of 12 top held-out frames labelled)) -1.79 [-2.44, -1.14], p = 2.5e-06; round-1 rank 54 by p of 4095 (Bonferroni passed); NES: not selected; NESS: not reported
- ants infested vs healthy colony, t=6 videos (colony and recording day confounded) (n = 43), per-video mean activation (code units): #49 (two ants in body contact, one grooming the other (grooming-to-focal pick; 12 of 12 top held-out frames labelled)) -2.02 [-2.7, -1.34], p = 4.4e-07; round-1 rank 179 by p of 4094 (Bonferroni passed); NES: not selected; NESS: not reported
- infested minus healthy colony, t=2 and t=6 videos, per-video mean activation (code units): #84 (tight cluster of all three ants in contact (fires on 93% of frames)) day F only (15 infested / 14 healthy videos) -2.98, Welch p = 5.9e-04; all days (41 / 40) -3.49, p = 1.8e-13
- infested minus healthy colony, t=2 and t=6 videos, per-video mean activation (code units): #13 (lone ant in stride, legs spread (walking alone)) day F only (15 infested / 14 healthy videos) +2.32, Welch p = 1.1e-04; all days (41 / 40) +2.97, p = 2.0e-15
- infested minus healthy colony, t=2 and t=6 videos, bout rate (bouts/min): #244 (rear end (gaster tip) of a single walking ant) day F only (15 infested / 14 healthy videos) +9.4, Welch p = 8.0e-08; all days (41 / 40) +11.3, p = 8.9e-19
- infested minus healthy colony, t=2 and t=6 videos, per-video mean activation (code units): #5 (body (thorax) of a lone ant) day F only (15 infested / 14 healthy videos) +1.06, Welch p = 2.2e-06; all days (41 / 40) +1.41, p = 1.2e-16

**Interpretation:** In the infested colony #84 ('tight cluster of all three ants') is lower at both treatment values, while #13 ('lone ant in stride'), #5 ('body of a lone ant') and the bout rate of #244 ('rear end of a single walking ant') are higher. The grooming-to-focal neuron #49 is lower too (not selected; it moves with the cluster neuron). Plain reading: the ants of the infested colony spend less time together and more time walking alone. The direction and size hold on recording day F, the only day both colonies were filmed (15 infested / 14 healthy videos). NESS (size covariate) keeps #5 at t=6 and none of the others, consistent with a change in how spread out the ants are.

**Confounds and caveats:**

- One colony per arm: infestation, colony identity (genetics, size, age, nest box) and batch are inseparable (n = 1 colony per arm).
- Outside day F, colony and recording day are the same partition; the day-F check reduces but does not remove this (14-15 videos per arm).
- #84 and the lone-ant neurons are not size-adjusted significant (size-adj N in the NES runner), so this is the same 'spread-out' signal, not separate behaviours.
- Not a treatment effect: within the infested colony t=2 vs 6 shows nothing (A1).

**What would confirm it:**

- A second infested and a second healthy colony, filmed on the same days.
- Tracking: nearest-neighbour distance and time in three-ant contact per video.

**Confidence:** high that the infested-colony videos differ (day-matched check holds); low on cause (one colony per arm); artefact check: none seen on the sheets (real ants; #84 cluster, #13 / #5 lone ants, #244 gaster tip)

**Top-frame sheets:** `results/vision/eci_v2_9/sheets/ants/v212d_PREDk16_s2903/n84.png`, `results/vision/eci_v2_9/sheets/ants/v212d_PREDk16_s2903/n13.png`, `results/vision/eci_v2_9/sheets/ants/v212d_PREDk16_s2903/n244.png`, `results/vision/eci_v2_9/sheets/ants/v212d_PREDk16_s2903/n49.png`

## Positive control, ants: grooming-to-focal (#49, frozen PREDk16_s2903) versus the human labels

- HUMAN labels, v2_1_vs_2 (annotated videos 24 control / 20 treated), grooming-to-focal: or 0.38 -> 0.55 bouts/min, diff +0.18 [-0.0499, +0.41], p = 1.2e-01; single 0.44 -> 0.67 bouts/min, diff +0.228 [-0.0589, +0.516], p = 1.2e-01; double 0.07 -> 0.12 bouts/min, diff +0.0442 [-0.0443, +0.133], p = 3.2e-01
- HUMAN labels, v3_2_vs_6 (annotated videos 38 control / 34 treated), grooming-to-focal: or 0.49 -> 0.63 bouts/min, diff +0.143 [-0.0552, +0.341], p = 1.5e-01; single 0.64 -> 0.82 bouts/min, diff +0.181 [-0.088, +0.45], p = 1.8e-01; double 0.16 -> 0.20 bouts/min, diff +0.0421 [-0.0907, +0.175], p = 5.3e-01
- HUMAN labels, v3_2_vs_8 (annotated videos 38 control / 35 treated), grooming-to-focal: or 0.49 -> 0.57 bouts/min, diff +0.0848 [-0.127, +0.296], p = 4.3e-01; single 0.64 -> 0.70 bouts/min, diff +0.0577 [-0.211, +0.326], p = 6.7e-01; double 0.16 -> 0.13 bouts/min, diff -0.0265 [-0.142, +0.0887], p = 6.5e-01
- HUMAN labels, v4_2_vs_6 (annotated videos 20 control / 20 treated), grooming-to-focal: or 0.67 -> 0.87 bouts/min, diff +0.2 [-0.0688, +0.469], p = 1.4e-01; single 0.96 -> 1.42 bouts/min, diff +0.46 [+0.0484, +0.872], p = 2.9e-02; double 0.30 -> 0.57 bouts/min, diff +0.275 [-0.0331, +0.583], p = 7.8e-02
- HUMAN labels, v4_infested_2_vs_6 (annotated videos 8 control / 13 treated), grooming-to-focal: or 0.60 -> 0.32 bouts/min, diff -0.277 [-0.545, -0.00917], p = 4.4e-02; single 0.75 -> 0.47 bouts/min, diff -0.281 [-0.654, +0.0926], p = 1.3e-01; double 0.16 -> 0.15 bouts/min, diff -0.00865 [-0.205, +0.188], p = 9.3e-01
- ants v2 (ISTAnt) treatment 1 vs 2 (proof of concept) (n = 44), bout rate (bouts/min): #49 (two ants in body contact, one grooming the other (grooming-to-focal pick; 12 of 12 top held-out frames labelled)) -0.107 [-1.97, +1.75], p = 9.1e-01; round-1 rank 3789 by p of 4086 (Bonferroni NOT passed); NES: not selected; NESS: not reported
- ants v3 t=2 vs t=6 (n = 72), bout rate (bouts/min): #49 (two ants in body contact, one grooming the other (grooming-to-focal pick; 12 of 12 top held-out frames labelled)) +1.47 [-0.198, +3.14], p = 8.3e-02; round-1 rank 375 by p of 4095 (Bonferroni NOT passed); NES: not selected; NESS: not reported
- ants v4 t=2 vs t=6 (n = 40), bout rate (bouts/min): #49 (two ants in body contact, one grooming the other (grooming-to-focal pick; 12 of 12 top held-out frames labelled)) -0.54 [-3.22, +2.14], p = 6.9e-01; round-1 rank 2951 by p of 4095 (Bonferroni NOT passed); NES: not selected; NESS: not reported
- ants v4_infested t=2 vs t=6 (n = 41), bout rate (bouts/min): #49 (two ants in body contact, one grooming the other (grooming-to-focal pick; 12 of 12 top held-out frames labelled)) -0.0209 [-1.73, +1.69], p = 9.8e-01; round-1 rank 4016 by p of 4094 (Bonferroni NOT passed); NES: not selected; NESS: not reported

Reading: the human labels show no Bonferroni-level treatment effect on grooming-to-focal (the only uncorrected p < 0.05 is v4_infested, lower in t=6, 8 vs 13 annotated videos), so #49 not moving is the expected outcome, not a failure of the neuron. It also means the ants data cannot test whether the representation would detect a real grooming change.

## Positive control, mice: do the behaviour neurons move with phase as the human labels do?

- HUMAN labels, nose-nose (24 annotated pools, both genotypes), events/min: social H->O +1.09 [+0.577, +1.61], p = 0.0002; social O->P -0.714 [-1.1, -0.332], p = 0.0008; fear H->O +1.58 [+0.931, +2.22], p = 4e-05; fear O->P -0.661 [-1.12, -0.201], p = 0.007
- HUMAN labels, nose-tail (24 annotated pools, both genotypes), events/min: social H->O -0.0667 [-0.238, +0.104], p = 0.4; social O->P +0.272 [+0.0681, +0.476], p = 0.01; fear H->O +0.489 [+0.288, +0.689], p = 4e-05; fear O->P -0.111 [-0.302, +0.0799], p = 0.2
- social H->O (both genotypes, 72 pools): #241 [threshold rate-matched to human nose-nose]. Day split, annotated-day (24) / other-day (48) pools: mean +0.525 (p = 0.0003) / +0.464 (p = 7e-10); time +3.56 (p = 1e-09) / +2.78 (p = 7e-16); events/min +6.64 (p = 4e-10) / +5.32 (p = 1e-17)
- social O->P (both genotypes, 72 pools): #241 [threshold rate-matched to human nose-nose]. Day split, annotated-day (24) / other-day (48) pools: mean -0.649 (p = 6e-06) / -0.911 (p = 1e-16); time -3.1 (p = 1e-08) / -3.46 (p = 5e-19); events/min -6.12 (p = 2e-09) / -6.79 (p = 3e-21)
- fear H->O (both genotypes, 72 pools): #241 [threshold rate-matched to human nose-nose]. Day split, annotated-day (24) / other-day (48) pools: mean +0.985 (p = 2e-05) / +1.26 (p = 4e-20); time +2.74 (p = 2e-06) / +2.94 (p = 5e-13); events/min +4.91 (p = 7e-08) / +4.91 (p = 6e-16)
- fear O->P (both genotypes, 72 pools): #241 [threshold rate-matched to human nose-nose]. Day split, annotated-day (24) / other-day (48) pools: mean -0.419 (p = 0.002) / -0.604 (p = 1e-10); time -1.46 (p = 0.0003) / -1.81 (p = 3e-08); events/min -2.29 (p = 8e-05) / -2.93 (p = 3e-10)
- social H->O (both genotypes, 72 pools): #3461 (nose-nose (behaviour neuron, v2.9 pick)) [threshold rate-matched to human nose-nose]. Day split, annotated-day (24) / other-day (48) pools: mean -0.012 (p = 0.4) / -0.0369 (p = 8e-06); time -0.329 (p = 0.5) / -1.08 (p = 1e-05); events/min +0.281 (p = 0.6) / -1.47 (p = 2e-05) (sign differs)
- social O->P (both genotypes, 72 pools): #3461 (nose-nose (behaviour neuron, v2.9 pick)) [threshold rate-matched to human nose-nose]. Day split, annotated-day (24) / other-day (48) pools: mean +0.0227 (p = 0.07) / +0.013 (p = 0.06); time +0.637 (p = 0.09) / +0.41 (p = 0.04); events/min +0.403 (p = 0.4) / +0.263 (p = 0.3)
- fear H->O (both genotypes, 72 pools): #3461 (nose-nose (behaviour neuron, v2.9 pick)) [threshold rate-matched to human nose-nose]. Day split, annotated-day (24) / other-day (48) pools: mean +0.0451 (p = 0.006) / +0.0498 (p = 1e-06); time +1.3 (p = 0.004) / +1.45 (p = 1e-07); events/min +2.22 (p = 8e-05) / +2.36 (p = 1e-11)
- fear O->P (both genotypes, 72 pools): #3461 (nose-nose (behaviour neuron, v2.9 pick)) [threshold rate-matched to human nose-nose]. Day split, annotated-day (24) / other-day (48) pools: mean -0.0141 (p = 0.4) / -0.023 (p = 0.02); time -0.375 (p = 0.4) / -0.675 (p = 0.02); events/min -0.417 (p = 0.4) / -0.836 (p = 0.008)
- social H->O (both genotypes, 72 pools): #135 [threshold rate-matched to human nose-tail]. Day split, annotated-day (24) / other-day (48) pools: mean +1.34 (p = 4e-07) / +0.953 (p = 6e-11); time +0.858 (p = 0.01) / +0.419 (p = 0.009); events/min +2.43 (p = 0.0003) / +1.55 (p = 5e-06)
- social O->P (both genotypes, 72 pools): #135 [threshold rate-matched to human nose-tail]. Day split, annotated-day (24) / other-day (48) pools: mean -1.57 (p = 1e-09) / -1.61 (p = 6e-20); time -1.49 (p = 3e-07) / -1.17 (p = 8e-12); events/min -3.56 (p = 2e-08) / -2.9 (p = 5e-14)
- fear H->O (both genotypes, 72 pools): #135 [threshold rate-matched to human nose-tail]. Day split, annotated-day (24) / other-day (48) pools: mean +1.71 (p = 3e-09) / +2.15 (p = 4e-23); time +0.688 (p = 0.0002) / +0.79 (p = 1e-08); events/min +1.56 (p = 7e-05) / +1.58 (p = 2e-11)
- fear O->P (both genotypes, 72 pools): #135 [threshold rate-matched to human nose-tail]. Day split, annotated-day (24) / other-day (48) pools: mean -0.657 (p = 1e-06) / -0.983 (p = 8e-13); time -0.396 (p = 0.0002) / -0.522 (p = 5e-05); events/min -0.967 (p = 8e-05) / -1.02 (p = 6e-07)
- social H->O (both genotypes, 72 pools): #1780 (nose-tail (behaviour neuron, v2.9 pick)) [threshold rate-matched to human nose-tail]. Day split, annotated-day (24) / other-day (48) pools: mean +0.099 (p = 0.0004) / +0.0509 (p = 3e-05); time +1.15 (p = 0.0009) / +0.539 (p = 0.0006); events/min +2.36 (p = 0.0002) / +1.58 (p = 8e-07)
- social O->P (both genotypes, 72 pools): #1780 (nose-tail (behaviour neuron, v2.9 pick)) [threshold rate-matched to human nose-tail]. Day split, annotated-day (24) / other-day (48) pools: mean -0.102 (p = 9e-05) / -0.0935 (p = 3e-09); time -1.17 (p = 0.0003) / -1.03 (p = 4e-08); events/min -2.65 (p = 2e-05) / -2.55 (p = 2e-10)
- fear H->O (both genotypes, 72 pools): #1780 (nose-tail (behaviour neuron, v2.9 pick)) [threshold rate-matched to human nose-tail]. Day split, annotated-day (24) / other-day (48) pools: mean +0.0758 (p = 0.0002) / +0.0892 (p = 7e-15); time +0.904 (p = 0.0007) / +1.07 (p = 1e-13); events/min +1.71 (p = 0.0002) / +1.99 (p = 2e-15)
- fear O->P (both genotypes, 72 pools): #1780 (nose-tail (behaviour neuron, v2.9 pick)) [threshold rate-matched to human nose-tail]. Day split, annotated-day (24) / other-day (48) pools: mean -0.0224 (p = 0.04) / -0.0334 (p = 0.002); time -0.274 (p = 0.07) / -0.438 (p = 0.0002); events/min -0.644 (p = 0.02) / -0.993 (p = 7e-07)

Each line above gives the within-pool change on both day sets (annotated-day / other-day pools) in mean activation, rate-matched time and rate-matched events/min. Human reference: the first two lines (events/min, same windows, 24 annotated pools).
Reading, nose-nose: the 512-budget pick #241 has the human sign in all 4 cells (onset up, offset down, both odours), on both day sets and in all three readouts. The full-budget pick #3461 agrees at the fear onset and, more weakly, at the fear offset. At the social onset it is flat on the annotated-day pools and falls on the other-day pools, while the human rate rises; at the social offset it has the wrong sign (not significant). The earlier draft's statement that 'the nose-nose neuron disagrees with the humans at the social onset' was a property of #3461, not of the representation.
Reading, nose-tail: both picks (#135 at 512, #1780 full) rise at the social onset (human: no change) and fall at the social offset (human: rises, +0.27 events/min). Both agree at the fear onset. So the nose-tail neurons follow the general activity change at the social odour, not the human nose-tail rate. This is consistent across day sets.
Consequence for the candidates: no mice candidate above rests on #3461. The behaviour neurons are not selected by NES on any transition (they rank > 500 by p), so they are controls here, not discoveries.

## Frogs: the other contrasts, and the dictionary choice

- tadpoles En1_vs_WT (n = 80), per-video mean activation (code units): #9 (tadpole head / body blob; fires on 85% of En1 frames vs 35% of WT) +5.27 [+4.4, +6.15], p = 9.4e-15; round-1 rank 1 by p of 4092 (Bonferroni passed); NES round 1; NESS: undetermined
- tadpoles En1_vs_WT (n = 80), bout rate (bouts/min): #950 (tail base of a tadpole swimming with the tail extended) +3.45 [+2.02, +4.88], p = 2.2e-05; round-1 rank 277 by p of 4092 (Bonferroni NOT passed); NES round 2; NESS: not reported
- tadpoles FoxP1_vs_WT (n = 81), per-video mean activation (code units): #27 +3.48 [+1.86, +5.09], p = 5.2e-05; round-1 rank 2 by p of 4092 (Bonferroni NOT passed); NES: not selected; NESS: kept

Dictionary: v2.10 PREDk16_s3001, trained on the frogs videos (juveniles and tadpoles), declared primary BEFORE any frogs NES result was seen. Health of the three seeds: FVE 0.831 / 0.831 / 0.830, L0 about 15.9, dead latents 3 / 6 / 0. s3002 / s3003 are the replication (on hold).
Juveniles, En1 vs WT: nothing passes on the full dictionary (the 128-latent prefix alone selects #93, p = 1.3e-4). NESS keeps nothing.
Tadpoles (bilateral crispants, stage 44-48), En1 vs WT: #9 ('tadpole head / body blob') is higher in every En1 session (session means 4.0 to 7.4) than in any WT session (0.4 to 1.6) or FoxP1 session (0.45 to 1.2); #950 ('tail base of a tadpole swimming with the tail extended') has more bouts. The direction is compatible with the paper's larger En1 tadpole tail range, but En1 tadpoles were all filmed later (2023-09 to 2023-12, substage 46-48) than every WT tadpole (up to 2023-07), so date and stage are confounded with genotype. Low confidence; not ranked.
Tadpoles, FoxP1 vs WT: NES selects nothing on mean activation or bout rate; NESS keeps #27 (+3.48, mean activation) and NES / NESS select #3745 on latency. The paper reports no FoxP1 tadpole phenotype, so these are most likely session effects. Not proposed.
Latency outcomes are degenerate on the frogs data (censoring ties; e.g. juvenile #449 +3,550 s, p = 6e-21) and are not interpreted.
Sheets: results/vision/eci_v212d/sheets/frogs/v212d_PREDk16_s3001_WT_vs_FoxP1/ (juveniles) and results/vision/eci_v212d/sheets/tadpoles/v212d_PREDk16_s3001_WT_vs_En1/ (tadpoles). Neurons selected only on latency (#449, #3455, #741, #3745) and the NESS-only #27 have no sheet.
