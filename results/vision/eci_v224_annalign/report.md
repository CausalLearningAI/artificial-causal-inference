# ECI v2.24: does the pipeline recover the behaviour effects the annotators see? (2026-12-18)

Code: scripts/eci/v2/v224_annalign.py (align = Slurm array 5837844; contrast = light), scripts/eci/v2/v224_report.py.
Every table: tables.md. Inputs are the exact NES inputs of the v2.23 page (v2.20 NES runs; v1 = DINOv2 Matryoshka
1024, frozen v2 = PREDk16 4096, mice s2901, ants s2903). No re-encoding: stored codes_max.
Identity checks:
- My round-1 tests reproduce the stored NES first-round t for all 4 models, every A/B and ants contrast, both
  readouts (max |t diff| 1.6e-11). NES uses the habituation videos' last 15 min.
- My annotated effects equal the page's annotation check in all 81 mice comparisons and in every ants Welch contrast.
  The page uses OLS with recording-day effects on 4 ants contrasts. The values differ there, but no conclusion changes.

Coverage (scored frames vs all annotated frames):
- Mice: 648,000 of 864,000 annotated frames (75%), from 144 videos in 24 pools. The other 25% are the first 15 min of
  habituation, which lie outside the NES window. Frame alignment uses all 648,000 frames at 5 fps. Contrasts use the
  annotated pools only (18 het, 6 wt). NES itself uses all 72 pools.
- Ants: 636,000 annotated frames in 212 videos (v2 44, v3 107, v4 40, v4_infested 21 of 41), all of them scored.
  Human labels cover only the first 10 min (3,000 frames) of each video. NES averages the full video (30 min for
  v3 and v4). For v3 and v4, minutes 10-30 carry only model predictions.

## 1. Are the annotated effects real?

Yes for mice phase transitions, no for mice genotype, and only on the confounded infested-vs-healthy contrast for ants.
- Mice transitions, bouts per minute (the classical outcome; the page check uses time fraction, which misses most of it):
  - Nose-nose (mutual) rises at odour onset and falls at removal, in both odours and both genotypes:
    - het social onset +0.94 bouts/min (p 1.7e-5, n 18 pools);
    - het social removal -0.73 (p 7e-5);
    - het fear onset +0.81 (p 1.8e-4);
    - wt social onset +1.09 (p 0.015, n 6);
    - wt fear onset +1.00 (p 0.002).
  - Nose-tail rises only at fear onset: het +0.49 bouts/min (p 0.001), wt +0.49 (p 0.013).
  - Nose-nose (directional) also rises at fear onset: het +0.76 bouts/min (p 0.027), wt +0.64 (p 0.001).
  - In time fraction, only fear onset is clear (for example het nose-nose mutual +0.0053, p 0.0029). Social onset is
    flat or negative in time fraction: the bouts get more frequent and shorter.
- Mice het vs wt, and the het-minus-wt change: 60 tests (10 contrasts x 3 behaviours x time fraction and bouts/min), of which
  5 have p < 0.05 (3.0 expected by chance). The pipeline finding nothing behavioural here is consistent with the annotations.
- Ants:
  - Treated vs control within a series (v2, v3 2 vs 6, v3 2 vs 8, v4): no annotated grooming effect. Time fraction
    p 0.12-0.97.
  - Infested vs healthy at t6: grooming either -0.23 time fraction (p 0.018) and -0.55 bouts/min (p 2e-4). Welch, 20
    vs 13 videos. This contrast is confounded by colony and recording day.
  - At t2 the same comparison shows nothing (p 0.75).

## 2. What the pipeline does

Best behaviour-aligned neuron. It is picked by average precision (AP) on one half of the pools and scored on the
other half; the figure given is the mean of the two directions. Chance AP equals the base rate.

| | behaviour | base rate | best inside 256: AP / AUROC | best in whole dictionary: AP / AUROC |
|---|---|---|---|---|
| mice v1 | nose-nose mutual | 0.0072 | #99/#224 0.012 / 0.56 | #611 0.022 / 0.72 |
| mice v1 | nose-tail | 0.0099 | #163 0.032 / 0.73 | #414 0.060 / 0.78 |
| mice v2 | nose-nose mutual | 0.0072 | #241 0.014 / 0.68 | #1487/#3461 0.038 / 0.70 |
| mice v2 | nose-nose directional | 0.0136 | #241 0.022 / 0.63 | #3461 0.176 / 0.71 |
| mice v2 | nose-nose either | 0.0208 | #241 0.036 / 0.65 | #3461 0.207 / 0.69 |
| mice v2 | nose-tail | 0.0099 | #135 0.035 / 0.80 | #1780 0.126 / 0.66 |
| ants v1 | grooming either | 0.339 | #90 0.785 / 0.89 | #90 (same) |
| ants v2 | grooming either | 0.339 | #49 0.770 / 0.88 | #49 (same) |

Mice v2 on the 8 transitions (mean activation, the NES primary readout):
- NES picks #67, the odour-wall neuron, in 7 of 8 transitions and #203 in the eighth (t 11-24). Then it stops at
  round 2 on every transition, with the message "no overlap on conditioning column". #67 moves the same way in all
  36 pools, so NES can never report a second neuron there, whatever the budget.
- 83-190 of the 256 neurons pass Bonferroni per transition, and 353-1237 of all 4096.
- The in-budget aligned neurons are #241 (nose-nose) and #135 (nose-tail).
  - They pass Bonferroni in all 8 transitions, with the annotated sign, but rank 10-132 (#241) and 4-88 (#135) of 256.
  - They are not specific. #135 has t +8.4 at het social onset, where annotated nose-tail did not change (p 0.73).
- The whole-dictionary neurons rank 647-3852 of 4096:
  - #1780 (nose-tail): p < 0.01 in 8 of 8 transitions, but its profile is again the generic odour on/off pattern.
  - #3461 (nose-nose directional / either): passes Bonferroni-4096 only at wt fear onset (t +6.0). It goes against
    the annotated nose-nose rise at social onset (wt t -4.1).

Specificity. Correlation, over the 8 transitions, between a neuron's t and the annotated t (bouts/min):

| behaviour | #67 | #241 | #135 | #3461 | #1780 |
|---|---|---|---|---|---|
| nose-nose mutual | 0.95 | 0.96 | 0.97 | 0.15 | 0.97 |
| nose-tail | 0.20 | 0.34 | 0.37 | **0.94** | 0.34 |

- The nose-nose (mutual) pattern has the same shape as odour on/off, so these 8 contrasts cannot tell a nose-nose
  neuron from the odour wall.
- The nose-tail pattern is distinctive: it goes up at fear onset and at social removal. The only neuron that follows
  it is #3461, which is outside the budget. In v1, #224 (r 0.86) is the closest.

Mice v1: #611 (nose-nose) passes Bonferroni-1024 in 6 of 8 transitions, with the annotated sign (r 0.98 with nose-nose
mutual). It ranks 112-317 of 1024 and is outside the 256 budget. NES picks #169, #150, #176, #217 and similar neurons
(t 8-20).

Ants. The grooming neuron (v1 #90, v2 #49) is inside the budget.
- Infested vs healthy t6: it is Bonferroni-significant with the annotated sign (v2 t -6.0, p 4.4e-7; v1 t -6.8). It
  ranks 44th (v2) and 18th (v1) of 256. NES picks #237 / #126 (t +9.3 / +8.5) and stops at round 2 ("no overlap").
- Infested vs healthy t2: the same neuron is just as significant (v2 t -5.6, p 2.5e-6), while the annotations show
  no grooming difference at t2 (p 0.75). So at least part of its t6 signal is the colony confound, not grooming.
- Within-series contrasts: no annotated grooming effect, and the neuron is not significant (best: v3 2 vs 6, v2
  t +2.1, p 0.038).

Readout validity: Spearman r between the per-video mean of a neuron and the annotated per-video behaviour.
- Mice in-budget neurons: r 0.24-0.43 for levels. For within-pool changes against bouts/min: 0.12-0.67.
- Mice whole-dictionary neurons: r 0.26-0.65 for levels. Changes: #3461 0.24-0.61; v1 #611 up to 0.75.
- Ants #49 / #90: r 0.72-0.73 against time fraction.

## 3. Diagnosis

1. **Representation (mice): the main gap.**
   - No neuron in the searched 256 is a behaviour neuron. AP is at most about 2-3x chance (0.012-0.036), AUROC at most
     0.80.
   - The best neurons anywhere still put most of their top-ranked frames on other behaviours. R-precision is 0.10
     (nose-nose mutual), 0.31 (nose-nose either) and 0.21 (nose-tail): 69-90% of the top frames are not the behaviour.
     Such neurons fire on about 4% of frames against a base rate of about 1-2%.
   - The neurons that do exist sit at Matryoshka indices above 1000 (#1487, #1780, #3461). The first 256 neurons are
     coarse scene features.
   - Ants grooming has no representation gap: AP 0.77 against a 0.34 base, inside the budget.
2. **Search: necessary but not enough.**
   - Budget: every mice behaviour neuron is outside 256 (v1 #611 / #414; v2 #1780 / #3461).
   - Picking a single winner plus the round-2 "no overlap" stop: on every mice transition and on the ants
     infested-vs-healthy contrasts, NES reports exactly one neuron. A behaviour neuron that passes Bonferroni (v2 #241
     and #135 in 8 of 8 transitions; ants #49 at t6) is never shown.
   - Bonferroni itself is not what blocks them.
   - Going to all 4096 would not help: 353-1237 neurons pass Bonferroni per transition, and the behaviour neurons rank
     647-3852 among them.
3. **Effect size relative to scene change.**
   - The odour-wall change (#67, t 11-24) is 2-3x the t of the best behaviour-like neuron, and much more than that
     for the specific neuron #3461 (t up to 6).
   - The annotated behaviour changes themselves are moderate: t 3.6-6.0 on 18 pools in bouts/min.
4. **Readout.** The per-video mean of a 4%-firing, low-precision neuron mixes the behaviour with everything else the
   neuron fires on. Example: #3461 moves against nose-nose (mutual) at social onset.
5. **Annotation-check mismatch on the page.** The badge tests time fraction, which misses the onset and removal
   effects that bouts/min shows (het social onset nose-nose mutual: time fraction p 0.69 vs bouts/min p 1.7e-5).
   For ants, it compares 10-min labels with a 30-min NES readout.

## 4. Recommendation

- **Add a pre-registered annotation-aligned check**, separate from NES:
  - for each behaviour, fix one neuron chosen on frame alignment (held-out pools);
  - test it alone on every contrast, Holm-corrected over that behaviour's contrasts;
  - report the result next to the annotated effect, in bouts/min and time fraction.
  - This costs no search budget and answers the PI's question directly. With today's neurons:
    - v1 #611 recovers the nose-nose (mutual) transitions (6 of 8 at Bonferroni-1024; r 0.98 with the annotated
      profile);
    - v2 #3461 recovers the nose-tail profile (r 0.94) and passes at fear onset in both genotypes (p 0.0016, 8.3e-7);
    - ants #49 is significant on infested vs healthy t6. Its t2 control result exposes the colony confound.
- **Do not just raise the budget.** It adds the behaviour neurons to the search but ranks them 647-3852 of 4096 behind
  scene neurons.
- **Fix the "one pick then stop" behaviour.** List every Bonferroni-significant neuron that carries a behaviour tag,
  or use the pooled onset/removal headline plus the aligned check. Otherwise no second finding can ever appear on a
  transition.
- **Switch the page's annotation check to bouts/min** (keep time fraction as secondary). For ants, compute the check on
  the same 10-min window that is labelled, or restrict the NES readout to it.
- **Representation work is still needed for mice. It is not needed for ants grooming.**
  - Target: a nose-nose and a nose-tail neuron with held-out AP at least about 0.3 (now 0.04-0.21; base 0.007-0.02)
    and per-video change correlation with annotated bouts/min of at least 0.7 (now 0.24-0.61 for v2 #3461).
  - Mutual nose-nose in v2 is the weakest: held-out AP 0.038 against a 0.0072 base.
