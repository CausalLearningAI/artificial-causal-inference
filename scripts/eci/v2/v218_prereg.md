# v2.18 pre-registration: single recipe PREDk16 (mice pick + held-out test; ants and frogs from existing tables)

Written 2026-12-16 ~16:05, BEFORE any v2.18 statistic. Committed before the scoring job. No training, no new embeddings.

Why: the motion input is out (v2.15 / v2.16: VPk16 below V_s1001 on mice nose-nose, below PREDk_s2703 on ants, below
PREDk16 on CalMS21). The user wants ONE recipe for all domains; PREDk16 is the public-benchmark pick (v2.12) and frogs
already use PREDk16_s3001 #122.
Seen before writing (post hoc with respect to): v2.17 tables (all seven dictionaries incl. PREDk16_s2901 / s2903 under
the v2.17 rule, held-out and cross-fit), v2.9 ants table section 5, v2.15 / v2.16 summaries.

## Recipe (fixed)
PREDk16: Matryoshka BatchTopK SAE, 4,096 latents, k = 16, decoder 1 predicts x_{t+2}, contact-proxy token weights (v2.9
arm PREDk16). Readout uses the first 512 latents (threshold encode is per latent).

## Mice
Dictionaries: PREDk16_s2901 ... s2906 (all six existing seeds). Codes: v2.17 encoder (scripts/eci/v2/v217_encode.py), all
863,424 eval frames: s2901 / s2903 from eci_codes/v2_17/videos, s2902 / s2904 / s2905 / s2906 from eci_codes/v2_18/videos
(same code, run 2026-12-16 ~16:00; identity of WC vs the stored first-512 codes checked per video).
Frames, labels, sets: as v2.17 (selection = 11 SG pools, 66 videos, all frames; held-out = 12 non-SG pools, 72 videos,
431,712 frames, all frames; nose-nose = mutual | passive, nose-tail = nt).
Readout menu per behaviour: {WC, C12, C13} x {raw, R1}, first 512 latents (no conjunction readouts).
Per dictionary and behaviour b: admissible = fires on >= 0.2% of selection frames, rate (threshold rate-matched to the
selection prevalence of b) within [0.5, 1.25] x prevalence, disc in b's direction > 0.55 (if no admissible latent at 0.55,
0.50; stated); best = max selection event F1 (+-1 s; nose-tail on pools with prevalence >= 0.002). The two behaviours may use
different settings. Distinct: if both best latents are the same latent number, the pair with the larger F1 sum among
(best nn, 2nd nt) and (2nd nn, best nt). Dictionary SG score = nn F1 + nt F1.
Seed: the dictionary with the highest SG score (single arm; = v2.13 SECONDARY selector).
PRIMARY test (pick on all SG -> held-out): event F1 (+-1 s) of the two readouts vs v1 #164 (nose-nose) / #414 (nose-tail),
WC raw, thresholds rate-matched on SG the same way; difference with 2,000 pool-bootstrap draws (12 held-out pools).
Context: vs V_s1001 #222 (nose-nose) and #453 (nose-tail), same draws. Also precision at the top 50 / 200 held-out events
(v2.17 Task 1 definition, pool bootstrap) for the picks, v1 and V_s1001.
Honesty check: SG 2-fold cross-fit (halves A / B as v2.13 / v2.17); seed AND readouts picked on one half, tested on the
other; mean of the two directions vs v1, pools resampled within halves.
WIN RULE (declared now, primary, held-out): WIN iff nose-nose event F1 minus v1 #164 has CI lower bound > 0 AND nose-tail
event F1 minus v1 #414 has CI lower bound > -0.03 (non-inferior). STRONG WIN iff both lower bounds > 0. Otherwise NO WIN,
stated with the numbers. The cross-fit is reported next to it and named if it disagrees.

## Ants (existing v2.9 table section 5, no new score)
v2.9 rule (best selection-half AUROC of grooming-to-focal "any", per direction) over PREDk16_s2901 ... s2906 -> the pick,
its held-out AUROC any and precision@top3/video per direction, and whether it meets the v2.9 ants criteria; compared with
PREDk_s2703 #33 (current ants candidate) and v1 #90 from the existing tables. Paired difference CIs only if the v2.15 ants
scorer can produce them without new code paths (then reported as computed).

## Frogs
PREDk16_s3001 #122 stays (no labels; no new score).
