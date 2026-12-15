# ECI v2.15 pre-registration: one frozen representation per domain (overnight 2026-12-15/16)

Written 2026-12-15 ~18:10, BEFORE any v2.15 number is computed. Sections are appended (dated) before the scores they govern;
nothing above an appended section is edited after its scores exist.

Goal: one justified, freezable dictionary per domain (mice, ants, frogs) for discovery (NES), ideally ONE training recipe for
all domains. Starting point (measured, committed): mice v2.13 picked V_s1001 (V arm = 2,048 latents, input x_t + c_t,
c_t = (x_{t+1} - x_{t-1}) / 2; nose-nose #222 held-out event F1 0.305 vs v1 0.136); ants candidate PREDk_s2703 #33.

## P1. Cross-domain check of the V arm on ants (no training)

Data, split, pick rule: exactly v2.9 section 5 (v23_ants.table: v3 + v4, first 10 min, 1 fps, 147 videos, halves A / B
stratified by series x treatment; per direction the eligible neuron with the best selection-half AUROC of grooming-to-focal
(any)). Keys: V_s1001-1006 (the ants V dictionaries of the same seeds), PREDk_s2701-2703, v1_s0.
Identity check: the recomputed picks must equal the v2.3 / v2.7 tags that v2.9 used (asserted), and held-out AUROC (any)
must match results/vision/eci_v2_9/tables.md section 5 to 3 decimals.

Measured on the held-out half, both directions: AUROC any / single / double, AP any, precision@top3/video, and NEW event F1:
R0 = raw 1 fps code; threshold = rate match on the selection half (firing rate = selection-half prevalence, code > 0);
tolerance 1 s (1 frame); counts pooled over held-out videos. Paired differences vs PREDk_s2703 and v1_s0, 2,000 stratified
video bootstrap draws, "both" = mean of the two directions.

The V ants dictionary (decided now, by the v2.9 deliverable rule): the same seed as the mice pick (V_s1001) if it meets the
v2.9 ants criteria (held-out AUROC any >= 0.85 AND precision@top3/video >= 0.75, both directions); otherwise the V seed with
the best selection-half (A) AUROC of its A -> B pick. (v2.9 already shows V_s1001 fails precision@top3/video in B2A, 0.700,
so this resolves to that best-selection seed.)

Decision P1, "V is acceptable for ants" iff the V ants dictionary vs PREDk_s2703 (mean of directions, 95% CI lower bounds):
AUROC any > -0.02 AND precision@top3/video > -0.05 AND event F1 > -0.03. Otherwise "V is worse than PREDk_s2703 on ants".
Also reported (no decision): the V arm mean over 6 seeds vs PREDk_s2703; every V seed vs v1_s0.
Gallery (illustration, post hoc): v213_clips (imported unchanged, output in results/vision/eci_v215/clips) for the V ants
dictionary's A -> B neuron and for V_s1001's A -> B neuron; precision of 8 held-out peaks vs base rate.

Benchmarks: the V vs PREDk16 comparison on CalMS21 / MABe22 / CRIM13 already exists (v2.10, results/vision/eci_v2_10/tables.md,
AUROC / AP / precision@top3/video, all latents) and is cited as is. Event F1 / VA2 under the v2.12 Amendment 2 rule for V is
computed only if time remains (it would be labelled as added after the fact).
