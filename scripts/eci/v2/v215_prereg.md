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

## P2. New training: VPk16 = PREDk16 + the V motion input (appended 2026-12-15 ~18:05, before any VPk16 score)

Why (measured weaknesses): V wins mice nose-nose (v2.13) but on ants its precision@top3/video is below PREDk_s2703 in every
seed (v2.9 section 5: V 0.700-0.812 vs PREDk_s2703 0.836 / 0.848) and only 2 / 6 V seeds meet the ants criteria; PRED (the
x_{t+2} decoder) is the one v2 change that helped nose-tail precision@top3/video (v2.6, +0.277 vs static). VPk16 tests
whether the motion INPUT of V and the PRED-contact LOSS combine.

Arm VPk16 (scripts/eci/v2/v215_train.py): PREDk16 exactly (Matryoshka BatchTopK 4,096 latents, k 16, prefixes
128/256/512/2048/4096, decoder 1 predicts x_{t+2}, contact-proxy token weights W_C of the domain, lr / warm-up / batch 4,096 of
v2.12) with ONE change: encoder input and decoder-0 target = x_t + c_t, c_t = (x_{t+1} - x_{t-1}) / 2 (the v2.1 V input; fp16
as the v2.1 V training arrays). Data: a 16M-token uniform window subsample of the domain's store (v212e_train stage,
subsample mode; the v2.1 V SAEs were trained on up to 16M tokens), 30,000 steps (= the v2.1 V step count). Seeds 1501, 1502,
1503, mice and ants (one GPU job per domain, 3 seeds in lockstep). Frogs / benchmarks: not trained tonight (time).
Code identity tests (must pass before any VPk16 score is trusted): (T1) with V215_PLAIN=1 the VPk16 path reproduces the
PREDk16 training history bit for bit (ants, 101 steps); (T2) the v2.15 encoder reproduces the stored V_s1001 codes (mice:
eci_codes/v2_12s/first512/V_s1001.npy on the task rows; ants: the v2.3 cache), tolerance = what earlier CPU / GPU re-encodes
showed (max |diff| of one fp16 step on a small fraction of values, identical active sets on >= 99% of rows); a larger
difference is reported and investigated before scoring.

Scoring = existing code, imported unchanged (outputs under eci_codes/v2_15 and results/vision/eci_v215):
- mice: v213_score.py on latents 0-511 of the scored frames; v213_report.Dict.joint (Amendment-1 rule, gate = the v2.13
  gate 0.55) and Dict.evaluate (held-out = the 12 non-SG pools; pool bootstrap = the v2.13 bidx draws).
- ants: v215_ants.py (P1 code), VPk16 caches built by v215_codes.py build.

Decisions (applied literally):
- D1 mice deploy pick: the v2.13 PRIMARY selector (arm median of SG score, then best seed) over the 66 v2.13 v2
  dictionaries + the 3 VPk16. If it picks a VPk16 dictionary, that dictionary REPLACES V_s1001 only if its held-out
  nose-nose event F1 minus V_s1001's has a pool-bootstrap 95% CI lower bound > -0.03; otherwise V_s1001 stays.
- D2 ants: the VPk16 ants dictionary = the same seed as the D1-picked VPk16 dictionary if it meets the v2.9 ants criteria,
  else the VPk16 seed with the best selection-half (A) AUROC of its A -> B pick. It "recovers PREDk's ants alignment" iff vs
  PREDk_s2703 (mean of the two directions, 95% CI lower bounds): AUROC any > -0.02 AND precision@top3/video > -0.05 AND event
  F1 > -0.03 (the P1 margins). If it recovers AND (if P1 failed) it is the only recipe that passes on ants, it replaces
  PREDk_s2703 as the ants candidate only if its point estimates are also >= PREDk_s2703 on AUROC any and
  precision@top3/video; otherwise PREDk_s2703 stays.
- D3 single recipe: VPk16 is the single recipe iff (mice) its best-SG seed is non-inferior to V_s1001 on held-out event F1
  for BOTH behaviours (pool CI lower bound of the difference > -0.03) AND (ants) D2 "recovers". Else V is the single recipe
  iff P1 says "V is acceptable for ants". Else: no single recipe (mice V_s1001, ants PREDk_s2703), stated with the numbers.
- Frogs (no behaviour labels): the domain's dictionary of the D3 recipe if it exists (PREDk16 frogs s3001-3003 exist; V and
  VPk16 frogs do not and would have to be trained, not scored).
Reported regardless: held-out metrics of all 3 VPk16 seeds per domain, training health (eval FVE, L0, dead latents), the
median ||c_t|| / ||x_t||.

## P2 Amendment 1 (2026-12-16 ~13:05, before any VPk16 score exists; no VPk16 code array has been built or scored)

- Codes step moved to GPU (partition visualize, RTX 2080 Ti; scripts/eci/v2/v215_codes.sh, plans mice_n6 / ants_n2).
  The first CPU array (jobs 5608730 / 5608731) did not finish: mice V_s1001 identity passed on all 16 tasks (863,424 rows,
  active sets equal on >= 99.99% of rows, rows bit-equal >= 93.5%, max |diff| 2.23), then 15 / 16 tasks never saw the
  VPk16 train.json files created at 18:59 (BeeGFS lookup) and timed out at 10 h; ants failed at once because the 4,096 column
  cap was applied to the 2,048-latent V_s1001 (fixed: width = min(cap, latents) per dictionary). All dictionaries now exist,
  so every key is encoded in one pass (no waiting). T2 tolerance unchanged; the GPU run repeats T2 on every mice task
  (V_s1001 vs eci_codes/v2_12s/first512/V_s1001.npy) and on ants in build (vs the v2.3 cache).
- D2 seed when D1 does not pick a VPk16 dictionary (the rule above names "the D1-picked VPk16 dictionary", which then does
  not exist): use the VPk16 seed with the best mice SG score (the D3 mice seed); same v2.9 ants criteria / fallback after that.
