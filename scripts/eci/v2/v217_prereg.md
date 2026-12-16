# v2.17 pre-registration (mice v1): large-sample alignment, failure taxonomy, nose-tail readout fix (no training)

Written 2026-12-16 13:15-13:40, BEFORE any v2.17 statistic was computed (the only job run before commit is a 400-frame
pipeline test of v217_encode.py, whose output is an identity check, not a score). Committed before the scoring job.

PI instruction (2026-12-16): judge alignment on ALL annotated frames, never on 8 clips; galleries are illustrations only.
"Principal alignment" = for each labelled behaviour, the most aligned neuron's top activations are clearly that behaviour,
with two DISTINCT neurons for nose-nose and nose-tail.

Seen before writing (post hoc with respect to): v2.13 tables / secondary / day split (V_s1001 #222 nose-nose, #453
nose-tail; v1 #164 / #414); v2.13 top-8 galleries (#453 0/8, looks like a tail detector); v2.14 pilot + Amendment V tables
(contact readouts help nose-tail in PREDk32/PREDk16 on pilot windows, not in V); the alignment audit (no lag, labels right).

## Frames
The edge-excluded eval table (v2.12a / v2.13; 863,424 frames of the 144 annotated videos). Selection = the 66 videos of
the 11 SG pools (halves A / B as v2.13 secondary / v2.14); held-out = ALL frames of the 72 videos of the 12 non-SG pools;
pool rd41_3 (annotator unknown, 6 videos) is in neither set. The report states the scored frame counts vs all annotated
frames. Labels: nose-nose = mutual | passive (the union), nose-tail = nt.

## Codes (scripts/eci/v2/v217_encode.py, one video per Slurm task)
Dictionaries (first 512 latents; existing SAEs, no training): V_s1001 (deployed v2.13 pick), VPk16_s1501-1503 (v2.15),
PREDk16_s2901, PREDk16_s2903, PREDk32_s2903 (v2.14 contact picks). v1_s0: stored whole-cage codes only.
Readouts per latent and frame: WC (frame max over mask tokens; must equal the stored first-512 codes: identity), C12 / C13
(max over v2.14 contact patches, e = 1 cores, r = 2 / 3; 0 without contact). Contact PAIRS (C13 geometry): every mask
patch is assigned to its nearest e = 1 core; for cores a < b, zone_a = patches of a with a patch of b within the 7 x 7
neighbourhood (and vice versa); per pair A_j = max code of latent j over zone_a, B_j over zone_b.
Temporal: raw or R1 (centred 5-frame mean, truncated at video ends).

## Task 1: large-sample alignment (precision at the top K events), held-out only
Score s per frame (the neuron's deployed readout). Events: held-out frames with s > 0 sorted by s descending (ties: earlier
row); a frame becomes an event if no earlier event of the same video lies within +-10 frames (2 s; event windows of +-1 s
never overlap). Top K events over all 72 held-out videos, K in {8, 24, 50, 100, 200}.
precision@K(b) = fraction of the K events with a human b frame within +-5 frames (+-1 s). Base rate(b) = the same indicator
averaged over ALL held-out frames. CI: 2,000 pool-bootstrap draws (12 held-out pools resampled, events fixed).
Composition of the top-K events: nose-nose (+-1 s); else nose-tail (+-1 s); else other contact (C12 contact patch at the
event frame); else no contact.
Neurons: V_s1001 #222 (nose-nose) and #453 (nose-tail) WC raw; v1 #164 / #414 WC raw; v2.14 contact picks PREDk32_s2903
#387 (nose-nose) / #405 (nose-tail) C13/R1; the Task-3 picks.

## Task 2: failure taxonomy (illustration + counts, not a selection input)
For V_s1001 #222 and for the best nose-tail readout (Task-3 primary pick if it exists, else #453): the top-50 held-out
events of Task 1, rendered (frame crop around the neuron's maximal patch, per-patch heat map, label status). Each event
WITHOUT a label of its behaviour within +-1 s is classified by eye into exactly one of: (i) near-miss in time (labelled bout
within +-3 s), (ii) unlabelled true behaviour (annotator miss), (iii) other social contact (side-by-side, nose-body,
huddle, nose-tail for the nose-nose neuron / nose-nose for the nose-tail neuron), (iv) wrong body part / single animal
(no contact), (v) artefact / mask error. (i) is decided from the labels, (ii)-(v) by eye; the classifier is the agent, not
blind to the label status (stated).

## Task 3: nose-tail readout fix (existing codes only; one readout per behaviour; distinct from nose-nose)
Candidates per dictionary D:
 (b) contact-local: latent j read as C12 or C13, raw or R1 (+ WC raw / R1 as the same-dictionary comparator);
 (a) conjunction CJ(T, H): per frame, max over the contact pairs of max(min(A^_T, B^_H), min(B^_T, A^_H)), A^ = A / q_j,
     q_j = the 99.9th percentile of latent j's WC code on all SG frames (label-free scale); raw or R1. "A tail-type latent T
     on one animal while a head-type latent H is on the other, at the same contact." T candidates = the 16 eligible latents
     with the best selection-set nose-tail event F1 under C13/raw; H candidates = the 16 eligible latents with the best
     selection-set nose-nose event F1 under C13/raw; T != H; 16 x 15 = 240 pairs per dictionary and fold.
Selection (v2.14 rule, SG only): threshold rate-matched to the selection set's nose-tail prevalence; admissible if eligible
(fires on >= 0.2% of selection frames), rate within [0.5, 1.25] x prevalence, disc (nose-tail vs nose-nose AUROC on frames
with exactly one behaviour, nose-tail direction) > 0.55; selection score = nose-tail event F1 (+-1 s) on the selection
pools with nose-tail prevalence >= 0.002. Distinctness: the readout must not use the dictionary's nose-nose neuron (V_s1001:
#222, the deployed pick; other dictionaries: their best selection-set nose-nose latent over WC / C12 / C13 raw), neither
as j nor as T (it may be H: "head on the other animal").
PRIMARY: dictionary V_s1001 (the deployed dictionary; nose-nose #222 stays), best admissible nose-tail readout over
{WC, C12, C13, CJ} x {raw, R1}. Pick on all SG -> held-out (12 non-SG pools, all frames): event F1 (+-1 s) and
precision@50 events vs v1 #414 (WC raw, threshold rate-matched on SG the same way); difference with 2,000 pool-bootstrap
draws. Honesty check: SG 2-fold cross-fit (A->B, B->A; mean of the two test halves, pools resampled within halves), same
comparison.
Verdict (primary, held-out): "fixed" iff event F1 difference vs v1 #414 has CI lower bound > 0 AND precision@50 events >
v1 #414's; "non-inferior" iff lower bound > -0.03; else "not fixed".
SECONDARY (reported, not deciding): the same pick per other dictionary (VPk16 x 3, PREDk16 x 2, PREDk32_s2903) with its own
nose-nose neuron; a dictionary only "offers" a better nose-tail readout if its nose-nose neuron is also non-inferior to
#222 on held-out event F1 (CI lower bound of the difference > -0.03), since the PI wants one dictionary for both.

## Not done here
No new SAE training, no new embeddings, no change to the labels or to the event F1 definition.
