# ECI v2: what changed from v1, what we tried, where we are (2026-12-14)

## Objective of the v2 freeze

Freeze ONE v2 representation recipe: DINOv3-L/16 tokens, mask v5 and a Matryoshka sparse autoencoder, with the best
temporal variant. The variant is chosen only on the public benchmarks (CalMS21, CRIM13, MABe22) by the pre-registered
v2.12 rule, with Amendment 1: the neuron search is capped at the first 512 neurons, and video-level agreement is measured
on total time, number of events, latency and duration. Then, as a single check on our own data, show that v2 agrees with
the human-annotated behaviour effects at least as well as v1 (the 8 mice phase-transition effects; ants grooming), using
at most 512 neurons and a dictionary chosen without lab labels. Only then use it for the discovery proposal on ants, mice
and frogs. Seed stability (iSAE) comes after the freeze.

Every v2 decision, with date, evidence and whether it was pre-registered, is in `docs/eci/decisions.md` (D1-D10).

## What ECI is

ECI (exploratory causal inference) turns videos into a dictionary of "neurons" (sparse autoencoder latents) and then
asks which neurons change between experimental conditions (the NES search). A neuron is useful if (a) it means one
behaviour a biologist recognises and (b) its per-video summaries track what human annotators see.
Code index: `scripts/eci/v2/README.md`. Sources are given in brackets; "(from notes)" = from the project memory
notes, not re-checked against a result file.

Terms: **AUROC** = how well a neuron ranks labelled frames above unlabelled ones (0.5 = chance). **AP** (average
precision) = the same for rare behaviours; chance = the behaviour's prevalence. **precision@top3/video** = the share
of correct frames among each held-out video's 3 most active frames. **Held-out** = pools / videos not used to pick
the neuron. Mouse behaviours: **nose-nose** and **nose-tail**; ant behaviour: **grooming-to-focal**.

## 1. The v1 baseline

- Representation: DINOv2-base last-layer patch tokens of the animal (foreground) region, a Matryoshka BatchTopK
  sparse autoencoder with 1,024 latents and 16 active latents per token (k 16); one per domain
  (`matryoshka_btk_1024_k16_fg448al_s0` mice, `..._antsfg_s0` ants) [`scripts/eci/train_sae_fg.sh`,
  `results/vision/eci_v2_nes/LOG.md`].
- Behaviour neurons: mice nose-nose #611, nose-tail #414; ants grooming-to-focal #90.
- Held-out alignment on mice (v2.9 tables, 72 held-out videos): nose-nose #611 AUROC 0.691, AP 0.040 (chance 0.0157);
  nose-tail #414 AUROC 0.777, AP 0.047 (chance 0.0103) [`results/vision/eci_v2_9/tables.md`]. Ants #90 is good:
  AUROC about 0.87 [`eci_v2_9/LOG.md`].
- NES on v1 finds strong phase-transition neurons in mice, e.g. #49, whose strongest tokens sit 78-79% on the odour
  bag (the positive control) [`eci_v2_nes/LOG.md`].

## 2. What v2 changes, and why

| change | v2 choice | why | source |
|---|---|---|---|
| encoder | DINOv3 ViT-L/16, block 20, native resolution (never upsampled), 5 fps | larger, sharper tokens; mice gain about 4x more patches per body | `configs/eci_v2/store_v21.json`; notes |
| animal mask | mask v5: a per-domain logistic probe on the same DINOv3 tokens, trained offline on SAM masks; kept tokens stored with the union of frames t-2..t+2 (3.01 TB). Lab domains: probe only. Benchmarks: probe + keypoint gate / skeleton fill (MABe22 and CRIM13 "KGt", CalMS21 "KG", a post hoc pick) | SAM at inference was too expensive; the probe keeps tails, legs and antennae with little background. Ants failed the mask's own pre-registered background rule and it was approved anyway (decisions D1, D2) | `results/vision/eci_v2_0B/mask_approval_v3/README.md`; `configs/eci_v2/store_v21.json` |
| dictionary | Matryoshka BatchTopK, 4,096 latents, k 16, nested levels 128 / 256 / 512 / 2,048 / 4,096 | room for rare behaviours | `scripts/eci/v2/v29_prereg.md` |
| PRED | a second decoder reconstructs the same patch 2 frames later (x_{t+2}) from the code of x_t; the input stays static | time enters only through the training loss; motion inputs failed (section 3) | `eci_v2_6/LOG.md` |
| contact weighting | tokens where two animals touch or nearly touch (a label-free proxy from the mask) get extra weight in the loss (20% of the total weight; mice weight 10.43, ants 5.01) | social contacts are rare; this makes the dictionary spend latents on them | `scripts/eci/v2/v27_prereg.md` |

## 3. The search, version by version

Each version had a pre-registered decision rule. FAIL = the change was not adopted.

| version | question | result (metric named) | decision |
|---|---|---|---|
| v2.0 | DINOv3 + thin-part mask N2 + 2,048 latents vs v1 | mice gate 4/4 cells; ants worse (v2 grooming-any AUROC 0.868 vs v1 0.911) [`eci_v2_0B/gate/gate.md`] | frozen 2026-10-25, then reopened |
| v2.1 | mask v5 store; static vs motion inputs | mice mean AUROC 0.674 (v1) -> 0.812 (motion input V); mask v5 alone lowered static mice AUROC -0.034; ants not better than v1 on any step [`eci_v2_1/wrapup.md`] | V recommended; not signed off (one neuron served both nose-nose and nose-tail; from notes) |
| v2.2 | split nose-nose / nose-tail by selection rules and readouts | all variants fail on nose-nose AUROC [`eci_v2_2/LOG.md`] | FAIL |
| v2.3 | train on ALL tokens ("Vall", 748 M mice tokens) | nose-nose AUROC -0.036 [-0.069, -0.004] vs V [`eci_v2_3/LOG.md`] | FAIL: more data did not help |
| v2.4 | pooled tokens (2x2, 4x4) + weighted motion | weighted motion hurts (nose-tail precision@top3/video -0.069); 4x4 pooling bad everywhere [`eci_v2_4/LOG.md`] | FAIL |
| v2.5 | motion over a +-0.4 s window; wide static SAE N0w | every motion arm below static on ants AUROC (-0.075, -0.024, -0.030); mice gains within noise; static N0w best post hoc [`eci_v2_5/LOG.md`] | FAIL for motion |
| v2.6 | PRED (time only through the loss) | nose-tail precision@top3/video +0.277 [+0.161, +0.376] vs the static control; nose-nose weak (precision@top3/video 0.164 vs V 0.272). Static N0w did NOT replicate on fresh seeds (nose-nose AUROC 0.773 vs 0.822) [`eci_v2_6/LOG.md`, `tables.md`] | PRED kept |
| v2.7 | confirm PRED on fresh seeds; contact-weighted PRED (PREDk) | PRED not confirmed by the rule (nose-nose AUROC -0.029 [-0.054, -0.001] vs V, lower CI below the -0.02 floor) [`eci_v2_7/LOG.md`] | no pick by rule |
| v2.8 | post hoc audit of every dictionary; pick by AP on one annotator's pools ("sgap") | PREDk seed 2703: nose-nose AP 0.230 vs v1 0.040, nose-tail AP 0.206 vs 0.047 (commit 16a94ac) | candidate |
| v2.9 | 6 fresh PREDk seeds; sparsity k 8 / 16 / 32 | only 1 of 6 fresh k 16 dictionaries passes (s2901). PREDk16_s2901: nose-nose #3461 AP 0.271, precision@top3/video 0.588; nose-tail #1780 AP 0.237 [`eci_v2_9/LOG.md`] | rule picked k 8 (PREDk8_s2901); PREDk16_s2901 used from the next day with no written decision (OPEN, decisions D5) |
| v2.10 | PREDk16 vs V on public benchmarks | at least as good on CalMS21 3/3 and CRIM13 11/11 behaviours; MABe22 4/5 ("approaches" loses on AP and precision@top3/video) [`eci_v2_10/LOG.md`] | PREDk16 kept |

## 4. Current state and the problem found today

Candidate dictionaries: mice v2.9 `PREDk16_s2901` (nose-nose #3461, nose-tail #1780) and ants v2.7 `PREDk_s2703`
(grooming-to-focal #33) [`eci_v2_nes/LOG.md`]. On frame-level alignment v2 is far ahead on mice: held-out nose-nose AP
0.271 vs v1 0.040, nose-tail AP 0.237 vs 0.047 [`eci_v2_9`]. Ants stay level with v1 (AUROC about 0.87 both).

The problem: discovery does not use frame-level hits. It compares per-video summaries between experimental phases.
On the social-odour phase transitions (habituation -> odour, odour -> post, het and wt pools), humans see nose-nose
go up then down (bouts/min +0.47 then -0.70 over the full window; `project_mice_phase_ate.md`, from notes).
Per-video mean activation [`eci_v2_nes/tables.md`]:

| neuron | het H->O | het O->P | wt H->O | wt O->P | signs matching humans |
|---|---|---|---|---|---|
| v1 nose-nose #611 | +0.300 | -0.355 | +0.258 | -0.395 | 4/4 (all p < 1e-5) |
| v2 nose-nose #3461 | -0.020 (p 0.06) | +0.010 (p 0.28) | -0.037 | +0.023 | 0/4 |

Bout rates tell the same story (#611 4/4; #3461 1/4, that one not significant). On the fear odour #3461 does move
in the human direction (4/4 signs, 3 at p < 0.05). Two caveats: the human table uses the full habituation window while NES uses its
last 15 minutes; and on nose-tail neither v1 #414 nor v2 #1780 matches the human social-odour signs on bout rate
(0/4 each) [`eci_v2_nes/tables.md`]. Our reading: picking the single best neuron out of 4,096 by AP finds rare,
precise detectors, and these do not track how MUCH of a behaviour a video contains.

## 5. How selection works from now on (decided 2026-12-14)

Written as Amendment 1 of `scripts/eci/v2/v212_prereg.md` (commit cc15fc9, before any v2.12 score was read):
1. **Model selection only on public benchmarks**: CalMS21, MABe22 mouse triplets, CRIM13. Lab data is one check
   afterwards and never picks an arm.
2. **Neuron budget**: candidate neurons are the first 512 latents (Matryoshka levels 128 / 256 / 512).
3. **Video-level agreement (VA)**: each neuron is turned into on / off frames by matching the human rate; per held-out
   video we compute total time, events per minute, latency to the first event and mean event duration, for neuron and
   humans; VA = the mean Spearman correlation of the four. An arm wins only if it also improves VA.
4. **v2.12 arms** (3 seeds each, vs PREDk16): bidirectional PRED (a third decoder reconstructs x_{t-2}); a temporal
   contrastive loss on the first 512 latents at three strengths (TSr03 / TSr10 / TSr30); readout pooling of the frame
   code over windows of 3-21 frames (mean or max). The original rule (4,096 candidates, winner by
   precision@top3/video) is still reported, marked superseded. Unit tests T1-T7 pass (T7 = the VA
   computation) [`results/vision/eci_v2_12/tests.json`]; scoring jobs were still queued at the time of writing.

## 6. Deferred, and open risks

- **Deferred**: seed stability with Walter Nelson's identifiable-SAE method (v2.11, Francesco's request), until after
  the freeze (memory note `project_eci_v2_release_criteria.md`; decisions D9). Its lab chain is queued. Its toy
  end-to-end test T7 failed its own expectation (iSAE should beat the base by > 0.05 on recovery of the true atoms; it
  gained +0.011, 0.788 vs 0.776) and plain iSAE was LESS seed-stable than the base in the toy (cross-seed DCS 0.586 vs
  0.675) [`eci_v2_11/tests.json`]. Open item to explain when v2.11 is judged.
- **Seed instability**: the clean nose-nose neuron appears in 1 of 6 fresh k 16 seeds (v2.9) and, by eye, in 1 of 3
  v2.7 seeds (nose-nose top-12 frames correct: 9/12, 6/12, 2/12) [`eci_v2_9/LOG.md`].
- **Choice of k (OPEN, needs sign-off at the freeze)**: the pre-registered v2.9 rule chose k 8 (PREDk8_s2901); its ants
  dictionary collapsed (2,333 dead latents) [`eci_v2_9/LOG.md`, commit c1a83bb]. From 2026-11-26 every run (NES, v2.10,
  v2.11, v2.12) uses PREDk16_s2901 / k 16, and no file records that decision. Ants likewise moved to v2.7 PREDk_s2703
  without a record. Facts for and against are in `docs/eci/decisions.md` D5 and D6.
- **Mask on ants (lab)**: mask v5 failed its own pre-registered rule on ants. Even on the extended setting, chosen post
  hoc, it keeps 2.6 background tokens per frame vs 0.8 for the old N2 mask. It was approved anyway (2026-10-30)
  [`mask_approval_v3/README.md`, `scripts/eci/v2/mask5_prereg.md`]. Consequence for discovery, counted on the v2 ants
  NES hits (12 distinct neurons selected at the full 4,096 latents, per-video mean and bout rate, all ants contrasts, unfiltered tables;
  `eci_v2_nes/tables.md`): 1 is named an edge / position artefact (#3922 "ant at the arena rim", v3 t=2 vs t=8,
  `eci_v212d/proposal.md`); 1 more may involve the mask border (#113 "whole-body outline of moving ants (broad halo)");
  4 are not named (#3652, #3260, #59, #1399); the other 6 are named as ant body parts or contacts
  (`eci_v2_nes/neuron_names.json`, single observer). NESS on ants is still running. Not re-extracted.
- **Mask on the benchmarks**: the benchmark masks use keypoints (a gate plus a skeleton fill) and the lab masks do not, so
  model selection on the benchmarks runs under a different mask than the lab check (`configs/eci_v2/store_v21.json`).
  On one CalMS21 video (stored flags, 3,561 frames) 34 of the 163 tokens per frame that the SAE sees are not in the
  probe-only mask, i.e. come from the keypoint fill. The CalMS21 mask is the untuned "KG" arm, a post hoc
  pick: the pre-registered tuning rule picked "Bt" (no keypoints) [`mask_approval_v3/tune_cal.md`, commit 304d57f].
  CalMS21 white-intruder miss rate of the stored KG mask (held-out keypoints): 1.4% on the tuning test half (216 frames,
  `tune_cal.md`), 2.9% on all 456 held-out frames (`kpg_cal.md`). The often-quoted "misses the white intruder in 8% of
  frames" (8.3%, `results/vision/benchmark_calms21/p2/p2.md`) is the OLD 'dark' pixel mask of the CalMS21 phase-2 study
  (`results/vision/benchmark_calms21/mask/maskqa_dark.json`), not mask v5.
- **No mask robustness check before the freeze**: re-scoring the benchmark dictionaries on probe-only tokens is not
  feasible by Tue 12:00 (no GPU slot before Wed 2026-12-16 by Slurm's estimate; the v2.12 winner is not known yet; the
  store keeps the probe-only flag only inside the keypoint-gated union, so the dropped background cannot be tested
  without a new encode). Cost and details: `docs/eci/decisions.md` D10.
- **Slow storage**: BeeGFS reads ran at about 4-5 MB/s per stream in jobs, so codes and stores are now staged to
  local disk first [`eci_v212d/LOG.md`, commit 6533e10].
- **NESS on mice phases** keeps no neuron, because visible animal area changes with phase [`eci_v212d/LOG.md`].
