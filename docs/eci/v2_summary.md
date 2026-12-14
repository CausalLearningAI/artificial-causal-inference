# ECI v2: what changed from v1, what we tried, where we are (2026-12-14)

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
| animal mask | mask v5: a per-domain logistic probe on the same DINOv3 tokens, trained offline on SAM masks; kept tokens stored with the union of frames t-2..t+2 (3.01 TB) | SAM at inference was too expensive; the probe keeps tails, legs and antennae with little background | `results/vision/eci_v2_0B/mask_approval_v3/README.md`; notes |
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
| v2.9 | 6 fresh PREDk seeds; sparsity k 8 / 16 / 32 | only 1 of 6 fresh k 16 dictionaries passes (s2901). PREDk16_s2901: nose-nose #3461 AP 0.271, precision@top3/video 0.588; nose-tail #1780 AP 0.237 [`eci_v2_9/LOG.md`] | rule picked k 8; PREDk16_s2901 used later (see section 6) |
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

- **Deferred**: seed stability with Walter Nelson's identifiable-SAE method (v2.11, Francesco's request). Its lab
  chain is queued; its toy end-to-end test (T7) did not meet its expectation [`eci_v2_11/tests.json`]. It will be
  judged after the representation is fixed.
- **Seed instability**: the clean nose-nose neuron appears in 1 of 6 fresh k 16 seeds (v2.9) and, by eye, in 1 of 3
  v2.7 seeds (nose-nose top-12 frames correct: 9/12, 6/12, 2/12) [`eci_v2_9/LOG.md`].
- **Mask quality**: mask v5 failed its own pre-registered rule on ants (more background than the old mask; approved
  anyway). On the benchmarks the stored mask adds a keypoint gate (CalMS21 "KG", untuned, a post hoc pick) that the
  lab mask does not have, so benchmark selection uses a slightly different mask. The often-quoted "misses the white
  intruder in 8% of CalMS21 frames" is the OLD dark-pixel mask (8.3%, `results/vision/benchmark_calms21/p2/p2.md`);
  for the stored v5 KG mask the held-out white-intruder miss rate is 1.4% (`mask_approval_v3/tune_cal.md`).
- **Choice of k**: the v2.9 rule chose k 8 (PREDk8_s2901), whose ants dictionary collapsed (2,333 dead latents).
  The NES and discovery runs use PREDk16_s2901 instead; I found no written decision record for that switch.
- **Slow storage**: BeeGFS reads ran at about 4-5 MB/s per stream in jobs, so codes and stores are now staged to
  local disk first [`eci_v212d/LOG.md`, commit 6533e10].
- **NESS on mice phases** keeps no neuron, because visible animal area changes with phase [`eci_v212d/LOG.md`].
