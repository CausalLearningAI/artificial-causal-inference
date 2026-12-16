# ECI v2: decision log

One entry per decision about the v2 representation, oldest first. Each entry says what was decided, when, by whom (only
if a file records it), where the evidence is, and whether the rule was **pre-registered** (written before the numbers it
judges were seen) or **post hoc** (chosen after seeing them). **OPEN** = no written decision exists yet; it needs the
user's sign-off at the freeze (Tue 2026-12-15).
Written 2026-12-14 from the primary files; every claim cites a file or commit. Plain story: `docs/eci/v2_summary.md`.

## D1. Mask v5 for the lab domains (2026-10-30) — approved by the user although ants failed the pre-registered rule

- **What:** the animal mask is a logistic probe on DINOv3-L block-20 tokens, one per domain, with the "extended" settings
  (mice t 0.9 / t_core 0.8, ants t 0.7 / 0.8, frogs t 0.9 / 0.8; no smoothing, no N2 OR)
  [`configs/eci_v2/store_v21.json`, `results/vision/eci_v2_0B/mask_approval_v3/README.md`].
- **Who:** the user ("mask v5 APPROVED by the user 2026-10-30", `configs/eci_v2/store_v21.json` field `status`).
- **Rule:** pre-registered in `scripts/eci/v2/mask5_prereg.md` (commit d5eeea2): PASS iff token F1 > N2 AND thin-part
  recall > N2 AND background tokens/frame <= N2. The "extended" grid is POST-HOC AMENDMENT 1 of that file, written after
  the ants test numbers were seen.
- **Result:** ants FAIL under both grids. Extended grid: background 2.6 tokens/frame vs N2 0.8 (token F1 0.911 vs 0.867
  and thin-part recall 0.761 vs 0.479 are better). Mice and frogs PASS on the extended grid
  [`mask_approval_v3/README.md`, test split, 10 frames per domain, no confidence intervals].
- **Status:** approved post hoc for ants. Consequence on ants discovery: see the risks section of `v2_summary.md`.

## D2. Benchmark masks (2026-10-30) — keypoint-gated, CalMS21 arm chosen post hoc

- **What:** the benchmark token stores keep tokens of a probe mask plus a keypoint gate / skeleton fill: MABe22 "KGt",
  CalMS21 "KG" (untuned: probe at the mice setting t 0.9 / 0.8 + keypoint gate), CRIM13 "KGt"
  [`configs/eci_v2/store_v21.json`, commit e2a1f5a]. The lab masks (D1) use no keypoints.
- **Who:** the user ("benchmark masks APPROVED by the user 2026-10-30", `store_v21.json` field `status_bench`).
- **Rule:** `scripts/eci/v2/mask5_tune_prereg.md` pre-registered the final pick per benchmark. For CalMS21 it picked
  **Bt** (tuned probe, no keypoints): KGt missed the recall tolerance by 0.001 (held-out recall 0.955 vs 0.961)
  [`mask_approval_v3/tune_cal.md` "FINAL PICK Bt", commit 304d57f]. The stored CalMS21 arm is **KG**, labelled
  "KG UNTUNED (post-hoc choice)" in `store_v21.json`. So the CalMS21 mask is a post hoc pick.
- **Numbers (held-out keypoints, i.e. parts not used to build the mask):** CalMS21 KG white-intruder miss rate 1.4% on the
  tuning test half (216 frames, 9 videos, `tune_cal.md`) and 2.9% on all 456 held-out frames (`kpg_cal.md`; 1.4% there
  is the miss rate over both mice). The "8.3% of frames" figure is the old 'dark' pixel mask of the CalMS21 phase-2 study
  (`results/vision/benchmark_calms21/mask/maskqa_dark.json`, `frac_frames_missing_intruder` 0.0833), not mask v5.

## D3. v2.8 candidate PREDk_s2703 and the "sgap" pick rule (2026-11-25) — post hoc

- **What:** pick the behaviour neuron by average precision on annotator SG's pools (with a discrimination filter and a
  firing cap); candidate dictionary v2.7 PREDk seed 2703 (mice nose-nose #3593, nose-tail #3009; ants #33).
- **Evidence:** memory note `project_eci_v2_deploy_candidate.md` (2026-11-25); `results/vision/eci_v2_9/LOG.md` states
  rule sgap was "written after the held-out numbers were seen" (`scripts/eci/v2/v29_prereg.md` line 8).
- **Status:** post hoc rule; v2.9 was pre-registered to confirm it on fresh seeds.

## D4. v2.9 sparsity k (2026-11-25) — the pre-registered rule chose k 8

- **What the rule said:** `v29_prereg.md` (commit 7cbda9b) Q2: k changes from 16 only if k 8 or k 32 has a strictly higher
  accepted fraction AND a higher median SG AP sum on seeds 2901-2903. Q3: the mice deliverable is the accepted dictionary
  of the winning k with the largest SG AP sum. Ants deliverable: the same arm and seed if it meets the ants criteria.
- **Result:** k 8 accepted 2/3, median SG AP sum 0.271; k 16 1/3, 0.175; k 32 0/3 -> **k = 8**; mice deliverable
  **PREDk8_s2901**; ants deliverable PREDk8_s2901 (passes the ants criteria, but it is one of two collapsed ants k 8
  dictionaries: 2,333 dead latents, 65.4% never fire on eval) [`results/vision/eci_v2_9/LOG.md`, `summary.json`,
  commit c1a83bb].
- **Pre-registered.**

## D5. PREDk16_s2901 replaced the k 8 deliverable — **OPEN: needs user sign-off at the freeze**

- **What the record shows:** from the next day every run uses k 16 and no file states a decision to override D4:
  - 2026-11-26, commit 093bf48: v2-temporary NES uses mice "v2.9 PREDk16_s2901" and ants "v2.7 PREDk_s2703"
    [`results/vision/eci_v2_nes/LOG.md` lines 6-8]; no reason given.
  - 2026-11-26, commit 5032514: the v2.10 pre-registration trains "PREDk, k = 16" on the benchmarks; it says only that
    everything up to v2.9 was seen [`scripts/eci/v2/v210_prereg.md` lines 1-5].
  - 2026-12-01, commit 2e4f53d: v2.11 BASE = "the stored v2.9 PREDk16 s2901-2906" [`v211_prereg.md` line 38].
  - 2026-12-14: v2.12 baseline = v2.10 PREDk16 [`v212_prereg.md`].
  - Memory notes `project_eci_v2_deploy_candidate.md` and `project_eci_v2_release_criteria.md` do not mention k 8 or a
    k decision.
  - Searched: `results/vision/eci_v2_*/LOG.md`, `scripts/eci/v2/*.md`, `docs/eci/`, commits c1a83bb, b2d2d78, 7d16983,
    42fd968, 093bf48, 5032514, 2e4f53d. Nothing found.
- **Facts for k 16 / PREDk16_s2901** (all from `results/vision/eci_v2_9/LOG.md`, mice, 72 held-out videos unless noted):
  - Highest SG AP sum of all 18 scored dictionaries (0.401 vs PREDk8_s2901 0.281).
  - Held-out nose-nose #3461: AUROC 0.847, AP 0.271 [0.230, 0.308], precision@top3/video 0.588; k 8 #3422: AUROC 0.818,
    AP 0.185 [0.148, 0.222], precision@top3/video 0.486.
  - Held-out nose-tail #1780: AUROC 0.845, AP 0.237 [0.137, 0.329], precision@top3/video 0.381; k 8 #1027: AUROC 0.847,
    AP 0.218 [0.123, 0.304], precision@top3/video 0.402.
  - Leave one annotator out (post hoc): the dictionary chosen by select-side AP sum is PREDk16_s2901 in 4 of 4.
  - By-eye top-12 sheets (post hoc, one observer): k 16 nose-nose 11/12, nose-tail 11/12; k 8 9/12, 12/12.
  - Per-video nose-nose time error (MAE): 8.9 s (k 16) vs 10.3 s (k 8); constant-rate guess 13.9 s.
  - Ants: k 8 collapsed in 2 of 3 seeds (s2901: 2,333 dead latents; s2902: 2,483); k 16 ants had 2-4 dead latents.
- **Facts against k 16 / for k 8:**
  - The pre-registered rule chose k 8 (D4); k 16 was accepted in only 1 of 6 fresh seeds (s2901), k 8 in 2 of 3.
  - Random annotator-stratified splits (post hoc, 50 splits): PREDk8_s2901 meets the point thresholds in 0.80 of splits,
    PREDk16_s2901 in 0.58; PREDk16_s2901 nose-nose AP 0.237 +- 0.078 vs k 8 0.169 +- 0.013 (higher mean, about 6x the
    spread).
  - Per-video nose-tail time error: 22.4 s (k 16) vs 14.4 s (k 8); both worse than the constant-rate guess (11.4 s).
  - PREDk16_s2901's own ants dictionary fails the ants criteria (A -> B AUROC 0.832); ants use v2.7 PREDk_s2703
    instead, which is a second undocumented switch (see D6).
- **Why it matters now:** all benchmark work (v2.10, v2.12) is built on k 16, so the v2.12 decision is a decision among
  k 16 variants. Proposed wording for the freeze: "k 16 adopted post hoc, overriding the v2.9 k rule, because the ants
  k 8 dictionaries collapsed and PREDk16_s2901 has the best mice held-out AP" — only if the user agrees.

## D6. Ants dictionary v2.7 PREDk_s2703 instead of the v2.9 ants deliverable — **OPEN**

- **What the record shows:** the v2.9 ants deliverable was PREDk8_s2901 (#53) by rule (D4). From 2026-11-26 the ants
  NES and the discovery proposal use v2.7 PREDk_s2703 (#33) [`eci_v2_nes/LOG.md` line 8;
  `results/vision/eci_v212d/proposal.md` line 3]. No written decision found.
- **Facts:** held-out grooming-to-focal AUROC / precision@top3/video A -> B: PREDk_s2703 #33 0.867 / 0.848; PREDk8_s2901
  #53 0.870 / 0.823 (collapsed); PREDk16_s2903 #49 0.884 / 0.869 [`eci_v2_9/LOG.md`, ants side-by-side table].
- **Needs:** user sign-off at the freeze, together with D5.

## D7. v2.10: PREDk16 kept on the public benchmarks (2026-12-01) — pre-registered

- **Result:** PREDk16 at least as good as recipe V on CalMS21 3/3 and CRIM13 11/11 behaviours, MABe22 4/5 ("approaches"
  fails on AP and precision@top3/video) [`results/vision/eci_v2_10/LOG.md`, commit cf4a5d0; rule in `v210_prereg.md`].

## D8. Model selection only on public benchmarks + Amendment 1 (2026-12-14) — pre-registered, user-approved

- **What:** v2.12 arms are chosen only on CalMS21, MABe22 and CRIM13; candidate neurons = latents 0-511; an arm must also
  improve video-level agreement (VA: total time, events per minute, latency, duration). Lab data is one check afterwards.
- **Who / when:** `scripts/eci/v2/v212_prereg.md`, "Amendment 1, written before any v2.12 score was read (2026-12-14
  ~14:10, approved by the user)"; commit cc15fc9. Also memory note `project_eci_v2_release_criteria.md`.
- **Known limitation:** benchmark masks are keypoint-gated (D2), lab masks are not (D1), so selection runs under a
  different mask than the lab check. A robustness check is not feasible before the freeze (see D10).

## D9. iSAE seed stability deferred until after the freeze (2026-12-14) — T7 open

- **What:** the identifiable-SAE stability study (v2.11; Walter Nelson's method, requested by Francesco) is judged after
  the representation is frozen, not before.
- **Evidence:** memory note `project_eci_v2_release_criteria.md` ("Francesco wants the Walter/iSAE stability check:
  deferred until after the representation is fixed", 2026-12-14 evening; earlier the same day "iSAE/stability is LESS
  urgent"). The v2.11 lab chain is queued (jobs 5536301-5536348, many waiting on failed dependencies,
  `squeue` 2026-12-14 17:30).
- **Open item T7:** the v2.11 toy end-to-end test failed its own stated expectation ("isae recovers the true atoms better
  than base by > 0.05"): mean best |cos| to the true atoms base 0.776, iSAE 0.788 (+0.011), iSAE-ME 0.863; cross-seed DCS
  base 0.675, **iSAE 0.586 (lower than base)**, iSAE-ME 0.752 [`results/vision/eci_v2_11/tests.json`,
  `scripts/eci/v2/v211_prereg.md` lines 63-66]. Not a correctness failure (training runs; FVE 0.68 / 0.76 / 0.87), but
  the toy shows plain iSAE less seed-stable than the base. To be explained when v2.11 is judged.

## D10. Benchmark mask robustness check (probe-only tokens) — not run before the freeze; **OPEN**

- **Question:** does the v2.12 decision hold if benchmark tokens use a probe-only mask, like the lab?
- **Why not now (measured 2026-12-14 ~17:30):**
  1. No GPU before the deadline: `sbatch --test-only` estimated a 1-GPU job to start 2026-12-16 05:22 on gpu100 (which
     also needs the user's approval, memory `feedback_slurm_partition.md`) and 2026-12-18 04:24 on gpu.
  2. The v2.12 winner is not known yet: the MABe22 / CRIM13 v2.12 staging jobs 5538146 / 5538159 were still writing
     codes (MABe22 851/1828 videos, CRIM13 51/236 at the last log lines), and their score512 jobs wait on them.
  3. The store only partly holds a probe-only token set. `index.npz` flag bit2 = probe-only mask, but each frame stores
     only U_t = union of the FINAL (keypoint-gated) masks of frames t-2..t+2 (`scripts/eci/v2/v21_store.py`, class
     `Writer.flush`). Probe tokens the keypoint gate removed far from the animals are not stored, and those are the
     background difference the check is about. On one CalMS21 video (mouse001_task1_annotator1, 3,561 frames):
     final mask 162.6 tokens/frame, probe-only 131.8, probe-only and not final 3.4, final and not probe-only 34.3
     (the keypoint skeleton fill adds about a fifth of the tokens the SAE sees). Also, bit2 is the benchmark-trained
     probe (arm B / Bt), not the lab mice probe.
- **Cost if done after the freeze:** stage the scored-role tokens (CalMS21 25.6 GB, MABe22 39.9 GB, CRIM13 235.8 GB =
  301 GB; at the measured 20-25 MB/s about 3.5-4 h, CRIM13 dominates), then frame-max codes for the 3 PREDk16 dictionaries
  + the winner's 3 dictionaries per benchmark on one GPU each (v2.10 reference: CRIM13 6 dictionaries in 2,084 s when
  BeeGFS was fast; `results/vision/eci_v2_10/bench/crim_codes.json`), then score512 on CPU (CalMS21: 98 s per dictionary
  after a 632 s code read, job 5560581; MABe22 / CRIM13 not yet measured). About 6-8 h wall per benchmark once a GPU
  starts. A faithful probe-only check (including the dropped background) needs a new DINOv3 encode of the benchmarks
  (store projections for the probe-only arm B: MABe22 0.095, CalMS21 0.076, CRIM13 0.252 TB,
  `mask_approval_v3/README.md`).

## D11. v2 FROZEN = PREDk16 for every domain (2026-12-16) — approved by the user; git tag `eci-v2.0`

- **Recipe (one for all domains):** frozen DINOv3 patch tokens -> animal mask v5 -> Matryoshka BatchTopK SAE, 4,096
  latents, k 16, with a second decoder that predicts the tokens at t+2 (0.4 s ahead), contact-weighted loss ("PREDk16").
- **What decided each design choice (public benchmarks CalMS21 / MABe22 / CRIM13 only, D8):**
  - v2.10: PREDk16 at least as good as recipe V on CalMS21 3/3, CRIM13 11/11, MABe22 4/5 behaviours (D7).
  - v2.12: no temporal training arm or pooled readout was STRONGER than PREDk16 (budget 512; winner "None = keep
    PREDk16") [`results/vision/eci_v2_12/tables.md`].
  - v2.12t: a temporal READOUT beats frame-independent codes: R1 (centred 5-frame mean) benchmark-equal d event F1
    +0.121 [+0.102, +0.127], R* +0.144 [+0.122, +0.154], verdict WIN [`results/vision/eci_v2_12t/tables.md`].
  - v2.16: adding a motion input (VPk16) is WORSE / NOT SHOWN NON-INFERIOR: benchmark-equal R1 d event F1 -0.007
    [-0.012, +0.000], d VA2_excess -0.027 [-0.047, -0.003] [`results/vision/eci_v216/tables.md`]. Motion input also lost
    on the lab data (mice `results/vision/eci_v215/mice.md`, ants `results/vision/eci_v215/ants_vpk16.md`).
- **Lab annotation data decided only the seed and the neuron** (selection on the SG / selection half; measured on held-out).
- **Mice:** PREDk16_s2901; nose-nose #127 (contact readout C12, raw code), nose-tail #287 (contact readout C13, R1 5-frame
  mean). v2.18 (pre-declared `scripts/eci/v2/v218_prereg.md`), held-out event F1 (431,712 frames, 72 non-SG videos):
  nose-nose 0.287 vs v1 0.136 (+0.151 [+0.119, +0.185]); nose-tail 0.235 vs v1 0.180 (+0.055 [+0.013, +0.096]); verdict
  STRONG WIN under the declared rule [`results/vision/eci_v218/tables.md`].
  Caveats: SG 2-fold cross-fit nose-tail -0.022 [-0.045, +0.001] vs v1; nose-nose precision at the top-50 held-out events
  0.24 (base rate 0.055) vs 0.44 for V_s1001 #222; PREDk16_s2901 had been seen doing well on held-out (v2.17) before
  v2.18 was declared. Failure taxonomy of the top-50 events: `results/vision/eci_v217_failures/taxonomy.md`.
- **Ants:** PREDk16_s2903 #49 (grooming-to-focal, v2.9 pick rule) [`results/vision/eci_v218/ants_predk16.md`]: on par
  with v1 #90 (held-out AUROC any +0.005 [-0.006, +0.017], precision@top3/video +0.019 [-0.029, +0.069], event F1 -0.032
  [-0.053, -0.011]).
- **Frogs:** PREDk16_s3001 (trained on the frogs videos, primary seed declared before any NES result); juvenile FoxP1
  neuron #122 separates all 14 FoxP1 from all 13 WT frogs [`results/vision/eci_v212d/proposal.md`, F1].
- **Discoveries:** `results/vision/eci_v212d/proposal.md` runs on the frozen mice and frogs dictionaries; its ants rows
  were computed on the pre-freeze ants dictionary PREDk_s2703 (rerun on PREDk16_s2903 submitted 2026-12-16).
- **Open items closed by the freeze:** D5 (k 16 instead of the pre-registered k 8) is accepted as a POST HOC choice: k was
  never compared on the public benchmarks, so the "public data choose the recipe" story does not cover k (nor the encoder,
  an October design choice, nor mask v5, D1). D6 is superseded: ants use PREDk16_s2903, not PREDk_s2703.
- **Pages (2026-12-16, drafts for publishing):** atlas `atlas/draft_v2_frozen/` (`scripts/eci/v2/v2freeze_page.py`),
  representation page `atlas/repr_page_draft/index.html` (`scripts/eci/v2/v2freeze_repr_page.py`).
