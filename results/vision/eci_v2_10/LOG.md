# ECI v2.10 log - PRED-contact (PREDk16) vs recipe V on the validation benchmarks

Pre-registration `scripts/eci/v2/v210_prereg.md` (commit 5032514). Code 20c5bcf; frogs fix 9ff1342.
Full tables: `tables.md`; machine-readable: `summary.json`; POST HOC: `posthoc.md` / `posthoc.json`.

## Answer (pre-registered rule, applied literally)
PASS for a behaviour and metric = best of 3 PREDk16 >= best of 3 V - seed spread, where spread = the larger seed range of the two arms.
A behaviour is "at least as good" if all 3 primary metrics (AUROC, AP, precision@top3/video) PASS.
- **CalMS21: 3/3 behaviours at least as good.** The new recipe is at least as good as V.
- **MABe22 mouse triplets: 4/5.** approaches FAILS on 2 metrics:
  - AP: best PREDk16 0.015 vs best V 0.020; spread 0.003; chance (prevalence) 0.0039.
  - precision@top3/video: best PREDk16 0.114 vs best V 0.171; spread 0.042; chance 0.0196.
  - Its AUROC PASSES: 0.830 vs 0.838.
  - By the rule, the answer is "NOT at least as good on every behaviour".
- **CRIM13: 11/11 behaviours at least as good.**
- MABe22 beetles are not in the v2_full store, so they were not scored.
- v1 has never been run on the benchmarks, so there is no v1 comparison.

## Checks (all passed)
- **Training identity.** v210_train with mice, k 16, seed 2701, 5,001 steps reproduced the v2.7 PREDk_s2701 history exactly at steps 0 and 5,000. The comparison covered loss, L0, L1, aux, n_dead, fve and l0, with 0 mismatches.
- **GPU feature identity.** GPU features were bit-exact with numpy on 16 windows in every training job.
- **Contact-proxy identity.** 0 mismatches in every prep: cal 11,493 tokens, mab 1,537, crim 5,538.
- **Scorer identity.** Re-scoring the v2.1 CalMS21 V codes gives exactly the stored v2.1 `cal_scores.json`. This held for all 3 seeds, both readouts and all 3 behaviours on AUROC, nAP and top-1% precision: 0 mismatches.

## What ran
**W_C and steps (pre-registered steps rule, ≥ 25,561 steps in whole passes):**

| set | train-role M_t tokens | passes | steps | contact-proxy fraction | W_C |
|---|---|---|---|---|---|
| CalMS21 | 13,019,932 | 9 | 28,608 | 0.0041 | 30 (capped from 60.8, so proxy weight share 0.110 instead of 0.20) |
| MABe22 | 4,748,211 | 23 | 26,662 | 0.0149 | 16.53 |
| CRIM13 | 24,943,764 | 5 | 30,448 | 0.0109 | 22.72 |

**PREDk16 training (3 SAEs per job, gpu277):**

| set | steps/s | median GPU util | wall time |
|---|---|---|---|
| CalMS21 | 25.7 | 0.5% (bound by data loading; 9 passes re-read from BeeGFS) | 24 min |
| MABe22 | 10.0 | 63% | 56 min |
| CRIM13 | 18.2 | 85% | 32 min |

**Recipe V training:**
- MABe22: 128–134 steps/s, 30,000 steps per seed.
- CRIM13: 129–131 steps/s, 30,000 steps per seed.
- The V token preparation took 50 min on MABe22 and 107 min on CRIM13. MABe22's pool is smaller than the token caps: 4.81M train, 0.60M calib, 0.59M eval tokens, all used.

**GPU-hours (gpu100, from sacct Elapsed):**

| item | wall time |
|---|---|
| identity check | 0:03 |
| PREDk16 train cal / mab / crim | 0:24 / 0:56 / 0:32 |
| V prep mab / crim | 0:50 / 1:47 |
| V train mab / crim | 0:32 / 0:33 |
| codes cal / mab / crim | 0:22 / 1:09 / 0:37 |
| **total** | **7.75 GPU-hours** |

Frogs is still to come.

**Health (FVE on V's held-out eval tokens):** PREDk16 is above V on every set.
- CalMS21: 0.832–0.833 vs 0.816.
- MABe22: 0.824 vs 0.819.
- CRIM13: 0.816–0.817 vs 0.803.
- L0 per token was 15.7–16.1 for both recipes.
- Dead latents at the end of training: PREDk16 had 0 on CalMS21 and CRIM13, and 6 / 7 / 9 of 4,096 on MABe22. V had 0 everywhere.

## Problems
- **Frogs prep crashed.** 100 of 27,596 frogs windows have zero stored tokens (tadpole En1_266_1, frames 9302–9602+). The V23 preadv reader cannot read an empty window.
  - Fix (9ff1342): non-lab sets use a reader that returns an empty window. The mice and ants reader is unchanged.
  - Resubmitted: prep 3517119 -> train 3517120 -> codes 3517121. The old frogs train/codes jobs (3232686, 3232694) were cancelled.
- **Stuck report job.** The original report job 3232713 depended on the frogs codes. I cancelled it and re-ran the report as job 3517122 without frogs. Frogs health rows show MISSING until `v210_bench.py report` is re-run after 3517121.

## POST HOC (asked after the results; see posthoc.md)
(a) **Seed stability.** On the benchmarks, the PREDk16 seed range is wider than V's in:
- AUROC: 9 of 19 behaviours.
- AP: 12 of 19.
- precision@top3/video: 12 of 19.

The benchmark ranges are mostly 0.01–0.12 (AP) and 0.02–0.17 (precision@top3/video). The largest are CRIM13 attack and copulation, which are wide for V too.

They are far smaller than the mice nose-nose range across the 6 k = 16 PRED-contact dictionaries that had an sgap pick:
- held-out AP 0.031 to 0.271 (range 0.241)
- precision@top3/video 0.056 to 0.588 (range 0.532)

3 more mice dictionaries had no pick at all.

(b) **No label-free health statistic separates accepted from rejected mice dictionaries.** This covers the 9 k = 16 dictionaries: 3 accepted, 6 rejected. The accepted and rejected ranges overlap for:

| statistic | accepted range | rejected range |
|---|---|---|
| eval FVE | 0.86329–0.86409 | 0.86340–0.86413 |
| L0 per token | 15.93–16.01 | 15.93–15.97 |
| dead latents (train) | 44–52 | 34–63 |
| never-firing fraction (eval) | 0.034–0.043 | 0.038–0.047 |
| theta* | 1.725–1.751 | 1.722–1.750 |
