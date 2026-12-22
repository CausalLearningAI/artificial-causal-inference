# ECI v2.25 pre-registration: bringing rare social behaviours into the first 256 Matryoshka neurons (2026-12-22)

Written and committed BEFORE any v2.25 training or benchmark scoring runs. No new DINOv3 extraction: all arms read the
existing DINOv3-L/16 + mask v5 token store (`eci_tokens/v2_full/<dom>/v2.1_m5`).

## Motivation

In `v2.9` and `v2.24` (`results/vision/eci_v224_annalign/report.md`), the frozen v2 dictionary (`PREDk16`) discovers strong
localized mice sniffing neurons (`#3461` nose-nose AP 0.271, `#1780` nose-tail AP 0.237), beating even a supervised linear
probe on frame-pooled DINOv3 tokens, yet **none** of them appear in the first 256 Matryoshka latents searched by NES
(all land in levels 4-5, indices > 1000). Two diagnosed causes:
1. **Insufficient contact share + noisy importance weights at coarse prefixes:** `PREDk16` draws batches uniformly (only
   0.4%-2.3% contact tokens) and applies importance weights `w = 10..30`, leaving 80%-89% of coarse-prefix loss on
   non-contact single-animal tokens and starving `BatchTopK` of contact slots.
2. **Lack of local spatial context:** single 8x8 patch tokens confuse two-animal fine contacts (nose-nose / nose-tail) with
   other contacts and multi-animal huddles (72%-74% of top-50 errors in `results/vision/eci_v217_failures/taxonomy.md`).

The user's release goal: keep NES disciplined at a small Matryoshka budget (first 256 neurons) while having known behaviours
emerge naturally inside those 256 neurons, using ONE clean, label-free representation recipe across all domains.

## Public benchmark selection (D8: lab labels never pick an arm)

Benchmarks: CalMS21 (`cal`, 3 behaviours), MABe22 mouse triplets (`mab`, 5 behaviours), CRIM13 (`crim`, 11 behaviours).
Seeds: `3001, 3002, 3003` per arm and benchmark.
Baseline: stored `v2.10` `PREDk16` checkpoints and codes (`s3001-s3003`), re-scored at **budget 256** (primary) and **512**
(secondary) with the exact same pipeline.

### Candidate arms (all Matryoshka BatchTopK SAE, 4,096 latents, prefixes 128/256/512/2048/4096, k = 16, PRED target x_{t+2})

1. **`CBAL` (Contact-Balanced Batching, `d_in = 1024`):**
   - Input: `x_t` (identical to `PREDk16`).
   - Replaces importance loss weighting (`w = 10..30`) with zero-variance stratified batch sampling (`w = 1` everywhere):
     each batch of 4,096 tokens draws `n_c = round(p_batch * 4096)` tokens uniformly from the chunk's contact-proxy tokens
     (`Cg == True`) and `4096 - n_c` uniformly from non-contact tokens (`Cg == False`), where
     `p_batch = min(0.35, 30.0 * p_dom)` and `p_dom` is the domain's label-free `proxy_token_frac` from prep
     (`cal`: 12.3%, `crim`: 32.7%, `mab`: 35.0%, `mice`: 35.0%, `ants`: 35.0%, `frogs`: 0% -> uniform).
   - `TokenNorm`, `b_dec`, and inference threshold `theta*` are calibrated on the true (unbalanced) token distribution.
   - `D0` reconstructs `x_t`, `D1` predicts `x_{t+2}`, `lam = 1.0`.

2. **`CTX` (Local 5x5 Spatial Context + Contact-Balanced Batching, `d_in = 2048`):**
   - Input per animal-mask token `(f, r, c)`: `concat(x_t(r, c), ctx_t(r, c))` (`2048`-d), where `ctx_t(r, c)` is the mean of
     all other animal-mask tokens (`flag & 1`) in frame `f` within Chebyshev distance `1 <= max(|r'-r|, |c'-c|) <= 2`
     (the 5x5 grid neighbourhood minus center; falls back to `x_t(r, c)` when isolated).
   - Normalization: `TokenNorm.fit_blocks(init, [1024, 1024])` on the true unbalanced distribution (equal L2 energy for the
     fine patch and its 5x5 context).
   - Decoders: `D0` (`4096 x 2048`) reconstructs `[x_t, ctx_t]`; `D1` (`4096 x 1024`) predicts `x_{t+2}` (normalized by the
     first 1,024 dims of `TokenNorm`) with `lam = 2.0` (matching `PREDk16`'s 50/50 energy balance between reconstruction and
     prediction).
   - Same `CBAL` stratified batching (`p_batch = min(0.35, 30.0 * p_dom)`, `w = 1`). `theta*` calibrated on unbalanced tokens.

## Primary evaluation & decision rule

- **Primary neuron budget:** **256** (latents `0..255`, the exact Do-Pilot NES search budget).
- **Primary readout:** **`R1`** (centred 5-frame mean of frame-max codes, the `v2.12t` winner).
- **Secondary diagnostics (reported, not in the decision rule):** budget `512`, readout `R0` (raw frame-max), and `mass`
  (frame mean over animal-mask tokens = activation mass / `n_fg`, with `R0` and `R1`).
- **Primary metrics (paired video bootstrap, 1,000 draws = `v212t` draws, `arm - PREDk16` at budget 256, `R1`):**
  - Benchmark-equal mean `delta event F1` (±1 s bouts, rate-matched on selection half)
  - Benchmark-equal mean `delta VA2_excess` (null-subtracted 4-summary Spearman agreement)
  - Benchmark-equal mean `delta AP` (frame average precision)
- **WIN rule (per arm vs `PREDk16` at budget 256, `R1`):** an arm beats `PREDk16` iff:
  1. (`delta event F1` 95% CI lower bound > 0 AND `delta VA2_excess` 95% CI lower bound > -0.01 AND `delta AP` > 0)
     OR (`delta VA2_excess` 95% CI lower bound > 0 AND `delta event F1` 95% CI lower bound > -0.01 AND `delta AP` > 0), AND
  2. No severe per-benchmark regression: on each of `cal`, `mab`, `crim`, `delta event F1` 95% CI upper bound > -0.02 AND
     `delta VA2_excess` 95% CI upper bound > -0.02.
- **Tie-breaker if both `CBAL` and `CTX` pass:** choose the arm with larger benchmark-equal `(delta event F1 + delta VA2_excess) / 2`,
  preferring `CBAL` if within `0.01` (simpler `d_in = 1024`, drop-in compatible with existing heat maps).

## Required identity & unit tests (must PASS before reporting)

- **T0 (`ctx` vectorization):** `ctx_of_window` matches an independent pure-Python reference loop on 20 real windows
  (max abs diff <= 1e-3 in fp16).
- **T1 (training loader identity):** `v225_train.py --arm PREDk16` matches unchanged `v212_train.py` bit-for-bit over 101
  steps on `mab` (`seed 3001`).
- **T2 (codes identity):** `v225_bench.py codes` for `PREDk16_s3001` matches stored `v2.10` codes bit-for-bit on the first
  2 scored videos of each benchmark.
- **T3 (scorer identity):** `v225_bench.py` R0/R1 evaluation of `PREDk16` at budget 512 reproduces stored `v2.12t` points to
  within `1e-6`.

## Lab check (only AFTER the public-benchmark winner is fixed)

Train the winning arm (3 seeds) on lab `mice` and `ants` (and `frogs` if `CTX` wins; for `CBAL`, frogs has `p_dom = 0` so
`CBAL == PREDk16`). Evaluate budget-256 held-out alignment (`nose-nose`, `nose-tail` on mice; `grooming-to-focal` on ants)
and NES/NESS proof-of-concept recovery of annotated effects.
