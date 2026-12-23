# ECI v2.28 pre-registration: FOVEA — Native-resolution (2064 px) egocentric pair-crop feasibility on lab mice (2026-12-22)

Written BEFORE running any `FOVEA` encoding, probing, or SAE training.

## Question
Can **label-free, tracking-free, native-resolution (`2064 px`) egocentric pair foveation** (cropping around touching-animal
contacts detected purely from `mask v5`, rotating each crop so the pair axis is horizontal, and encoding with the same frozen
`DINOv3-L/16` block 20) break the `~0.27` AP ceiling of whole-arena `1024 px` `v2` tokens on mice `nose-nose` and `nose-tail` —
both for a supervised probe and for a compact **128-neuron unsupervised SAE** (fitting inside Do-Pilot's 256-neuron budget)?

## Data & Exact Matched Baseline
- **Videos:** all 144 annotated lab mice videos (24 pools × 6 stages, NES windows: habituation last 15 min, odour/post full).
- **Frames:** uniform 0.5 fps grid (every 10th 5-fps frame = 1 frame every 2 s → **64,800 scored NES-window frames** across all
  24 pools and all 4 annotators).
- **Cross-fit split:** exact `v2.24` pool-grouped 2-fold split (`sorted(pools)[i] -> half i % 2`, 12 pools per half).
- **Matched `v2` baselines on the EXACT SAME 64,800 frames:**
  1. `v2` budget 256 (`PREDk16_s2901`, latents `0..255`, `R0_max` and `R1_max`)
  2. `v2` full 4,096 (`PREDk16_s2901`, `#3461` nose-nose, `#1780` nose-tail, `R0_max` and `R1_max`)

## Label-Free FOVEA Pipeline (zero labels anywhere in contact detection, cropping, encoding, or SAE training)
1. **Contact detection from stored `mask v5` (`64 × 64` grid):**
   - For each video, compute single-animal area `A1 = median(total_mask_cells / 4)` over frames.
   - Per frame, find 8-connected components of `mask v5` (dropping tiny fragments `< 0.25 * A1`), split merged blobs
     (`n = clamp(round(area / A1), 1, 4)`) with deterministic k-means (`src/eci/v2/pair.py`), and emit contacts for:
     (a) adjacent k-means parts inside a merged blob, and (b) pairs of distinct blobs within `<= 2.5` grid cells (`~0.27` body
     lengths, generous enough to include close nose-to-nose approaches without touching).
   - Each contact gives `(x, y)` in native canonical `2064 × 2064` pixel coordinates and pair axis angle `theta` (centroid i → j).
2. **Native-resolution egocentric pair crops (`src/eci/v2/pair.py` `sample_crops`):**
   - Decode canonical `2064 × 2064` frames (rotated so odour corner = top right) ONLY for the 0.5 fps frames that have ≥1
     detected contact.
   - Crop side = `448` native px (`~1.48` body lengths), encoded at `S_c = 384 px` (`24 × 24 = 576` tokens, `16.0` patches/body,
     1.7× finer spatial resolution than `1024 px` `v2`!).
   - Both orientations `theta` and `theta + 180°` are encoded (180° symmetry).
   - **Visual sanity check (`T0`):** save a montage of 24 real `384 × 384` crops (12 labelled `nose-nose`, 6 `nose-tail`,
     6 non-labelled contacts) to visually confirm framing, orientation, and sharpness.
3. **Structured crop representation (`z_crop`, 3,072-d, label-free):**
   - On the `24 × 24` DINOv3-L token grid of each oriented crop:
     - `z_center`: mean of the central `8 × 8` contact zone (`rows 8..15, cols 8..15`, 1024-d)
     - `z_left`: mean of the left animal zone (`rows 4..19, cols 2..11`, 1024-d)
     - `z_right`: mean of the right animal zone (`rows 4..19, cols 12..21`, 1024-d)
   - Concatenate `[z_center, z_left, z_right]` (`3072`-d, block-normalized by `TokenNorm.fit_blocks([1024, 1024, 1024])`).
   - Because each contact is evaluated at both `theta` and `theta + 180°`, frame-max pooling over all contacts & both orientations
     is 100% invariant to the arbitrary `A ↔ B` ordering while preserving head-head (symmetric) vs head-tail (asymmetric)
     geometry!
   - Also evaluate a plain `1024`-d crop mean (`mean(all 24×24 tokens)`) and `1024`-d center-only (`z_center`) as ablations.
4. **Evaluation (exact 2-fold pool-grouped CV on all 64,800 frames; frames without detected contacts get score `0`):**
   - **Supervised ceiling probe:** L2-regularized logistic regression on `z_crop` (max-pooled over a frame's contacts, or
     contact-level trained & max-pooled over contacts per frame) — measures the true visual ceiling of `2064 px` foveation!
   - **Unsupervised 128-neuron BatchTopK SAE (`W = 128`, `k = 8`, 3 seeds `4001–4003`):** trained strictly on the contact crop
     vectors of the 24 pools (unsupervised, zero labels!), calibrated threshold `theta*`, frame-max over contacts & orientations,
     cross-fitted best single neuron AP / AUROC / R-precision on `nose-nose (mutual)`, `nose-nose (directional)`,
     `nose-nose (either)`, and `nose-tail`.

## Pre-Registered Go / No-Go Decision Rule
- **STRONG GO (scale to all 432 videos & integrate as a 128-neuron contact bank in Do-Pilot):**
  Unsupervised 128-neuron `FOVEA` SAE achieves mean cross-fitted AP **≥ 0.35** on `nose-nose (either)` OR **≥ 0.30** on
  `nose-tail` (with supervised probe AP ≥ 0.45), beating `v2` budget 256 by ~9× and beating `v2` full-4096 `#3461` / `#1780`.
- **PROMISING (refine crop SAE / add `t+2`):** supervised probe AP **≥ 0.45** (proving native `2064 px` foveation breaks the
  `~0.27` ceiling!), even if the simple 128-neuron static SAE is between `0.25` and `0.35`.
- **NO-GO:** supervised probe on `2064 px` pair crops stays **< 0.35** on both `nose-nose (either)` and `nose-tail`.
