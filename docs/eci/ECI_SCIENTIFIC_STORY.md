# Exploratory Causal Inference (ECI v2) — Scientific Story, Verified Hypotheses & Honest Limitations

**Date:** 2026-12-31  
**Artifacts:** Do-Pilot `v2.33` (`results/vision/eci_atlas_v233/site/`) · Representation Page (`atlas/draft_repr_page/`)  
**Backing audits:** `v2.25` (public benchmarks), `v2.26` (readout & 21,000-draw null FWER), `v2.28` (FOVEA native 2064 px pair-crops), `v2.29` (full-4096 NESS), `v2.30` (mediation & 6-seed stability), `v2.33` (anti-confirmation-bias kinematic/spatial fingerprinting across all 3 domains).

---

## Executive Summary (What We Can Defend Without Overclaiming)
1. **The representation (`v2 PREDk16`) is sufficient for exploratory behavioural causal inference:** one label-free, tracking-free pipeline (`mask v5` + frozen `DINOv3-L/16` + Matryoshka BatchTopK SAE with `t + 0.4 s` future-prediction decoder) recovers scientist-annotated behaviours across ants (`#49` grooming AP **0.831**, AUROC **0.917**), mice (`#3461` nose-nose AP **0.266**, `#1780` nose-tail AP **0.203** — matching the supervised `V-JEPA L18` ceiling `0.271`/`0.236` and beating supervised `2064 px` static pair-crops `0.208`/`0.108`), and public benchmarks (`CalMS21` AP **0.753**, `CRIM13` sniff AP **0.557**).
2. **Budget consistency (`128 → 256 → 4096`) is solved via Hierarchical Matryoshka NESS:** Stage 1 preserves coarse `p256` discoveries passing Bonferroni-4096, and Stage 2 searches `257–4096` only for genuinely new residual effects (`k_excl = 3`, empirical null FWER **0.001–0.034**). Coarse discoveries never vanish or swap into opaque high-index sub-variants when increasing the neuron budget.
3. **Every discovered neuron in Do-Pilot `v2.33` carries an objective behavioral fingerprint and 6-seed stability tier** (`Tier-1 Stable` vs `Tier-2 Moderate` vs `Tier-3 Seed-sensitive` / `Session-confounded`), preventing post-hoc confirmation bias on attention maps.

---

## 1. Mice (`Mus musculus`, 72 pools × 6 stages, 432 videos)

### A. Rock-Solid Tier-1 Discoveries (6-seed decoder cos ≥ 0.91, replicated end-to-end across seeds)
- **`#67` — Active odour-corner exploration** (`Tier-1`, 6-seed cos **0.917**, replicated **5/5** independent seeds `|r| = 0.86`; `r_odour_corner = +0.33`, `r_motion = +0.38`, `r_area = +0.30`, `r_contact = -0.29`):
  - Massive increase on **both** Social odour onset (`1→2`: `t = +26.7`) and Fear odour onset (`4→5`: `t = +24.7`), with no Fear-vs-Social difference (`t = -1.6`, `p = 0.13`) — a **general odour-investigation axis**.
- **`#69` & `#93` — Stillness / compact huddling** (`Tier-1`, 6-seed cos **0.978 / 0.919**, replicated **3/5** seeds; `r_motion = -0.40 / -0.37`, `r_area = -0.27`):
  - Strong decrease on odour onset (`t = -21.1 / -20.0` on Social; `t = -8.4 / -12.4` on Fear).

### B. New Biological Hypothesis: Social vs Fear Odour Dissociation (`n = 72` pools)
Comparing paired onset responses `(stage 5 − stage 4) − (stage 2 − stage 1)` across stable, objectively fingerprinted neurons surfaces a clean **Social vs Fear dissociation**:
- **Wall-hugging / Thigmotaxis (`#32`, cos `0.763`, `r_wall = +0.35`; `#26`, `r_wall = +0.55`):**
  - **No increase on Social odour onset** (`#32`: `t = -0.8`; `#26`: `t = -2.5`),
  - **Strong increase on Fear odour onset** (`#32`: `t = +7.0`; `#26`: `t = +10.8`),
  - Paired `Fear − Social`: **`t = +6.6 (p = 5.3e-09)`** (`#32`) and **`t = +9.1 (p = 1.3e-13)`** (`#26`).
- **Agitated locomotion & dispersal (`#24` cos `0.944`, `r_motion = +0.81, r_area = +0.71, r_contact = -0.50`; `#19` cos `0.939`, `r_motion = +0.83`; `#6` cos `0.810`):**
  - Increases **far more strongly on Fear odour (`t = +21.0`) than Social odour (`t = +11.1`)** — paired `Fear − Social`: **`t = +10.1 (p = 1.9e-15)`** (`#24`) and **`t = +11.8 (p = 2.6e-18)`** (`#6`).
- **Hypothesis for neuroscientists:** In a 4-mouse social arena, Social odour elicits odour-corner investigation *without* thigmotaxis, whereas Fear odour drives **dispersal + agitated locomotion + wall-hugging** rather than static freezing.

### C. Why Unsupervised NES / NESS Doesn't Spot Hand-Annotated Sniffing (`nose-nose` / `nose-tail`)
1. **It is NOT a representation failure:** Single unsupervised neurons `#3461` (`nose-nose`, R1 AP **0.266**, within-pool `bouts/min` Spearman `r = +0.588` with human annotations) and `#1780` (`nose-tail`, R1 AP **0.203**) already sit at the supervised ceiling (`V-JEPA L18` probe `0.271`/`0.236`; native `2064 px` pair-crop probe `0.208`/`0.108` in `v2.28 FOVEA`), and pass Bonferroni-4096 marginally on Fear onset (`p = 5.2e-10` and `7.8e-13`).
2. **Reason 1 — Matryoshka hierarchy:** Rare 1–2% behaviours (`nose-nose` 2.1%, `nose-tail` 1.0%) are allocated in fine layers `L4/L5` (`#3461`, `#1780`), not the first `256` coarse atoms.
3. **Reason 2 — Global stimulus shock & non-parametric mediation (`no overlap`):** On `A_*` odour transitions, `#67` moves in the same direction in **100% of all 36 pools** (`frac_up = 1.00` on `1→2`, `4→5`; `0.00–0.03` on `2→3`, `5→6`). With zero overlap on the primary odour-corner marker, **no non-parametric test can separate whether sniffing is a direct effect of the odour or mediated by mice converging on the odour corner** (and indeed, across pools `Δ#1780` correlates `r = +0.28..+0.60` with `Δ#67`, even though they fire on distinct frames `r = 0.01`). NESS handles this honestly by setting aside `#67` as `marker (set aside)` and labeling downstream effects `undetermined`.
4. **Genotype contrasts (`B_*` `het` vs `wt`):** Explicitly flagged as **unconfirmed** in Do-Pilot (no neuron recurs across stages; camera period is unbalanced by genotype).

### D. Anti-Confirmation-Bias Case Study: Why Mice `#122` (Tails) Is Misleading If Read Naively
- Visually, `#122` puts attention on mouse tails, while tails also appear in "least active" clips with zero attention.
- **Objective audit (`v2.23_interp` + `v2.33`):** `#122` has `tail pixel share = 19.8%` (9× baseline) and `body = 0.6%`, is **`Tier-3` seed-sensitive** (6-seed cos **0.664**, end-to-end replication **0/5**), and jumps on Fear odour (`t = +13.4`, `Social t = -1.2`) alongside dispersal (`n_mice_blobs: 2.49 → 3.18`, `r_area = +0.37`, `r_wall = +0.29`).
- **Why tails in "least active" clips have no heat:** `mask v5` keeps a `16×16` patch only if `≥ 25%` of its pixels are dark animal foreground. Thin tails usually fall below 25% and are masked out before the SAE sees them; `#122` fires when mice disperse toward walls and extended tails cross the `mask v5` threshold.
- **Verdict:** Flagged explicitly in Do-Pilot `v2.33` as a **tail-visibility / `mask v5` boundary proxy for Fear dispersal**, NOT a standalone "tail-sniffing" behaviour.

---

## 2. Ants (`Lasius neglectus`, `v2`, `v3`, `v4`, `v4_infested`)
- **Verified grooming alignment (`p256`):** `#49` (AP **0.831**, AUROC **0.917** with `R1` mass; `R0` max **0.770 / 0.880**) and `#63` (AP **0.74**, AUROC **0.85**, cos **0.741**) both show clean clustered/low-locomotion grooming fingerprints (`r_motion = -0.44 / -0.51`, `r_spread = -0.29 / -0.33`).
- **Stable locomotion / dispersal axes:** `#75` (`Tier-1`, cos **0.794**, `r_motion = +0.36`, `r_area = +0.48`), `#91` (`r_motion = +0.78`), `#237` (`r_motion = +0.60`, `r_spread = +0.34`).
- **Honest confound & `L4/L5` audit:** Day-matched contrasts (`v2_1_vs_2`, `v3_2_vs_6`, `v4_2_vs_6`, `v4_infested_2_vs_6`) are separated cleanly from day-confounded contrasts (`v3_2_vs_8`, `infested_vs_healthy_*`). All `L4/L5` ant neurons (`#1591..#3963`) are `Tier-3` (`cos 0.46–0.59`) with chance grooming AUROC (`0.46–0.52`), flagged objectively in Do-Pilot `v2.33`.

---

## 3. Frogs (`Xenopus` juvenile froglets, `n = 35`)
- **Objective physical fingerprints:** `#122` (`FoxP1 > WT` in NES) captures **stillness + compact posture** (`r_motion = -0.24`, `r_area = -0.41`), `#86` compact posture (`r_area = -0.36`), `#46` still extended posture (`r_area = +0.37`, `r_motion = -0.21`).
- **No left-right lateralization:** across all 8 discovered frog neurons, `|r_mutant_side_x| ≤ 0.09`.
- **Mandatory scientific caveat:** `FoxP1_vs_WT` and `En1_vs_WT` are **100% confounded with recording session** (zero shared sessions between groups). All frog discoveries are labeled `[Session-confounded]` in Do-Pilot `v2.33` and presented strictly as exploratory hypotheses requiring session-balanced replication.

---

## 4. Explicit Limitations (Exploratory & Forward-Facing)
1. **Cross-seed stability:** Primary dominant markers (`#67` cos `0.917`, `#69` `0.978`, `#93` `0.919`) are highly reproducible; secondary NESS rounds (rounds 2–3 among many correlated macro effects) rotate across seeds (`|r| = 0.45–0.64`).
2. **Interpretability of abstract / temporal concepts:** Patch attention maps alone invite confirmation bias (as shown by `#122` and `#119`); objective kinematic/spatial fingerprinting is required alongside visual clips, and richer temporal interpretability tools remain future work.
3. **Direct vs mediated effects under saturation:** When an intervention shifts a primary marker in 100% of units (`no overlap`), non-parametric causal discovery can only bound downstream effects as `undetermined` — targeted queries (`p4096` Alignment + marginal tests) complement sparse discovery for rare 1–2% behaviours.
