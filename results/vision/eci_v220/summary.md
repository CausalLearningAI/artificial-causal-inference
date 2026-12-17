# ECI v2.20 — p-rule NES, redundancy / irrelevance / consistency / maps (2026-12-17)
Declared before scoring in scripts/eci/v2/v220_prereg.md (one post-hoc amendment, A1, marked there). Numbers: measure.json, render_check.json.

**p rule.** The NES greedy pick now takes the smallest p-value (was: largest |tau|), for v1 and frozen v2, every domain, readout, contrast and budget. Round-1 t-statistics match the published runs exactly (max |t diff| 0.0 over 67k–141k tests per run). Total picks drop: mice v2 94 → 72, mice v1 (published page) 118 → 72, ants v2 38 → 27, ants v1 34 → 23.

**1. Redundant and irrelevant hits**
- Near-duplicate neurons are rare. Within one discovery list, neuron pairs with frame-code Pearson r ≥ 0.8: 0 of 34 pairs (mice v2, published page), 0 of 72 (mice v1 page); under the p rule 1 of 8 pairs (ants v2: #91 and #127). Across the whole page, concept groups (r ≥ 0.8) merge 3 of 39 listed mice v2 neurons (#24, #40, #73; #26, #54) on the published page, 1 of 34 under the p rule (#19, #40).
- So "redundant" hits are mostly *different* neurons that react to correlated situations (top wall, odour corner), not copies. Why NES lets them through: it conditions on earlier picks only through a pooled linear adjustment, and under the |tau| rule each later round favoured large but noisy effects. The p rule shortens the lists (above).
- Irrelevant hits in ants are confound hits. Every ants discovery at budget 256 sits in a contrast flagged confounded (day or colony): v1 17/17 (page), 11/11 (p rule); v2 19/19 (page), 13/13 (p rule). The unconfounded ants contrasts are empty for both models. NES tests a contrast; it cannot know that the contrast itself is confounded.
- Size proxy: of round-1 picks (mean activation, budget 256), still significant after adjusting for the animal-mask size: mice v1 10/14, mice v2 8/11, ants v1 1/4, ants v2 2/4.
- Off-animal share (I1): NOT reported. The declared check failed: v1 #123, a mouse-body neuron, came out at 0.74 (gate: must be < 0.3), so the measure is not trusted and no off-animal flag was put on the page. v2 is 0 by construction (codes exist only on animal tokens).
- Fixes on the page: a concept chip ("≈ #rep") on neurons with an r ≥ 0.8 partner; contrasts with a confound get their existing confound flag. Rows are not collapsed.

**2. Consistency across contrasts (mice, 8 habituation transitions + 6 stage contrasts, budget 256)**
- The "v1 is consistent" picture came from the published v1 rows. Those were made by NES code from before the 2026-10-04 overlap fix, with the |tau| rule and the whole-habituation window. Mean activation, published: #49 picked in 7 of 8 transitions, #123 in 4, #169 in 3.
- Same data, current code: |tau| rule → #49 in 5, #123 in 5; p rule → no neuron in more than 2 contrasts (15 neurons for 17 picks), no concept group recurs ≥ 3 times.
- Frozen v2 under the p rule is the consistent one. Mean activation: #67 is the first pick in 7 of 8 transitions (all but wt 4→5, #203). Its sign flips correctly: up at odour onset (1→2, 4→5), down at removal (2→3, 5→6), in wt and het alike. Bout rate: #203 in 4 transitions, same sign pattern.
- Caveat: the p rule prefers low-noise neurons. v1 #53 (p 6e-15) beats #49 (p 2e-11) on wt 1→2 at budget 128.

**What the "bag effect" was (v1 #49).** Test: 200,000 sampled frames, odour stages. "Mouse at the corner" = a stored v2 animal token in the top-right 12 × 12 cells.
- With a mouse at the corner, #49 fires in 67% of frames (P(code > 0)); with no mouse there, in 34%. Mean code is 11.4 vs 2.9. AUROC for "mouse at the corner" is 0.72.
- Outside the odour stages it is mostly silent (P(code > 0) 0.18 without a mouse at the corner).
- By the declared reading this is *mixed*: neither a pure bag detector (that needs ≥ 0.5 without a mouse) nor a clean "mouse at the bag" neuron (that needs < 0.2 and AUROC ≥ 0.8). In plain terms: it responds to the bag being there and much more when a mouse is at it.
- v2 #67 has almost the same profile: 82% vs 50% (P(code > 0) with vs without a mouse at the corner), AUROC 0.725. Its closest v1 neuron is #176 ("backs of mice at the top wall"; frame-code r 0.68). The closest v2 neuron to v1 #49 is #325 (r 0.61), which NES does not pick.
- So v2 carries the same odour-corner effect, mostly through one neuron (#67) rather than #49-like corner pixels.

**3. Map readability**
- Single-small-patch maps (one blob of ≤ 2 cells): v2 12/848 maps (1.4%), v1 0/591. v2 maps are just smaller: median effective area 0.9% of the grid vs v1 2.9%.
- The real problem was rendered size. Share of top-frame tiles whose hot area (cells ≥ 0.2 × max) covers < 100 px²: mice 22.9% → 0.0% (median hot area 172 → 1220 px²); ants 11.7% → 4.0% (227 → 582 px²).
- How: a context crop (mice 192 px of the 512 px frame shown at 224 px; ants 320 at 320). Heat stays at patch resolution, no smoothing.
- Honesty check (the outlined max patch must be inside the tile): 100% on single-frame tiles (mice 336/336, ants 1456/1456). It failed on 1 s clips (mice 166/1680, ants 188/7277 frames outside). Amendment A1 therefore crops only the single-frame clips; 1 s clips stay whole-frame as published.

**4. Explorer** (results/vision/eci_atlas_v220/site → atlas/draft_v220_explorer; not published)
- Rebuilt on p-rule NES for v1 and frozen v2.
- Budget check: page discoveries == NES output files for 426 (entry, outcome, contrast, budget) cells, 0 mismatches, v1 included.
- Not done or deviating:
  - 20 v1 mice neurons newly picked by the p rule have no clips (map and per-video values only).
  - The "Discoveries on the frozen v2" box (M1–M3) is still the |tau|-era text.
  - v1 latency uses the common window; v0 keeps the paper's |tau| rule.
  - The v1 ants v4 run failed (missing contrast); the ants eci30 run covers all v1 page contrasts.
