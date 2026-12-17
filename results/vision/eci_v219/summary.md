# ECI v2.19: frozen v2 vs v1 discoveries, consistency + interpretability, and the 128 -> 256 budget puzzle (2026-12-17)

Pre-registration: scripts/eci/v2/v219_prereg.md (written before any comparison; amendment A1 before its scoring).
Models: v1 = fg448al / antsfg (1024 neurons); v2 = frozen PREDk16 (mice s2901, ants s2903; 4096 neurons). Mice = 8
within-pool phase transitions (36 pools each); primary budget = first 256 neurons for both.

## 1. Budget puzzle: a page bug, not a statistical effect
- On the atlas explorer, the v2 model is still v2.0 (superseded, 2048 neurons). Its NES was run at the Matryoshka levels
  128 / 512 / 2048 only, never at 256. The page shows the 256 button because the frame-level family C and NESS were run
  at 128 / 256, and 256 is the page default. So at "256", every phase-transition and genotype search of v2.0 is EMPTY:
  v2.0 NES mean activation shows 32 hits at 128 (A 8, B 7, S 17) and 0 at 256; bout rate 39 -> 1 (budget.md, page data).
- In the result files themselves the budget barely changes the hit count, for every model: v1 family A mean 10 hits at
  128 and 10 at 256 (page: 17 -> 20); frozen v2 14 / 14 / 13 / 13 / 13 hits at 128 / 256 / 512 / 2048 / 4096. NES stops after 1-3 rounds in mice
  because the first pick moves in 34-36 of 36 pools ("no overlap on conditioning"); round-1 Bonferroni hits grow with
  budget (v1 wt 1->2: 56 / 110 / 342 at 128 / 256 / 1024). Ants unconfounded contrasts: 0 hits at every budget, both.
- Fix (for the explorer worker): enable a prefix only if the main families were searched at it. The frozen-v2 NES has
  every level incl. 256, so the rebuild is not affected if it uses it.

## 2. Consistency (mice; consistency.md, amend_a1.md)
| metric (mean activation, budget 256) | v1 | v2 | v2 - v1 [95% CI] |
|---|---|---|---|
| C2 day split: top-10 replication (select on 48 other-day pools, test on 24 annotated-day pools) | 0.875 | 0.950 | +0.075 [+0.025, +0.100] |
| C3 bootstrap first-pick stability, runners' rule (largest abs tau, code units) | 0.894 | 0.607 | -0.288 [-0.441, -0.113] |
| C3 same, scale-free rule (smallest p; amendment A1a) | 0.428 | 0.664 | +0.236 [+0.023, +0.415] |
| C1 first pick in the matched transition's top 5 (other genotype / other odour), abs-tau / p rule | 0.81 / 0.31 | 0.63 / 0.88 | |
- By the pre-declared rule v2 is WORSE on C3 under the runners' pick rule. Cause (diag_c3.json): v2's largest effects are
  close in code units (wt 2->3: #66 -4.72, #73 -4.49, #94 -4.38), so the pick swaps; the swapped-in neurons often have a
  far larger t (#73 t -15.5 vs #66 t -5.3). v1 has one dominant neuron per transition: #123 (tails) and #49, which is the
  odour BAG outside the arena (a setup artefact, first pick in 3 of 8 transitions) that v2's mask removes.
- With the scale-free rule (code units are arbitrary per neuron) v2 is more stable and more consistent across
  transitions: NES picks #67 in 7 of 8 transitions (back of a mouse facing the top / odour wall; up at every odour onset,
  down at every removal, t +11 to +22), #203 in the 8th. v1 picks 7 different neurons (169, 232, 217, 130, 150, 176, 234).
- Ants (treatment t=2 vs 6 in v3 / v4 / v4_infested): no reproducible profile for either model (Spearman of t between
  experiments -0.30 to +0.32; top-10 replication 0-0.1 for both). Nothing to compare beyond "both null".

## 3. Interpretability (interp.md; 16 top frames per pick, maps on a common 32 x 32 grid)
- S1 effective map area (share of frame, lower = localised): v1 median 0.030, v2 0.015; v2 - v1 means -0.0375
  [-0.0921, -0.0046] -> v2 MORE localised. S2 single-blob share: 0.61 vs 0.64, +0.046 [-0.082, +0.174] (n.s.).
- Neither model's picks are nose-nose / nose-tail detectors (top-1% lift ~0.7-1.1 for both). By eye (one observer,
  this agent): v2 #66 rearing at the odour wall, #67 / #73 back of a single mouse, #14 tails; v1 #123 tails, #49 bag.
- Content match: v1 #123 <-> v2 #14 (frame r 0.83); v2 #66 <-> v1 #35 (r 0.94; v1 has the concept but never picked it).

## Recommendation
Keep the frozen dictionary: v2 is not worse on interpretability, better on day-split replication, and its one deficit
(pick stability) comes from the NES pick rule meeting a flatter effect profile, not from worse neurons. PROPOSED (needs
PI sign-off): run v2 NES with the scale-free pick rule (--select p), and fix the explorer's 256 button.
Caveats: low n (4-8 transitions, 8-13 picks); the select-p rule was proposed after seeing the abs-tau result (A1 was
written before its scoring); P1 / P2 / T1 are descriptive; single observer for names.
