# ECI v2.21: why NESS misses the odour corner, how consistent NES/NESS are, and which fixes help (mice, 2026-12-18)

Rules were declared before scoring in scripts/eci/v2/v221_prereg.md (commit c701c3b). Numbers come from consistency_ness.json (job 5813435).
- Outcome: per-video mean activation.
- Window: the last 15 min of habituation, for BOTH models.
- Models: v1 = fg448al (1024 latents); v2 = frozen PREDk16 s2901 (4096 latents).
- Identity checks passed:
  - The NES p-rule picks recomputed here equal the v2.20 NES files (v1 and v2; family A 16/16, family B 12/12).
  - The v2 NESS family A sets recomputed here equal the stored hidden run (16/16).
- Concept = average-linkage clusters of the first k latents, with frame-code r >= 0.5 on the 200,000-frame sample.
  - v2, 256 latents: 155 concepts (32 with more than one member).
  - v1, 256 latents: 168 concepts (29 with more than one member).

## 1. Why NESS does not show the odour-corner effect
1. **The page never shows NESS on a transition.** build_atlas_v37.py (DINES_A_BLOCK) replaces all 8 habituation/odour/post transitions with "Not shown for NESS". This applies to v1 and v2. NESS rows exist only for het vs wt at each stage (family B). The odour corner is not a genotype effect, so it cannot appear there.
2. **When NESS is run on the transitions (the hidden run), the size covariate n_fg kills it.** n_fg is the per-video mean animal-mask size.
   - n_fg is caused by the stage itself. In v2, n_fg goes up at odour onset in 83-94% of pools and down at removal in 72-97% of pools.
   - The within-pool-centred n_fg separates the two videos of a pool with AUROC up to 0.997 (wt 4->5), or down to 0.003 (wt 2->3, perfect separation in the other direction).
   - NESS conditions on n_fg from round 0, which leaves an effective sample of 1.7-12 of 72 rows.
   - Result: the best round-1 p is 3e-4 to 3e-2 in 6 of 8 transitions, where NES gets #67 at p 1e-13 to 1e-22. #67 sits at round-1 rank 12-73 in 6 of 8 transitions.
   - #67 is "kept" only in het 5->6 (budget 256), and in wt and het 5->6 (budget 128).
   - NES has the same problem when given n_fg as a nuisance: the search stops with "no overlap" in 4 of 8 v2 transitions.
3. **Without n_fg (F3), NESS finds #67 first but cannot keep anything.**
   - Round 1 = #67 in 7 of 8 transitions (wt 4->5: #203, with #67 third).
   - Its overlap rule then sets aside every atom that changes consistently across pools, which is exactly what a strong odour effect does. Result: 0 kept atoms in 8 transitions, at either budget, for either model.
   - Reported sets are 0, 1 or 30 atoms, all "undetermined" (#67 undetermined in 4 transitions, dropped in 4).
   - So the page's block is justified, but its stated reason is incomplete: n_fg is a post-treatment covariate in this design and should not be used there.

## 2. Consistency: most common first pick (number of contrasts sharing it)
Family A = 8 transitions; family B = 6 het-vs-wt stage contrasts. "–" = nothing selected in most contrasts.

| family | method | budget | v1 neuron | v1 concept | v2 neuron | v2 concept |
|---|---|---|---|---|---|---|
| A | NES (current) | 256 | 2/8 | 3/8 | 7/8 (#67) | 7/8 |
| A | NES (current) | 128 | 5/8 (#53) | 7/8 | 8/8 (#67) | 8/8 |
| A | NESS (page settings, W = n_fg) | 256 | 1/8 (3 non-empty) | 1/8 | 1/8 (2 non-empty) | 1/8 |
| A | NESS (page settings, W = n_fg) | 128 | 2/8 | 2/8 | 2/8 | 3/8 |
| A | F3 NESS, W = none (first reported atom) | 256 | 1/8 | – | 4/8 (#67) | – |
| A | F1 concept-level NES | 256 | – | 5/8 | – | 2/8 |
| A | F1 concept-level NES | 128 | – | 2/8 | – | 2/8 |
| B | NES | 256 | 2/6 | 2/6 | 1/6 (3 non-empty) | 1/6 |
| B | NESS | 256 | 1/6 | 1/6 | 1/6 (2 non-empty) | 1/6 |
| B | NES / NESS | 128 | 1/6 | 1/6 | 1/6 | 1/6 |

**F2 (pooled shared-effect NES; 72 pools; odour onset or removal; both odours, wt and het):**
- v2, both budgets: #67 is the first pick in all 6 pooled searches (onset/removal × both/social/fear). Its p-values (paired t) are 2e-46 (onset, both odours) and 1e-41 (removal, both odours). It replicates with p < 0.05 and the same sign in 4 of 4 component transitions.
- v1, budget 256: onset 175 and removal 150 each replicate 4 of 4. Social vs fear disagree at neuron level (onset 169 vs 217; removal 150 vs 234). At concept level, onset agrees (concept 90) and removal does not.

**Bootstrap first-pick stability** (200 pool resamples; mean over 8 transitions; budget 256 / 128):

| | v1 | v2 |
|---|---|---|
| neuron level | 0.42 / 0.53 | 0.68 / 0.73 |
| concept of the neuron pick | 0.57 / 0.68 | 0.73 / 0.77 |
| F1 concept units | 0.50 / 0.43 | 0.42 / 0.57 |

**Sign-flip null** (searches with ≥ 1 false pick out of 160 = 8 transitions × 20 flips; budget 256 / 128):

| | v1 | v2 |
|---|---|---|
| neuron NES | 2 / 3 | 3 / 1 |
| F1 concept NES | 3 / 3 | 5 / 2 |

F2, out of 20 flips per search: v2 neuron 0/20 in all 4 searches; v1 neuron 1/20.

## 3. Is the effect split across near-equivalent v2 neurons?
- **Yes, but #67 still wins.** At budget 256, #67's concept has 10 members (3, 17, 67, 70, 75, 94, 109, 141, 231, 255). All 10 are Bonferroni-significant in 7 of 8 transitions, and 9 of 10 in het 5->6. At full width, 38 latents have r >= 0.5 with #67, and all 38 are significant in 7 of 8 transitions.
- #67 is the single best member everywhere. Summing the concept makes the p-value worse (paired t), for example wt 1->2: #67 1e-20, concept sum 6e-15. So the split does not make v2 NES pick different neurons for this effect.
- **v1 is the one that is split.** v1 #49 is not the first pick in any transition at budget 256; its round-1 rank is 2-112.
  - Each transition is won by a different top-wall or corner neuron (169, 232, 217, 130, 150, 176, 234).
  - #49's frame-level AUROC for "mouse at the odour corner" is only 0.69. The v1 neurons best at this are #668 (0.84) and #62 (0.82).
  - The "v1 found the bag repeatedly" impression came from the old published rows (pre-fix code, |tau| rule, whole habituation), not from the current method.

## 4. Family B (het vs wt) picks
- Weak and one-off: p-values (Welch t) between 3e-7 and 2e-4, and no neuron recurs across the 6 stages in either model.
- Declared month check: 0 of 12 v2 picks and 2 of 23 v1 picks are flagged (within-month permutation p > 0.05). The 2 flagged v1 picks are later-round picks whose plain p-value was not significant either.
- Descriptive (not a declared test): after stratifying by recording month, none of the 12 v2 picks reaches its Bonferroni level (2e-4 at budget 256, 3.9e-4 at budget 128). Their within-month permutation p-values are 5e-4 to 3e-3. Treat family B hits as unconfirmed.

## 5. Verdict (declared rule: concept-level agreement >= 6/8 at budget 256 on BOTH models, null <= 2 of 20 per search)
- **F1 concept-level NES fails.** It reaches 5/8 on v1 but 2/8 on v2, compared with 7/8 for plain NES on v2, and its null rate is slightly higher.
- **F3 does not make NESS usable on transitions.** Removing n_fg restores the #67 signal, but nothing is ever kept.
- **F2 pooled shared-effect NES is the recommended addition for the odour question.** One search per onset or removal, 72 pools, with a 4-of-4 replication rule. On v2 it gives #67 in every pooled search with a 0/20 null rate. On v1 it gives one replicated pick per family, but social and fear do not agree. F2 is not part of the K1 table, because it makes one pick per family rather than one per contrast.
- **Keep the plain neuron-level p-rule NES as the per-transition result.** On v2 it is already consistent (7/8 and 8/8).
- **Do not use n_fg as a NESS or NES covariate in paired designs.** It is post-treatment there.
