# ECI v2.23: are the do-pilot discoveries consistent, why not, and which rule keeps only consistent ones (2026-12-18)

Declared before scoring: scripts/eci/v2/v223_cons_prereg.md (commit c2c6e6e; amendment A1, pool-shared mice null, committed
before that null was computed). Code: scripts/eci/v2/v223_cons.py (compute, Slurm jobs 5822403 mice, 5822434 others,
5822468 shared null), v223_cons_report.py (job 5822474). Numbers: report.json (every profile), tables.md (every row,
every 128/256 and mean/bout-rate pair). Inputs: the v2.22 rule decisions (results/vision/eci_v222/rules, "shown" = drop
null, full cohort), v2.20 per-video caches, v2.21 row checks. Identity check: recomputed NES picks == the page's raw NES
rows in every search of every spec (0 mismatches).

"Partner" = frame-code Pearson r >= 0.5 on a 200,000-frame sample. A discovery is "isolated" when no partner is picked
in any other cell along any of: other budget, other method, sibling contrast, other readout (declared sibling groups:
mice onset transitions together, removal transitions together, het-vs-wt stages together; ants t=2 vs 6/8 batches
together, infested-vs-healthy t2 with t6; frog juveniles with tadpoles).

## 1. Short answer

- **Few discoveries are isolated, and only about half of those look like false positives.** On v2, 14 of 119 shown rows
  are isolated: mice 8 of 69, ants 3 of 31, frogs 1 of 7, tadpoles 2 of 12. Expected false picks on the v2 page
  under exchangeable nulls: about 1.9 NES picks for mean activation and bout rate (measured here, 20 null pages),
  plus 0.8 NES latency picks and at most 4.3 NESS picks (v2.21 nulls; the NESS figure is counted before the
  "kept only" rule, so it is an upper bound). Total: at most about 7. So isolated rows are roughly 2x chance.
  - Three isolated rows are weak and look false: NESS mice het vs wt stage 2 #29 (maxT p 0.05, half-split
    replication 0.67), NESS ants v3 2 vs 8 #95 (maxT p 0.06, replication 0.74), NESS frogs En1 #46 (maxT p 0.10,
    replication 0.71). All three are NESS, and none is backed by NES.
  - The other 11 are statistically strong (maxT p ≤ 0.01, replication ≥ 0.89) but specific to one readout or
    contrast. Six of them are latency rows, which already sit behind the exploratory toggle.
- **What the PI sees as inconsistency is mostly not false positives. It is near-ties.** Many neurons pass the test at
  once and NES reports only the single smallest p-value. Mean activation and bout rate measure almost the same thing,
  and the 128 and 256 searches share their first 128 neurons. In both cases the reported neuron changes when another
  neuron edges ahead by a few percent of t. Sections 2a to 2d give the numbers.
- **Recommended rule (declared criterion): C3, sibling replication.** A discovery stays only if the same neuron also
  passes round-1 Bonferroni with the same sign in at least one sibling contrast.
  - False discoveries: 0 kept on all 20 null pages for every spec, v1 and v2, under both the exchangeable null and the
    stricter pool-shared mice null. With 20 pages, the 95% upper bound on that rate is about 14% of pages.
  - Positive control: mice #67 is kept in all 7 of the 8 transitions where it is shown.
  - Kept (mean activation and bout rate, NES and NESS rows):

    | | mice | ants | frogs | tadpoles |
    |---|---|---|---|---|
    | v2 | 44 of 56 | 11 of 27 | 0 of 7 | 0 of 11 |
    | v1 | 48 of 63 | 8 of 24 | 0 of 4 | – |

## 2. Mechanism of each inconsistency type (v2 unless stated; mean activation and bout rate)

**a. 128 vs 256 neurons.** NES round 1 tests each neuron on its own. So the statistics of neurons 0-127 are identical
in the 128 and 256 searches, and the first pick can change for only two reasons: a neuron numbered 128-255 beats it, or
the stricter Bonferroni level (0.05/256 instead of 0.05/128) removes it.
- The first pick differs in 9 of 23 v2 mice search pairs and 5 of 8 v2 ants pairs; frogs and tadpoles have no
  differences. v1 mice: 21 of 26.
- In 8 of the 9 mice cases, and all 5 ants cases, the 256 pick is a neuron numbered 128 or higher.
  - Its |t| beats the 128 pick by a median of 10% (mice; maximum 25%) and 17% (ants).
  - The 128 pick still ranks 2nd to 7th at budget 256.
- Only 3 of the 9 mice pairs are partners (r ≥ 0.5). So when the pick changes, it usually moves to a different
  concept that is nearly tied, not to a duplicate.
- Bonferroni alone explains the other 2 mice cases: het vs wt stage 1 bout rate #32 (p 2.8e-4, above the 256 level
  of 1.95e-4) and stage 5 bout rate #8.
- In transitions, a median of 149 of 256 neurons pass Bonferroni. The relative gap between the top two |t| is a median
  of 8.6%.
- "Prefix neurons are coarser" is not needed to explain anything: the first 128 neurons do not lose their signal,
  they get outrun.

**b. NES vs NESS.**
- NESS rows agree with a NES pick (partner, same cell): mice 8 of 11, ants 8 of 10, frogs 0 of 1, tadpoles 0 of 3.
- The disagreeing rows are mice #29, #80, #229; ants #95, and #5 (infested vs healthy t6, mean activation, budget
  256, where NES picked #237); frogs #46; tadpoles #27 (both budgets) and #64. Every isolated NESS row is among them.
- Causes (v2.21):
  - NESS conditions on animal size (n_fg). With n_fg as a covariate, only 6 of 19 NES het-vs-wt rows stay significant.
  - NESS uses a normal reference distribution, which gives slightly too many false picks (4-8% per search instead of
    5% or less).
  - Its forward step can promote a neuron whose plain (marginal) effect is weak.
- Where both methods find something, they agree at concept level. Where only NESS finds something, it is usually
  the size covariate talking, or noise.

**c. Sibling contrasts.**
- Mice transitions, mean activation: #67 is the first pick in 7 of 8 transitions at 256 and 8 of 8 at 128. The
  exception is wt fear onset, where #203 wins with t 23.6 against #67's 21.3.
- Mice transitions, bout rate: #67 is still significant everywhere but ranks 1st to 39th, so the pick jumps among
  #40/#180, #203, #234, #17, #19 and #121.
  - #203 is a different concept: r with #67 is 0.17.
  - The pooled onset/removal search (v2.21 F2) picks #67 in 6 of 6.
- Mice het vs wt:
  - Every pick has the same sign in most other stages, with sibling t about 1-5. Example: #119 has t 3.4, 3.3, 3.7,
    2.8 and 5.0 in the other stages.
  - But it crosses Bonferroni in at most 1-2 of 5 siblings.
  - These are weak effects shared across stages. The neuron that crosses the threshold in a given stage is the one
    with the luckiest noise.
  - Under the pool-shared null this cross-stage agreement never appears (0 of 20 pages), so it is not a pool
    artifact of the permutation kind. Camera period and recording month are not tested by this null (v2.21: no v2
    genotype pick survives month stratification).
- Frogs vs tadpoles: no agreement. FoxP1 #122 has t 25.7 in juveniles and 1.2 in tadpoles. Both domains are
  confounded with recording session anyway.

**d. Readouts.**
- For k=16 sparse codes, mean activation and bout rate are nearly the same measurement.
  - Per video, over all videos, Pearson r(mean, bout rate) has a median of 0.84 across the first 256 v2 mice neurons
    (ants 0.89, frogs 0.83, tadpoles 0.83).
  - The round-1 t vectors over neurons correlate at r 0.92 (mice, range 0.77-0.95) and 0.91 (ants).
- Yet the two readouts pick the same neuron in only 8 of 20 mice searches (partner: 10 of 20). The mean-activation
  pick ranks 1st to 39th in the bout-rate search.
- This is the near-tie problem again, not two different findings.

**Stability (half-subsample selection, 100 per search).** NES picks are unstable at the level of single neurons.
- Mice transitions: the most common first pick wins only 50% of half-subsamples (median).
- Ants: 43%.
- Mice het vs wt: half-subsamples are empty 73% of the time, because the effects need the full sample to pass
  Bonferroni.
- Only very strong single effects are stable: frogs FoxP1 #122 (0.83), tadpoles En1 #9 (0.92).

## 3. Candidate rules (declared), kept rows and null false-keep rate

Kept counts are for mean activation and bout rate, NES and NESS rows. Null = mean kept per null page (20 pages), first
exchangeable, then pool-shared (mice only, amendment A1).

| rule | v2 mice | v2 ants | v2 frogs | v2 tad | v1 mice | v1 ants | v1 frogs | null v2 mice (exch / shared) | null worst other spec | #67 control (of 8) |
|---|---|---|---|---|---|---|---|---|---|---|
| K0 current page | 56 | 27 | 7 | 11 | 63 | 24 | 4 | 1.25 / 0.90 | 1.60 (v1 mice) | 7 |
| C1 both budgets | 39 | 14 | 6 | 8 | 14 | 12 | 2 | 0.90 / 0.40 | 0.70 | 7 |
| C2 mean and bout rate agree | 20 | 19 | 4 | 4 | 28 | 6 | 0 | 0.00 / 0.40 | 0.10 | 3 |
| **C3 sibling significant** | **44** | **11** | **0** | **0** | **48** | **8** | **0** | **0.00 / 0.00** | **0.00** | **7** |
| C4 stability ≥ 0.6 | 14 | 0 | 2 | 2 | 7 | 0 | 2 | 0.00 / 0.00 | 0.00 | 4 |
| C4c stability, partner level | 24 | 2 | 2 | 2 | 10 | 1 | 2 | 0.00 / 0.00 | 0.00 | 5 |
| C5 C4 and (C2 or C3) | 14 | 0 | 2 | 2 | 7 | 0 | 0 | 0.00 / 0.00 | 0.00 | 4 |
| C6 bootstrap ≥ 0.5 | 26 | 10 | 2 | 4 | 17 | 2 | 2 | 0.30 / n.a. | 0.70 | 6 |

How the declared criterion applies (null ≤ 0.25 kept per page in every spec, #67 kept in ≥ 6 of 8, then most kept):
- C1 and C6 fail on null false keeps. Agreement between budgets is not independent evidence, because the two searches
  share their data.
- C2 fails the pool-shared null (0.40) and the control (3 of 8).
- C4, C4c and C5 fail the control (4-5 of 8). Half-samples lose the power to separate #67 from its near-ties.
- **C3 is the only rule that passes.**

## 4. Recommendation and honest trade-offs

Adopt **C3 (sibling replication)**: show a discovery as "replicated" only if the same neuron passes round-1 Bonferroni
with the same sign in at least one declared sibling contrast. Show the rest as "single-contrast, not replicated" rather
than deleting them.

What C3 gets right:
- It never fired on 20 null pages per spec, under either null.
- It keeps the odour effect.
- It removes all 3 weak isolated NESS rows, plus the het-vs-wt picks that cross the threshold only once: v2 mice
  #32, #238, #80, #229, #29, and #122 / #8 at budget 256.

What it cannot do, or could wrongly drop:
1. **Mice transitions: it is vacuous.** 32 of 32 rows pass, because about 150 of 256 neurons change in every
   transition. It does not fix the arbitrariness of which near-tied neuron gets named. For that, keep the pooled
   onset/removal headline, and show each transition pick with its "k of m changed" count (v2.22 R6) and its partner
   set.
2. **Real effects specific to one contrast are dropped**: a genotype effect present at only one stage, a juvenile-only
   frog effect, or anything in a contrast without a sibling (ants v2 1 vs 2, infested vs healthy t2+6, every frog and
   tadpole row, including the strong FoxP1 #122 with t 25.7).
3. **Siblings that share a confound replicate the confound.** The 11 kept ants rows are infested-vs-healthy t2 / t6,
   and both share the colony / recording-day confound. C3 is about consistency, not causal validity. Keep the
   "confounded" banners.
4. **It depends on the Bonferroni level of the sibling search.** Example: v2 mice #122 at stage 6 passes at budget 128
   but fails at budget 256.
5. **Limits of the evidence.** The null used 20 pages, with 50 subsamples in the null against 100 on real data, and
   evaluated mean activation and bout rate only. Latency stays exploratory and was not evaluated.

Not recommended as the main rule, but worth adding as display:
- A partner-level label ("#67 and 8 partners"). In 2a, 6 of 9 budget switches and 10 of 20 readout disagreements are
  to non-partners, so partner grouping alone would not make picks agree.
- Reporting at most one readout as primary (mean activation), since bout rate carries the same information (r 0.84)
  and only adds near-tie flips.
