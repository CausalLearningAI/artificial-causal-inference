# ECI v2.23 declaration: consistency of the do-pilot discoveries, and a rule to report only consistent ones

Written 2026-12-18, BEFORE any v2.23 number is computed. Post hoc with respect to the v2.21 / v2.22 reviews
(results/vision/eci_v221/*.md, scripts/eci/v2/v222_prereg.md) and the PI's complaint that v2.22 discoveries are
inconsistent across budgets (128 / 256), methods (NES / NESS), similar contrasts and readouts. Analysis only: no page
code changes here.

Inputs (unchanged): the v2.22 rule decisions results/vision/eci_v222/rules/<spec>.json (a row is "shown" iff drop is
null; v1 mice: full cohort only, line / sex subsets excluded), the v2.20 per-video caches (via scripts/eci/v2/v221_null.py
setup / data_a / data_b, window 'full' = last 15 min of habituation), the NES page function (src/eci/nes.py, select='p',
Bonferroni 0.05, no nuisance), v2.21 row checks (results/vision/eci_v221/null/rows_*.csv) and v2.21 null counts.
Specs: v2f_mice, v2f_ants, v2f_frogs, v2f_tad (frozen v2) and v1_mice, v1_ants30, v1_frogs (v1, for comparison).

## 1. Definitions

D1 discovery = a shown row (spec, method, contrast, readout, budget, neuron).
D2 partner neurons: j ~ j' iff j == j' or frame-code Pearson r(j, j') >= 0.5, r on a 200,000-frame random sample of the
   model's domain (codes_max; mice: the v2.21 sample BEE/eci_codes/v221/frames_<m>.npz), first 256 latents.
D3 axes of a discovery (search cell = contrast x readout x budget x method):
   budget  : same method, contrast, readout, the other budget.
   method  : same contrast, readout, budget, the other method (NES <-> NESS). Not available for mice transitions
             (NESS not shown there).
   sibling : same method, readout, budget, a sibling contrast. Sibling groups (declared):
             mice transitions: same event type (onset = 1->2, 4->5; removal = 2->3, 5->6), the other 3 of {wt, het} x
             {social, fear}; mice het vs wt: the other 5 stages; ants: {v3 2v6, v4 2v6, v4_infested 2v6, v3 2v8};
             ants {infested vs healthy t2, t6}; frogs juvenile <-> tadpole for the same genotype contrast (same
             dictionary s3001; v2 only). No sibling (not evaluable): ants v2 1v2, infested vs healthy t2+6, v1 frogs.
   readout : same method, contrast, budget, another readout (mean activation, bout rate, latency).
D4 pick-level match on an axis: some shown discovery in that cell has a partner neuron (D2).
   significance-level match: the exact neuron passes round-1 Bonferroni (0.05 / tested) with the same sign in that cell
   (NES round-1 statistic; for the budget axis only when the neuron is inside the other budget).
D5 isolated = no pick-level match on any available axis.

## 2. Measurements (descriptive)

M1 consistency profile of every shown v2 (and v1) discovery; counts isolated / consistent per domain; for isolated:
   v2.21 maxT p, permutation p, half-split replication, effect size, activity (joined from rows_*.csv).
M2 expected false discoveries on the page: exchangeable null pages (Section 3), NES mean + bout rate, R1 + R2 applied;
   NESS from v2.21 null_counts.csv (free / sign-flip null, expected column, shown searches). Compared with the observed
   isolated count.
M3 mechanisms: (a) 128 vs 256: for every NES search pair, first picks, whether the 256 pick is >= 128, rank of the 128
   pick in the 256 round-1 p order, |t| gap between the top two at 256, picks whose round-1 p lies between 0.05/256 and
   0.05/128; (b) NES vs NESS: agreement at neuron and partner level, NESS covariate / rule effects from v2.21;
   (c) siblings: round-1 t of each pick in its siblings; (d) readouts: per-video Pearson r(mean, bout rate) of each shown
   neuron over all videos, and the correlation over neurons of the round-1 t vectors of mean vs bout rate per search.
M4 selection stability per search: NES on 100 random half-subsamples (floor(n/2) units; two-sample: half of each arm;
   paired: half of the pools) and on 100 bootstrap resamples; a subsample pick counts if its round-1 marginal p in that
   subsample passes that subsample's Bonferroni level (R2) and the neuron passes R1. Frequencies per neuron, neuron-level
   and partner-level (any partner picked).

## 3. Candidate rules (evaluated on mean activation and bout rate; latency stays exploratory)

K0 current page (v2.22 shown rows).
C1 budget agreement: pick-level match at the other budget.
C2 readout agreement: pick-level match between mean activation and bout rate.
C3 sibling significance: significance-level match in >= 1 sibling contrast (contrasts with no sibling cannot pass).
C4 stability selection (Meinshausen-Buehlmann): half-subsample selection frequency of the neuron >= 0.6.
   Error bound per search E[V] <= q^2 / ((2*0.6 - 1) * p), q = mean picks per subsample, p = neurons tested.
C4c partner-level stability >= 0.6.
C5 C4 and (C2 or C3).
C6 bootstrap selection frequency >= 0.5.
NESS rows under any rule: kept only if a NES discovery of the same cell is kept by the rule and is a partner (method
agreement), since NESS is too slow (3 s per run) for subsample nulls.

Null (exchangeable): 20 null pages per spec. A null page permutes each contrast once (two-sample: arm labels permuted
across units; paired: each pool's change sign-flipped at random), the same permutation shared by both readouts and
budgets of that contrast; contrasts permuted independently (frogs / tadpoles juvenile-tadpole siblings: rep r of each).
NES with page settings; R1 + R2; C4 in the null with 50 subsamples (real data: 100). Reported per rule: kept per real
page, mean kept per null page, share of null pages with >= 1 kept.

Recommendation criterion (declared): among C1-C6, the rule with the most kept v2 discoveries summed over domains,
subject to (i) mean kept per null page <= 0.25 in every spec (v1 and v2), (ii) the v2 mice odour positive control
(#67, NES mean activation budget 256 transitions) kept in >= 6 of 8 transitions. Ties -> the simpler rule. The ants /
frogs / tadpole confounds (v2.21) are untouched by any rule here: an exchangeable null cannot see them.

## Amendment A1 (2026-12-18, written AFTER the exchangeable-null results, BEFORE the shared null below is computed)
Reason: in mice the sibling contrasts share pools (het vs wt: the same 72 pools at all 6 stages; transitions: the same
36 pools of a genotype in 1->2, 2->3, 4->5, 5->6). Independent permutations per contrast break any pool-level
idiosyncrasy (camera period, body size, a "weird" pool) that persists across stages, so the exchangeable null of
Section 3 is too lenient for C3 (sibling) and C5 in mice. Added null (mice v1 and v2 only): 20 pool-shared null pages,
genotype labels permuted once over pools and applied to all 6 stages; each pool's sign flip drawn once per genotype and
applied to all 4 transitions of that genotype; shared across readouts and budgets as before. Criterion (i) of Section 3
must also hold under this null for mice. No other change.
