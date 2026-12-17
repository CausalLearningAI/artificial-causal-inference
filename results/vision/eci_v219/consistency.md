# v2.19 consistency (C1-C4), v1 vs frozen v2

Mice: 8 phase transitions (36 pools each), NES round-1 rule; ants: round-1 t of the treatment contrasts. Budget 256 = primary (same Bonferroni divisor for both); full = 1024 (v1) / 4096 (v2).

## mice, outcome mean

### budget 256

| metric | v1 | v2 | v2 - v1 [95% CI] |
|---|---|---|---|
| C1 pick significant same sign in matched contrast (rate; n pairs v1 20, v2 28) | 0.950 | 0.857 | |
| C1 pick in matched contrast's NES top 5 (rate) | 0.800 | 0.500 | |
| C2 day split: first pick replicates (of 4 transitions) | 4/4 | 4/4 | |
| C2 day split: top-10 replication rate (mean of 4 transitions) PRIMARY | 0.875 | 0.950 | +0.075 [+0.025, +0.100] |
| C2 day split: Spearman of t, other-day vs annotated-day pools (mean) | 0.901 | 0.951 | |
| C3 bootstrap first-pick stability (mean of 8) PRIMARY | 0.894 | 0.607 | -0.288 [-0.440, -0.118] |
| C3 bootstrap top-5 Jaccard (mean of 8) | 0.747 | 0.702 | |
| C4 Spearman of t between matched contrasts (mean of 8 pairs) | 0.875 | 0.923 | |

per-transition C3 pick stability: wt_1to2: v1 0.71 (#[123]) / v2 0.90 (#[50]); wt_2to3: v1 0.99 (#[123]) / v2 0.56 (#[66]); wt_4to5: v1 1.00 (#[123]) / v2 0.65 (#[66]); wt_5to6: v1 0.98 (#[123]) / v2 0.48 (#[66]); het_1to2: v1 0.97 (#[49]) / v2 0.72 (#[50]); het_2to3: v1 0.74 (#[49]) / v2 0.73 (#[73]); het_4to5: v1 1.00 (#[123]) / v2 0.63 (#[14]); het_5to6: v1 0.76 (#[49]) / v2 0.19 (#[40])

### budget full

| metric | v1 | v2 | v2 - v1 [95% CI] |
|---|---|---|---|
| C1 pick significant same sign in matched contrast (rate; n pairs v1 22, v2 26) | 0.864 | 0.769 | |
| C1 pick in matched contrast's NES top 5 (rate) | 0.636 | 0.423 | |
| C2 day split: first pick replicates (of 4 transitions) | 4/4 | 4/4 | |
| C2 day split: top-10 replication rate (mean of 4 transitions) PRIMARY | 0.875 | 0.950 | +0.075 [+0.025, +0.100] |
| C2 day split: Spearman of t, other-day vs annotated-day pools (mean) | 0.889 | 0.842 | |
| C3 bootstrap first-pick stability (mean of 8) PRIMARY | 0.900 | 0.641 | -0.259 [-0.420, -0.067] |
| C3 bootstrap top-5 Jaccard (mean of 8) | 0.753 | 0.663 | |
| C4 Spearman of t between matched contrasts (mean of 8 pairs) | 0.859 | 0.771 | |

per-transition C3 pick stability: wt_1to2: v1 0.69 (#[123]) / v2 0.91 (#[50]); wt_2to3: v1 0.99 (#[123]) / v2 0.53 (#[66]); wt_4to5: v1 1.00 (#[123]) / v2 0.65 (#[66]); wt_5to6: v1 0.98 (#[123]) / v2 0.53 (#[14]); het_1to2: v1 0.96 (#[49]) / v2 0.73 (#[50]); het_2to3: v1 0.70 (#[49]) / v2 0.80 (#[73]); het_4to5: v1 1.00 (#[123]) / v2 0.63 (#[14]); het_5to6: v1 0.89 (#[49]) / v2 0.36 (#[73])

## mice, outcome bouts

### budget 256

| metric | v1 | v2 | v2 - v1 [95% CI] |
|---|---|---|---|
| C1 pick significant same sign in matched contrast (rate; n pairs v1 16, v2 16) | 1.000 | 1.000 | |
| C1 pick in matched contrast's NES top 5 (rate) | 0.500 | 0.625 | |
| C2 day split: first pick replicates (of 4 transitions) | 4/4 | 4/4 | |
| C2 day split: top-10 replication rate (mean of 4 transitions) PRIMARY | 0.875 | 1.000 | +0.125 [+0.050, +0.200] |
| C2 day split: Spearman of t, other-day vs annotated-day pools (mean) | 0.864 | 0.924 | |
| C3 bootstrap first-pick stability (mean of 8) PRIMARY | 0.616 | 0.735 | +0.119 [-0.084, +0.326] |
| C3 bootstrap top-5 Jaccard (mean of 8) | 0.616 | 0.651 | |
| C4 Spearman of t between matched contrasts (mean of 8 pairs) | 0.892 | 0.870 | |

per-transition C3 pick stability: wt_1to2: v1 0.50 (#[169]) / v2 0.59 (#[17]); wt_2to3: v1 0.89 (#[17]) / v2 0.96 (#[24]); wt_4to5: v1 0.30 (#[17]) / v2 0.47 (#[211]); wt_5to6: v1 0.81 (#[234]) / v2 0.41 (#[211]); het_1to2: v1 0.84 (#[40]) / v2 1.00 (#[24]); het_2to3: v1 0.40 (#[150]) / v2 0.98 (#[24]); het_4to5: v1 0.32 (#[71]) / v2 0.80 (#[255]); het_5to6: v1 0.87 (#[234]) / v2 0.68 (#[91])

### budget full

| metric | v1 | v2 | v2 - v1 [95% CI] |
|---|---|---|---|
| C1 pick significant same sign in matched contrast (rate; n pairs v1 16, v2 16) | 0.938 | 1.000 | |
| C1 pick in matched contrast's NES top 5 (rate) | 0.500 | 0.250 | |
| C2 day split: first pick replicates (of 4 transitions) | 4/4 | 4/4 | |
| C2 day split: top-10 replication rate (mean of 4 transitions) PRIMARY | 1.000 | 1.000 | +0.000 [+0.000, +0.000] |
| C2 day split: Spearman of t, other-day vs annotated-day pools (mean) | 0.878 | 0.878 | |
| C3 bootstrap first-pick stability (mean of 8) PRIMARY | 0.574 | 0.396 | -0.178 [-0.327, -0.035] |
| C3 bootstrap top-5 Jaccard (mean of 8) | 0.567 | 0.530 | |
| C4 Spearman of t between matched contrasts (mean of 8 pairs) | 0.875 | 0.795 | |

per-transition C3 pick stability: wt_1to2: v1 0.37 (#[800]) / v2 0.54 (#[17]); wt_2to3: v1 0.65 (#[17]) / v2 0.38 (#[24]); wt_4to5: v1 0.38 (#[815]) / v2 0.27 (#[2150]); wt_5to6: v1 0.44 (#[234]) / v2 0.18 (#[1537]); het_1to2: v1 0.88 (#[800]) / v2 0.59 (#[24]); het_2to3: v1 0.52 (#[673]) / v2 0.55 (#[24]); het_4to5: v1 0.85 (#[526]) / v2 0.28 (#[255]); het_5to6: v1 0.51 (#[234]) / v2 0.37 (#[271])

## ants, outcome mean (treatment t=2 vs 6 in v3 / v4 / v4_infested)

| metric | budget | v1 | v2 |
|---|---|---|---|
| spearman_v3_2_vs_6__v4_2_vs_6 | 256 | 0.168 | 0.320 |
| spearman_v3_2_vs_6__v4_infested_2_vs_6 | 256 | -0.088 | -0.300 |
| spearman_v4_2_vs_6__v4_infested_2_vs_6 | 256 | -0.094 | -0.236 |
| top10_v3_2_vs_6_in_v4_2_vs_6 | 256 | 0.100 | 0.000 |
| top10_v3_2_vs_6_in_v4_infested_2_vs_6 | 256 | 0.000 | 0.000 |
| top10_v4_2_vs_6_in_v3_2_vs_6 | 256 | 0.100 | 0.100 |
| top10_v4_2_vs_6_in_v4_infested_2_vs_6 | 256 | 0.000 | 0.000 |
| top10_v4_infested_2_vs_6_in_v3_2_vs_6 | 256 | 0.000 | 0.000 |
| top10_v4_infested_2_vs_6_in_v4_2_vs_6 | 256 | 0.000 | 0.000 |
| round-1 Bonferroni hits | 256 | {'v3_2_vs_6': 0, 'v4_2_vs_6': 0, 'v4_infested_2_vs_6': 0, 'v2_1_vs_2': 0} | {'v3_2_vs_6': 0, 'v4_2_vs_6': 0, 'v4_infested_2_vs_6': 0, 'v2_1_vs_2': 0} |
| spearman_v3_2_vs_6__v4_2_vs_6 | full | 0.119 | 0.163 |
| spearman_v3_2_vs_6__v4_infested_2_vs_6 | full | -0.015 | -0.073 |
| spearman_v4_2_vs_6__v4_infested_2_vs_6 | full | -0.008 | -0.105 |
| top10_v3_2_vs_6_in_v4_2_vs_6 | full | 0.000 | 0.000 |
| top10_v3_2_vs_6_in_v4_infested_2_vs_6 | full | 0.000 | 0.000 |
| top10_v4_2_vs_6_in_v3_2_vs_6 | full | 0.000 | 0.000 |
| top10_v4_2_vs_6_in_v4_infested_2_vs_6 | full | 0.000 | 0.000 |
| top10_v4_infested_2_vs_6_in_v3_2_vs_6 | full | 0.000 | 0.000 |
| top10_v4_infested_2_vs_6_in_v4_2_vs_6 | full | 0.000 | 0.000 |
| round-1 Bonferroni hits | full | {'v3_2_vs_6': 0, 'v4_2_vs_6': 0, 'v4_infested_2_vs_6': 0, 'v2_1_vs_2': 0} | {'v3_2_vs_6': 0, 'v4_2_vs_6': 0, 'v4_infested_2_vs_6': 0, 'v2_1_vs_2': 0} |

## ants, outcome bouts (treatment t=2 vs 6 in v3 / v4 / v4_infested)

| metric | budget | v1 | v2 |
|---|---|---|---|
| spearman_v3_2_vs_6__v4_2_vs_6 | 256 | 0.020 | 0.281 |
| spearman_v3_2_vs_6__v4_infested_2_vs_6 | 256 | 0.096 | -0.162 |
| spearman_v4_2_vs_6__v4_infested_2_vs_6 | 256 | -0.004 | -0.246 |
| top10_v3_2_vs_6_in_v4_2_vs_6 | 256 | 0.000 | 0.000 |
| top10_v3_2_vs_6_in_v4_infested_2_vs_6 | 256 | 0.000 | 0.000 |
| top10_v4_2_vs_6_in_v3_2_vs_6 | 256 | 0.000 | 0.000 |
| top10_v4_2_vs_6_in_v4_infested_2_vs_6 | 256 | 0.000 | 0.000 |
| top10_v4_infested_2_vs_6_in_v3_2_vs_6 | 256 | 0.000 | 0.000 |
| top10_v4_infested_2_vs_6_in_v4_2_vs_6 | 256 | 0.000 | 0.000 |
| round-1 Bonferroni hits | 256 | {'v3_2_vs_6': 0, 'v4_2_vs_6': 0, 'v4_infested_2_vs_6': 0, 'v2_1_vs_2': 0} | {'v3_2_vs_6': 0, 'v4_2_vs_6': 0, 'v4_infested_2_vs_6': 0, 'v2_1_vs_2': 0} |
| spearman_v3_2_vs_6__v4_2_vs_6 | full | 0.072 | 0.212 |
| spearman_v3_2_vs_6__v4_infested_2_vs_6 | full | 0.062 | -0.074 |
| spearman_v4_2_vs_6__v4_infested_2_vs_6 | full | -0.029 | -0.117 |
| top10_v3_2_vs_6_in_v4_2_vs_6 | full | 0.000 | 0.000 |
| top10_v3_2_vs_6_in_v4_infested_2_vs_6 | full | 0.000 | 0.000 |
| top10_v4_2_vs_6_in_v3_2_vs_6 | full | 0.000 | 0.000 |
| top10_v4_2_vs_6_in_v4_infested_2_vs_6 | full | 0.000 | 0.000 |
| top10_v4_infested_2_vs_6_in_v3_2_vs_6 | full | 0.000 | 0.000 |
| top10_v4_infested_2_vs_6_in_v4_2_vs_6 | full | 0.000 | 0.000 |
| round-1 Bonferroni hits | full | {'v3_2_vs_6': 0, 'v4_2_vs_6': 0, 'v4_infested_2_vs_6': 0, 'v2_1_vs_2': 0} | {'v3_2_vs_6': 0, 'v4_2_vs_6': 0, 'v4_infested_2_vs_6': 0, 'v2_1_vs_2': 0} |
