# v2.19 amendment A1: NES pick rule |tau| (runners) vs smallest p (scale-free), and concept-level stability

Mice, 8 phase transitions; C1 on the first pick only (matched contrasts: other genotype, other odour); C2 = select on 48 other-day pools, test on 24 annotated-day pools (same sign, p < 0.05), 4 transitions; C3 = 500 pool resamples per transition. Diffs = v2 - v1 with 95% bootstrap CI over transitions.

## mean, budget 256

| rule | metric | v1 | v2 | v2 - v1 [95% CI] |
|---|---|---|---|---|
| tau | C1 first pick sig. same sign in matched contrast (rate, 16 pairs) | 0.938 | 0.812 | |
| tau | C1 first pick in matched contrast's top 5 (rate) | 0.812 | 0.625 | |
| tau | C2 day-split top-10 replication | 0.875 | 0.950 | +0.075 [+0.025, +0.100] |
| tau | C2 day-split first pick replicates | 1.000 | 1.000 | +0.000 [+0.000, +0.000] |
| tau | C3 first-pick stability | 0.894 | 0.607 | -0.288 [-0.441, -0.113] |
| tau | C3 concept-level stability (r >= 0.8) | 0.894 | 0.678 | -0.216 [-0.366, -0.049] |
| tau | first picks | {'wt_1to2': [123], 'wt_2to3': [123], 'wt_4to5': [123], 'wt_5to6': [123], 'het_1to2': [49], 'het_2to3': [49], 'het_4to5': [123], 'het_5to6': [49]} | {'wt_1to2': [50], 'wt_2to3': [66], 'wt_4to5': [66], 'wt_5to6': [66], 'het_1to2': [50], 'het_2to3': [73], 'het_4to5': [14], 'het_5to6': [40]} | |
| p | C1 first pick sig. same sign in matched contrast (rate, 16 pairs) | 0.938 | 1.000 | |
| p | C1 first pick in matched contrast's top 5 (rate) | 0.312 | 0.875 | |
| p | C2 day-split top-10 replication | 1.000 | 1.000 | +0.000 [+0.000, +0.000] |
| p | C2 day-split first pick replicates | 1.000 | 1.000 | +0.000 [+0.000, +0.000] |
| p | C3 first-pick stability | 0.428 | 0.664 | +0.236 [+0.023, +0.415] |
| p | C3 concept-level stability (r >= 0.8) | 0.629 | 0.856 | +0.227 [+0.066, +0.383] |
| p | first picks | {'wt_1to2': [169], 'wt_2to3': [232], 'wt_4to5': [217], 'wt_5to6': [130], 'het_1to2': [169], 'het_2to3': [150], 'het_4to5': [176], 'het_5to6': [234]} | {'wt_1to2': [67], 'wt_2to3': [67], 'wt_4to5': [203], 'wt_5to6': [67], 'het_1to2': [67], 'het_2to3': [67], 'het_4to5': [67], 'het_5to6': [67]} | |

## mean, budget full

| rule | metric | v1 | v2 | v2 - v1 [95% CI] |
|---|---|---|---|---|
| tau | C1 first pick sig. same sign in matched contrast (rate, 16 pairs) | 0.938 | 0.688 | |
| tau | C1 first pick in matched contrast's top 5 (rate) | 0.875 | 0.500 | |
| tau | C2 day-split top-10 replication | 0.875 | 0.950 | +0.075 [+0.025, +0.100] |
| tau | C2 day-split first pick replicates | 1.000 | 1.000 | +0.000 [+0.000, +0.000] |
| tau | C3 first-pick stability | 0.900 | 0.645 | -0.255 [-0.421, -0.074] |
| tau | C3 concept-level stability (r >= 0.8) | 0.901 | 0.700 | -0.200 [-0.345, -0.043] |
| tau | first picks | {'wt_1to2': [123], 'wt_2to3': [123], 'wt_4to5': [123], 'wt_5to6': [123], 'het_1to2': [49], 'het_2to3': [49], 'het_4to5': [123], 'het_5to6': [49]} | {'wt_1to2': [50], 'wt_2to3': [66], 'wt_4to5': [66], 'wt_5to6': [14], 'het_1to2': [50], 'het_2to3': [73], 'het_4to5': [14], 'het_5to6': [73]} | |
| p | C1 first pick sig. same sign in matched contrast (rate, 16 pairs) | 1.000 | 1.000 | |
| p | C1 first pick in matched contrast's top 5 (rate) | 0.562 | 0.562 | |
| p | C2 day-split top-10 replication | 1.000 | 1.000 | +0.000 [+0.000, +0.000] |
| p | C2 day-split first pick replicates | 1.000 | 1.000 | +0.000 [+0.000, +0.000] |
| p | C3 first-pick stability | 0.405 | 0.234 | -0.171 [-0.360, +0.009] |
| p | C3 concept-level stability (r >= 0.8) | 0.621 | 0.859 | +0.238 [+0.074, +0.413] |
| p | first picks | {'wt_1to2': [662], 'wt_2to3': [394], 'wt_4to5': [514], 'wt_5to6': [662], 'het_1to2': [662], 'het_2to3': [662], 'het_4to5': [662], 'het_5to6': [234]} | {'wt_1to2': [67], 'wt_2to3': [1379], 'wt_4to5': [203], 'wt_5to6': [67], 'het_1to2': [67], 'het_2to3': [2814], 'het_4to5': [67], 'het_5to6': [67]} | |

## bouts, budget 256

| rule | metric | v1 | v2 | v2 - v1 [95% CI] |
|---|---|---|---|---|
| tau | C1 first pick sig. same sign in matched contrast (rate, 16 pairs) | 1.000 | 1.000 | |
| tau | C1 first pick in matched contrast's top 5 (rate) | 0.500 | 0.625 | |
| tau | C2 day-split top-10 replication | 0.875 | 1.000 | +0.125 [+0.050, +0.200] |
| tau | C2 day-split first pick replicates | 1.000 | 1.000 | +0.000 [+0.000, +0.000] |
| tau | C3 first-pick stability | 0.619 | 0.746 | +0.127 [-0.070, +0.318] |
| tau | C3 concept-level stability (r >= 0.8) | 0.743 | 0.857 | +0.114 [-0.051, +0.266] |
| tau | first picks | {'wt_1to2': [169], 'wt_2to3': [17], 'wt_4to5': [17], 'wt_5to6': [234], 'het_1to2': [40], 'het_2to3': [150], 'het_4to5': [71], 'het_5to6': [234]} | {'wt_1to2': [17], 'wt_2to3': [24], 'wt_4to5': [211], 'wt_5to6': [211], 'het_1to2': [24], 'het_2to3': [24], 'het_4to5': [255], 'het_5to6': [91]} | |
| p | C1 first pick sig. same sign in matched contrast (rate, 16 pairs) | 1.000 | 1.000 | |
| p | C1 first pick in matched contrast's top 5 (rate) | 0.375 | 0.625 | |
| p | C2 day-split top-10 replication | 0.950 | 1.000 | +0.050 [+0.000, +0.150] |
| p | C2 day-split first pick replicates | 1.000 | 1.000 | +0.000 [+0.000, +0.000] |
| p | C3 first-pick stability | 0.461 | 0.538 | +0.077 [-0.039, +0.205] |
| p | C3 concept-level stability (r >= 0.8) | 0.588 | 0.983 | +0.395 [+0.290, +0.498] |
| p | first picks | {'wt_1to2': [49], 'wt_2to3': [150], 'wt_4to5': [244], 'wt_5to6': [234], 'het_1to2': [53], 'het_2to3': [223], 'het_4to5': [225], 'het_5to6': [234]} | {'wt_1to2': [234], 'wt_2to3': [203], 'wt_4to5': [203], 'wt_5to6': [67], 'het_1to2': [180], 'het_2to3': [203], 'het_4to5': [203], 'het_5to6': [67]} | |

## bouts, budget full

| rule | metric | v1 | v2 | v2 - v1 [95% CI] |
|---|---|---|---|---|
| tau | C1 first pick sig. same sign in matched contrast (rate, 16 pairs) | 0.938 | 1.000 | |
| tau | C1 first pick in matched contrast's top 5 (rate) | 0.500 | 0.250 | |
| tau | C2 day-split top-10 replication | 1.000 | 1.000 | +0.000 [+0.000, +0.000] |
| tau | C2 day-split first pick replicates | 1.000 | 1.000 | +0.000 [+0.000, +0.000] |
| tau | C3 first-pick stability | 0.569 | 0.390 | -0.179 [-0.327, -0.036] |
| tau | C3 concept-level stability (r >= 0.8) | 0.659 | 0.763 | +0.104 [-0.011, +0.234] |
| tau | first picks | {'wt_1to2': [800], 'wt_2to3': [17], 'wt_4to5': [815], 'wt_5to6': [234], 'het_1to2': [800], 'het_2to3': [673], 'het_4to5': [526], 'het_5to6': [234]} | {'wt_1to2': [17], 'wt_2to3': [24], 'wt_4to5': [2150], 'wt_5to6': [1537], 'het_1to2': [24], 'het_2to3': [24], 'het_4to5': [255], 'het_5to6': [271]} | |
| p | C1 first pick sig. same sign in matched contrast (rate, 16 pairs) | 1.000 | 1.000 | |
| p | C1 first pick in matched contrast's top 5 (rate) | 0.188 | 0.438 | |
| p | C2 day-split top-10 replication | 1.000 | 1.000 | +0.000 [+0.000, +0.000] |
| p | C2 day-split first pick replicates | 1.000 | 1.000 | +0.000 [+0.000, +0.000] |
| p | C3 first-pick stability | 0.343 | 0.254 | -0.089 [-0.254, +0.049] |
| p | C3 concept-level stability (r >= 0.8) | 0.452 | 0.842 | +0.390 [+0.246, +0.536] |
| p | first picks | {'wt_1to2': [662], 'wt_2to3': [394], 'wt_4to5': [448], 'wt_5to6': [665], 'het_1to2': [662], 'het_2to3': [223], 'het_4to5': [991], 'het_5to6': [234]} | {'wt_1to2': [784], 'wt_2to3': [1379], 'wt_4to5': [1102], 'wt_5to6': [3518], 'het_1to2': [694], 'het_2to3': [2368], 'het_4to5': [3939], 'het_5to6': [2368]} | |
