# NES discoveries per neuron budget (primary setting: frame max, per-video mean or bout rate, t-test, Bonferroni 0.05, greedy rounds)

cell = n selected (n significant in round 1) [selected neurons]; stop reason of the last prefix in the notes

## mice, outcome mean

### v1 (fg448al, 1024)

| contrast | p128 | p256 | p1024 |
|---|---|---|---|
| A_wt_1to2 | 2 (56) [123, 49] | 2 (110) [123, 49] | 3 (342) [123, 47, 209] |
| A_wt_2to3 | 1 (81) [123] | 1 (151) [123] | 1 (457) [123] |
| A_wt_4to5 | 1 (90) [123] | 1 (159) [123] | 1 (509) [123] |
| A_wt_5to6 | 2 (59) [123, 49] | 2 (98) [123, 49] | 2 (235) [123, 234] |
| A_het_1to2 | 1 (72) [49] | 1 (127) [49] | 1 (390) [49] |
| A_het_2to3 | 1 (74) [49] | 1 (132) [49] | 1 (411) [49] |
| A_het_4to5 | 1 (78) [123] | 1 (135) [123] | 1 (447) [123] |
| A_het_5to6 | 1 (21) [49] | 1 (37) [49] | 1 (96) [49] |

- A_wt_1to2 p128: stop = round 3: no overlap on conditioning column 1 (1 pools with change <= 0, 35 with change >= 0, < 3 on a side of 0)
- A_wt_1to2 p256: stop = round 3: no overlap on conditioning column 1 (1 pools with change <= 0, 35 with change >= 0, < 3 on a side of 0)
- A_wt_1to2 p1024: stop = 
- A_wt_2to3 p128: stop = round 2: no overlap on conditioning column 0 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_wt_2to3 p256: stop = round 2: no overlap on conditioning column 0 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_wt_2to3 p1024: stop = round 2: no overlap on conditioning column 0 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_wt_4to5 p128: stop = round 2: no overlap on conditioning column 0 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_4to5 p256: stop = round 2: no overlap on conditioning column 0 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_4to5 p1024: stop = round 2: no overlap on conditioning column 0 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_5to6 p128: stop = round 3: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_wt_5to6 p256: stop = round 3: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_wt_5to6 p1024: stop = 
- A_het_1to2 p128: stop = round 2: no overlap on conditioning column 0 (1 pools with change <= 0, 35 with change >= 0, < 3 on a side of 0)
- A_het_1to2 p256: stop = round 2: no overlap on conditioning column 0 (1 pools with change <= 0, 35 with change >= 0, < 3 on a side of 0)
- A_het_1to2 p1024: stop = round 2: no overlap on conditioning column 0 (1 pools with change <= 0, 35 with change >= 0, < 3 on a side of 0)
- A_het_2to3 p128: stop = round 2: no overlap on conditioning column 0 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_het_2to3 p256: stop = round 2: no overlap on conditioning column 0 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_het_2to3 p1024: stop = round 2: no overlap on conditioning column 0 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_het_4to5 p128: stop = round 2: no overlap on conditioning column 0 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_4to5 p256: stop = round 2: no overlap on conditioning column 0 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_4to5 p1024: stop = round 2: no overlap on conditioning column 0 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_5to6 p128: stop = round 2: no overlap on conditioning column 0 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_het_5to6 p256: stop = round 2: no overlap on conditioning column 0 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_het_5to6 p1024: stop = round 2: no overlap on conditioning column 0 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)

### v2.0 smooth (2048)

| contrast | p128 | p512 | p2048 |
|---|---|---|---|
| A_wt_1to2 | 1 (64) [9] | 1 (202) [259] | 1 (513) [259] |
| A_wt_2to3 | 1 (57) [123] | 1 (162) [315] | 1 (350) [315] |
| A_wt_4to5 | 1 (36) [109] | 1 (109) [292] | 1 (283) [292] |
| A_wt_5to6 | 1 (14) [9] | 1 (35) [259] | 1 (97) [259] |
| A_het_1to2 | 1 (79) [60] | 1 (260) [259] | 1 (652) [259] |
| A_het_2to3 | 1 (61) [60] | 1 (176) [178] | 1 (385) [880] |
| A_het_4to5 | 1 (35) [109] | 1 (82) [259] | 1 (188) [259] |
| A_het_5to6 | 1 (6) [108] | 1 (19) [259] | 1 (49) [259] |

- A_wt_1to2 p128: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_1to2 p512: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_1to2 p2048: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_2to3 p128: stop = round 2: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_wt_2to3 p512: stop = round 2: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_wt_2to3 p2048: stop = round 2: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_wt_4to5 p128: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_4to5 p512: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_4to5 p2048: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_5to6 p128: stop = round 2: no overlap on conditioning column 1 (35 pools with change <= 0, 1 with change >= 0, < 3 on a side of 0)
- A_wt_5to6 p512: stop = round 2: no overlap on conditioning column 1 (35 pools with change <= 0, 1 with change >= 0, < 3 on a side of 0)
- A_wt_5to6 p2048: stop = round 2: no overlap on conditioning column 1 (35 pools with change <= 0, 1 with change >= 0, < 3 on a side of 0)
- A_het_1to2 p128: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_1to2 p512: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_1to2 p2048: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_2to3 p128: stop = round 2: no overlap on conditioning column 1 (35 pools with change <= 0, 1 with change >= 0, < 3 on a side of 0)
- A_het_2to3 p512: stop = round 2: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_het_2to3 p2048: stop = round 2: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_het_4to5 p128: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_4to5 p512: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_4to5 p2048: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_5to6 p128: stop = 
- A_het_5to6 p512: stop = round 2: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_het_5to6 p2048: stop = round 2: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)

### v2.0 thr (2048)

| contrast | p128 | p512 | p2048 |
|---|---|---|---|
| A_wt_1to2 | 1 (6) [109] | 1 (39) [197] | 1 (160) [197] |
| A_wt_2to3 | 1 (4) [83] | 1 (22) [292] | 1 (58) [1904] |
| A_wt_4to5 | 1 (3) [109] | 1 (15) [173] | 1 (74) [1753] |
| A_wt_5to6 | 1 (1) [109] | 1 (11) [242] | 1 (35) [1753] |
| A_het_1to2 | 1 (5) [109] | 1 (39) [197] | 1 (174) [703] |
| A_het_2to3 | 1 (5) [83] | 1 (15) [178] | 1 (49) [880] |
| A_het_4to5 | 1 (2) [109] | 1 (16) [246] | 1 (38) [246] |
| A_het_5to6 | 1 (1) [109] | 1 (6) [283] | 1 (13) [890] |

- A_wt_1to2 p128: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_1to2 p512: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_1to2 p2048: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_2to3 p128: stop = round 2: no overlap on conditioning column 1 (2 pools with change <= 0, 34 with change >= 0, < 3 on a side of 0)
- A_wt_2to3 p512: stop = round 2: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_wt_2to3 p2048: stop = round 2: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_wt_4to5 p128: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_4to5 p512: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_4to5 p2048: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_5to6 p128: stop = 
- A_wt_5to6 p512: stop = round 2: no overlap on conditioning column 1 (35 pools with change <= 0, 1 with change >= 0, < 3 on a side of 0)
- A_wt_5to6 p2048: stop = round 2: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_het_1to2 p128: stop = round 2: no overlap on conditioning column 1 (1 pools with change <= 0, 35 with change >= 0, < 3 on a side of 0)
- A_het_1to2 p512: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_1to2 p2048: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_2to3 p128: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_2to3 p512: stop = round 2: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_het_2to3 p2048: stop = round 2: no overlap on conditioning column 1 (35 pools with change <= 0, 1 with change >= 0, < 3 on a side of 0)
- A_het_4to5 p128: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_4to5 p512: stop = round 2: no overlap on conditioning column 1 (1 pools with change <= 0, 35 with change >= 0, < 3 on a side of 0)
- A_het_4to5 p2048: stop = round 2: no overlap on conditioning column 1 (1 pools with change <= 0, 35 with change >= 0, < 3 on a side of 0)
- A_het_5to6 p128: stop = round 2: no overlap on conditioning column 1 (35 pools with change <= 0, 1 with change >= 0, < 3 on a side of 0)
- A_het_5to6 p512: stop = round 2: no overlap on conditioning column 1 (35 pools with change <= 0, 1 with change >= 0, < 3 on a side of 0)
- A_het_5to6 p2048: stop = round 2: no overlap on conditioning column 1 (34 pools with change <= 0, 2 with change >= 0, < 3 on a side of 0)

### v2 frozen PREDk16_s2901 (4096)

| contrast | p128 | p256 | p512 | p2048 | p4096 |
|---|---|---|---|---|---|
| A_wt_1to2 | 2 (81) [50, 70] | 2 (156) [50, 70] | 2 (266) [50, 70] | 2 (592) [50, 70] | 2 (899) [50, 70] |
| A_wt_2to3 | 2 (97) [66, 73] | 2 (190) [66, 73] | 2 (325) [66, 73] | 2 (756) [66, 73] | 2 (1085) [66, 73] |
| A_wt_4to5 | 2 (92) [66, 14] | 2 (178) [66, 14] | 2 (304) [66, 14] | 2 (780) [66, 94] | 2 (1237) [66, 6] |
| A_wt_5to6 | 3 (72) [66, 15, 105] | 3 (135) [66, 40, 67] | 2 (210) [14, 67] | 2 (408) [14, 67] | 2 (600) [14, 67] |
| A_het_1to2 | 1 (92) [50] | 1 (179) [50] | 1 (313) [50] | 1 (671) [50] | 1 (968) [50] |
| A_het_2to3 | 1 (93) [73] | 1 (190) [73] | 1 (324) [73] | 1 (733) [73] | 1 (1035) [73] |
| A_het_4to5 | 1 (90) [14] | 1 (176) [14] | 1 (295) [14] | 1 (739) [14] | 1 (1147) [14] |
| A_het_5to6 | 2 (48) [40, 67] | 2 (83) [40, 67] | 2 (129) [40, 67] | 2 (244) [40, 67] | 2 (353) [73, 67] |

- A_wt_1to2 p128: stop = round 3: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_1to2 p256: stop = round 3: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_1to2 p512: stop = round 3: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_1to2 p2048: stop = round 3: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_1to2 p4096: stop = round 3: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_2to3 p128: stop = round 3: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_wt_2to3 p256: stop = round 3: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_wt_2to3 p512: stop = round 3: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_wt_2to3 p2048: stop = round 3: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_wt_2to3 p4096: stop = round 3: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_wt_4to5 p128: stop = round 3: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_4to5 p256: stop = round 3: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_4to5 p512: stop = round 3: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_4to5 p2048: stop = round 3: no overlap on conditioning column 1 (2 pools with change <= 0, 34 with change >= 0, < 3 on a side of 0)
- A_wt_4to5 p4096: stop = round 3: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_5to6 p128: stop = round 4: no overlap on conditioning column 2 (35 pools with change <= 0, 1 with change >= 0, < 3 on a side of 0)
- A_wt_5to6 p256: stop = round 4: no overlap on conditioning column 2 (35 pools with change <= 0, 1 with change >= 0, < 3 on a side of 0)
- A_wt_5to6 p512: stop = round 3: no overlap on conditioning column 1 (35 pools with change <= 0, 1 with change >= 0, < 3 on a side of 0)
- A_wt_5to6 p2048: stop = round 3: no overlap on conditioning column 1 (35 pools with change <= 0, 1 with change >= 0, < 3 on a side of 0)
- A_wt_5to6 p4096: stop = round 3: no overlap on conditioning column 1 (35 pools with change <= 0, 1 with change >= 0, < 3 on a side of 0)
- A_het_1to2 p128: stop = round 2: no overlap on conditioning column 0 (34 pools with change <= 0, 2 with change >= 0, < 3 on a side of 0)
- A_het_1to2 p256: stop = round 2: no overlap on conditioning column 0 (34 pools with change <= 0, 2 with change >= 0, < 3 on a side of 0)
- A_het_1to2 p512: stop = round 2: no overlap on conditioning column 0 (34 pools with change <= 0, 2 with change >= 0, < 3 on a side of 0)
- A_het_1to2 p2048: stop = round 2: no overlap on conditioning column 0 (34 pools with change <= 0, 2 with change >= 0, < 3 on a side of 0)
- A_het_1to2 p4096: stop = round 2: no overlap on conditioning column 0 (34 pools with change <= 0, 2 with change >= 0, < 3 on a side of 0)
- A_het_2to3 p128: stop = round 2: no overlap on conditioning column 0 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_het_2to3 p256: stop = round 2: no overlap on conditioning column 0 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_het_2to3 p512: stop = round 2: no overlap on conditioning column 0 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_het_2to3 p2048: stop = round 2: no overlap on conditioning column 0 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_het_2to3 p4096: stop = round 2: no overlap on conditioning column 0 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_het_4to5 p128: stop = round 2: no overlap on conditioning column 0 (1 pools with change <= 0, 35 with change >= 0, < 3 on a side of 0)
- A_het_4to5 p256: stop = round 2: no overlap on conditioning column 0 (1 pools with change <= 0, 35 with change >= 0, < 3 on a side of 0)
- A_het_4to5 p512: stop = round 2: no overlap on conditioning column 0 (1 pools with change <= 0, 35 with change >= 0, < 3 on a side of 0)
- A_het_4to5 p2048: stop = round 2: no overlap on conditioning column 0 (1 pools with change <= 0, 35 with change >= 0, < 3 on a side of 0)
- A_het_4to5 p4096: stop = round 2: no overlap on conditioning column 0 (1 pools with change <= 0, 35 with change >= 0, < 3 on a side of 0)
- A_het_5to6 p128: stop = round 3: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_het_5to6 p256: stop = round 3: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_het_5to6 p512: stop = round 3: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_het_5to6 p2048: stop = round 3: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_het_5to6 p4096: stop = round 3: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)

## mice, outcome bouts

### v1 (fg448al, 1024)

| contrast | p128 | p256 | p1024 |
|---|---|---|---|
| A_wt_1to2 | 1 (71) [40] | 1 (125) [169] | 1 (377) [800] |
| A_wt_2to3 | 1 (83) [17] | 1 (143) [17] | 1 (486) [17] |
| A_wt_4to5 | 1 (99) [17] | 1 (188) [17] | 1 (668) [815] |
| A_wt_5to6 | 2 (54) [17, 79] | 1 (91) [234] | 1 (274) [234] |
| A_het_1to2 | 1 (59) [40] | 1 (111) [40] | 1 (377) [800] |
| A_het_2to3 | 1 (66) [17] | 1 (121) [150] | 1 (422) [673] |
| A_het_4to5 | 1 (94) [71] | 1 (171) [71] | 1 (606) [526] |
| A_het_5to6 | 2 (30) [17, 49] | 1 (58) [234] | 1 (164) [234] |

- A_wt_1to2 p128: stop = round 2: no overlap on conditioning column 0 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_1to2 p256: stop = round 2: no overlap on conditioning column 0 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_1to2 p1024: stop = round 2: no overlap on conditioning column 0 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_2to3 p128: stop = round 2: no overlap on conditioning column 0 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_wt_2to3 p256: stop = round 2: no overlap on conditioning column 0 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_wt_2to3 p1024: stop = round 2: no overlap on conditioning column 0 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_wt_4to5 p128: stop = round 2: no overlap on conditioning column 0 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_4to5 p256: stop = round 2: no overlap on conditioning column 0 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_4to5 p1024: stop = round 2: no overlap on conditioning column 0 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_5to6 p128: stop = round 3: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_wt_5to6 p256: stop = round 2: no overlap on conditioning column 0 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_wt_5to6 p1024: stop = round 2: no overlap on conditioning column 0 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_het_1to2 p128: stop = round 2: no overlap on conditioning column 0 (1 pools with change <= 0, 35 with change >= 0, < 3 on a side of 0)
- A_het_1to2 p256: stop = round 2: no overlap on conditioning column 0 (1 pools with change <= 0, 35 with change >= 0, < 3 on a side of 0)
- A_het_1to2 p1024: stop = round 2: no overlap on conditioning column 0 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_2to3 p128: stop = round 2: no overlap on conditioning column 0 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_het_2to3 p256: stop = round 2: no overlap on conditioning column 0 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_het_2to3 p1024: stop = round 2: no overlap on conditioning column 0 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_het_4to5 p128: stop = round 2: no overlap on conditioning column 0 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_4to5 p256: stop = round 2: no overlap on conditioning column 0 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_4to5 p1024: stop = round 2: no overlap on conditioning column 0 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_5to6 p128: stop = round 3: no overlap on conditioning column 1 (36 pools with change <= 0, 2 with change >= 0, < 3 on a side of 0)
- A_het_5to6 p256: stop = round 2: no overlap on conditioning column 0 (35 pools with change <= 0, 1 with change >= 0, < 3 on a side of 0)
- A_het_5to6 p1024: stop = round 2: no overlap on conditioning column 0 (35 pools with change <= 0, 1 with change >= 0, < 3 on a side of 0)

### v2.0 smooth (2048)

| contrast | p128 | p512 | p2048 |
|---|---|---|---|
| A_wt_1to2 | 1 (47) [9] | 1 (163) [292] | 1 (532) [292] |
| A_wt_2to3 | 1 (36) [55] | 1 (115) [292] | 1 (351) [292] |
| A_wt_4to5 | 1 (40) [13] | 1 (135) [13] | 1 (375) [1487] |
| A_wt_5to6 | 1 (18) [109] | 1 (47) [109] | 1 (128) [1487] |
| A_het_1to2 | 1 (58) [55] | 1 (206) [406] | 1 (643) [1362] |
| A_het_2to3 | 1 (40) [67] | 1 (131) [178] | 1 (395) [880] |
| A_het_4to5 | 1 (30) [9] | 1 (97) [377] | 1 (246) [517] |
| A_het_5to6 | 1 (12) [109] | 1 (18) [292] | 1 (55) [1269] |

- A_wt_1to2 p128: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_1to2 p512: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_1to2 p2048: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_2to3 p128: stop = round 2: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_wt_2to3 p512: stop = round 2: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_wt_2to3 p2048: stop = round 2: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_wt_4to5 p128: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_4to5 p512: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_4to5 p2048: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_5to6 p128: stop = round 2: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_wt_5to6 p512: stop = round 2: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_wt_5to6 p2048: stop = round 2: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_het_1to2 p128: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_1to2 p512: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_1to2 p2048: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_2to3 p128: stop = round 2: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_het_2to3 p512: stop = round 2: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_het_2to3 p2048: stop = round 2: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_het_4to5 p128: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_4to5 p512: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_4to5 p2048: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_5to6 p128: stop = round 2: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_het_5to6 p512: stop = round 2: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_het_5to6 p2048: stop = round 2: no overlap on conditioning column 1 (35 pools with change <= 0, 1 with change >= 0, < 3 on a side of 0)

### v2.0 thr (2048)

| contrast | p128 | p512 | p2048 |
|---|---|---|---|
| A_wt_1to2 | 1 (9) [109] | 1 (67) [197] | 1 (272) [197] |
| A_wt_2to3 | 1 (2) [109] | 1 (27) [197] | 1 (126) [703] |
| A_wt_4to5 | 1 (3) [109] | 1 (30) [283] | 1 (140) [1952] |
| A_wt_5to6 | 1 (2) [109] | 1 (15) [292] | 1 (62) [1805] |
| A_het_1to2 | 1 (7) [109] | 1 (62) [197] | 1 (284) [197] |
| A_het_2to3 | 1 (4) [83] | 1 (31) [178] | 1 (125) [880] |
| A_het_4to5 | 1 (2) [109] | 1 (26) [246] | 1 (100) [246] |
| A_het_5to6 | 1 (1) [109] | 1 (9) [283] | 1 (26) [601] |

- A_wt_1to2 p128: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_1to2 p512: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_1to2 p2048: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_2to3 p128: stop = round 2: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_wt_2to3 p512: stop = round 2: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_wt_2to3 p2048: stop = round 2: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_wt_4to5 p128: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_4to5 p512: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_4to5 p2048: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_5to6 p128: stop = round 2: no overlap on conditioning column 1 (35 pools with change <= 0, 1 with change >= 0, < 3 on a side of 0)
- A_wt_5to6 p512: stop = round 2: no overlap on conditioning column 1 (35 pools with change <= 0, 1 with change >= 0, < 3 on a side of 0)
- A_wt_5to6 p2048: stop = round 2: no overlap on conditioning column 1 (34 pools with change <= 0, 2 with change >= 0, < 3 on a side of 0)
- A_het_1to2 p128: stop = round 2: no overlap on conditioning column 1 (1 pools with change <= 0, 35 with change >= 0, < 3 on a side of 0)
- A_het_1to2 p512: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_1to2 p2048: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_2to3 p128: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_2to3 p512: stop = round 2: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_het_2to3 p2048: stop = round 2: no overlap on conditioning column 1 (35 pools with change <= 0, 1 with change >= 0, < 3 on a side of 0)
- A_het_4to5 p128: stop = round 2: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_4to5 p512: stop = round 2: no overlap on conditioning column 1 (1 pools with change <= 0, 35 with change >= 0, < 3 on a side of 0)
- A_het_4to5 p2048: stop = round 2: no overlap on conditioning column 1 (1 pools with change <= 0, 35 with change >= 0, < 3 on a side of 0)
- A_het_5to6 p128: stop = 
- A_het_5to6 p512: stop = round 2: no overlap on conditioning column 1 (35 pools with change <= 0, 1 with change >= 0, < 3 on a side of 0)
- A_het_5to6 p2048: stop = round 2: no overlap on conditioning column 1 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)

### v2 frozen PREDk16_s2901 (4096)

| contrast | p128 | p256 | p512 | p2048 | p4096 |
|---|---|---|---|---|---|
| A_wt_1to2 | 1 (59) [17] | 1 (119) [17] | 1 (226) [17] | 1 (618) [17] | 1 (1001) [17] |
| A_wt_2to3 | 1 (80) [24] | 1 (155) [24] | 1 (287) [24] | 1 (808) [24] | 1 (1276) [24] |
| A_wt_4to5 | 2 (78) [25, 91] | 1 (148) [211] | 1 (270) [273] | 1 (814) [963] | 1 (1439) [2150] |
| A_wt_5to6 | 1 (40) [17] | 1 (79) [211] | 1 (139) [211] | 1 (388) [1537] | 1 (653) [1537] |
| A_het_1to2 | 1 (65) [24] | 1 (136) [24] | 1 (248) [24] | 1 (663) [24] | 1 (1031) [24] |
| A_het_2to3 | 1 (77) [24] | 1 (150) [24] | 1 (280) [24] | 1 (761) [24] | 1 (1167) [24] |
| A_het_4to5 | 1 (73) [91] | 1 (135) [255] | 1 (258) [255] | 1 (785) [255] | 1 (1351) [255] |
| A_het_5to6 | 1 (28) [91] | 1 (63) [91] | 1 (109) [271] | 1 (269) [271] | 1 (425) [271] |

- A_wt_1to2 p128: stop = round 2: no overlap on conditioning column 0 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_1to2 p256: stop = round 2: no overlap on conditioning column 0 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_1to2 p512: stop = round 2: no overlap on conditioning column 0 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_1to2 p2048: stop = round 2: no overlap on conditioning column 0 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_1to2 p4096: stop = round 2: no overlap on conditioning column 0 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_2to3 p128: stop = round 2: no overlap on conditioning column 0 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_wt_2to3 p256: stop = round 2: no overlap on conditioning column 0 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_wt_2to3 p512: stop = round 2: no overlap on conditioning column 0 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_wt_2to3 p2048: stop = round 2: no overlap on conditioning column 0 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_wt_2to3 p4096: stop = round 2: no overlap on conditioning column 0 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_wt_4to5 p128: stop = round 3: no overlap on conditioning column 1 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_4to5 p256: stop = round 2: no overlap on conditioning column 0 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_4to5 p512: stop = round 2: no overlap on conditioning column 0 (35 pools with change <= 0, 1 with change >= 0, < 3 on a side of 0)
- A_wt_4to5 p2048: stop = round 2: no overlap on conditioning column 0 (1 pools with change <= 0, 35 with change >= 0, < 3 on a side of 0)
- A_wt_4to5 p4096: stop = round 2: no overlap on conditioning column 0 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_wt_5to6 p128: stop = round 2: no overlap on conditioning column 0 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_wt_5to6 p256: stop = round 2: no overlap on conditioning column 0 (34 pools with change <= 0, 2 with change >= 0, < 3 on a side of 0)
- A_wt_5to6 p512: stop = round 2: no overlap on conditioning column 0 (34 pools with change <= 0, 2 with change >= 0, < 3 on a side of 0)
- A_wt_5to6 p2048: stop = round 2: no overlap on conditioning column 0 (35 pools with change <= 0, 1 with change >= 0, < 3 on a side of 0)
- A_wt_5to6 p4096: stop = round 2: no overlap on conditioning column 0 (35 pools with change <= 0, 1 with change >= 0, < 3 on a side of 0)
- A_het_1to2 p128: stop = round 2: no overlap on conditioning column 0 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_1to2 p256: stop = round 2: no overlap on conditioning column 0 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_1to2 p512: stop = round 2: no overlap on conditioning column 0 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_1to2 p2048: stop = round 2: no overlap on conditioning column 0 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_1to2 p4096: stop = round 2: no overlap on conditioning column 0 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_2to3 p128: stop = round 2: no overlap on conditioning column 0 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_het_2to3 p256: stop = round 2: no overlap on conditioning column 0 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_het_2to3 p512: stop = round 2: no overlap on conditioning column 0 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_het_2to3 p2048: stop = round 2: no overlap on conditioning column 0 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_het_2to3 p4096: stop = round 2: no overlap on conditioning column 0 (36 pools with change <= 0, 0 with change >= 0, < 3 on a side of 0)
- A_het_4to5 p128: stop = round 2: no overlap on conditioning column 0 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_4to5 p256: stop = round 2: no overlap on conditioning column 0 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_4to5 p512: stop = round 2: no overlap on conditioning column 0 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_4to5 p2048: stop = round 2: no overlap on conditioning column 0 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_4to5 p4096: stop = round 2: no overlap on conditioning column 0 (0 pools with change <= 0, 36 with change >= 0, < 3 on a side of 0)
- A_het_5to6 p128: stop = round 2: no overlap on conditioning column 0 (34 pools with change <= 0, 2 with change >= 0, < 3 on a side of 0)
- A_het_5to6 p256: stop = round 2: no overlap on conditioning column 0 (34 pools with change <= 0, 2 with change >= 0, < 3 on a side of 0)
- A_het_5to6 p512: stop = round 2: no overlap on conditioning column 0 (34 pools with change <= 0, 2 with change >= 0, < 3 on a side of 0)
- A_het_5to6 p2048: stop = round 2: no overlap on conditioning column 0 (34 pools with change <= 0, 2 with change >= 0, < 3 on a side of 0)
- A_het_5to6 p4096: stop = round 2: no overlap on conditioning column 0 (34 pools with change <= 0, 2 with change >= 0, < 3 on a side of 0)

## ants, outcome mean

### v1 (antsfg, 1024)

| contrast | p128 | p256 | p1024 |
|---|---|---|---|
| v2_1_vs_2 | 0 (0) [] | 0 (0) [] | 0 (0) [] |
| v3_2_vs_6 | 0 (0) [] | 0 (0) [] | 0 (0) [] |
| v3_2_vs_8 | 2 (5) [74, 37] | 3 (12) [74, 37, 133] | 5 (26) [74, 37, 275, 223, 680] |
| v4_2_vs_6 | 0 (0) [] | 0 (0) [] | 0 (0) [] |
| v4_infested_2_vs_6 | 0 (0) [] | 0 (0) [] | 0 (0) [] |

- v2_1_vs_2 p128: stop = 
- v2_1_vs_2 p256: stop = 
- v2_1_vs_2 p1024: stop = 
- v3_2_vs_6 p128: stop = 
- v3_2_vs_6 p256: stop = 
- v3_2_vs_6 p1024: stop = 
- v3_2_vs_8 p128: stop = 
- v3_2_vs_8 p256: stop = 
- v3_2_vs_8 p1024: stop = 
- v4_2_vs_6 p128: stop = 
- v4_2_vs_6 p256: stop = 
- v4_2_vs_6 p1024: stop = 
- v4_infested_2_vs_6 p128: stop = 
- v4_infested_2_vs_6 p256: stop = 
- v4_infested_2_vs_6 p1024: stop = 

### v2.0 smooth (2048)

| contrast | p128 | p512 | p2048 |
|---|---|---|---|
| v2_1_vs_2 | 0 (0) [] | 0 (0) [] | 0 (0) [] |
| v3_2_vs_6 | 0 (0) [] | 0 (0) [] | 0 (0) [] |
| v3_2_vs_8 | missing |
| v4_2_vs_6 | 0 (0) [] | 0 (0) [] | 0 (0) [] |
| v4_infested_2_vs_6 | 0 (0) [] | 0 (0) [] | 0 (0) [] |

- v2_1_vs_2 p128: stop = 
- v2_1_vs_2 p512: stop = 
- v2_1_vs_2 p2048: stop = 
- v3_2_vs_6 p128: stop = 
- v3_2_vs_6 p512: stop = 
- v3_2_vs_6 p2048: stop = 
- v4_2_vs_6 p128: stop = 
- v4_2_vs_6 p512: stop = 
- v4_2_vs_6 p2048: stop = 
- v4_infested_2_vs_6 p128: stop = 
- v4_infested_2_vs_6 p512: stop = 
- v4_infested_2_vs_6 p2048: stop = 

### v2 frozen PREDk16_s2903 (4096)

| contrast | p128 | p256 | p512 | p2048 | p4096 |
|---|---|---|---|---|---|
| v2_1_vs_2 | 0 (0) [] | 0 (0) [] | 0 (0) [] | 0 (0) [] | 0 (0) [] |
| v3_2_vs_6 | 0 (0) [] | 0 (0) [] | 0 (0) [] | 0 (0) [] | 0 (0) [] |
| v3_2_vs_8 | 2 (5) [75, 93] | 3 (7) [75, 93, 193] | 2 (8) [75, 453] | 2 (6) [75, 415] | 2 (8) [75, 415] |
| v4_2_vs_6 | 0 (0) [] | 0 (0) [] | 0 (0) [] | 0 (0) [] | 0 (0) [] |
| v4_infested_2_vs_6 | 0 (0) [] | 0 (0) [] | 0 (0) [] | 0 (0) [] | 0 (0) [] |

- v2_1_vs_2 p128: stop = 
- v2_1_vs_2 p256: stop = 
- v2_1_vs_2 p512: stop = 
- v2_1_vs_2 p2048: stop = 
- v2_1_vs_2 p4096: stop = 
- v3_2_vs_6 p128: stop = 
- v3_2_vs_6 p256: stop = 
- v3_2_vs_6 p512: stop = 
- v3_2_vs_6 p2048: stop = 
- v3_2_vs_6 p4096: stop = 
- v3_2_vs_8 p128: stop = 
- v3_2_vs_8 p256: stop = 
- v3_2_vs_8 p512: stop = 
- v3_2_vs_8 p2048: stop = 
- v3_2_vs_8 p4096: stop = 
- v4_2_vs_6 p128: stop = 
- v4_2_vs_6 p256: stop = 
- v4_2_vs_6 p512: stop = 
- v4_2_vs_6 p2048: stop = 
- v4_2_vs_6 p4096: stop = 
- v4_infested_2_vs_6 p128: stop = 
- v4_infested_2_vs_6 p256: stop = 
- v4_infested_2_vs_6 p512: stop = 
- v4_infested_2_vs_6 p2048: stop = 
- v4_infested_2_vs_6 p4096: stop = 

## ants, outcome bouts

### v1 (antsfg, 1024)

| contrast | p128 | p256 | p1024 |
|---|---|---|---|
| v2_1_vs_2 | 0 (0) [] | 0 (0) [] | 0 (0) [] |
| v3_2_vs_6 | 0 (0) [] | 0 (0) [] | 0 (0) [] |
| v3_2_vs_8 | 2 (5) [74, 37] | 2 (12) [240, 133] | 3 (25) [240, 275, 896] |
| v4_2_vs_6 | 0 (0) [] | 0 (0) [] | 0 (0) [] |
| v4_infested_2_vs_6 | 0 (0) [] | 0 (0) [] | 0 (0) [] |

- v2_1_vs_2 p128: stop = 
- v2_1_vs_2 p256: stop = 
- v2_1_vs_2 p1024: stop = 
- v3_2_vs_6 p128: stop = 
- v3_2_vs_6 p256: stop = 
- v3_2_vs_6 p1024: stop = 
- v3_2_vs_8 p128: stop = 
- v3_2_vs_8 p256: stop = 
- v3_2_vs_8 p1024: stop = 
- v4_2_vs_6 p128: stop = 
- v4_2_vs_6 p256: stop = 
- v4_2_vs_6 p1024: stop = 
- v4_infested_2_vs_6 p128: stop = 
- v4_infested_2_vs_6 p256: stop = 
- v4_infested_2_vs_6 p1024: stop = 

### v2.0 smooth (2048)

| contrast | p128 | p512 | p2048 |
|---|---|---|---|
| v2_1_vs_2 | 0 (0) [] | 0 (0) [] | 0 (0) [] |
| v3_2_vs_6 | 0 (0) [] | 0 (0) [] | 0 (0) [] |
| v3_2_vs_8 | missing |
| v4_2_vs_6 | 0 (0) [] | 0 (0) [] | 0 (0) [] |
| v4_infested_2_vs_6 | 0 (0) [] | 0 (0) [] | 0 (0) [] |

- v2_1_vs_2 p128: stop = 
- v2_1_vs_2 p512: stop = 
- v2_1_vs_2 p2048: stop = 
- v3_2_vs_6 p128: stop = 
- v3_2_vs_6 p512: stop = 
- v3_2_vs_6 p2048: stop = 
- v4_2_vs_6 p128: stop = 
- v4_2_vs_6 p512: stop = 
- v4_2_vs_6 p2048: stop = 
- v4_infested_2_vs_6 p128: stop = 
- v4_infested_2_vs_6 p512: stop = 
- v4_infested_2_vs_6 p2048: stop = 

### v2 frozen PREDk16_s2903 (4096)

| contrast | p128 | p256 | p512 | p2048 | p4096 |
|---|---|---|---|---|---|
| v2_1_vs_2 | 0 (0) [] | 0 (0) [] | 0 (0) [] | 0 (0) [] | 0 (0) [] |
| v3_2_vs_6 | 0 (0) [] | 0 (0) [] | 0 (0) [] | 0 (0) [] | 0 (0) [] |
| v3_2_vs_8 | 2 (4) [75, 93] | 3 (4) [75, 93, 220] | 2 (6) [75, 93] | 1 (12) [778] | 2 (20) [778, 2532] |
| v4_2_vs_6 | 0 (0) [] | 0 (0) [] | 0 (0) [] | 0 (0) [] | 0 (0) [] |
| v4_infested_2_vs_6 | 0 (0) [] | 0 (0) [] | 0 (0) [] | 0 (0) [] | 0 (0) [] |

- v2_1_vs_2 p128: stop = 
- v2_1_vs_2 p256: stop = 
- v2_1_vs_2 p512: stop = 
- v2_1_vs_2 p2048: stop = 
- v2_1_vs_2 p4096: stop = 
- v3_2_vs_6 p128: stop = 
- v3_2_vs_6 p256: stop = 
- v3_2_vs_6 p512: stop = 
- v3_2_vs_6 p2048: stop = 
- v3_2_vs_6 p4096: stop = 
- v3_2_vs_8 p128: stop = 
- v3_2_vs_8 p256: stop = 
- v3_2_vs_8 p512: stop = 
- v3_2_vs_8 p2048: stop = 
- v3_2_vs_8 p4096: stop = 
- v4_2_vs_6 p128: stop = 
- v4_2_vs_6 p256: stop = 
- v4_2_vs_6 p512: stop = 
- v4_2_vs_6 p2048: stop = 
- v4_2_vs_6 p4096: stop = 
- v4_infested_2_vs_6 p128: stop = 
- v4_infested_2_vs_6 p256: stop = 
- v4_infested_2_vs_6 p512: stop = 
- v4_infested_2_vs_6 p2048: stop = 
- v4_infested_2_vs_6 p4096: stop = 
