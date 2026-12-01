# ECI v2-temporary NES: v1 vs v2 per contrast

Primary setting of each runner (codes_max pooling, t-test, Bonferroni alpha 0.05, full window; latency: common window), nuisance none, selection by |tau| (the v1 settings). Cells: selected neurons in round order, tau [95% CI] and p; behaviour neurons: FIRST-ROUND tau [95% CI], p and rank by |tau| among the tested neurons, at the full dictionary (v1 1024, v2 4096), selected or not. tau units: mean activation = code units of each dictionary (not comparable across v1 / v2); bout rate = bouts/min; latency = s.

Dictionaries: v1 mice matryoshka_btk_1024_k16_fg448al_s0, v1 ants matryoshka_btk_1024_k16_antsfg_s0; v2 mice PREDk16_s2901 (nose-nose #3461, nose-tail #1780), v2 ants PREDk_s2703 (grooming-to-focal #33). v1 behaviour neurons for reference: mice nose-nose #611, nose-tail #414; ants grooming #90.

## mice

### per-video mean activation

| contrast | n | v1 selected (full 1024) | v2 selected (full 4096) | v1 behaviour neurons | v2 behaviour neurons |
|---|---|---|---|---|---|
| A_het_1to2 (het, social habituation -> odour) | 36 | #49 +5.46 [+4.33, +6.6] p=1.6e-11 | #50 -3.81 [-4.94, -2.68] p=6.4e-08 | nose-nose #611: +0.3 [+0.226, +0.374] p=9.6e-10 (rank 414 by |tau|); nose-tail #414: +0.0309 [-0.0616, +0.123] p=5.0e-01 (rank 906 by |tau|) | nose-nose #3461: -0.0201 [-0.0414, +0.00118] p=6.3e-02 (rank 2446 by |tau|); nose-tail #1780: +0.0792 [+0.0445, +0.114] p=4.9e-05 (rank 1665 by |tau|) |
| A_het_2to3 (het, social odour -> post) | 36 | #49 -6.12 [-7.37, -4.88] p=8.7e-12 | #73 -4.21 [-4.88, -3.53] p=1.1e-14 | nose-nose #611: -0.355 [-0.443, -0.268] p=9.3e-10 (rank 402 by |tau|); nose-tail #414: -0.137 [-0.246, -0.0283] p=1.5e-02 (rank 719 by |tau|) | nose-nose #3461: +0.00964 [-0.00811, +0.0274] p=2.8e-01 (rank 3094 by |tau|); nose-tail #1780: -0.102 [-0.134, -0.0701] p=1.6e-07 (rank 1597 by |tau|) |
| A_het_4to5 (het, fear habituation -> odour) | 36 | #123 +14.5 [+12, +17] p=1.2e-13 | #14 +9.13 [+7.04, +11.2] p=1.7e-10 | nose-nose #611: +0.527 [+0.411, +0.643] p=6.8e-11 (rank 465 by |tau|); nose-tail #414: +0.446 [+0.243, +0.649] p=7.9e-05 (rank 543 by |tau|) | nose-nose #3461: +0.0435 [+0.0177, +0.0694] p=1.6e-03 (rank 2938 by |tau|); nose-tail #1780: +0.0873 [+0.061, +0.114] p=8.3e-08 (rank 2475 by |tau|) |
| A_het_5to6 (het, fear odour -> post) | 36 | #49 -3.71 [-4.73, -2.69] p=1.2e-08 | #73 -1.96 [-2.63, -1.28] p=1.1e-06; #67 -0.863 [-1.1, -0.623] p=2.1e-08 | nose-nose #611: -0.142 [-0.24, -0.0444] p=5.6e-03 (rank 561 by |tau|); nose-tail #414: +0.0182 [-0.15, +0.187] p=8.3e-01 (rank 943 by |tau|) | nose-nose #3461: -0.0136 [-0.0388, +0.0115] p=2.8e-01 (rank 2810 by |tau|); nose-tail #1780: -0.0285 [-0.0486, -0.00841] p=6.8e-03 (rank 2303 by |tau|) |
| A_wt_1to2 (wt, social habituation -> odour) | 36 | #123 +5.2 [+3.35, +7.06] p=1.9e-06; #47 -3.07 [-4.13, -2.01] p=1.3e-06; #209 -1.41 [-2.01, -0.818] p=3.5e-05 | #50 -5.67 [-7.13, -4.22] p=2.5e-09; #70 +2.8 [+2.02, +3.59] p=2.3e-08 | nose-nose #611: +0.258 [+0.158, +0.358] p=7.6e-06 (rank 504 by |tau|); nose-tail #414: -0.00937 [-0.144, +0.125] p=8.9e-01 (rank 985 by |tau|) | nose-nose #3461: -0.037 [-0.0555, -0.0186] p=2.6e-04 (rank 2259 by |tau|); nose-tail #1780: +0.0547 [+0.0265, +0.083] p=3.8e-04 (rank 1979 by |tau|) |
| A_wt_2to3 (wt, social odour -> post) | 36 | #123 -7.77 [-9.33, -6.22] p=5.6e-12 | #66 -4.72 [-6.53, -2.9] p=7.1e-06; #73 -3.61 [-4.44, -2.79] p=2.5e-10 | nose-nose #611: -0.395 [-0.485, -0.306] p=1.4e-10 (rank 431 by |tau|); nose-tail #414: -0.169 [-0.289, -0.0486] p=7.2e-03 (rank 711 by |tau|) | nose-nose #3461: +0.0228 [+0.00632, +0.0392] p=8.1e-03 (rank 2717 by |tau|); nose-tail #1780: -0.0908 [-0.123, -0.0586] p=1.8e-06 (rank 1742 by |tau|) |
| A_wt_4to5 (wt, fear habituation -> odour) | 36 | #123 +16.7 [+14.6, +18.7] p=3.3e-18 | #66 +11.9 [+9.08, +14.8] p=4.8e-10; #6 +5.16 [+3.44, +6.89] p=7.5e-07 | nose-nose #611: +0.586 [+0.476, +0.695] p=9.5e-13 (rank 457 by |tau|); nose-tail #414: +0.783 [+0.665, +0.902] p=2.2e-15 (rank 315 by |tau|) | nose-nose #3461: +0.053 [+0.035, +0.071] p=8.3e-07 (rank 2903 by |tau|); nose-tail #1780: +0.0823 [+0.0647, +0.0999] p=3.4e-11 (rank 2585 by |tau|) |
| A_wt_5to6 (wt, fear odour -> post) | 36 | #123 -6.37 [-8.29, -4.46] p=7.6e-08; #234 -1.38 [-1.82, -0.942] p=3.1e-07 | #14 -3.98 [-5.21, -2.74] p=1.5e-07; #67 -0.916 [-1.19, -0.645] p=7.2e-08 | nose-nose #611: -0.241 [-0.358, -0.124] p=1.8e-04 (rank 471 by |tau|); nose-tail #414: -0.126 [-0.267, +0.0154] p=7.9e-02 (rank 694 by |tau|) | nose-nose #3461: -0.0264 [-0.0484, -0.00448] p=2.0e-02 (rank 2657 by |tau|); nose-tail #1780: -0.0309 [-0.0539, -0.00795] p=9.8e-03 (rank 2532 by |tau|) |
| B_stage1 (het vs wt, stage 1) | 72 | #337 +0.748 [+0.466, +1.03] p=1.3e-06 | none | nose-nose #611: +0.0649 [-0.0562, +0.186] p=2.9e-01 (rank 680 by |tau|); nose-tail #414: +0.0183 [-0.13, +0.167] p=8.1e-01 (rank 904 by |tau|) | nose-nose #3461: -0.0093 [-0.0368, +0.0182] p=5.0e-01 (rank 2627 by |tau|); nose-tail #1780: +0.0102 [-0.0306, +0.051] p=6.2e-01 (rank 2573 by |tau|) |
| B_stage2 (het vs wt, stage 2) | 72 | #177 +0.716 [+0.428, +1] p=5.3e-06 | none | nose-nose #611: +0.107 [-0.0071, +0.221] p=6.6e-02 (rank 418 by |tau|); nose-tail #414: +0.0586 [-0.0227, +0.14] p=1.6e-01 (rank 610 by |tau|) | nose-nose #3461: +0.00763 [-0.0118, +0.0271] p=4.4e-01 (rank 2293 by |tau|); nose-tail #1780: +0.0347 [-0.0198, +0.0892] p=2.1e-01 (rank 1239 by |tau|) |
| B_stage3 (het vs wt, stage 3) | 72 | #216 +0.496 [+0.292, +0.7] p=7.6e-06 | none | nose-nose #611: +0.147 [-0.000583, +0.294] p=5.1e-02 (rank 488 by |tau|); nose-tail #414: +0.0898 [-0.0767, +0.256] p=2.9e-01 (rank 663 by |tau|) | nose-nose #3461: -0.00551 [-0.0285, +0.0175] p=6.3e-01 (rank 3228 by |tau|); nose-tail #1780: +0.0237 [-0.00766, +0.0551] p=1.4e-01 (rank 2241 by |tau|) |
| B_stage4 (het vs wt, stage 4) | 72 | none | none | nose-nose #611: +0.185 [+0.000797, +0.369] p=4.9e-02 (rank 475 by |tau|); nose-tail #414: +0.35 [+0.129, +0.571] p=2.5e-03 (rank 270 by |tau|) | nose-nose #3461: +0.0119 [-0.0159, +0.0397] p=4.0e-01 (rank 3374 by |tau|); nose-tail #1780: +0.0123 [+0.000207, +0.0243] p=4.6e-02 (rank 3363 by |tau|) |
| B_stage5 (het vs wt, stage 5) | 72 | #337 +0.694 [+0.422, +0.966] p=3.3e-06 | none | nose-nose #611: +0.126 [-0.0182, +0.271] p=8.6e-02 (rank 497 by |tau|); nose-tail #414: +0.0129 [-0.112, +0.138] p=8.4e-01 (rank 956 by |tau|) | nose-nose #3461: +0.00246 [-0.0283, +0.0333] p=8.7e-01 (rank 3540 by |tau|); nose-tail #1780: +0.0172 [-0.0172, +0.0517] p=3.2e-01 (rank 2540 by |tau|) |
| B_stage6 (het vs wt, stage 6) | 72 | #89 +5.11 [+2.8, +7.42] p=3.6e-05 | #15 +2.6 [+1.55, +3.66] p=5.7e-06; #1364 +0.954 [+0.583, +1.33] p=2.7e-06; #3146 +0.321 [+0.208, +0.435] p=3.7e-07 | nose-nose #611: +0.225 [+0.0668, +0.384] p=6.0e-03 (rank 429 by |tau|); nose-tail #414: +0.157 [-0.0301, +0.344] p=9.9e-02 (rank 568 by |tau|) | nose-nose #3461: +0.0152 [-0.00738, +0.0379] p=1.8e-01 (rank 3027 by |tau|); nose-tail #1780: +0.0197 [-0.0145, +0.0538] p=2.5e-01 (rank 2870 by |tau|) |

### per-video mean activation, POST HOC eligibility filter (code > 0 on >= 0.2% of frames)

| contrast | n | v1 selected (full 1024) | v2 selected (full 4096) | v1 behaviour neurons | v2 behaviour neurons |
|---|---|---|---|---|---|
| A_het_1to2 (het, social habituation -> odour) | 36 | #49 +5.46 [+4.33, +6.6] p=1.6e-11 | pending | nose-nose #611: +0.3 [+0.226, +0.374] p=9.6e-10 (rank 414 by |tau|); nose-tail #414: +0.0309 [-0.0616, +0.123] p=5.0e-01 (rank 906 by |tau|) | pending |
| A_het_2to3 (het, social odour -> post) | 36 | #49 -6.12 [-7.37, -4.88] p=8.7e-12 | pending | nose-nose #611: -0.355 [-0.443, -0.268] p=9.3e-10 (rank 402 by |tau|); nose-tail #414: -0.137 [-0.246, -0.0283] p=1.5e-02 (rank 719 by |tau|) | pending |
| A_het_4to5 (het, fear habituation -> odour) | 36 | #123 +14.5 [+12, +17] p=1.2e-13 | pending | nose-nose #611: +0.527 [+0.411, +0.643] p=6.8e-11 (rank 465 by |tau|); nose-tail #414: +0.446 [+0.243, +0.649] p=7.9e-05 (rank 543 by |tau|) | pending |
| A_het_5to6 (het, fear odour -> post) | 36 | #49 -3.71 [-4.73, -2.69] p=1.2e-08 | pending | nose-nose #611: -0.142 [-0.24, -0.0444] p=5.6e-03 (rank 561 by |tau|); nose-tail #414: +0.0182 [-0.15, +0.187] p=8.3e-01 (rank 943 by |tau|) | pending |
| A_wt_1to2 (wt, social habituation -> odour) | 36 | #123 +5.2 [+3.35, +7.06] p=1.9e-06; #47 -3.07 [-4.13, -2.01] p=1.3e-06; #209 -1.41 [-2.01, -0.818] p=3.5e-05 | pending | nose-nose #611: +0.258 [+0.158, +0.358] p=7.6e-06 (rank 504 by |tau|); nose-tail #414: -0.00937 [-0.144, +0.125] p=8.9e-01 (rank 985 by |tau|) | pending |
| A_wt_2to3 (wt, social odour -> post) | 36 | #123 -7.77 [-9.33, -6.22] p=5.6e-12 | pending | nose-nose #611: -0.395 [-0.485, -0.306] p=1.4e-10 (rank 431 by |tau|); nose-tail #414: -0.169 [-0.289, -0.0486] p=7.2e-03 (rank 711 by |tau|) | pending |
| A_wt_4to5 (wt, fear habituation -> odour) | 36 | #123 +16.7 [+14.6, +18.7] p=3.3e-18 | pending | nose-nose #611: +0.586 [+0.476, +0.695] p=9.5e-13 (rank 457 by |tau|); nose-tail #414: +0.783 [+0.665, +0.902] p=2.2e-15 (rank 315 by |tau|) | pending |
| A_wt_5to6 (wt, fear odour -> post) | 36 | #123 -6.37 [-8.29, -4.46] p=7.6e-08; #234 -1.38 [-1.82, -0.942] p=3.1e-07 | pending | nose-nose #611: -0.241 [-0.358, -0.124] p=1.8e-04 (rank 471 by |tau|); nose-tail #414: -0.126 [-0.267, +0.0154] p=7.9e-02 (rank 694 by |tau|) | pending |
| B_stage1 (het vs wt, stage 1) | 72 | #337 +0.748 [+0.466, +1.03] p=1.3e-06 | pending | nose-nose #611: +0.0649 [-0.0562, +0.186] p=2.9e-01 (rank 680 by |tau|); nose-tail #414: +0.0183 [-0.13, +0.167] p=8.1e-01 (rank 904 by |tau|) | pending |
| B_stage2 (het vs wt, stage 2) | 72 | #177 +0.716 [+0.428, +1] p=5.3e-06 | pending | nose-nose #611: +0.107 [-0.0071, +0.221] p=6.6e-02 (rank 418 by |tau|); nose-tail #414: +0.0586 [-0.0227, +0.14] p=1.6e-01 (rank 610 by |tau|) | pending |
| B_stage3 (het vs wt, stage 3) | 72 | #216 +0.496 [+0.292, +0.7] p=7.6e-06 | pending | nose-nose #611: +0.147 [-0.000583, +0.294] p=5.1e-02 (rank 488 by |tau|); nose-tail #414: +0.0898 [-0.0767, +0.256] p=2.9e-01 (rank 663 by |tau|) | pending |
| B_stage4 (het vs wt, stage 4) | 72 | none | pending | nose-nose #611: +0.185 [+0.000797, +0.369] p=4.9e-02 (rank 475 by |tau|); nose-tail #414: +0.35 [+0.129, +0.571] p=2.5e-03 (rank 270 by |tau|) | pending |
| B_stage5 (het vs wt, stage 5) | 72 | #337 +0.694 [+0.422, +0.966] p=3.3e-06 | pending | nose-nose #611: +0.126 [-0.0182, +0.271] p=8.6e-02 (rank 497 by |tau|); nose-tail #414: +0.0129 [-0.112, +0.138] p=8.4e-01 (rank 956 by |tau|) | pending |
| B_stage6 (het vs wt, stage 6) | 72 | #89 +5.11 [+2.8, +7.42] p=3.6e-05 | pending | nose-nose #611: +0.225 [+0.0668, +0.384] p=6.0e-03 (rank 429 by |tau|); nose-tail #414: +0.157 [-0.0301, +0.344] p=9.9e-02 (rank 568 by |tau|) | pending |


Smaller prefixes (selected neurons): 

| contrast | v1 p128 | v1 p256 | v2 p128 | v2 p256 | v2 p512 | v2 p2048 |
|---|---|---|---|---|---|---|
| A_het_1to2 | #49 +5.46 [+4.33, +6.6] p=1.6e-11 | #49 +5.46 [+4.33, +6.6] p=1.6e-11 | #50 -3.81 [-4.94, -2.68] p=6.4e-08 | #50 -3.81 [-4.94, -2.68] p=6.4e-08 | #50 -3.81 [-4.94, -2.68] p=6.4e-08 | #50 -3.81 [-4.94, -2.68] p=6.4e-08 |
| A_het_2to3 | #49 -6.12 [-7.37, -4.88] p=8.7e-12 | #49 -6.12 [-7.37, -4.88] p=8.7e-12 | #73 -4.21 [-4.88, -3.53] p=1.1e-14 | #73 -4.21 [-4.88, -3.53] p=1.1e-14 | #73 -4.21 [-4.88, -3.53] p=1.1e-14 | #73 -4.21 [-4.88, -3.53] p=1.1e-14 |
| A_het_4to5 | #123 +14.5 [+12, +17] p=1.2e-13 | #123 +14.5 [+12, +17] p=1.2e-13 | #14 +9.13 [+7.04, +11.2] p=1.7e-10 | #14 +9.13 [+7.04, +11.2] p=1.7e-10 | #14 +9.13 [+7.04, +11.2] p=1.7e-10 | #14 +9.13 [+7.04, +11.2] p=1.7e-10 |
| A_het_5to6 | #49 -3.71 [-4.73, -2.69] p=1.2e-08 | #49 -3.71 [-4.73, -2.69] p=1.2e-08 | #40 -1.97 [-2.77, -1.17] p=1.7e-05; #67 -0.985 [-1.23, -0.735] p=2.9e-09 | #40 -1.97 [-2.77, -1.17] p=1.7e-05; #67 -0.985 [-1.23, -0.735] p=2.9e-09 | #40 -1.97 [-2.77, -1.17] p=1.7e-05; #67 -0.985 [-1.23, -0.735] p=2.9e-09 | #40 -1.97 [-2.77, -1.17] p=1.7e-05; #67 -0.985 [-1.23, -0.735] p=2.9e-09 |
| A_wt_1to2 | #123 +5.2 [+3.35, +7.06] p=1.9e-06; #49 +3.78 [+2.08, +5.48] p=7.6e-05 | #123 +5.2 [+3.35, +7.06] p=1.9e-06; #49 +3.78 [+2.08, +5.48] p=7.6e-05 | #50 -5.67 [-7.13, -4.22] p=2.5e-09; #70 +2.8 [+2.02, +3.59] p=2.3e-08 | #50 -5.67 [-7.13, -4.22] p=2.5e-09; #70 +2.8 [+2.02, +3.59] p=2.3e-08 | #50 -5.67 [-7.13, -4.22] p=2.5e-09; #70 +2.8 [+2.02, +3.59] p=2.3e-08 | #50 -5.67 [-7.13, -4.22] p=2.5e-09; #70 +2.8 [+2.02, +3.59] p=2.3e-08 |
| A_wt_2to3 | #123 -7.77 [-9.33, -6.22] p=5.6e-12 | #123 -7.77 [-9.33, -6.22] p=5.6e-12 | #66 -4.72 [-6.53, -2.9] p=7.1e-06; #73 -3.61 [-4.44, -2.79] p=2.5e-10 | #66 -4.72 [-6.53, -2.9] p=7.1e-06; #73 -3.61 [-4.44, -2.79] p=2.5e-10 | #66 -4.72 [-6.53, -2.9] p=7.1e-06; #73 -3.61 [-4.44, -2.79] p=2.5e-10 | #66 -4.72 [-6.53, -2.9] p=7.1e-06; #73 -3.61 [-4.44, -2.79] p=2.5e-10 |
| A_wt_4to5 | #123 +16.7 [+14.6, +18.7] p=3.3e-18 | #123 +16.7 [+14.6, +18.7] p=3.3e-18 | #66 +11.9 [+9.08, +14.8] p=4.8e-10; #14 +7.48 [+4.06, +10.9] p=9.0e-05 | #66 +11.9 [+9.08, +14.8] p=4.8e-10; #14 +7.48 [+4.06, +10.9] p=9.0e-05 | #66 +11.9 [+9.08, +14.8] p=4.8e-10; #14 +7.48 [+4.06, +10.9] p=9.0e-05 | #66 +11.9 [+9.08, +14.8] p=4.8e-10; #94 +6.8 [+4.08, +9.52] p=1.4e-05 |
| A_wt_5to6 | #123 -6.37 [-8.29, -4.46] p=7.6e-08; #49 -3.18 [-4.6, -1.76] p=6.9e-05 | #123 -6.37 [-8.29, -4.46] p=7.6e-08; #49 -3.18 [-4.6, -1.76] p=6.9e-05 | #66 -4.43 [-6.58, -2.29] p=1.8e-04; #15 -1.26 [-1.9, -0.626] p=3.0e-04; #105 -1.05 [-1.5, -0.605] p=4.1e-05 | #66 -4.43 [-6.58, -2.29] p=1.8e-04; #40 -1.24 [-1.83, -0.641] p=1.8e-04; #67 -0.877 [-1.15, -0.606] p=2.5e-07 | #14 -3.98 [-5.21, -2.74] p=1.5e-07; #67 -0.916 [-1.19, -0.645] p=7.2e-08 | #14 -3.98 [-5.21, -2.74] p=1.5e-07; #67 -0.916 [-1.19, -0.645] p=7.2e-08 |
| B_stage1 | #84 -2.06 [-3.04, -1.08] p=9.4e-05 | #84 -2.06 [-3.04, -1.08] p=9.4e-05 | none | none | none | none |
| B_stage2 | none | #177 +0.716 [+0.428, +1] p=5.3e-06 | none | none | none | none |
| B_stage3 | #89 +4 [+1.9, +6.1] p=3.1e-04 | #216 +0.496 [+0.292, +0.7] p=7.6e-06 | #54 +1.88 [+0.916, +2.85] p=2.5e-04 | #26 +0.994 [+0.536, +1.45] p=5.4e-05 | #26 +0.994 [+0.536, +1.45] p=5.4e-05 | #375 +0.38 [+0.217, +0.543] p=1.5e-05 |
| B_stage4 | #74 +2.86 [+1.39, +4.33] p=2.4e-04 | #70 +1.15 [+0.582, +1.72] p=1.4e-04 | none | none | none | none |
| B_stage5 | none | #201 -0.619 [-0.906, -0.332] p=5.4e-05 | #119 +1.1 [+0.569, +1.62] p=9.4e-05 | #119 +1.1 [+0.569, +1.62] p=9.4e-05 | #119 +1.1 [+0.569, +1.62] p=9.4e-05 | #1100 +0.313 [+0.178, +0.448] p=2.1e-05 |
| B_stage6 | #89 +5.11 [+2.8, +7.42] p=3.6e-05 | #89 +5.11 [+2.8, +7.42] p=3.6e-05 | #50 -4.56 [-6.89, -2.22] p=2.8e-04; #118 +1.85 [+0.881, +2.83] p=3.1e-04 | #14 +3.44 [+1.71, +5.18] p=1.8e-04; #167 +0.784 [+0.413, +1.15] p=7.6e-05 | #15 +2.6 [+1.55, +3.66] p=5.7e-06 | #15 +2.6 [+1.55, +3.66] p=5.7e-06; #1364 +0.954 [+0.583, +1.33] p=2.7e-06; #1886 +0.159 [+0.0896, +0.229] p=2.3e-05 |

### bout rate (bouts/min)

| contrast | n | v1 selected (full 1024) | v2 selected (full 4096) | v1 behaviour neurons | v2 behaviour neurons |
|---|---|---|---|---|---|
| A_het_1to2 (het, social habituation -> odour) | 36 | #800 +17.7 [+14.9, +20.4] p=6.2e-15 | #24 +20.9 [+18.1, +23.8] p=1.1e-16 | nose-nose #611: +6.32 [+4.85, +7.8] p=2.7e-10 (rank 193 by |tau|); nose-tail #414: +1.51 [+0.328, +2.69] p=1.4e-02 (rank 665 by |tau|) | nose-nose #3461: -0.509 [-1.44, +0.424] p=2.8e-01 (rank 2619 by |tau|); nose-tail #1780: +5.39 [+3.4, +7.38] p=3.6e-06 (rank 604 by |tau|) |
| A_het_2to3 (het, social odour -> post) | 36 | #673 -16.7 [-19.2, -14.2] p=1.5e-15 | #24 -22.2 [-25.7, -18.7] p=7.3e-15 | nose-nose #611: -7.13 [-8.51, -5.76] p=2.1e-12 (rank 186 by |tau|); nose-tail #414: -3.43 [-4.67, -2.18] p=2.7e-06 (rank 403 by |tau|) | nose-nose #3461: -0.209 [-1.03, +0.607] p=6.1e-01 (rank 3397 by |tau|); nose-tail #1780: -7.26 [-9.12, -5.4] p=2.5e-09 (rank 488 by |tau|) |
| A_het_4to5 (het, fear habituation -> odour) | 36 | #526 +14.1 [+11.8, +16.4] p=1.8e-14 | #255 +14.4 [+11.8, +17] p=4.5e-13 | nose-nose #611: +8.06 [+6.42, +9.7] p=8.9e-12 (rank 184 by |tau|); nose-tail #414: +6.42 [+5.07, +7.77] p=2.1e-11 (rank 317 by |tau|) | nose-nose #3461: +2.74 [+1.81, +3.67] p=7.7e-07 (rank 1701 by |tau|); nose-tail #1780: +5.46 [+4.18, +6.74] p=3.1e-10 (rank 910 by |tau|) |
| A_het_5to6 (het, fear odour -> post) | 36 | #234 -8.21 [-9.89, -6.53] p=1.1e-11 | #271 -7.79 [-10.3, -5.33] p=2.1e-07 | nose-nose #611: -2.77 [-4.34, -1.21] p=9.6e-04 (rank 245 by |tau|); nose-tail #414: -1.61 [-2.87, -0.356] p=1.3e-02 (rank 447 by |tau|) | nose-nose #3461: -0.622 [-1.49, +0.244] p=1.5e-01 (rank 2065 by |tau|); nose-tail #1780: -2.27 [-3.43, -1.11] p=3.4e-04 (rank 711 by |tau|) |
| A_wt_1to2 (wt, social habituation -> odour) | 36 | #800 +16.7 [+14.1, +19.3] p=7.3e-15 | #17 +21.5 [+18.9, +24.1] p=2.0e-18 | nose-nose #611: +5.98 [+4.09, +7.86] p=2.0e-07 (rank 239 by |tau|); nose-tail #414: +1.24 [-0.135, +2.62] p=7.6e-02 (rank 749 by |tau|) | nose-nose #3461: -1.5 [-2.37, -0.623] p=1.4e-03 (rank 1881 by |tau|); nose-tail #1780: +4.93 [+3.42, +6.44] p=1.1e-07 (rank 695 by |tau|) |
| A_wt_2to3 (wt, social odour -> post) | 36 | #17 -17.4 [-19.6, -15.2] p=8.1e-18 | #24 -22.2 [-25.1, -19.4] p=2.2e-17 | nose-nose #611: -7.64 [-9.08, -6.2] p=1.2e-12 (rank 201 by |tau|); nose-tail #414: -3.85 [-4.97, -2.73] p=4.2e-08 (rank 420 by |tau|) | nose-nose #3461: +0.515 [-0.203, +1.23] p=1.5e-01 (rank 2906 by |tau|); nose-tail #1780: -7.72 [-9.47, -5.98] p=1.3e-10 (rank 492 by |tau|) |
| A_wt_4to5 (wt, fear habituation -> odour) | 36 | #815 +12.3 [+10.6, +14] p=1.5e-16 | #2150 +13.1 [+11.4, +14.8] p=2.4e-17 | nose-nose #611: +8.4 [+7.24, +9.55] p=1.3e-16 (rank 93 by |tau|); nose-tail #414: +7.08 [+6.16, +7.99] p=2.2e-17 (rank 228 by |tau|) | nose-nose #3461: +3.47 [+2.64, +4.3] p=5.2e-10 (rank 1434 by |tau|); nose-tail #1780: +5.11 [+4.16, +6.06] p=7.8e-13 (rank 921 by |tau|) |
| A_wt_5to6 (wt, fear odour -> post) | 36 | #234 -7.64 [-9.08, -6.21] p=1.0e-12 | #1537 -7.06 [-8.52, -5.59] p=1.6e-11 | nose-nose #611: -3.58 [-4.89, -2.27] p=2.9e-06 (rank 175 by |tau|); nose-tail #414: -2.89 [-4.05, -1.73] p=1.4e-05 (rank 288 by |tau|) | nose-nose #3461: -1.13 [-2.03, -0.223] p=1.6e-02 (rank 1847 by |tau|); nose-tail #1780: -2.36 [-3.24, -1.49] p=3.9e-06 (rank 955 by |tau|) |
| B_stage1 (het vs wt, stage 1) | 72 | #337 +9.12 [+5.44, +12.8] p=7.8e-06 | #3544 +4.78 [+2.79, +6.77] p=1.1e-05 | nose-nose #611: +1.21 [-0.476, +2.89] p=1.6e-01 (rank 465 by |tau|); nose-tail #414: +0.294 [-1.35, +1.94] p=7.2e-01 (rank 865 by |tau|) | nose-nose #3461: -0.661 [-1.87, +0.551] p=2.8e-01 (rank 1693 by |tau|); nose-tail #1780: +0.83 [-1.35, +3.01] p=4.5e-01 (rank 1420 by |tau|) |
| B_stage2 (het vs wt, stage 2) | 72 | #337 +10.9 [+6.36, +15.5] p=1.4e-05 | none | nose-nose #611: +1.55 [-0.417, +3.52] p=1.2e-01 (rank 313 by |tau|); nose-tail #414: +0.563 [-0.386, +1.51] p=2.4e-01 (rank 669 by |tau|) | nose-nose #3461: +0.326 [-0.689, +1.34] p=5.2e-01 (rank 1946 by |tau|); nose-tail #1780: +1.29 [-1.5, +4.07] p=3.6e-01 (rank 581 by |tau|) |
| B_stage3 (het vs wt, stage 3) | 72 | #216 +3.39 [+1.97, +4.8] p=1.4e-05 | none | nose-nose #611: +2.06 [+0.0685, +4.04] p=4.3e-02 (rank 214 by |tau|); nose-tail #414: +0.987 [-0.664, +2.64] p=2.4e-01 (rank 591 by |tau|) | nose-nose #3461: -0.398 [-1.61, +0.813] p=5.1e-01 (rank 2397 by |tau|); nose-tail #1780: +1.75 [+0.216, +3.29] p=2.6e-02 (rank 547 by |tau|) |
| B_stage4 (het vs wt, stage 4) | 72 | none | none | nose-nose #611: +2.29 [+0.778, +3.8] p=3.8e-03 (rank 33 by |tau|); nose-tail #414: +1.26 [-0.0346, +2.55] p=5.6e-02 (rank 194 by |tau|) | nose-nose #3461: +0.659 [-0.71, +2.03] p=3.4e-01 (rank 1829 by |tau|); nose-tail #1780: +0.754 [+0.109, +1.4] p=2.3e-02 (rank 1573 by |tau|) |
| B_stage5 (het vs wt, stage 5) | 72 | #337 +8.45 [+5.27, +11.6] p=2.6e-06 | none | nose-nose #611: +1.95 [-0.331, +4.24] p=9.2e-02 (rank 219 by |tau|); nose-tail #414: +0.596 [-0.672, +1.86] p=3.5e-01 (rank 750 by |tau|) | nose-nose #3461: -0.0704 [-1.24, +1.1] p=9.1e-01 (rank 3591 by |tau|); nose-tail #1780: +1.1 [-0.578, +2.78] p=1.9e-01 (rank 1261 by |tau|) |
| B_stage6 (het vs wt, stage 6) | 72 | #731 +7.51 [+4.56, +10.5] p=6.4e-06 | #2907 +6.48 [+3.88, +9.07] p=7.8e-06 | nose-nose #611: +2.76 [+0.777, +4.74] p=7.1e-03 (rank 143 by |tau|); nose-tail #414: +1.88 [+0.603, +3.15] p=4.5e-03 (rank 339 by |tau|) | nose-nose #3461: +0.433 [-0.781, +1.65] p=4.8e-01 (rank 2774 by |tau|); nose-tail #1780: +1.2 [-0.12, +2.52] p=7.4e-02 (rank 1609 by |tau|) |


Smaller prefixes (selected neurons): 

| contrast | v1 p128 | v1 p256 | v2 p128 | v2 p256 | v2 p512 | v2 p2048 |
|---|---|---|---|---|---|---|
| A_het_1to2 | #40 +15.6 [+13, +18.1] p=1.6e-14 | #40 +15.6 [+13, +18.1] p=1.6e-14 | #24 +20.9 [+18.1, +23.8] p=1.1e-16 | #24 +20.9 [+18.1, +23.8] p=1.1e-16 | #24 +20.9 [+18.1, +23.8] p=1.1e-16 | #24 +20.9 [+18.1, +23.8] p=1.1e-16 |
| A_het_2to3 | #17 -16.1 [-18.2, -14] p=3.1e-17 | #150 -16.1 [-18.5, -13.8] p=8.8e-16 | #24 -22.2 [-25.7, -18.7] p=7.3e-15 | #24 -22.2 [-25.7, -18.7] p=7.3e-15 | #24 -22.2 [-25.7, -18.7] p=7.3e-15 | #24 -22.2 [-25.7, -18.7] p=7.3e-15 |
| A_het_4to5 | #71 +12.1 [+10.5, +13.8] p=7.1e-17 | #71 +12.1 [+10.5, +13.8] p=7.1e-17 | #91 +11.9 [+9.53, +14.4] p=7.4e-12 | #255 +14.4 [+11.8, +17] p=4.5e-13 | #255 +14.4 [+11.8, +17] p=4.5e-13 | #255 +14.4 [+11.8, +17] p=4.5e-13 |
| A_het_5to6 | #17 -6.33 [-8.5, -4.16] p=9.8e-07; #49 -5.3 [-7.1, -3.5] p=1.0e-06 | #234 -8.21 [-9.89, -6.53] p=1.1e-11 | #91 -7.21 [-9.15, -5.28] p=6.8e-09 | #91 -7.21 [-9.15, -5.28] p=6.8e-09 | #271 -7.79 [-10.3, -5.33] p=2.1e-07 | #271 -7.79 [-10.3, -5.33] p=2.1e-07 |
| A_wt_1to2 | #40 +16.1 [+13.3, +19] p=1.6e-13 | #169 +16.2 [+13.7, +18.8] p=5.1e-15 | #17 +21.5 [+18.9, +24.1] p=2.0e-18 | #17 +21.5 [+18.9, +24.1] p=2.0e-18 | #17 +21.5 [+18.9, +24.1] p=2.0e-18 | #17 +21.5 [+18.9, +24.1] p=2.0e-18 |
| A_wt_2to3 | #17 -17.4 [-19.6, -15.2] p=8.1e-18 | #17 -17.4 [-19.6, -15.2] p=8.1e-18 | #24 -22.2 [-25.1, -19.4] p=2.2e-17 | #24 -22.2 [-25.1, -19.4] p=2.2e-17 | #24 -22.2 [-25.1, -19.4] p=2.2e-17 | #24 -22.2 [-25.1, -19.4] p=2.2e-17 |
| A_wt_4to5 | #17 +10.8 [+8.87, +12.7] p=2.5e-13 | #17 +10.8 [+8.87, +12.7] p=2.5e-13 | #25 -11.7 [-14.7, -8.62] p=4.1e-09; #91 +10.6 [+7.24, +13.9] p=2.5e-07 | #211 +12 [+10.1, +13.9] p=6.3e-15 | #273 -12.6 [-15.1, -10.1] p=4.2e-12 | #963 +12.8 [+10.6, +14.9] p=8.2e-14 |
| A_wt_5to6 | #17 -6.68 [-8.59, -4.76] p=3.1e-08; #79 -5.62 [-7.09, -4.15] p=6.1e-09 | #234 -7.64 [-9.08, -6.21] p=1.0e-12 | #17 -6.41 [-7.73, -5.08] p=1.4e-11 | #211 -6.81 [-8.51, -5.1] p=1.4e-09 | #211 -6.81 [-8.51, -5.1] p=1.4e-09 | #1537 -7.06 [-8.52, -5.59] p=1.6e-11 |
| B_stage1 | none | #177 +8.64 [+4.55, +12.7] p=9.2e-05 | #32 +7.57 [+3.69, +11.4] p=2.8e-04 | none | none | none |
| B_stage2 | none | #183 -10.2 [-14.8, -5.48] p=5.5e-05 | #8 +4.31 [+2.39, +6.23] p=2.9e-05; #17 -8.17 [-12.2, -4.15] p=1.3e-04 | #8 +4.31 [+2.39, +6.23] p=2.9e-05; #17 -8.17 [-12.2, -4.15] p=1.3e-04; #241 +4.38 [+2.41, +6.36] p=3.7e-05 | #8 +4.31 [+2.39, +6.23] p=2.9e-05 | none |
| B_stage3 | #38 +1.84 [+0.892, +2.78] p=2.4e-04 | #216 +3.39 [+1.97, +4.8] p=1.4e-05; #22 +5.11 [+2.65, +7.56] p=9.5e-05 | none | none | none | none |
| B_stage4 | none | none | none | none | none | none |
| B_stage5 | none | none | #8 +3.87 [+1.89, +5.85] p=2.3e-04 | #238 -1.95 [-2.83, -1.07] p=4.4e-05 | #238 -1.95 [-2.83, -1.07] p=4.4e-05 | #1261 +3.42 [+1.94, +4.89] p=1.8e-05 |
| B_stage6 | #38 +2.33 [+1.33, +3.33] p=2.0e-05 | #164 +4.14 [+2.1, +6.19] p=1.8e-04; #90 +2.64 [+1.31, +3.98] p=1.9e-04 | #118 +3.63 [+1.8, +5.46] p=2.0e-04 | #168 -4.23 [-6.26, -2.21] p=9.9e-05 | #114 +3.56 [+2.05, +5.08] p=1.5e-05 | #1560 +6.14 [+3.67, +8.6] p=7.8e-06 |

### latency to first bout (s)

| contrast | n | v1 selected (full 1024) | v2 selected (full 4096) | v1 behaviour neurons | v2 behaviour neurons |
|---|---|---|---|---|---|
| A_het_1to2 (het, social habituation -> odour) | 36 | #119 +389 [+265, +514] p=2.7e-07; #234 -89.7 [-125, -54.2] p=1.2e-05 | #220 +568 [+459, +678] p=2.2e-12 | nose-nose #611: -4.39 [-9.04, +0.262] p=6.4e-02 (rank 830 by |tau|); nose-tail #414: -4.22 [-11.4, +2.94] p=2.4e-01 (rank 839 by |tau|) | nose-nose #3461: +12.4 [-5.47, +30.2] p=1.7e-01 (rank 2917 by |tau|); nose-tail #1780: -20.8 [-37.7, -3.9] p=1.7e-02 (rank 2467 by |tau|) |
| A_het_2to3 (het, social odour -> post) | 36 | #285 +858 [+807, +908] p=1.1e-28 | #795 -472 [-574, -369] p=5.3e-11; #843 -297 [-408, -185] p=5.3e-06 | nose-nose #611: +8.86 [+3.02, +14.7] p=4.0e-03 (rank 673 by |tau|); nose-tail #414: +9.53 [+3.84, +15.2] p=1.7e-03 (rank 644 by |tau|) | nose-nose #3461: +0.856 [-18.4, +20.1] p=9.3e-01 (rank 4014 by |tau|); nose-tail #1780: +19.8 [+5.87, +33.8] p=6.7e-03 (rank 2362 by |tau|) |
| A_het_4to5 (het, fear habituation -> odour) | 36 | #483 -739 [-832, -645] p=1.1e-17 | #2012 -726 [-824, -628] p=7.4e-17 | nose-nose #611: -261 [-372, -151] p=3.0e-05 (rank 697 by |tau|); nose-tail #414: -367 [-493, -240] p=1.1e-06 (rank 476 by |tau|) | nose-nose #3461: -148 [-235, -60.7] p=1.5e-03 (rank 2452 by |tau|); nose-tail #1780: -387 [-513, -260] p=4.1e-07 (rank 1119 by |tau|) |
| A_het_5to6 (het, fear odour -> post) | 36 | #285 +871 [+861, +881] p=2.1e-53 | #1216 -266 [-368, -164] p=7.1e-06; #3611 +111 [+69.3, +153] p=5.5e-06 | nose-nose #611: +12.7 [+6.63, +18.8] p=1.6e-04 (rank 671 by |tau|); nose-tail #414: +16.1 [+7.12, +25] p=8.6e-04 (rank 550 by |tau|) | nose-nose #3461: +1.62 [-12.1, +15.4] p=8.1e-01 (rank 3969 by |tau|); nose-tail #1780: +20.2 [+11.6, +28.9] p=3.5e-05 (rank 2428 by |tau|) |
| A_wt_1to2 (wt, social habituation -> odour) | 36 | #691 +455 [+351, +560] p=1.8e-10 | #1897 +497 [+381, +614] p=3.0e-10; #2854 -583 [-809, -357] p=9.0e-06 | nose-nose #611: -6.04 [-12, -0.0828] p=4.7e-02 (rank 923 by |tau|); nose-tail #414: -12.8 [-37, +11.4] p=2.9e-01 (rank 823 by |tau|) | nose-nose #3461: +16.1 [+3.84, +28.4] p=1.2e-02 (rank 3420 by |tau|); nose-tail #1780: -24.9 [-74.8, +25.1] p=3.2e-01 (rank 2903 by |tau|) |
| A_wt_2to3 (wt, social odour -> post) | 36 | #49 +853 [+821, +885] p=2.0e-35 | #2696 +453 [+309, +597] p=2.3e-07; #1826 -549 [-725, -373] p=3.4e-07 | nose-nose #611: +16.5 [+7.94, +25.1] p=4.1e-04 (rank 522 by |tau|); nose-tail #414: +7.2 [+0.037, +14.4] p=4.9e-02 (rank 787 by |tau|) | nose-nose #3461: +10.6 [-3.01, +24.3] p=1.2e-01 (rank 3257 by |tau|); nose-tail #1780: +7.86 [+1.01, +14.7] p=2.6e-02 (rank 3539 by |tau|) |
| A_wt_4to5 (wt, fear habituation -> odour) | 36 | #410 -829 [-885, -773] p=1.3e-26 | #3811 -792 [-864, -720] p=2.9e-22 | nose-nose #611: -322 [-437, -208] p=1.9e-06 (rank 689 by |tau|); nose-tail #414: -442 [-569, -315] p=3.2e-08 (rank 492 by |tau|) | nose-nose #3461: -207 [-311, -103] p=2.8e-04 (rank 2251 by |tau|); nose-tail #1780: -563 [-690, -436] p=1.3e-10 (rank 680 by |tau|) |
| A_wt_5to6 (wt, fear odour -> post) | 36 | #49 +817 [+748, +885] p=1.9e-23 | #2775 -304 [-408, -200] p=1.0e-06; #11 -299 [-396, -201] p=4.8e-07 | nose-nose #611: +17.5 [+7.01, +28] p=1.8e-03 (rank 465 by |tau|); nose-tail #414: +12.9 [+5.9, +19.8] p=6.4e-04 (rank 621 by |tau|) | nose-nose #3461: -0.972 [-13.9, +12] p=8.8e-01 (rank 4022 by |tau|); nose-tail #1780: +13.2 [+4.83, +21.5] p=2.9e-03 (rank 2981 by |tau|) |
| B_stage1 (het vs wt, stage 1) | 72 | none | none | nose-nose #611: -4.89 [-12.4, +2.62] p=2.0e-01 (rank 885 by |tau|); nose-tail #414: -13 [-38.2, +12.1] p=3.0e-01 (rank 726 by |tau|) | nose-nose #3461: +5.28 [-6.74, +17.3] p=3.8e-01 (rank 3637 by |tau|); nose-tail #1780: -8.04 [-61.1, +45] p=7.6e-01 (rank 3423 by |tau|) |
| B_stage2 (het vs wt, stage 2) | 72 | none | none | nose-nose #611: -3.24 [-6.84, +0.358] p=7.7e-02 (rank 741 by |tau|); nose-tail #414: -4.42 [-9.18, +0.338] p=6.8e-02 (rank 664 by |tau|) | nose-nose #3461: +1.52 [-18.4, +21.4] p=8.8e-01 (rank 3632 by |tau|); nose-tail #1780: -3.97 [-8.66, +0.712] p=9.4e-02 (rank 3109 by |tau|) |
| B_stage3 (het vs wt, stage 3) | 72 | none | #4010 -41.7 [-58.7, -24.7] p=9.4e-06 | nose-nose #611: -10.9 [-20.8, -0.991] p=3.2e-02 (rank 547 by |tau|); nose-tail #414: -2.09 [-9.8, +5.62] p=5.9e-01 (rank 925 by |tau|) | nose-nose #3461: -8.26 [-21.6, +5.03] p=2.2e-01 (rank 2750 by |tau|); nose-tail #1780: +8 [-6.78, +22.8] p=2.8e-01 (rank 2776 by |tau|) |
| B_stage4 (het vs wt, stage 4) | 72 | none | none | nose-nose #611: -67.4 [-224, +88.9] p=3.9e-01 (rank 616 by |tau|); nose-tail #414: -78.6 [-255, +97.7] p=3.8e-01 (rank 545 by |tau|) | nose-nose #3461: -63.2 [-200, +73.8] p=3.6e-01 (rank 2323 by |tau|); nose-tail #1780: -186 [-361, -10.7] p=3.8e-02 (rank 357 by |tau|) |
| B_stage5 (het vs wt, stage 5) | 72 | none | none | nose-nose #611: -6.38 [-11.5, -1.25] p=1.6e-02 (rank 588 by |tau|); nose-tail #414: -3.65 [-7.85, +0.548] p=8.7e-02 (rank 762 by |tau|) | nose-nose #3461: -4.04 [-18.3, +10.2] p=5.7e-01 (rank 3150 by |tau|); nose-tail #1780: -9.6 [-15.4, -3.83] p=1.6e-03 (rank 2391 by |tau|) |
| B_stage6 (het vs wt, stage 6) | 72 | none | none | nose-nose #611: -11.2 [-23.1, +0.787] p=6.7e-02 (rank 491 by |tau|); nose-tail #414: -0.444 [-11.5, +10.6] p=9.4e-01 (rank 996 by |tau|) | nose-nose #3461: -1.46 [-14.2, +11.3] p=8.2e-01 (rank 3825 by |tau|); nose-tail #1780: -2.53 [-13.8, +8.69] p=6.5e-01 (rank 3620 by |tau|) |

### latency to first bout (s), POST HOC eligibility filter (code > 0 on >= 0.2% of frames)

| contrast | n | v1 selected (full 1024) | v2 selected (full 4096) | v1 behaviour neurons | v2 behaviour neurons |
|---|---|---|---|---|---|
| A_het_1to2 (het, social habituation -> odour) | 36 | #119 +389 [+265, +514] p=2.7e-07; #234 -89.7 [-125, -54.2] p=1.2e-05 | pending | nose-nose #611: -4.39 [-9.04, +0.262] p=6.4e-02 (rank 828 by |tau|); nose-tail #414: -4.22 [-11.4, +2.94] p=2.4e-01 (rank 837 by |tau|) | pending |
| A_het_2to3 (het, social odour -> post) | 36 | #285 +858 [+807, +908] p=1.1e-28 | pending | nose-nose #611: +8.86 [+3.02, +14.7] p=4.0e-03 (rank 671 by |tau|); nose-tail #414: +9.53 [+3.84, +15.2] p=1.7e-03 (rank 642 by |tau|) | pending |
| A_het_4to5 (het, fear habituation -> odour) | 36 | #483 -739 [-832, -645] p=1.1e-17 | pending | nose-nose #611: -261 [-372, -151] p=3.0e-05 (rank 696 by |tau|); nose-tail #414: -367 [-493, -240] p=1.1e-06 (rank 476 by |tau|) | pending |
| A_het_5to6 (het, fear odour -> post) | 36 | #285 +871 [+861, +881] p=2.1e-53 | pending | nose-nose #611: +12.7 [+6.63, +18.8] p=1.6e-04 (rank 669 by |tau|); nose-tail #414: +16.1 [+7.12, +25] p=8.6e-04 (rank 548 by |tau|) | pending |
| A_wt_1to2 (wt, social habituation -> odour) | 36 | #691 +455 [+351, +560] p=1.8e-10 | pending | nose-nose #611: -6.04 [-12, -0.0828] p=4.7e-02 (rank 921 by |tau|); nose-tail #414: -12.8 [-37, +11.4] p=2.9e-01 (rank 821 by |tau|) | pending |
| A_wt_2to3 (wt, social odour -> post) | 36 | #49 +853 [+821, +885] p=2.0e-35 | pending | nose-nose #611: +16.5 [+7.94, +25.1] p=4.1e-04 (rank 520 by |tau|); nose-tail #414: +7.2 [+0.037, +14.4] p=4.9e-02 (rank 785 by |tau|) | pending |
| A_wt_4to5 (wt, fear habituation -> odour) | 36 | #410 -829 [-885, -773] p=1.3e-26 | pending | nose-nose #611: -322 [-437, -208] p=1.9e-06 (rank 688 by |tau|); nose-tail #414: -442 [-569, -315] p=3.2e-08 (rank 492 by |tau|) | pending |
| A_wt_5to6 (wt, fear odour -> post) | 36 | #49 +817 [+748, +885] p=1.9e-23 | pending | nose-nose #611: +17.5 [+7.01, +28] p=1.8e-03 (rank 463 by |tau|); nose-tail #414: +12.9 [+5.9, +19.8] p=6.4e-04 (rank 619 by |tau|) | pending |
| B_stage1 (het vs wt, stage 1) | 72 | none | pending | nose-nose #611: -4.89 [-12.4, +2.62] p=2.0e-01 (rank 883 by |tau|); nose-tail #414: -13 [-38.2, +12.1] p=3.0e-01 (rank 724 by |tau|) | pending |
| B_stage2 (het vs wt, stage 2) | 72 | none | pending | nose-nose #611: -3.24 [-6.84, +0.358] p=7.7e-02 (rank 739 by |tau|); nose-tail #414: -4.42 [-9.18, +0.338] p=6.8e-02 (rank 662 by |tau|) | pending |
| B_stage3 (het vs wt, stage 3) | 72 | none | pending | nose-nose #611: -10.9 [-20.8, -0.991] p=3.2e-02 (rank 545 by |tau|); nose-tail #414: -2.09 [-9.8, +5.62] p=5.9e-01 (rank 923 by |tau|) | pending |
| B_stage4 (het vs wt, stage 4) | 72 | none | pending | nose-nose #611: -67.4 [-224, +88.9] p=3.9e-01 (rank 615 by |tau|); nose-tail #414: -78.6 [-255, +97.7] p=3.8e-01 (rank 544 by |tau|) | pending |
| B_stage5 (het vs wt, stage 5) | 72 | none | pending | nose-nose #611: -6.38 [-11.5, -1.25] p=1.6e-02 (rank 586 by |tau|); nose-tail #414: -3.65 [-7.85, +0.548] p=8.7e-02 (rank 760 by |tau|) | pending |
| B_stage6 (het vs wt, stage 6) | 72 | none | pending | nose-nose #611: -11.2 [-23.1, +0.787] p=6.7e-02 (rank 490 by |tau|); nose-tail #414: -0.444 [-11.5, +10.6] p=9.4e-01 (rank 994 by |tau|) | pending |


Smaller prefixes (selected neurons): 

| contrast | v1 p128 | v1 p256 | v2 p128 | v2 p256 | v2 p512 | v2 p2048 |
|---|---|---|---|---|---|---|
| A_het_1to2 | #119 +389 [+265, +514] p=2.7e-07 | #119 +389 [+265, +514] p=2.7e-07; #234 -89.7 [-125, -54.2] p=1.2e-05 | #50 +505 [+394, +616] p=6.7e-11; #25 +558 [+351, +765] p=4.5e-06 | #220 +568 [+459, +678] p=2.2e-12 | #220 +568 [+459, +678] p=2.2e-12 | #220 +568 [+459, +678] p=2.2e-12 |
| A_het_2to3 | #49 +857 [+806, +907] p=1.5e-28 | #49 +857 [+806, +907] p=1.5e-28 | #25 -394 [-508, -279] p=4.0e-08; #80 -393 [-562, -223] p=4.2e-05 | #25 -394 [-508, -279] p=4.0e-08; #220 -456 [-661, -251] p=7.5e-05 | #25 -394 [-508, -279] p=4.0e-08; #220 -456 [-661, -251] p=7.5e-05 | #795 -472 [-574, -369] p=5.3e-11; #843 -297 [-408, -185] p=5.3e-06 |
| A_het_4to5 | #77 -713 [-817, -609] p=6.8e-16 | #77 -713 [-817, -609] p=6.8e-16 | #88 -651 [-770, -533] p=4.4e-13 | #88 -651 [-770, -533] p=4.4e-13 | #88 -651 [-770, -533] p=4.4e-13 | #2012 -726 [-824, -628] p=7.4e-17 |
| A_het_5to6 | #49 +817 [+747, +887] p=3.6e-23 | #49 +817 [+747, +887] p=3.6e-23 | #13 -234 [-351, -117] p=2.7e-04; #73 +36.6 [+18.1, +55.1] p=3.2e-04 | #51 -95.9 [-138, -53.4] p=5.7e-05; #137 +23.7 [+12.7, +34.7] p=1.1e-04; #119 +47.2 [+24.6, +69.8] p=1.9e-04 | #361 -158 [-217, -98] p=5.3e-06; #267 -200 [-288, -113] p=4.8e-05 | #1216 -266 [-368, -164] p=7.1e-06 |
| A_wt_1to2 | #119 +433 [+317, +550] p=7.0e-09 | #119 +433 [+317, +550] p=7.0e-09 | #21 +396 [+271, +520] p=2.0e-07; #50 +539 [+351, +728] p=1.7e-06 | #178 +439 [+334, +543] p=4.4e-10; #144 +373 [+192, +555] p=1.9e-04 | #178 +439 [+334, +543] p=4.4e-10; #248 -220 [-317, -123] p=5.9e-05 | #1897 +497 [+381, +614] p=3.0e-10; #1423 +493 [+311, +675] p=4.0e-06 |
| A_wt_2to3 | #49 +853 [+821, +885] p=2.0e-35 | #49 +853 [+821, +885] p=2.0e-35 | #13 -424 [-523, -325] p=2.9e-10 | #13 -424 [-523, -325] p=2.9e-10 | #13 -424 [-523, -325] p=2.9e-10 | #1826 -438 [-557, -319] p=9.0e-09; #1434 -567 [-741, -394] p=1.4e-07 |
| A_wt_4to5 | #77 -788 [-869, -707] p=1.5e-20 | #77 -788 [-869, -707] p=1.5e-20 | #105 -706 [-812, -601] p=1.7e-15 | #198 -730 [-831, -630] p=1.4e-16 | #198 -730 [-831, -630] p=1.4e-16 | #2012 -773 [-853, -693] p=1.7e-20 |
| A_wt_5to6 | #49 +817 [+748, +885] p=1.9e-23 | #49 +817 [+748, +885] p=1.9e-23 | #11 -166 [-241, -91.4] p=7.0e-05; #21 -259 [-375, -142] p=7.5e-05 | #165 -200 [-296, -103] p=1.8e-04; #11 -204 [-298, -109] p=1.1e-04; #50 -394 [-582, -206] p=1.8e-04 | #273 -281 [-409, -152] p=8.6e-05; #322 +33.9 [+19.2, +48.6] p=4.7e-05; #303 -120 [-172, -67.9] p=5.2e-05 | #1091 -273 [-371, -176] p=2.0e-06; #718 +17.3 [+10.3, +24.2] p=1.5e-05 |
| B_stage1 | none | none | none | none | none | none |
| B_stage2 | none | none | none | none | none | none |
| B_stage3 | none | #235 -21.6 [-31.9, -11.2] p=9.8e-05 | none | none | none | none |
| B_stage4 | none | none | none | #163 -327 [-492, -161] p=1.9e-04 | none | none |
| B_stage5 | none | none | #120 +249 [+136, +362] p=4.1e-05 | #120 +249 [+136, +362] p=4.1e-05 | #120 +249 [+136, +362] p=4.1e-05 | none |
| B_stage6 | none | none | #120 +226 [+106, +347] p=3.7e-04 | none | none | none |

## ants

### per-video mean activation

| contrast | n | v1 selected (full 1024) | v2 selected (full 4096) | v1 behaviour neurons | v2 behaviour neurons |
|---|---|---|---|---|---|
| v2_1_vs_2 (v2 (ISTAnt) treatment 1 vs 2) | 44 | none | none | grooming-to-focal #90: +0.213 [-0.417, +0.842] p=5.0e-01 (rank 86 by |tau|) | grooming-to-focal #33: +0.283 [-0.235, +0.801] p=2.8e-01 (rank 36 by |tau|) |
| v3_2_vs_6 (v3 t=2 vs t=6) | 72 | none | none | grooming-to-focal #90: +0.398 [-0.186, +0.982] p=1.8e-01 (rank 23 by |tau|) | grooming-to-focal #33: +0.343 [-0.13, +0.816] p=1.5e-01 (rank 38 by |tau|) |
| v3_2_vs_8 (v3 t=2 vs t=8 (confounded with recording day)) | 73 | #74 +2.12 [+1.27, +2.96] p=4.1e-06; #37 +0.841 [+0.487, +1.19] p=1.1e-05; #275 -0.33 [-0.481, -0.18] p=4.3e-05; #223 -0.323 [-0.466, -0.18] p=2.6e-05; #680 +0.2 [+0.111, +0.288] p=3.1e-05 | #256 +0.358 [+0.227, +0.489] p=1.4e-06; #3922 +0.335 [+0.205, +0.464] p=2.3e-06 | grooming-to-focal #90: -0.541 [-1.15, +0.0653] p=7.9e-02 (rank 27 by |tau|) | grooming-to-focal #33: -0.284 [-0.765, +0.196] p=2.4e-01 (rank 82 by |tau|) |
| v4_2_vs_6 (v4 t=2 vs t=6) | 40 | none | none | grooming-to-focal #90: +0.0106 [-0.813, +0.834] p=9.8e-01 (rank 673 by |tau|) | grooming-to-focal #33: -0.26 [-0.846, +0.327] p=3.8e-01 (rank 82 by |tau|) |
| v4_infested_2_vs_6 (v4_infested t=2 vs t=6) | 41 | none | none | grooming-to-focal #90: -0.417 [-0.987, +0.153] p=1.5e-01 (rank 13 by |tau|) | grooming-to-focal #33: -0.226 [-0.755, +0.303] p=3.9e-01 (rank 65 by |tau|) |
| infested_vs_healthy_t2 (infested vs healthy, t=2 (not day-matched)) | 38 | #123 +5.04 [+3.04, +7.03] p=1.8e-05; #337 +0.289 [+0.169, +0.409] p=2.4e-05 | #113 +2.09 [+1.34, +2.84] p=2.7e-06 | grooming-to-focal #90: -1.87 [-2.61, -1.13] p=1.0e-05 (rank 17 by |tau|) | grooming-to-focal #33: -1.42 [-2.01, -0.836] p=2.0e-05 (rank 24 by |tau|) |
| infested_vs_healthy_t6 (infested vs healthy, t=6 (not day-matched)) | 43 | #123 +6.38 [+4.44, +8.33] p=1.1e-07; #491 +0.505 [+0.289, +0.722] p=3.1e-05; #275 +0.472 [+0.266, +0.678] p=4.2e-05 | #52 -4.25 [-5.43, -3.07] p=3.2e-08 | grooming-to-focal #90: -2.3 [-2.98, -1.61] p=9.1e-08 (rank 18 by |tau|) | grooming-to-focal #33: -1.39 [-1.92, -0.865] p=3.8e-06 (rank 45 by |tau|) |
| infested_vs_healthy_t2_6 (infested vs healthy, t=2+6 (not day-matched)) | 81 | #123 +5.73 [+4.36, +7.1] p=7.1e-12; #174 +0.614 [+0.344, +0.884] p=2.1e-05; #275 +0.362 [+0.233, +0.49] p=3.1e-07 | #52 -3.69 [-4.57, -2.82] p=7.8e-12; #59 +1.14 [+0.671, +1.6] p=5.9e-06; #1399 -0.119 [-0.168, -0.0702] p=6.5e-06 | grooming-to-focal #90: -2.11 [-2.6, -1.62] p=1.4e-12 (rank 17 by |tau|) | grooming-to-focal #33: -1.42 [-1.81, -1.03] p=2.1e-10 (rank 35 by |tau|) |

### per-video mean activation, POST HOC eligibility filter (code > 0 on >= 0.2% of frames)

| contrast | n | v1 selected (full 1024) | v2 selected (full 4096) | v1 behaviour neurons | v2 behaviour neurons |
|---|---|---|---|---|---|
| v2_1_vs_2 (v2 (ISTAnt) treatment 1 vs 2) | 44 | none | none | grooming-to-focal #90: +0.213 [-0.417, +0.842] p=5.0e-01 (rank 86 by |tau|) | grooming-to-focal #33: +0.283 [-0.235, +0.801] p=2.8e-01 (rank 34 by |tau|) |
| v3_2_vs_6 (v3 t=2 vs t=6) | 72 | none | none | grooming-to-focal #90: +0.398 [-0.186, +0.982] p=1.8e-01 (rank 23 by |tau|) | grooming-to-focal #33: +0.343 [-0.13, +0.816] p=1.5e-01 (rank 38 by |tau|) |
| v3_2_vs_8 (v3 t=2 vs t=8 (confounded with recording day)) | 73 | #74 +2.12 [+1.27, +2.96] p=4.1e-06; #37 +0.841 [+0.487, +1.19] p=1.1e-05; #275 -0.33 [-0.481, -0.18] p=4.3e-05; #223 -0.323 [-0.466, -0.18] p=2.6e-05; #680 +0.2 [+0.111, +0.288] p=3.1e-05 | #256 +0.358 [+0.227, +0.489] p=1.4e-06; #3922 +0.335 [+0.205, +0.464] p=2.3e-06 | grooming-to-focal #90: -0.541 [-1.15, +0.0653] p=7.9e-02 (rank 27 by |tau|) | grooming-to-focal #33: -0.284 [-0.765, +0.196] p=2.4e-01 (rank 82 by |tau|) |
| v4_2_vs_6 (v4 t=2 vs t=6) | 40 | none | none | grooming-to-focal #90: +0.0106 [-0.813, +0.834] p=9.8e-01 (rank 671 by |tau|) | grooming-to-focal #33: -0.26 [-0.846, +0.327] p=3.8e-01 (rank 82 by |tau|) |
| v4_infested_2_vs_6 (v4_infested t=2 vs t=6) | 41 | none | none | grooming-to-focal #90: -0.417 [-0.987, +0.153] p=1.5e-01 (rank 13 by |tau|) | grooming-to-focal #33: -0.226 [-0.755, +0.303] p=3.9e-01 (rank 65 by |tau|) |
| infested_vs_healthy_t2 (infested vs healthy, t=2 (not day-matched)) | 38 | #123 +5.04 [+3.04, +7.03] p=1.8e-05; #337 +0.289 [+0.169, +0.409] p=2.4e-05 | #113 +2.09 [+1.34, +2.84] p=2.7e-06 | grooming-to-focal #90: -1.87 [-2.61, -1.13] p=1.0e-05 (rank 17 by |tau|) | grooming-to-focal #33: -1.42 [-2.01, -0.836] p=2.0e-05 (rank 24 by |tau|) |
| infested_vs_healthy_t6 (infested vs healthy, t=6 (not day-matched)) | 43 | #123 +6.38 [+4.44, +8.33] p=1.1e-07; #491 +0.505 [+0.289, +0.722] p=3.1e-05; #275 +0.472 [+0.266, +0.678] p=4.2e-05 | #52 -4.25 [-5.43, -3.07] p=3.2e-08 | grooming-to-focal #90: -2.3 [-2.98, -1.61] p=9.1e-08 (rank 18 by |tau|) | grooming-to-focal #33: -1.39 [-1.92, -0.865] p=3.8e-06 (rank 45 by |tau|) |
| infested_vs_healthy_t2_6 (infested vs healthy, t=2+6 (not day-matched)) | 81 | #123 +5.73 [+4.36, +7.1] p=7.1e-12; #174 +0.614 [+0.344, +0.884] p=2.1e-05; #275 +0.362 [+0.233, +0.49] p=3.1e-07 | #52 -3.69 [-4.57, -2.82] p=7.8e-12; #59 +1.14 [+0.671, +1.6] p=5.9e-06; #1399 -0.119 [-0.168, -0.0702] p=6.5e-06; #750 -0.132 [-0.188, -0.0751] p=1.5e-05 | grooming-to-focal #90: -2.11 [-2.6, -1.62] p=1.4e-12 (rank 17 by |tau|) | grooming-to-focal #33: -1.42 [-1.81, -1.03] p=2.1e-10 (rank 35 by |tau|) |


Smaller prefixes (selected neurons): 

| contrast | v1 p128 | v1 p256 | v2 p128 | v2 p256 | v2 p512 | v2 p2048 |
|---|---|---|---|---|---|---|
| v2_1_vs_2 | none | none | none | none | none | none |
| v3_2_vs_6 | none | none | none | none | none | none |
| v3_2_vs_8 | #74 +2.12 [+1.27, +2.96] p=4.1e-06; #37 +0.841 [+0.487, +1.19] p=1.1e-05 | #74 +2.12 [+1.27, +2.96] p=4.1e-06; #37 +0.841 [+0.487, +1.19] p=1.1e-05; #133 -0.437 [-0.656, -0.217] p=1.8e-04 | #39 +1.92 [+0.966, +2.87] p=1.5e-04; #57 +0.909 [+0.49, +1.33] p=5.0e-05; #99 -0.52 [-0.753, -0.287] p=3.3e-05 | #39 +1.92 [+0.966, +2.87] p=1.5e-04; #57 +0.909 [+0.49, +1.33] p=5.0e-05; #99 -0.52 [-0.753, -0.287] p=3.3e-05 | #16 +1.35 [+0.725, +1.97] p=5.2e-05; #213 +0.558 [+0.358, +0.757] p=4.7e-07; #76 +2.08 [+1.13, +3.02] p=4.4e-05 | #57 +0.852 [+0.478, +1.23] p=2.4e-05; #99 -0.645 [-0.863, -0.428] p=1.1e-07; #1779 +0.178 [+0.0999, +0.256] p=2.3e-05 |
| v4_2_vs_6 | none | none | none | none | none | none |
| v4_infested_2_vs_6 | none | none | none | none | none | none |
| infested_vs_healthy_t2 | #123 +5.04 [+3.04, +7.03] p=1.8e-05 | #123 +5.04 [+3.04, +7.03] p=1.8e-05 | #52 -3.11 [-4.45, -1.78] p=4.8e-05; #95 +1.02 [+0.574, +1.48] p=5.6e-05 | #52 -3.11 [-4.45, -1.78] p=4.8e-05; #95 +1.02 [+0.574, +1.48] p=5.6e-05 | #52 -3.11 [-4.45, -1.78] p=4.8e-05; #95 +1.02 [+0.574, +1.48] p=5.6e-05 | #113 +2.09 [+1.34, +2.84] p=2.7e-06 |
| infested_vs_healthy_t6 | #123 +6.38 [+4.44, +8.33] p=1.1e-07 | #123 +6.38 [+4.44, +8.33] p=1.1e-07 | #52 -4.25 [-5.43, -3.07] p=3.2e-08; #26 +1.99 [+1.06, +2.93] p=1.0e-04 | #52 -4.25 [-5.43, -3.07] p=3.2e-08; #26 +1.99 [+1.06, +2.93] p=1.0e-04 | #52 -4.25 [-5.43, -3.07] p=3.2e-08; #286 +0.48 [+0.282, +0.677] p=1.6e-05 | #52 -4.25 [-5.43, -3.07] p=3.2e-08; #286 +0.48 [+0.282, +0.677] p=1.6e-05 |
| infested_vs_healthy_t2_6 | #123 +5.73 [+4.36, +7.1] p=7.1e-12; #86 +1.43 [+0.732, +2.12] p=1.1e-04 | #123 +5.73 [+4.36, +7.1] p=7.1e-12; #86 +1.43 [+0.732, +2.12] p=1.1e-04 | #52 -3.69 [-4.57, -2.82] p=7.8e-12; #113 +1.7 [+0.947, +2.45] p=2.4e-05 | #52 -3.69 [-4.57, -2.82] p=7.8e-12; #113 +1.7 [+0.947, +2.45] p=2.4e-05 | #52 -3.69 [-4.57, -2.82] p=7.8e-12; #113 +1.7 [+0.947, +2.45] p=2.4e-05 | #52 -3.69 [-4.57, -2.82] p=7.8e-12; #113 +1.7 [+0.947, +2.45] p=2.4e-05; #1399 -0.122 [-0.17, -0.0737] p=3.1e-06; #1347 +0.189 [+0.108, +0.27] p=1.4e-05 |

### bout rate (bouts/min)

| contrast | n | v1 selected (full 1024) | v2 selected (full 4096) | v1 behaviour neurons | v2 behaviour neurons |
|---|---|---|---|---|---|
| v2_1_vs_2 (v2 (ISTAnt) treatment 1 vs 2) | 44 | none | none | grooming-to-focal #90: +0.117 [-1.17, +1.4] p=8.5e-01 (rank 759 by |tau|) | grooming-to-focal #33: +0.442 [-1.4, +2.29] p=6.3e-01 (rank 1435 by |tau|) |
| v3_2_vs_6 (v3 t=2 vs t=6) | 72 | none | none | grooming-to-focal #90: +0.896 [-0.74, +2.53] p=2.8e-01 (rank 289 by |tau|) | grooming-to-focal #33: +1.02 [-0.53, +2.58] p=1.9e-01 (rank 573 by |tau|) |
| v3_2_vs_8 (v3 t=2 vs t=8 (confounded with recording day)) | 73 | #240 +10.8 [+7.1, +14.5] p=3.1e-07; #275 -6 [-8.32, -3.68] p=2.4e-06; #896 +6.61 [+3.57, +9.64] p=4.8e-05 | #3652 +8.56 [+5.9, +11.2] p=3.4e-08; #99 -7.08 [-10, -4.14] p=8.7e-06 | grooming-to-focal #90: -0.612 [-2.26, +1.03] p=4.6e-01 (rank 556 by |tau|) | grooming-to-focal #33: -0.758 [-2.34, +0.826] p=3.4e-01 (rank 1282 by |tau|) |
| v4_2_vs_6 (v4 t=2 vs t=6) | 40 | none | none | grooming-to-focal #90: +0.197 [-2.45, +2.85] p=8.8e-01 (rank 681 by |tau|) | grooming-to-focal #33: -1.4 [-3.83, +1.04] p=2.5e-01 (rank 375 by |tau|) |
| v4_infested_2_vs_6 (v4_infested t=2 vs t=6) | 41 | none | none | grooming-to-focal #90: -0.462 [-1.52, +0.592] p=3.8e-01 (rank 442 by |tau|) | grooming-to-focal #33: -0.499 [-1.82, +0.818] p=4.5e-01 (rank 1059 by |tau|) |
| infested_vs_healthy_t2 (infested vs healthy, t=2 (not day-matched)) | 38 | #86 +8.77 [+5.21, +12.3] p=2.6e-05; #62 +3.77 [+2.38, +5.16] p=4.2e-06 | #3260 +10 [+6.8, +13.2] p=6.3e-07 | grooming-to-focal #90: -4.64 [-6.75, -2.54] p=1.3e-04 (rank 109 by |tau|) | grooming-to-focal #33: -4.65 [-6.96, -2.34] p=3.1e-04 (rank 248 by |tau|) |
| infested_vs_healthy_t6 (infested vs healthy, t=6 (not day-matched)) | 43 | #99 +11 [+7.92, +14.1] p=8.0e-09 | #1779 +13.9 [+10.8, +16.9] p=2.5e-11 | grooming-to-focal #90: -5.3 [-7.3, -3.31] p=9.9e-06 (rank 135 by |tau|) | grooming-to-focal #33: -3.75 [-5.3, -2.21] p=2.1e-05 (rank 590 by |tau|) |
| infested_vs_healthy_t2_6 (infested vs healthy, t=2+6 (not day-matched)) | 81 | #703 +9.49 [+6.93, +12] p=1.8e-10; #86 +7.41 [+4.8, +10] p=2.7e-07; #275 +4.65 [+2.55, +6.75] p=3.3e-05 | #1085 -11.1 [-13.7, -8.63] p=7.9e-12; #55 +7.6 [+5.01, +10.2] p=1.2e-07 | grooming-to-focal #90: -5 [-6.4, -3.6] p=2.8e-09 (rank 112 by |tau|) | grooming-to-focal #33: -4.23 [-5.59, -2.87] p=5.3e-08 (rank 386 by |tau|) |

### bout rate (bouts/min), POST HOC eligibility filter (code > 0 on >= 0.2% of frames)

| contrast | n | v1 selected (full 1024) | v2 selected (full 4096) | v1 behaviour neurons | v2 behaviour neurons |
|---|---|---|---|---|---|
| v2_1_vs_2 (v2 (ISTAnt) treatment 1 vs 2) | 44 | none | pending | grooming-to-focal #90: +0.117 [-1.17, +1.4] p=8.5e-01 (rank 745 by |tau|) | pending |
| v3_2_vs_6 (v3 t=2 vs t=6) | 72 | none | pending | grooming-to-focal #90: +0.896 [-0.74, +2.53] p=2.8e-01 (rank 289 by |tau|) | pending |
| v3_2_vs_8 (v3 t=2 vs t=8 (confounded with recording day)) | 73 | #240 +10.8 [+7.1, +14.5] p=3.1e-07; #275 -6 [-8.32, -3.68] p=2.4e-06; #896 +6.61 [+3.57, +9.64] p=4.8e-05 | pending | grooming-to-focal #90: -0.612 [-2.26, +1.03] p=4.6e-01 (rank 556 by |tau|) | pending |
| v4_2_vs_6 (v4 t=2 vs t=6) | 40 | none | pending | grooming-to-focal #90: +0.197 [-2.45, +2.85] p=8.8e-01 (rank 678 by |tau|) | pending |
| v4_infested_2_vs_6 (v4_infested t=2 vs t=6) | 41 | none | pending | grooming-to-focal #90: -0.462 [-1.52, +0.592] p=3.8e-01 (rank 441 by |tau|) | pending |
| infested_vs_healthy_t2 (infested vs healthy, t=2 (not day-matched)) | 38 | #86 +8.77 [+5.21, +12.3] p=2.6e-05; #62 +3.77 [+2.38, +5.16] p=4.2e-06 | pending | grooming-to-focal #90: -4.64 [-6.75, -2.54] p=1.3e-04 (rank 109 by |tau|) | pending |
| infested_vs_healthy_t6 (infested vs healthy, t=6 (not day-matched)) | 43 | #99 +11 [+7.92, +14.1] p=8.0e-09 | pending | grooming-to-focal #90: -5.3 [-7.3, -3.31] p=9.9e-06 (rank 135 by |tau|) | pending |
| infested_vs_healthy_t2_6 (infested vs healthy, t=2+6 (not day-matched)) | 81 | #703 +9.49 [+6.93, +12] p=1.8e-10; #86 +7.41 [+4.8, +10] p=2.7e-07; #275 +4.65 [+2.55, +6.75] p=3.3e-05 | pending | grooming-to-focal #90: -5 [-6.4, -3.6] p=2.8e-09 (rank 112 by |tau|) | pending |


Smaller prefixes (selected neurons): 

| contrast | v1 p128 | v1 p256 | v2 p128 | v2 p256 | v2 p512 | v2 p2048 |
|---|---|---|---|---|---|---|
| v2_1_vs_2 | none | none | none | none | none | none |
| v3_2_vs_6 | none | none | none | none | none | none |
| v3_2_vs_8 | #74 +10.1 [+6.81, +13.3] p=6.6e-08; #37 +4.76 [+2.58, +6.94] p=4.4e-05 | #240 +10.8 [+7.1, +14.5] p=3.1e-07; #133 -4.27 [-5.84, -2.7] p=8.0e-07 | #57 +8.02 [+5.08, +11] p=1.0e-06; #99 -6.86 [-9.51, -4.21] p=2.2e-06; #109 +3.2 [+1.75, +4.66] p=4.1e-05 | #57 +8.02 [+5.08, +11] p=1.0e-06; #99 -6.86 [-9.51, -4.21] p=2.2e-06; #109 +3.2 [+1.75, +4.66] p=4.1e-05 | #57 +8.02 [+5.08, +11] p=1.0e-06; #99 -6.86 [-9.51, -4.21] p=2.2e-06; #355 +4.02 [+2.29, +5.76] p=1.7e-05 | #57 +8.02 [+5.08, +11] p=1.0e-06; #99 -6.86 [-9.51, -4.21] p=2.2e-06; #355 +4.02 [+2.29, +5.76] p=1.7e-05 |
| v4_2_vs_6 | none | none | none | none | none | none |
| v4_infested_2_vs_6 | none | none | none | none | none | none |
| infested_vs_healthy_t2 | #86 +8.77 [+5.21, +12.3] p=2.6e-05; #62 +3.77 [+2.38, +5.16] p=4.2e-06; #22 +3.58 [+1.84, +5.31] p=2.0e-04 | #86 +8.77 [+5.21, +12.3] p=2.6e-05; #62 +3.77 [+2.38, +5.16] p=4.2e-06; #22 +3.58 [+1.84, +5.31] p=2.0e-04 | #55 +9.39 [+6.75, +12] p=3.9e-08 | #55 +9.39 [+6.75, +12] p=3.9e-08 | #55 +9.39 [+6.75, +12] p=3.9e-08 | #1343 +9.47 [+6.7, +12.2] p=6.5e-08 |
| infested_vs_healthy_t6 | #99 +11 [+7.92, +14.1] p=8.0e-09; #81 +4.79 [+2.46, +7.12] p=1.7e-04 | #99 +11 [+7.92, +14.1] p=8.0e-09; #81 +4.79 [+2.46, +7.12] p=1.7e-04 | #55 +11.4 [+8.86, +14] p=4.9e-11; #74 +3.07 [+1.47, +4.67] p=3.9e-04 | #199 +11.5 [+8.15, +14.9] p=5.3e-08; #55 +8.25 [+4.66, +11.8] p=3.6e-05 | #199 +11.5 [+8.15, +14.9] p=5.3e-08; #55 +8.25 [+4.66, +11.8] p=3.6e-05 | #1779 +13.9 [+10.8, +16.9] p=2.5e-11 |
| infested_vs_healthy_t2_6 | #99 +9.34 [+6.61, +12.1] p=1.7e-09; #2 +5.05 [+2.82, +7.29] p=2.4e-05; #86 +4.56 [+2.36, +6.75] p=9.2e-05 | #99 +9.34 [+6.61, +12.1] p=1.7e-09; #193 -11.3 [-16.7, -5.99] p=6.6e-05; #80 +5.63 [+3.45, +7.81] p=2.3e-06 | #55 +10.5 [+8.7, +12.3] p=5.0e-18 | #55 +10.5 [+8.7, +12.3] p=5.0e-18; #133 +3.34 [+1.76, +4.93] p=7.2e-05 | #55 +10.5 [+8.7, +12.3] p=5.0e-18; #483 +6.77 [+3.53, +10] p=8.3e-05 | #1085 -11.1 [-13.7, -8.63] p=7.9e-12; #55 +7.6 [+5.01, +10.2] p=1.2e-07; #1664 +7.83 [+4.44, +11.2] p=1.7e-05; #1183 -5.26 [-7.58, -2.94] p=2.2e-05 |


## Parsimony (POST HOC request): tested / round-1 Bonferroni-significant / selected

Cell = n tested / n significant at round 1 (Bonferroni over the tested neurons) / n selected by NES. "f" = after the eligibility filter (frame code > 0 on >= 0.2% of all frames).

### mice, per-video mean activation

| contrast | v1 p128 | v1 p256 | v1 p1024 | v2 p128 | v2 p256 | v2 p512 | v2 p2048 | v2 p4096 |
|---|---|---|---|---|---|---|---|---|
| A_het_1to2 | 128/72/1 (f 128/72/1) | 256/127/1 (f 256/127/1) | 1024/390/1 (f 1022/390/1) | 128/92/1 (f -) | 256/179/1 (f -) | 512/313/1 (f -) | 2046/671/1 (f -) | 4090/968/1 (f -) |
| A_het_2to3 | 128/74/1 (f 128/74/1) | 256/132/1 (f 256/132/1) | 1024/411/1 (f 1022/411/1) | 128/93/1 (f -) | 256/190/1 (f -) | 512/324/1 (f -) | 2047/733/1 (f -) | 4092/1035/1 (f -) |
| A_het_4to5 | 128/78/1 (f 128/78/1) | 256/135/1 (f 256/135/1) | 1024/447/1 (f 1022/447/1) | 128/90/1 (f -) | 256/176/1 (f -) | 512/295/1 (f -) | 2046/739/1 (f -) | 4092/1147/1 (f -) |
| A_het_5to6 | 128/21/1 (f 128/21/1) | 256/37/1 (f 256/37/1) | 1024/96/1 (f 1022/96/1) | 128/48/2 (f -) | 256/83/2 (f -) | 512/129/2 (f -) | 2046/244/2 (f -) | 4092/353/2 (f -) |
| A_wt_1to2 | 128/56/2 (f 128/56/2) | 256/110/2 (f 256/110/2) | 1024/342/3 (f 1022/342/3) | 128/81/2 (f -) | 256/156/2 (f -) | 512/266/2 (f -) | 2047/592/2 (f -) | 4093/899/2 (f -) |
| A_wt_2to3 | 128/81/1 (f 128/81/1) | 256/151/1 (f 256/151/1) | 1024/457/1 (f 1022/457/1) | 128/97/2 (f -) | 256/190/2 (f -) | 512/325/2 (f -) | 2045/756/2 (f -) | 4090/1085/2 (f -) |
| A_wt_4to5 | 128/90/1 (f 128/90/1) | 256/159/1 (f 256/159/1) | 1024/509/1 (f 1022/509/1) | 128/92/2 (f -) | 256/178/2 (f -) | 512/304/2 (f -) | 2047/780/2 (f -) | 4093/1237/2 (f -) |
| A_wt_5to6 | 128/59/2 (f 128/59/2) | 256/98/2 (f 256/98/2) | 1024/235/2 (f 1022/235/2) | 128/72/3 (f -) | 256/135/3 (f -) | 512/210/2 (f -) | 2047/408/2 (f -) | 4093/600/2 (f -) |
| B_stage1 | 128/1/1 (f 128/1/1) | 256/3/1 (f 256/3/1) | 1024/1/1 (f 1022/1/1) | 128/0/0 (f -) | 256/0/0 (f -) | 512/0/0 (f -) | 2047/0/0 (f -) | 4093/0/0 (f -) |
| B_stage2 | 128/0/0 (f 128/0/0) | 256/2/1 (f 256/2/1) | 1024/2/1 (f 1022/2/1) | 128/0/0 (f -) | 256/0/0 (f -) | 512/0/0 (f -) | 2043/0/0 (f -) | 4077/0/0 (f -) |
| B_stage3 | 128/4/1 (f 128/4/1) | 256/1/1 (f 256/1/1) | 1024/2/1 (f 1022/2/1) | 128/4/1 (f -) | 256/1/1 (f -) | 512/2/1 (f -) | 2047/2/1 (f -) | 4094/0/0 (f -) |
| B_stage4 | 128/3/1 (f 128/3/1) | 256/1/1 (f 256/1/1) | 1024/0/0 (f 1022/0/0) | 128/0/0 (f -) | 256/0/0 (f -) | 512/0/0 (f -) | 2046/0/0 (f -) | 4093/0/0 (f -) |
| B_stage5 | 128/0/0 (f 128/0/0) | 256/1/1 (f 256/1/1) | 1024/1/1 (f 1022/1/1) | 128/1/1 (f -) | 256/2/1 (f -) | 512/1/1 (f -) | 2047/1/1 (f -) | 4091/0/0 (f -) |
| B_stage6 | 128/15/1 (f 128/15/1) | 256/15/1 (f 256/15/1) | 1024/9/1 (f 1022/9/1) | 128/16/2 (f -) | 256/19/2 (f -) | 512/16/1 (f -) | 2047/8/3 (f -) | 4094/8/3 (f -) |

### mice, bout rate (bouts/min)

| contrast | v1 p128 | v1 p256 | v1 p1024 | v2 p128 | v2 p256 | v2 p512 | v2 p2048 | v2 p4096 |
|---|---|---|---|---|---|---|---|---|
| A_het_1to2 | 128/59/1 (f -) | 256/111/1 (f -) | 1024/377/1 (f -) | 128/65/1 (f -) | 256/136/1 (f -) | 512/248/1 (f -) | 2046/663/1 (f -) | 4090/1031/1 (f -) |
| A_het_2to3 | 128/66/1 (f -) | 256/121/1 (f -) | 1024/422/1 (f -) | 128/77/1 (f -) | 256/150/1 (f -) | 512/280/1 (f -) | 2047/761/1 (f -) | 4091/1167/1 (f -) |
| A_het_4to5 | 128/94/1 (f -) | 256/171/1 (f -) | 1024/606/1 (f -) | 128/73/1 (f -) | 256/135/1 (f -) | 512/258/1 (f -) | 2046/785/1 (f -) | 4091/1351/1 (f -) |
| A_het_5to6 | 128/30/2 (f -) | 256/58/1 (f -) | 1024/164/1 (f -) | 128/28/1 (f -) | 256/63/1 (f -) | 512/109/1 (f -) | 2046/269/1 (f -) | 4092/425/1 (f -) |
| A_wt_1to2 | 128/71/1 (f -) | 256/125/1 (f -) | 1024/377/1 (f -) | 128/59/1 (f -) | 256/119/1 (f -) | 512/226/1 (f -) | 2047/618/1 (f -) | 4093/1001/1 (f -) |
| A_wt_2to3 | 128/83/1 (f -) | 256/143/1 (f -) | 1024/486/1 (f -) | 128/80/1 (f -) | 256/155/1 (f -) | 512/287/1 (f -) | 2045/808/1 (f -) | 4090/1276/1 (f -) |
| A_wt_4to5 | 128/99/1 (f -) | 256/188/1 (f -) | 1024/668/1 (f -) | 128/78/2 (f -) | 256/148/1 (f -) | 512/270/1 (f -) | 2047/814/1 (f -) | 4093/1439/1 (f -) |
| A_wt_5to6 | 128/54/2 (f -) | 256/91/1 (f -) | 1024/274/1 (f -) | 128/40/1 (f -) | 256/79/1 (f -) | 512/139/1 (f -) | 2047/388/1 (f -) | 4093/653/1 (f -) |
| B_stage1 | 128/0/0 (f -) | 256/2/1 (f -) | 1024/2/1 (f -) | 128/2/1 (f -) | 256/0/0 (f -) | 512/0/0 (f -) | 2047/0/0 (f -) | 4093/1/1 (f -) |
| B_stage2 | 128/0/0 (f -) | 256/2/1 (f -) | 1024/2/1 (f -) | 128/1/2 (f -) | 256/1/3 (f -) | 512/1/1 (f -) | 2043/0/0 (f -) | 4077/0/0 (f -) |
| B_stage3 | 127/1/1 (f -) | 255/1/2 (f -) | 1023/1/1 (f -) | 128/0/0 (f -) | 256/0/0 (f -) | 512/0/0 (f -) | 2047/0/0 (f -) | 4094/0/0 (f -) |
| B_stage4 | 128/0/0 (f -) | 256/0/0 (f -) | 1024/0/0 (f -) | 128/0/0 (f -) | 256/0/0 (f -) | 512/0/0 (f -) | 2046/0/0 (f -) | 4093/0/0 (f -) |
| B_stage5 | 128/0/0 (f -) | 256/0/0 (f -) | 1024/1/1 (f -) | 128/1/1 (f -) | 256/1/1 (f -) | 512/1/1 (f -) | 2047/1/1 (f -) | 4091/0/0 (f -) |
| B_stage6 | 127/2/1 (f -) | 255/3/2 (f -) | 1023/3/1 (f -) | 128/5/1 (f -) | 256/5/1 (f -) | 512/3/1 (f -) | 2047/9/1 (f -) | 4094/6/1 (f -) |

### mice, latency to first bout (s)

| contrast | v1 p128 | v1 p256 | v1 p1024 | v2 p128 | v2 p256 | v2 p512 | v2 p2048 | v2 p4096 |
|---|---|---|---|---|---|---|---|---|
| A_het_1to2 | 128/6/1 (f 128/6/1) | 256/5/2 (f 256/5/2) | 1024/19/2 (f 1022/19/2) | 128/26/2 (f -) | 256/32/1 (f -) | 512/60/1 (f -) | 2046/142/1 (f -) | 4090/240/1 (f -) |
| A_het_2to3 | 128/18/1 (f 128/18/1) | 256/21/1 (f 256/21/1) | 1024/33/1 (f 1022/33/1) | 128/21/2 (f -) | 256/34/2 (f -) | 512/48/2 (f -) | 2047/87/2 (f -) | 4092/119/2 (f -) |
| A_het_4to5 | 128/109/1 (f 128/109/1) | 256/197/1 (f 256/197/1) | 1024/688/1 (f 1022/687/1) | 128/82/1 (f -) | 256/153/1 (f -) | 512/282/1 (f -) | 2046/882/1 (f -) | 4092/1579/1 (f -) |
| A_het_5to6 | 128/13/1 (f 128/13/1) | 256/15/1 (f 256/15/1) | 1024/26/1 (f 1022/26/1) | 128/12/2 (f -) | 256/16/3 (f -) | 512/25/2 (f -) | 2046/37/1 (f -) | 4092/39/2 (f -) |
| A_wt_1to2 | 128/5/1 (f 128/5/1) | 256/9/1 (f 256/9/1) | 1024/11/1 (f 1022/11/1) | 128/22/2 (f -) | 256/33/2 (f -) | 512/59/2 (f -) | 2047/162/2 (f -) | 4093/298/2 (f -) |
| A_wt_2to3 | 128/34/1 (f 128/34/1) | 256/51/1 (f 256/51/1) | 1024/104/1 (f 1022/104/1) | 128/35/1 (f -) | 256/61/1 (f -) | 512/84/1 (f -) | 2045/168/2 (f -) | 4090/253/2 (f -) |
| A_wt_4to5 | 128/110/1 (f 128/110/1) | 256/212/1 (f 256/212/1) | 1024/756/1 (f 1022/755/1) | 128/87/1 (f -) | 256/168/1 (f -) | 512/312/1 (f -) | 2047/1008/1 (f -) | 4093/1842/1 (f -) |
| A_wt_5to6 | 128/15/1 (f 128/15/1) | 256/25/1 (f 256/25/1) | 1024/32/1 (f 1022/32/1) | 128/12/2 (f -) | 256/18/3 (f -) | 512/23/3 (f -) | 2047/30/2 (f -) | 4093/30/2 (f -) |
| B_stage1 | 128/0/0 (f 128/0/0) | 256/0/0 (f 256/0/0) | 1024/0/0 (f 1022/0/0) | 128/0/0 (f -) | 256/0/0 (f -) | 512/0/0 (f -) | 2047/0/0 (f -) | 4093/0/0 (f -) |
| B_stage2 | 128/0/0 (f 128/0/0) | 256/0/0 (f 256/0/0) | 1024/0/0 (f 1022/0/0) | 128/0/0 (f -) | 256/0/0 (f -) | 512/0/0 (f -) | 2043/0/0 (f -) | 4077/0/0 (f -) |
| B_stage3 | 127/0/0 (f 127/0/0) | 255/1/1 (f 255/1/1) | 1023/0/0 (f 1021/0/0) | 128/0/0 (f -) | 256/0/0 (f -) | 512/0/0 (f -) | 2047/0/0 (f -) | 4094/1/1 (f -) |
| B_stage4 | 128/0/0 (f 128/0/0) | 256/0/0 (f 256/0/0) | 1024/0/0 (f 1022/0/0) | 128/0/0 (f -) | 256/1/1 (f -) | 512/0/0 (f -) | 2046/0/0 (f -) | 4093/0/0 (f -) |
| B_stage5 | 128/0/0 (f 128/0/0) | 256/0/0 (f 256/0/0) | 1024/0/0 (f 1022/0/0) | 128/1/1 (f -) | 256/1/1 (f -) | 512/1/1 (f -) | 2047/0/0 (f -) | 4091/0/0 (f -) |
| B_stage6 | 127/0/0 (f 127/0/0) | 255/0/0 (f 255/0/0) | 1023/0/0 (f 1021/0/0) | 128/1/1 (f -) | 256/0/0 (f -) | 512/0/0 (f -) | 2047/0/0 (f -) | 4094/0/0 (f -) |

### ants, per-video mean activation

| contrast | v1 p128 | v1 p256 | v1 p1024 | v2 p128 | v2 p256 | v2 p512 | v2 p2048 | v2 p4096 |
|---|---|---|---|---|---|---|---|---|
| v2_1_vs_2 | 128/0/0 (f 119/0/0) | 256/0/0 (f 226/0/0) | 1023/0/0 (f 833/0/0) | 128/0/0 (f 128/0/0) | 256/0/0 (f 256/0/0) | 512/0/0 (f 508/0/0) | 2044/0/0 (f 1796/0/0) | 4082/0/0 (f 3297/0/0) |
| v3_2_vs_6 | 128/0/0 (f 119/0/0) | 256/0/0 (f 226/0/0) | 1024/0/0 (f 833/0/0) | 128/0/0 (f 128/0/0) | 256/0/0 (f 256/0/0) | 512/0/0 (f 508/0/0) | 2048/0/0 (f 1798/0/0) | 4096/0/0 (f 3300/0/0) |
| v3_2_vs_8 | 128/5/2 (f 119/5/2) | 256/12/3 (f 226/12/3) | 1024/26/5 (f 833/27/5) | 128/5/3 (f 128/5/3) | 256/5/3 (f 256/5/3) | 512/5/3 (f 508/5/3) | 2048/4/3 (f 1798/4/3) | 4096/7/2 (f 3300/6/2) |
| v4_2_vs_6 | 128/0/0 (f 119/0/0) | 256/0/0 (f 226/0/0) | 1023/0/0 (f 833/0/0) | 128/0/0 (f 128/0/0) | 256/0/0 (f 256/0/0) | 512/0/0 (f 508/0/0) | 2047/0/0 (f 1797/0/0) | 4091/0/0 (f 3299/0/0) |
| v4_infested_2_vs_6 | 128/0/0 (f 119/0/0) | 256/0/0 (f 226/0/0) | 1023/0/0 (f 833/0/0) | 128/0/0 (f 128/0/0) | 256/0/0 (f 256/0/0) | 512/0/0 (f 508/0/0) | 2048/0/0 (f 1798/0/0) | 4095/0/0 (f 3300/0/0) |
| infested_vs_healthy_t2 | 128/26/1 (f 119/28/1) | 256/34/1 (f 226/36/1) | 1024/54/2 (f 833/56/2) | 128/36/2 (f 128/36/2) | 256/58/2 (f 256/58/2) | 512/66/2 (f 508/66/2) | 2047/84/1 (f 1797/90/1) | 4094/99/1 (f 3299/104/1) |
| infested_vs_healthy_t6 | 128/47/1 (f 119/48/1) | 255/67/1 (f 226/68/1) | 1023/141/3 (f 833/145/3) | 128/49/2 (f 128/49/2) | 256/82/2 (f 256/82/2) | 512/115/2 (f 508/115/2) | 2048/209/2 (f 1798/211/2) | 4095/286/1 (f 3300/294/1) |
| infested_vs_healthy_t2_6 | 128/61/2 (f 119/61/2) | 256/92/2 (f 226/94/2) | 1024/204/3 (f 833/209/3) | 128/74/2 (f 128/74/2) | 256/123/2 (f 256/123/2) | 512/181/2 (f 508/180/2) | 2048/363/4 (f 1798/364/4) | 4095/494/3 (f 3300/503/4) |

### ants, bout rate (bouts/min)

| contrast | v1 p128 | v1 p256 | v1 p1024 | v2 p128 | v2 p256 | v2 p512 | v2 p2048 | v2 p4096 |
|---|---|---|---|---|---|---|---|---|
| v2_1_vs_2 | 128/0/0 (f 119/0/0) | 256/0/0 (f 226/0/0) | 1023/0/0 (f 833/0/0) | 128/0/0 (f -) | 256/0/0 (f -) | 512/0/0 (f -) | 2044/0/0 (f -) | 4082/0/0 (f -) |
| v3_2_vs_6 | 128/0/0 (f 119/0/0) | 256/0/0 (f 226/0/0) | 1024/0/0 (f 833/0/0) | 128/0/0 (f -) | 256/0/0 (f -) | 512/0/0 (f -) | 2048/0/0 (f -) | 4096/0/0 (f -) |
| v3_2_vs_8 | 128/5/2 (f 119/5/2) | 256/12/2 (f 226/12/2) | 1024/25/3 (f 833/27/3) | 128/4/3 (f -) | 256/7/3 (f -) | 512/8/3 (f -) | 2048/19/3 (f -) | 4096/20/2 (f -) |
| v4_2_vs_6 | 128/0/0 (f 119/0/0) | 256/0/0 (f 226/0/0) | 1023/0/0 (f 833/0/0) | 128/0/0 (f -) | 256/0/0 (f -) | 512/0/0 (f -) | 2047/0/0 (f -) | 4091/0/0 (f -) |
| v4_infested_2_vs_6 | 128/0/0 (f 119/0/0) | 256/0/0 (f 226/0/0) | 1023/0/0 (f 833/0/0) | 128/0/0 (f -) | 256/0/0 (f -) | 512/0/0 (f -) | 2048/0/0 (f -) | 4095/0/0 (f -) |
| infested_vs_healthy_t2 | 128/27/3 (f 119/27/3) | 256/28/3 (f 226/31/3) | 1024/55/2 (f 833/59/2) | 128/22/1 (f -) | 256/40/1 (f -) | 512/55/1 (f -) | 2047/92/1 (f -) | 4094/111/1 (f -) |
| infested_vs_healthy_t6 | 128/46/2 (f 119/46/2) | 255/62/2 (f 226/65/2) | 1023/151/1 (f 833/154/1) | 128/49/2 (f -) | 256/77/2 (f -) | 512/121/2 (f -) | 2048/295/1 (f -) | 4095/408/1 (f -) |
| infested_vs_healthy_t2_6 | 128/56/3 (f 119/57/3) | 256/88/3 (f 226/90/3) | 1024/231/3 (f 833/237/3) | 128/65/1 (f -) | 256/120/2 (f -) | 512/195/2 (f -) | 2048/484/4 (f -) | 4095/743/2 (f -) |

