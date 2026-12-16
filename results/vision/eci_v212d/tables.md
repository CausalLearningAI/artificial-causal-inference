# ECI v2.12d discoveries: every target contrast, v2 dictionaries

NES = v1 settings (codes_max, t-test, Bonferroni 0.05, selection by |tau|), full dictionary. NES-f = POST HOC eligibility filter (code > 0 on >= 0.2% of frames). NESS = DINES (alpha 0.05, delta 0, ridge, W = n_fg); its p = max p over the non-skipped conditioning sets. tau [95% CI] p; dz = paired standardized effect (t / sqrt(n), mice only). Behaviour neurons: FIRST-ROUND statistics, rank by |tau| and by p.

## mice

### per-video mean activation (code units)

| dictionary | contrast | n | NES | NES-f | NESS | behaviour neurons |
|---|---|---|---|---|---|---|
| v2tmp_PREDk16_s2901 | mice wt, social odour: habituation -> odour | 36 | #50 -5.67 [-7.13, -4.22] p=2.5e-09 dz=-1.32 (mice resting in a huddle in the nesting material); #70 +2.8 [+2.02, +3.59] p=2.3e-08 dz=+1.21 (mouse at the top-right (odour) corner wall) | #50; #70 | none kept (+30 undetermined) | nose-nose #3461: -0.037 [-0.0555, -0.0186] p=2.6e-04 (rank 2259 by |tau|, 1167 by p); nose-tail #1780: +0.0547 [+0.0265, +0.083] p=3.8e-04 (rank 1979 by |tau|, 1224 by p) |
| v2tmp_PREDk16_s2901 | mice wt, social odour: odour -> post | 36 | #66 -4.72 [-6.53, -2.9] p=7.1e-06 dz=-0.88 (mouse rearing against the top (odour-side) wall); #73 -3.61 [-4.44, -2.79] p=2.5e-10 dz=-1.49 (mid back of a lone mouse (shave-mark area)) | #66; #73 | none kept | nose-nose #3461: +0.0228 [+0.00632, +0.0392] p=8.1e-03 (rank 2717 by |tau|, 1905 by p); nose-tail #1780: -0.0908 [-0.123, -0.0586] p=1.8e-06 (rank 1742 by |tau|, 996 by p) |
| v2tmp_PREDk16_s2901 | mice wt, fear odour: habituation -> odour | 36 | #66 +11.9 [+9.08, +14.8] p=4.8e-10 dz=+1.42 (mouse rearing against the top (odour-side) wall); #6 +5.16 [+3.44, +6.89] p=7.5e-07 dz=+1.01 (tails (tips crossing)) | #66; #6 | none kept | nose-nose #3461: +0.053 [+0.035, +0.071] p=8.3e-07 (rank 2903 by |tau|, 1089 by p); nose-tail #1780: +0.0823 [+0.0647, +0.0999] p=3.4e-11 (rank 2585 by |tau|, 647 by p) |
| v2tmp_PREDk16_s2901 | mice wt, fear odour: odour -> post | 36 | #14 -3.98 [-5.21, -2.74] p=1.5e-07 dz=-1.09 (tail lying on the bedding (any visible tail segment; fires on 98% of frames)); #67 -0.916 [-1.19, -0.645] p=7.2e-08 dz=-1.15 (rear / tail base of a mouse facing up) | #14; #67 | none kept | nose-nose #3461: -0.0264 [-0.0484, -0.00448] p=2.0e-02 (rank 2657 by |tau|, 1445 by p); nose-tail #1780: -0.0309 [-0.0539, -0.00795] p=9.8e-03 (rank 2532 by |tau|, 1297 by p) |
| v2tmp_PREDk16_s2901 | mice het, social odour: habituation -> odour | 36 | #50 -3.81 [-4.94, -2.68] p=6.4e-08 dz=-1.14 (mice resting in a huddle in the nesting material) | #50 | none kept (+1 undetermined) | nose-nose #3461: -0.0201 [-0.0414, +0.00118] p=6.3e-02 (rank 2446 by |tau|, 2657 by p); nose-tail #1780: +0.0792 [+0.0445, +0.114] p=4.9e-05 (rank 1665 by |tau|, 1096 by p) |
| v2tmp_PREDk16_s2901 | mice het, social odour: odour -> post | 36 | #73 -4.21 [-4.88, -3.53] p=1.1e-14 dz=-2.12 (mid back of a lone mouse (shave-mark area)) | #73 | none kept | nose-nose #3461: +0.00964 [-0.00811, +0.0274] p=2.8e-01 (rank 3094 by |tau|, 3594 by p); nose-tail #1780: -0.102 [-0.134, -0.0701] p=1.6e-07 (rank 1597 by |tau|, 765 by p) |
| v2tmp_PREDk16_s2901 | mice het, fear odour: habituation -> odour | 36 | #14 +9.13 [+7.04, +11.2] p=1.7e-10 dz=+1.48 (tail lying on the bedding (any visible tail segment; fires on 98% of frames)) | #14 | none kept | nose-nose #3461: +0.0435 [+0.0177, +0.0694] p=1.6e-03 (rank 2938 by |tau|, 1558 by p); nose-tail #1780: +0.0873 [+0.061, +0.114] p=8.3e-08 (rank 2475 by |tau|, 853 by p) |
| v2tmp_PREDk16_s2901 | mice het, fear odour: odour -> post | 36 | #73 -1.96 [-2.63, -1.28] p=1.1e-06 dz=-0.98 (mid back of a lone mouse (shave-mark area)); #67 -0.863 [-1.1, -0.623] p=2.1e-08 dz=-1.22 (rear / tail base of a mouse facing up) | #73; #67 | none kept | nose-nose #3461: -0.0136 [-0.0388, +0.0115] p=2.8e-01 (rank 2810 by |tau|, 2587 by p); nose-tail #1780: -0.0285 [-0.0486, -0.00841] p=6.8e-03 (rank 2303 by |tau|, 877 by p) |

### bout rate (bouts/min)

| dictionary | contrast | n | NES | NES-f | NESS | behaviour neurons |
|---|---|---|---|---|---|---|
| v2tmp_PREDk16_s2901 | mice wt, social odour: habituation -> odour | 36 | #17 +21.5 [+18.9, +24.1] p=2.0e-18 dz=+2.82 (head and shoulders of a lone mouse) | #17 | none kept (+30 undetermined) | nose-nose #3461: -1.5 [-2.37, -0.623] p=1.4e-03 (rank 1881 by |tau|, 1625 by p); nose-tail #1780: +4.93 [+3.42, +6.44] p=1.1e-07 (rank 695 by |tau|, 668 by p) |
| v2tmp_PREDk16_s2901 | mice wt, social odour: odour -> post | 36 | #24 -22.2 [-25.1, -19.4] p=2.2e-17 dz=-2.61 (backs of active, spread-out mice (fires on 97% of frames)) | #24 | none kept | nose-nose #3461: +0.515 [-0.203, +1.23] p=1.5e-01 (rank 2906 by |tau|, 3407 by p); nose-tail #1780: -7.72 [-9.47, -5.98] p=1.3e-10 (rank 492 by |tau|, 631 by p) |
| v2tmp_PREDk16_s2901 | mice wt, fear odour: habituation -> odour | 36 | #2150 +13.1 [+11.4, +14.8] p=2.4e-17 dz=+2.60 (neck / upper back of a lone mouse walking) | #2150 | none kept | nose-nose #3461: +3.47 [+2.64, +4.3] p=5.2e-10 (rank 1434 by |tau|, 872 by p); nose-tail #1780: +5.11 [+4.16, +6.06] p=7.8e-13 (rank 921 by |tau|, 565 by p) |
| v2tmp_PREDk16_s2901 | mice wt, fear odour: odour -> post | 36 | #1537 -7.06 [-8.52, -5.59] p=1.6e-11 dz=-1.63 (head / snout of a lone mouse walking (side view of the head)) | #1537 | none kept | nose-nose #3461: -1.13 [-2.03, -0.223] p=1.6e-02 (rank 1847 by |tau|, 1639 by p); nose-tail #1780: -2.36 [-3.24, -1.49] p=3.9e-06 (rank 955 by |tau|, 576 by p) |
| v2tmp_PREDk16_s2901 | mice het, social odour: habituation -> odour | 36 | #24 +20.9 [+18.1, +23.8] p=1.1e-16 dz=+2.48 (backs of active, spread-out mice (fires on 97% of frames)) | #24 | none kept (+30 undetermined) | nose-nose #3461: -0.509 [-1.44, +0.424] p=2.8e-01 (rank 2619 by |tau|, 3469 by p); nose-tail #1780: +5.39 [+3.4, +7.38] p=3.6e-06 (rank 604 by |tau|, 915 by p) |
| v2tmp_PREDk16_s2901 | mice het, social odour: odour -> post | 36 | #24 -22.2 [-25.7, -18.7] p=7.3e-15 dz=-2.15 (backs of active, spread-out mice (fires on 97% of frames)) | #24 | none kept | nose-nose #3461: -0.209 [-1.03, +0.607] p=6.1e-01 (rank 3397 by |tau|, 3907 by p); nose-tail #1780: -7.26 [-9.12, -5.4] p=2.5e-09 (rank 488 by |tau|, 641 by p) |
| v2tmp_PREDk16_s2901 | mice het, fear odour: habituation -> odour | 36 | #255 +14.4 [+11.8, +17] p=4.5e-13 dz=+1.86 (head and shoulders of a lone mouse) | #255 | none kept | nose-nose #3461: +2.74 [+1.81, +3.67] p=7.7e-07 (rank 1701 by |tau|, 1152 by p); nose-tail #1780: +5.46 [+4.18, +6.74] p=3.1e-10 (rank 910 by |tau|, 699 by p) |
| v2tmp_PREDk16_s2901 | mice het, fear odour: odour -> post | 36 | #271 -7.79 [-10.3, -5.33] p=2.1e-07 dz=-1.07 (mouse back, broad (fires on 68% of frames; low specificity)) | #271 | none kept | nose-nose #3461: -0.622 [-1.49, +0.244] p=1.5e-01 (rank 2065 by |tau|, 2196 by p); nose-tail #1780: -2.27 [-3.43, -1.11] p=3.4e-04 (rank 711 by |tau|, 659 by p) |

### latency to first bout (s)

| dictionary | contrast | n | NES | NES-f | NESS | behaviour neurons |
|---|---|---|---|---|---|---|
| v2tmp_PREDk16_s2901 | mice wt, social odour: habituation -> odour | 36 | #1897 +497 [+381, +614] p=3.0e-10 dz=+1.45; #2854 -583 [-809, -357] p=9.0e-06 dz=-0.87 | #1897; #2854 | none kept | nose-nose #3461: +16.1 [+3.84, +28.4] p=1.2e-02 (rank 3420 by |tau|, 1125 by p); nose-tail #1780: -24.9 [-74.8, +25.1] p=3.2e-01 (rank 2903 by |tau|, 2896 by p) |
| v2tmp_PREDk16_s2901 | mice wt, social odour: odour -> post | 36 | #2696 +453 [+309, +597] p=2.3e-07 dz=+1.07; #1826 -549 [-725, -373] p=3.4e-07 dz=-1.06 | #2696; #1826 | none kept | nose-nose #3461: +10.6 [-3.01, +24.3] p=1.2e-01 (rank 3257 by |tau|, 2742 by p); nose-tail #1780: +7.86 [+1.01, +14.7] p=2.6e-02 (rank 3539 by |tau|, 2024 by p) |
| v2tmp_PREDk16_s2901 | mice wt, fear odour: habituation -> odour | 36 | #3811 -792 [-864, -720] p=2.9e-22 dz=-3.71 (two mice lying side by side in body contact (junction between the flanks)) | #3811 | none kept | nose-nose #3461: -207 [-311, -103] p=2.8e-04 (rank 2251 by |tau|, 2181 by p); nose-tail #1780: -563 [-690, -436] p=1.3e-10 (rank 680 by |tau|, 743 by p) |
| v2tmp_PREDk16_s2901 | mice wt, fear odour: odour -> post | 36 | #2775 -304 [-408, -200] p=1.0e-06 dz=-0.98; #11 -299 [-396, -201] p=4.8e-07 dz=-1.04 | #2775; #11 | none kept | nose-nose #3461: -0.972 [-13.9, +12] p=8.8e-01 (rank 4022 by |tau|, 3913 by p); nose-tail #1780: +13.2 [+4.83, +21.5] p=2.9e-03 (rank 2981 by |tau|, 567 by p) |
| v2tmp_PREDk16_s2901 | mice het, social odour: habituation -> odour | 36 | #220 +568 [+459, +678] p=2.2e-12 dz=+1.75 (mice in / under the nesting material) | #220 | none kept (+2 undetermined) | nose-nose #3461: +12.4 [-5.47, +30.2] p=1.7e-01 (rank 2917 by |tau|, 2779 by p); nose-tail #1780: -20.8 [-37.7, -3.9] p=1.7e-02 (rank 2467 by |tau|, 1599 by p) |
| v2tmp_PREDk16_s2901 | mice het, social odour: odour -> post | 36 | #795 -472 [-574, -369] p=5.3e-11 dz=-1.55; #843 -297 [-408, -185] p=5.3e-06 dz=-0.90 | #795; #843 | none kept | nose-nose #3461: +0.856 [-18.4, +20.1] p=9.3e-01 (rank 4014 by |tau|, 3998 by p); nose-tail #1780: +19.8 [+5.87, +33.8] p=6.7e-03 (rank 2362 by |tau|, 1049 by p) |
| v2tmp_PREDk16_s2901 | mice het, fear odour: habituation -> odour | 36 | #2012 -726 [-824, -628] p=7.4e-17 dz=-2.51 | #2012 | none kept | nose-nose #3461: -148 [-235, -60.7] p=1.5e-03 (rank 2452 by |tau|, 2239 by p); nose-tail #1780: -387 [-513, -260] p=4.1e-07 (rank 1119 by |tau|, 1095 by p) |
| v2tmp_PREDk16_s2901 | mice het, fear odour: odour -> post | 36 | #1216 -266 [-368, -164] p=7.1e-06 dz=-0.88; #3611 +111 [+69.3, +153] p=5.5e-06 dz=+0.90 | #1216; #3611 | none kept | nose-nose #3461: +1.62 [-12.1, +15.4] p=8.1e-01 (rank 3969 by |tau|, 3761 by p); nose-tail #1780: +20.2 [+11.6, +28.9] p=3.5e-05 (rank 2428 by |tau|, 83 by p) |

## ants

### per-video mean activation (code units)

| dictionary | contrast | n | NES | NES-f | NESS | behaviour neurons |
|---|---|---|---|---|---|---|
| v2tmp_PREDk16_s2903 | ants v2 (ISTAnt) treatment 1 vs 2 (proof of concept) | 44 | none | - | none kept | grooming-to-focal #49: +0.16 [-0.421, +0.741] p=5.8e-01 (rank 105 by |tau|, 2595 by p) |
| v2tmp_PREDk16_s2903 | ants v3 t=2 vs t=6 | 72 | none | - | none kept | grooming-to-focal #49: +0.535 [+0.0297, +1.04] p=3.8e-02 (rank 20 by |tau|, 125 by p) |
| v2tmp_PREDk16_s2903 | ants v3 t=2 vs t=8 (FULLY confounded with recording day) | 73 | #75 +1.74 [+1.04, +2.44] p=4.9e-06 (empty floor just ahead of a walking ant's antenna tips (antenna sweep area; fires on 92% of frames)); #415 -0.386 [-0.536, -0.236] p=2.7e-06 (floor at the antenna / leg tips around ants (low naming confidence)) | - | none kept | grooming-to-focal #49: +0.0773 [-0.463, +0.618] p=7.8e-01 (rank 623 by |tau|, 3527 by p) |
| v2tmp_PREDk16_s2903 | ants v4 t=2 vs t=6 | 40 | none | - | none kept | grooming-to-focal #49: -0.0783 [-0.75, +0.593] p=8.1e-01 (rank 450 by |tau|, 3469 by p) |
| v2tmp_PREDk16_s2903 | ants v4_infested t=2 vs t=6 | 41 | none | - | none kept | grooming-to-focal #49: -0.311 [-0.967, +0.346] p=3.4e-01 (rank 41 by |tau|, 1269 by p) |
| v2tmp_PREDk16_s2903 | ants infested vs healthy colony, t=2 videos (colony and recording day confounded) | 38 | #13 +2.57 [+1.71, +3.43] p=1.2e-06 (lone ant in stride, legs spread (walking alone)); #362 -0.195 [-0.263, -0.127] p=1.7e-06; #289 +0.08 [+0.053, +0.107] p=9.6e-07 | - | none kept | grooming-to-focal #49: -1.79 [-2.44, -1.14] p=2.5e-06 (rank 14 by |tau|, 54 by p) |
| v2tmp_PREDk16_s2903 | ants infested vs healthy colony, t=6 videos (colony and recording day confounded) | 43 | #84 -4.03 [-5.05, -3.02] p=1.1e-09 (tight cluster of all three ants in contact (fires on 93% of frames)); #1343 -0.265 [-0.372, -0.158] p=1.2e-05 | - | none kept | grooming-to-focal #49: -2.02 [-2.7, -1.34] p=4.4e-07 (rank 16 by |tau|, 179 by p) |
| v2tmp_PREDk16_s2903 | ants infested vs healthy colony, t=2 and t=6 videos (colony and recording day confounded) | 81 | #84 -3.49 [-4.26, -2.72] p=1.8e-13 (tight cluster of all three ants in contact (fires on 93% of frames)); #244 +0.663 [+0.385, +0.942] p=9.6e-06 (rear end (gaster tip) of a single walking ant); #362 -0.195 [-0.272, -0.117] p=3.6e-06 | - | none kept (+1 undetermined) | grooming-to-focal #49: -1.92 [-2.38, -1.46] p=2.6e-12 (rank 15 by |tau|, 106 by p) |

### bout rate (bouts/min)

| dictionary | contrast | n | NES | NES-f | NESS | behaviour neurons |
|---|---|---|---|---|---|---|
| v2tmp_PREDk16_s2903 | ants v2 (ISTAnt) treatment 1 vs 2 (proof of concept) | 44 | none | - | none kept | grooming-to-focal #49: -0.107 [-1.97, +1.75] p=9.1e-01 (rank 2704 by |tau|, 3789 by p) |
| v2tmp_PREDk16_s2903 | ants v3 t=2 vs t=6 | 72 | none | - | none kept | grooming-to-focal #49: +1.47 [-0.198, +3.14] p=8.3e-02 (rank 271 by |tau|, 375 by p) |
| v2tmp_PREDk16_s2903 | ants v3 t=2 vs t=8 (FULLY confounded with recording day) | 73 | #778 +9.88 [+6.12, +13.6] p=2.9e-06 (floor at the antenna tip of an ant, often near another ant); #2532 -3.08 [-4.31, -1.86] p=3.9e-06 (base of a painted gaster (the colour-marked nestmate's rear), often with another ant's head near it) | - | none kept | grooming-to-focal #49: -0.145 [-1.89, +1.6] p=8.7e-01 (rank 2723 by |tau|, 3734 by p) |
| v2tmp_PREDk16_s2903 | ants v4 t=2 vs t=6 | 40 | none | - | none kept | grooming-to-focal #49: -0.54 [-3.22, +2.14] p=6.9e-01 (rank 1368 by |tau|, 2951 by p) |
| v2tmp_PREDk16_s2903 | ants v4_infested t=2 vs t=6 | 41 | none | - | none kept | grooming-to-focal #49: -0.0209 [-1.73, +1.69] p=9.8e-01 (rank 3478 by |tau|, 4016 by p) |
| v2tmp_PREDk16_s2903 | ants infested vs healthy colony, t=2 videos (colony and recording day confounded) | 38 | #244 +10.4 [+7.44, +13.3] p=5.0e-08 (rear end (gaster tip) of a single walking ant) | - | none kept | grooming-to-focal #49: -5.96 [-8.27, -3.65] p=1.2e-05 (rank 119 by |tau|, 129 by p) |
| v2tmp_PREDk16_s2903 | ants infested vs healthy colony, t=6 videos (colony and recording day confounded) | 43 | #1187 -12.5 [-16.3, -8.74] p=7.3e-07 | - | none kept | grooming-to-focal #49: -5.44 [-7.65, -3.23] p=1.5e-05 (rank 322 by |tau|, 454 by p) |
| v2tmp_PREDk16_s2903 | ants infested vs healthy colony, t=2 and t=6 videos (colony and recording day confounded) | 81 | #244 +11.3 [+9.42, +13.2] p=8.9e-19 (rear end (gaster tip) of a single walking ant) | - | #3256 +9.29 p=1.0e-06 | grooming-to-focal #49: -5.7 [-7.26, -4.14] p=4.5e-10 (rank 198 by |tau|, 249 by p) |

### latency to first bout (s)

| dictionary | contrast | n | NES | NES-f | NESS | behaviour neurons |
|---|---|---|---|---|---|---|
| v2tmp_PREDk16_s2903 | ants v2 (ISTAnt) treatment 1 vs 2 (proof of concept) | 44 | none | - | none kept | grooming-to-focal #49: -13.8 [-76.6, +49.1] p=6.6e-01 (rank 2331 by |tau|, 2826 by p) |
| v2tmp_PREDk16_s2903 | ants v3 t=2 vs t=6 | 72 | none | - | none kept | grooming-to-focal #49: -7 [-62.5, +48.5] p=8.0e-01 (rank 2998 by |tau|, 3356 by p) |
| v2tmp_PREDk16_s2903 | ants v3 t=2 vs t=8 (FULLY confounded with recording day) | 73 | none | - | #1954 +634 p=2.6e-08 | grooming-to-focal #49: +23.7 [-22.4, +69.8] p=3.1e-01 (rank 2281 by |tau|, 1825 by p) |
| v2tmp_PREDk16_s2903 | ants v4 t=2 vs t=6 | 40 | none | - | none kept | grooming-to-focal #49: -7.42 [-29.1, +14.3] p=4.9e-01 (rank 3537 by |tau|, 2415 by p) |
| v2tmp_PREDk16_s2903 | ants v4_infested t=2 vs t=6 | 41 | none | - | none kept | grooming-to-focal #49: +56.3 [-20.2, +133] p=1.4e-01 (rank 1384 by |tau|, 543 by p) |
| v2tmp_PREDk16_s2903 | ants infested vs healthy colony, t=2 videos (colony and recording day confounded) | 38 | none | - | none kept | grooming-to-focal #49: +27.9 [-6.08, +61.8] p=1.0e-01 (rank 2397 by |tau|, 718 by p) |
| v2tmp_PREDk16_s2903 | ants infested vs healthy colony, t=6 videos (colony and recording day confounded) | 43 | #3213 -914 [-1.25e+03, -581] p=3.6e-06 | - | none kept | grooming-to-focal #49: +91.6 [+18.8, +164] p=1.6e-02 (rank 1917 by |tau|, 483 by p) |
| v2tmp_PREDk16_s2903 | ants infested vs healthy colony, t=2 and t=6 videos (colony and recording day confounded) | 81 | #1648 -830 [-1.08e+03, -575] p=1.0e-08; #2346 -694 [-970, -419] p=3.4e-06 | - | none kept | grooming-to-focal #49: +63.1 [+20.2, +106] p=4.8e-03 (rank 2012 by |tau|, 410 by p) |

## frogs

### per-video mean activation (code units)

| dictionary | contrast | n | NES | NES-f | NESS | behaviour neurons |
|---|---|---|---|---|---|---|
| v2tmp_PREDk16_s3001 | frogs FoxP1_vs_WT | 27 | #122 +12.5 [+11.5, +13.5] p=2.8e-15 (hind limb region of the juvenile frog; fires on 100% of FoxP1 frames vs 30% of WT (likely the FoxP1 extended hind-leg phenotype; side not yet checked on this dictionary)) | - | none kept | - |
| v2tmp_PREDk16_s3001 | frogs En1_vs_WT | 21 | none | - | none kept | - |

### bout rate (bouts/min)

| dictionary | contrast | n | NES | NES-f | NESS | behaviour neurons |
|---|---|---|---|---|---|---|
| v2tmp_PREDk16_s3001 | frogs FoxP1_vs_WT | 27 | #1069 -22.1 [-29.2, -15] p=8.9e-06 (hind foot / toes of a frog near the dish wall) | - | none kept | - |
| v2tmp_PREDk16_s3001 | frogs En1_vs_WT | 21 | none | - | none kept | - |

### latency to first bout (s)

| dictionary | contrast | n | NES | NES-f | NESS | behaviour neurons |
|---|---|---|---|---|---|---|
| v2tmp_PREDk16_s3001 | frogs FoxP1_vs_WT | 27 | #449 +3.55e+03 [+3.49e+03, +3.6e+03] p=5.8e-21 | - | none kept | - |
| v2tmp_PREDk16_s3001 | frogs En1_vs_WT | 21 | none | - | none kept | - |

## tadpoles

### per-video mean activation (code units)

| dictionary | contrast | n | NES | NES-f | NESS | behaviour neurons |
|---|---|---|---|---|---|---|
| v2tmp_PREDk16_s3001 | tadpoles FoxP1_vs_WT | 81 | none | - | #27 +3.48 p=1.4e-06 | - |
| v2tmp_PREDk16_s3001 | tadpoles En1_vs_WT | 80 | #9 +5.27 [+4.4, +6.15] p=9.4e-15 (tadpole head / body blob; fires on 85% of En1 frames vs 35% of WT); #2584 +0.132 [+0.0784, +0.186] p=5.2e-06 (water just ahead of the tadpole's head (off-body token)) | - | none kept (+1 undetermined) | - |

### bout rate (bouts/min)

| dictionary | contrast | n | NES | NES-f | NESS | behaviour neurons |
|---|---|---|---|---|---|---|
| v2tmp_PREDk16_s3001 | tadpoles FoxP1_vs_WT | 81 | none | - | none kept | - |
| v2tmp_PREDk16_s3001 | tadpoles En1_vs_WT | 80 | #155 +13.8 [+10.2, +17.4] p=4.1e-09 (edge of the tadpole body); #950 +5.6 [+3.67, +7.52] p=1.5e-07 (tail base of a tadpole swimming with the tail extended) | - | none kept | - |

### latency to first bout (s)

| dictionary | contrast | n | NES | NES-f | NESS | behaviour neurons |
|---|---|---|---|---|---|---|
| v2tmp_PREDk16_s3001 | tadpoles FoxP1_vs_WT | 81 | #3745 -1.34e+03 [-1.88e+03, -803] p=4.7e-06 | - | #3745 -1.34e+03 p=1.8e-06 | - |
| v2tmp_PREDk16_s3001 | tadpoles En1_vs_WT | 80 | #3455 -2.58e+03 [-3.02e+03, -2.15e+03] p=5.1e-19; #741 -2.11e+03 [-2.87e+03, -1.36e+03] p=3.6e-07 | - | none kept | - |
