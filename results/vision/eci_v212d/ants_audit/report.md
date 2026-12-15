# v2.12d ants audit: infested vs normal colony, human grooming audit, meta-analysis

Plan written and committed before computing: scripts/eci/v2/v212d_ants_audit_plan.md (commit 0817577). Representation: ants v2.7 PREDk_s2703 (grooming-to-focal neuron #33). Names: by eye, ONE observer (Claude), from 12-frame held-out sheets (v3 / v4 half-B frames; no v4_infested frames in the sheets).

## Confound statement

- Colony = infestation: one colony per arm (nest box C = normal, v4; INFESTED = v4_infested). Anything specific to the colony (genetics, size, age, history, box) is inseparable from the parasite. n = 1 colony per arm.
- Recording days (videos): {"D": {"v4 / 2": 12, "v4 / 6": 14, "v4_infested / 2": 0, "v4_infested / 6": 0}, "E": {"v4 / 2": 0, "v4 / 6": 0, "v4_infested / 2": 12, "v4_infested / 6": 14}, "F": {"v4 / 2": 8, "v4 / 6": 6, "v4_infested / 2": 6, "v4_infested / 6": 9}}. Only day F is shared; C5 is the day-matched check.
- Batches: v4 ['1', '21', '22', '23', '24', '25', '3', '5', '7', '9']; v4_infested ['12', '14', '16', '18', '20', '26', '27', '28', '29', '30']; shared none.
- Human labels: annotated window = the first 10 min of every annotated video (measured: {"v2": 44, "v3": 107, "v4": 40, "v4_infested": 21} annotated videos, each exactly 3,000 frames at 5 fps); no longer human annotation exists in the dataset.
- Grooming columns: Y2F, B2F only (nestmate grooms the focal ant). FOL / YOL / BOL = on the lid (not grooming). No self-grooming, no nestmate-nestmate grooming column.

## Part 1: colony contrasts, NES hits (full dictionary, Bonferroni over tested neurons)

| analysis | search | outcome | round | neuron | name | tau [95% CI] | p | rank by p (round 1) | round-1 Bonferroni count | sheet |
|---|---|---|---|---|---|---|---|---|---|---|
| C1 infested vs normal colony, t=2 | NES | mean activation (code units) | 1 | #113 | whole-body outline of moving ants (broad halo) | +2.09 [+1.34, +2.84] | 2.7e-06 | 55 | 99 of 4094 | results/vision/eci_v2_8/sheets/ants/v2nes_PREDk_s2703_c1/n113.png |
| C1 infested vs normal colony, t=2 | NES | bout rate (bouts/min, 0.95-quantile threshold) | 1 | #3260 | antenna tip just ahead of a walking ant (off-body token) | +10 [+6.8, +13.2] | 6.3e-07 | 36 | 111 of 4094 | results/vision/eci_v2_8/sheets/ants/v2nes_PREDk_s2703_c2/n3260.png |
| C1 infested vs normal colony, t=2 | NES | latency (s) | - | none | | | | | 0 of 4094 | |
| C1 infested vs normal colony, t=2 | NES-f | mean activation (code units) | 1 | #113 | whole-body outline of moving ants (broad halo) | +2.09 [+1.34, +2.84] | 2.7e-06 | 55 | 104 of 3299 | results/vision/eci_v2_8/sheets/ants/v2nes_PREDk_s2703_c1/n113.png |
| C1 infested vs normal colony, t=2 | NES-f | bout rate (bouts/min, 0.95-quantile threshold) | 1 | #3260 | antenna tip just ahead of a walking ant (off-body token) | +10 [+6.8, +13.2] | 6.3e-07 | 36 | 120 of 3299 | results/vision/eci_v2_8/sheets/ants/v2nes_PREDk_s2703_c2/n3260.png |
| C2 infested vs normal colony, t=6 | NES | mean activation (code units) | 1 | #52 | all three ants clumped together | -4.25 [-5.43, -3.07] | 3.2e-08 | 112 | 286 of 4095 | results/vision/eci_v2_8/sheets/ants/v2nes_PREDk_s2703_c0/n52.png |
| C2 infested vs normal colony, t=6 | NES | bout rate (bouts/min, 0.95-quantile threshold) | 1 | #1779 | single ant, rear body | +13.9 [+10.8, +16.9] | 2.5e-11 | 3 | 408 of 4095 | results/vision/eci_v2_8/sheets/ants/v2nes_PREDk_s2703_c2/n1779.png |
| C2 infested vs normal colony, t=6 | NES | latency (s) | 1 | #3516 | (unnamed: latency only, no sheet) | -1.05e+03 [-1.4e+03, -695] | 5.9e-07 | 2 | 6 of 4095 | - |
| C2 infested vs normal colony, t=6 | NES | latency (s) | 2 | #3282 | (unnamed: latency only, no sheet) | -534 [-741, -328] | 6.2e-06 | 349 | 6 of 4095 | - |
| C2 infested vs normal colony, t=6 | NES-f | mean activation (code units) | 1 | #52 | all three ants clumped together | -4.25 [-5.43, -3.07] | 3.2e-08 | 112 | 294 of 3300 | results/vision/eci_v2_8/sheets/ants/v2nes_PREDk_s2703_c0/n52.png |
| C2 infested vs normal colony, t=6 | NES-f | bout rate (bouts/min, 0.95-quantile threshold) | 1 | #1779 | single ant, rear body | +13.9 [+10.8, +16.9] | 2.5e-11 | 3 | 420 of 3300 | results/vision/eci_v2_8/sheets/ants/v2nes_PREDk_s2703_c2/n1779.png |
| C3 infested vs normal, t=2+6 pooled, arm covariate | NES | mean activation (code units) | 1 | #52 | all three ants clumped together | -3.72 [-4.58, -2.85] | 8.1e-13 | 85 | 509 of 4095 | results/vision/eci_v2_8/sheets/ants/v2nes_PREDk_s2703_c0/n52.png |
| C3 infested vs normal, t=2+6 pooled, arm covariate | NES | mean activation (code units) | 2 | #59 | painted body of an ant pressed against another ant | +1.1 [+0.638, +1.55] | 9e-06 | 88 | 509 of 4095 | results/vision/eci_v2_8/sheets/ants/v2nes_PREDk_s2703_c0/n59.png |
| C3 infested vs normal, t=2+6 pooled, arm covariate | NES | mean activation (code units) | 3 | #1399 | dark debris / stain on the arena floor, not an ant (ARTEFACT) | -0.119 [-0.168, -0.0697] | 7.6e-06 | 1998 | 509 of 4095 | results/vision/eci_v2_8/sheets/ants/v2nes_PREDk_s2703_c2/n1399.png |
| C3 infested vs normal, t=2+6 pooled, arm covariate | NES | bout rate (bouts/min, 0.95-quantile threshold) | 1 | #1085 | head at a painted gaster (grooming-like; 8/12 frames labelled grooming) | -11.2 [-13.7, -8.71] | 1.2e-13 | 63 | 750 of 4095 | results/vision/eci_v2_8/sheets/ants/v2nes_PREDk_s2703_c2/n1085.png |
| C3 infested vs normal, t=2+6 pooled, arm covariate | NES | bout rate (bouts/min, 0.95-quantile threshold) | 2 | #55 | one ant on its own, away from the others | +7.51 [+4.92, +10.1] | 1.7e-07 | 2 | 750 of 4095 | results/vision/eci_v2_8/sheets/ants/v2nes_PREDk_s2703_c0/n55.png |
| C3 infested vs normal, t=2+6 pooled, arm covariate | NES | latency (s) | 1 | #2327 | (unnamed: latency only, no sheet) | -882 [-1.16e+03, -608] | 1e-08 | 3 | 39 of 4095 | - |
| C3 infested vs normal, t=2+6 pooled, arm covariate | NES | latency (s) | 2 | #786 | (unnamed: latency only, no sheet) | -687 [-941, -432] | 8.3e-07 | 1 | 39 of 4095 | - |
| C3 infested vs normal, t=2+6 pooled, arm covariate | NES-f | mean activation (code units) | 1 | #52 | all three ants clumped together | -3.72 [-4.58, -2.85] | 8.1e-13 | 85 | 517 of 3300 | results/vision/eci_v2_8/sheets/ants/v2nes_PREDk_s2703_c0/n52.png |
| C3 infested vs normal, t=2+6 pooled, arm covariate | NES-f | mean activation (code units) | 2 | #59 | painted body of an ant pressed against another ant | +1.1 [+0.638, +1.55] | 9e-06 | 88 | 517 of 3300 | results/vision/eci_v2_8/sheets/ants/v2nes_PREDk_s2703_c0/n59.png |
| C3 infested vs normal, t=2+6 pooled, arm covariate | NES-f | mean activation (code units) | 3 | #1399 | dark debris / stain on the arena floor, not an ant (ARTEFACT) | -0.119 [-0.168, -0.0697] | 7.6e-06 | 1803 | 517 of 3300 | results/vision/eci_v2_8/sheets/ants/v2nes_PREDk_s2703_c2/n1399.png |
| C3 infested vs normal, t=2+6 pooled, arm covariate | NES-f | bout rate (bouts/min, 0.95-quantile threshold) | 1 | #1085 | head at a painted gaster (grooming-like; 8/12 frames labelled grooming) | -11.2 [-13.7, -8.71] | 1.2e-13 | 63 | 758 of 3300 | results/vision/eci_v2_8/sheets/ants/v2nes_PREDk_s2703_c2/n1085.png |
| C3 infested vs normal, t=2+6 pooled, arm covariate | NES-f | bout rate (bouts/min, 0.95-quantile threshold) | 2 | #55 | one ant on its own, away from the others | +7.51 [+4.92, +10.1] | 1.7e-07 | 2 | 758 of 3300 | results/vision/eci_v2_8/sheets/ants/v2nes_PREDk_s2703_c0/n55.png |
| C4 DiD: (infested t6-t2) - (normal t6-t2) | NES | mean activation (code units) | - | none | | | | | 0 of 4095 | |
| C4 DiD: (infested t6-t2) - (normal t6-t2) | NES | bout rate (bouts/min, 0.95-quantile threshold) | - | none | | | | | 0 of 4095 | |
| C4 DiD: (infested t6-t2) - (normal t6-t2) | NES | latency (s) | - | none | | | | | 0 of 4095 | |
| C4 DiD: (infested t6-t2) - (normal t6-t2) | NES-f | mean activation (code units) | - | none | | | | | 0 of 3300 | |
| C4 DiD: (infested t6-t2) - (normal t6-t2) | NES-f | bout rate (bouts/min, 0.95-quantile threshold) | - | none | | | | | 0 of 3300 | |
| C5 infested vs normal, day F only, arm covariate | NES | mean activation (code units) | 1 | #77 | head / thorax of an ant near others (broad; fires on 95% of held-out frames) | +2.08 [+1.42, +2.73] | 6.6e-07 | 14 | 59 of 4094 | results/vision/eci_v2_8/sheets/ants/v212d_ants_audit/n77.png |
| C5 infested vs normal, day F only, arm covariate | NES | bout rate (bouts/min, 0.95-quantile threshold) | 1 | #1583 | thorax of the unpainted focal ant walking on its own | +9.75 [+7.14, +12.4] | 3.9e-08 | 2 | 56 of 4094 | results/vision/eci_v2_8/sheets/ants/v212d_ants_audit/n1583.png |
| C5 infested vs normal, day F only, arm covariate | NES | latency (s) | 1 | #2592 | (unnamed: latency only, no sheet) | +1.05e+03 [+666, +1.43e+03] | 6.4e-06 | 1 | 1 of 4094 | - |
| C5 infested vs normal, day F only, arm covariate | NES-f | mean activation (code units) | 1 | #77 | head / thorax of an ant near others (broad; fires on 95% of held-out frames) | +2.08 [+1.42, +2.73] | 6.6e-07 | 14 | 64 of 3299 | results/vision/eci_v2_8/sheets/ants/v212d_ants_audit/n77.png |
| C5 infested vs normal, day F only, arm covariate | NES-f | bout rate (bouts/min, 0.95-quantile threshold) | 1 | #199 | mid-body (waist) of a single ant | +10.5 [+6.47, +14.6] | 1.4e-05 | 61 | 63 of 3299 | results/vision/eci_v2_8/sheets/ants/v2nes_PREDk_s2703_c1/n199.png |

n videos per analysis: C1 infested vs normal colony, t=2: {"normal t=2": 20, "normal t=6": 0, "infested t=2": 18, "infested t=6": 0}; C2 infested vs normal colony, t=6: {"normal t=2": 0, "normal t=6": 20, "infested t=2": 0, "infested t=6": 23}; C3 infested vs normal, t=2+6 pooled, arm covariate: {"normal t=2": 20, "normal t=6": 20, "infested t=2": 18, "infested t=6": 23}; C4 DiD: (infested t6-t2) - (normal t6-t2): {"normal t=2": 20, "normal t=6": 20, "infested t=2": 18, "infested t=6": 23}; C5 infested vs normal, day F only, arm covariate: {"normal t=2": 8, "normal t=6": 6, "infested t=2": 6, "infested t=6": 9}

NESS (existing DINES runs, no covariate): infested_vs_healthy_t2|mean: none kept; infested_vs_healthy_t2_6|mean: #1678 +0.564 (p 1.7e-07); infested_vs_healthy_t6|mean: none kept; infested_vs_healthy_t2|bouts: none kept; infested_vs_healthy_t2_6|bouts: #2333 +7.33 (p 1.2e-06); infested_vs_healthy_t6|bouts: none kept; infested_vs_healthy_t2|latency: none kept; infested_vs_healthy_t2_6|latency: none kept; infested_vs_healthy_t6|latency: none kept. NESS = existing DINES runs of infested_vs_healthy_t2 / _t6 / _t2_6 (t2_6 pooled WITHOUT the arm covariate); DINES has no covariate / interaction design, so C3 / C4 / C5 have no NESS column.

### #33 (grooming-to-focal) in every readout, colony contrasts

| analysis | full window: mean activation | full window: bout rate (bouts/min) | full window: latency (s) | first 10 min: mean activation | first 10 min: rate-matched time (%) | first 10 min: rate-matched events/min | first 10 min: mean event duration (s) | first 10 min: latency (s) |
|---|---|---|---|---|---|---|---|---|
| C1 infested vs normal colony, t=2 | -1.42 [-2.01, -0.836] p=2e-05 (rank 118) | -4.65 [-6.96, -2.34] p=0.00031 (rank 342) | +63.7 [-9.89, +137] p=0.086 (rank 554) | -1.31 [-2.07, -0.552] p=0.0013 / 0.0057 | -20.3 [-32, -8.58] p=0.0012 / 0.0035 | -3.14 [-5.31, -0.967] p=0.0058 / 0.022 | -0.761 [-1.45, -0.0734] p=0.031 / 0.12 | +4.84 [-2.22, +11.9] p=0.17 / 0.56 |
| C2 infested vs normal colony, t=6 | -1.39 [-1.92, -0.865] p=3.8e-06 (rank 249) | -3.75 [-5.3, -2.21] p=2.1e-05 (rank 446) | +116 [+14.8, +218] p=0.026 (rank 660) | -1.69 [-2.29, -1.09] p=1.3e-06 / 2.4e-05 | -25.8 [-35.1, -16.5] p=1.5e-06 / 2.4e-05 | -3.41 [-5.62, -1.21] p=0.0034 / 0.0068 | -0.746 [-1.08, -0.414] p=4.8e-05 / 0.00013 | +6.57 [-4.58, +17.7] p=0.24 / 0.46 |
| C3 infested vs normal, t=2+6 pooled, arm covariate | -1.41 [-1.79, -1.02] p=2.8e-10 (rank 188) | -4.18 [-5.51, -2.84] p=2.4e-08 (rank 376) | +91.7 [+28, +155] p=0.0053 (rank 470) | -1.51 [-1.99, -1.04] p=1.4e-08 / 5e-05 | -23.2 [-30.5, -15.9] p=1.5e-08 / 5e-05 | -3.28 [-4.84, -1.73] p=6.8e-05 / 0.00015 | -0.753 [-1.12, -0.388] p=9.9e-05 / 5e-05 | +5.76 [-0.946, +12.5] p=0.091 / 0.088 |
| C4 DiD: (infested t6-t2) - (normal t6-t2) | +0.0334 [-0.747, +0.814] p=0.93 (rank 3860) | +0.897 [-1.8, +3.59] p=0.51 (rank 2175) | +52.7 [-75.2, +181] p=0.41 (rank 2066) | -0.373 [-1.33, +0.581] p=0.44 / 0.53 | -5.51 [-20.2, +9.19] p=0.46 / 0.55 | -0.277 [-3.41, +2.86] p=0.86 / 0.88 | +0.015 [-0.721, +0.751] p=0.97 / 0.97 | +1.73 [-11.8, +15.3] p=0.8 / 0.8 |
| C5 infested vs normal, day F only, arm covariate | -1.43 [-2.22, -0.652] p=0.00085 (rank 255) | -3.92 [-6.76, -1.08] p=0.0086 (rank 773) | +121 [-47.5, +289] p=0.15 (rank 929) | -1.52 [-2.43, -0.618] p=0.0019 / 0.0024 | -23.9 [-38.2, -9.61] p=0.002 / 0.0024 | -3.57 [-5.97, -1.17] p=0.0051 / 0.006 | -0.842 [-1.63, -0.056] p=0.037 / 0.033 | +1.84 [-6.85, +10.5] p=0.67 / 0.69 |

First-10-min cells: parametric p / rank-or-permutation p. Rate-matched threshold: 3.535 (human or-fraction 0.3388, #33 achieved 0.3388, 636000 annotated frames).

## Part 2: human grooming audit (every test with uncorrected p < 0.1; Holm within contrast over 20 tests)

Parametric = Welch (two-arm) or OLS (C3 arm covariate, C4 interaction, C5); rank = Mann-Whitney with Hodges-Lehmann shift (two-arm) or within-arm permutation of colony (C3-C5, 20,000). Difference = treated (or infested) minus control (or normal). #33 matched = #33 rate-matched readout (same window, videos, summary, test); rho = per-video Spearman #33 vs human.

| contrast | n annotated (ctrl / trt) | behaviour | summary | means ctrl -> trt | diff [95% CI], p, Holm | rank diff [95% CI], p, Holm | #33 matched diff [95% CI], p | rho #33 vs human (p, n) |
|---|---|---|---|---|---|---|---|---|
| v2 (ISTAnt) 1 vs 2 | [24, 20] | B2F | bouts/min | 0.179 -> 0.335 | +0.156 [+0.035, +0.277], p = 0.013, Holm 0.26 | +0.2 [+0.1, +0.3], p = 0.0086, Holm 0.17 | +1.72 [-1.04, +4.48], p = 0.21 | +0.20 (0.19, 44) |
| v2 (ISTAnt) 1 vs 2 | [24, 20] | B2F | latency (s) | 266 -> 159 | -107 [-236, +20.9], p = 0.098, Holm 1 | -23.1 [-285, +40.4], p = 0.46, Holm 1 | -2.83 [-5.59, -0.0765], p = 0.044 | +0.30 (0.044, 44) |
| v2 (ISTAnt) 1 vs 2 | [24, 20] | single | bouts/min | 0.442 -> 0.67 | +0.228 [-0.0589, +0.516], p = 0.12, Holm 1 | +0.2 [+0, +0.4], p = 0.07, Holm 1 | +1.72 [-1.04, +4.48], p = 0.21 | +0.23 (0.13, 44) |
| v2 (ISTAnt) 1 vs 2 | [24, 20] | or | bouts/min | 0.375 -> 0.555 | +0.18 [-0.0499, +0.41], p = 0.12, Holm 1 | +0.2 [+0, +0.4], p = 0.061, Holm 1 | +1.72 [-1.04, +4.48], p = 0.21 | +0.28 (0.068, 44) |
| v3 t=2 vs 6 | [38, 34] | Y2F | bouts/min | 0.292 -> 0.474 | +0.181 [-0.0156, +0.378], p = 0.071, Holm 1 | +0.1 [+0, +0.3], p = 0.038, Holm 0.76 | +0.762 [-1.14, +2.66], p = 0.43 | +0.10 (0.42, 72) |
| v3 t=2 vs 6 | [38, 34] | Y2F | total time (%) | 16.8 -> 24.1 | +7.25 [-3.34, +17.8], p = 0.18, Holm 1 | +7.83 [+0, +19.3], p = 0.047, Holm 0.87 | +8.6 [+0.0605, +17.1], p = 0.048 | +0.72 (1.2e-12, 72) |
| v3 t=2 vs 6 | [38, 34] | single | bouts/min | 0.639 -> 0.821 | +0.181 [-0.088, +0.45], p = 0.18, Holm 1 | +0.2 [+0, +0.4], p = 0.094, Holm 1 | +0.762 [-1.14, +2.66], p = 0.43 | +0.15 (0.22, 72) |
| v3 t=2 vs 6 | [38, 34] | single | total time (%) | 24.4 -> 32.5 | +8.12 [-1.27, +17.5], p = 0.089, Holm 1 | +10.1 [-0.3, +20.5], p = 0.056, Holm 0.96 | +8.6 [+0.0605, +17.1], p = 0.048 | +0.80 (2.9e-17, 72) |
| v3 t=2 vs 6 | [38, 34] | single | latency (s) | 197 -> 81.9 | -115 [-205, -24.9], p = 0.013, Holm 0.27 | -11.6 [-97.2, +4.8], p = 0.18, Holm 1 | -1.67 [-4.34, +1], p = 0.22 | +0.32 (0.0059, 72) |
| v3 t=2 vs 6 | [38, 34] | double | latency (s) | 461 -> 340 | -121 [-230, -12.6], p = 0.029, Holm 0.53 | +0 [-265, +0], p = 0.046, Holm 0.87 | -1.67 [-4.34, +1], p = 0.22 | +0.07 (0.58, 72) |
| v3 t=2 vs 6 | [38, 34] | or | total time (%) | 29.7 -> 39.8 | +10.1 [-2.55, +22.8], p = 0.12, Holm 1 | +12.6 [-0.5, +24.1], p = 0.062, Holm 0.99 | +8.6 [+0.0605, +17.1], p = 0.048 | +0.85 (2.3e-21, 72) |
| v3 t=2 vs 6 | [38, 34] | or | latency (s) | 197 -> 81.7 | -115 [-205, -25], p = 0.013, Holm 0.27 | -12 [-97.2, +3.8], p = 0.17, Holm 1 | -1.67 [-4.34, +1], p = 0.22 | +0.32 (0.0055, 72) |
| v3 t=2 vs 8 (day-confounded) | [38, 35] | Y2F | bouts/min | 0.292 -> 0.423 | +0.131 [-0.0599, +0.321], p = 0.18, Holm 1 | +0.1 [+0, +0.2], p = 0.065, Holm 1 | -1.96 [-3.81, -0.109], p = 0.038 | +0.11 (0.36, 73) |
| v3 t=2 vs 8 (day-confounded) | [38, 35] | Y2F | total time (%) | 16.8 -> 18.4 | +1.57 [-8.18, +11.3], p = 0.75, Holm 1 | +5.43 [+0, +10.9], p = 0.086, Holm 1 | -2.69 [-11.4, +6.04], p = 0.54 | +0.68 (3.1e-11, 73) |
| v3 t=2 vs 8 (day-confounded) | [38, 35] | single | latency (s) | 197 -> 81.8 | -115 [-205, -24.8], p = 0.013, Holm 0.27 | -10.6 [-92, +6.4], p = 0.23, Holm 1 | -1.46 [-4.26, +1.33], p = 0.3 | +0.40 (0.00053, 73) |
| v3 t=2 vs 8 (day-confounded) | [38, 35] | or | latency (s) | 197 -> 81.8 | -115 [-205, -24.8], p = 0.013, Holm 0.27 | -10.6 [-92, +6.4], p = 0.23, Holm 1 | -1.46 [-4.26, +1.33], p = 0.3 | +0.40 (0.00053, 73) |
| v4 t=2 vs 6 | [20, 20] | Y2F | bouts/min | 0.535 -> 0.8 | +0.265 [-0.0364, +0.566], p = 0.083, Holm 1 | +0.2 [+0, +0.5], p = 0.092, Holm 1 | +0.415 [-1.61, +2.44], p = 0.68 | +0.22 (0.17, 40) |
| v4 t=2 vs 6 | [20, 20] | Y2F | latency (s) | 183 -> 79.9 | -103 [-223, +17.3], p = 0.091, Holm 1 | -33.5 [-90.4, +6.6], p = 0.16, Holm 1 | +2.41 [-4.48, +9.3], p = 0.48 | +0.49 (0.0014, 40) |
| v4 t=2 vs 6 | [20, 20] | B2F | bouts/min | 0.435 -> 0.645 | +0.21 [-0.0327, +0.453], p = 0.088, Holm 1 | +0.2 [-0.1, +0.4], p = 0.12, Holm 1 | +0.415 [-1.61, +2.44], p = 0.68 | -0.05 (0.75, 40) |
| v4 t=2 vs 6 | [15, 19] | B2F | mean bout duration (s) | 44.4 -> 32.4 | -12 [-26.6, +2.54], p = 0.1, Holm 1 | -8.9 [-22.8, -0.15], p = 0.048, Holm 0.86 | -0.24 [-0.9, +0.419], p = 0.46 | +0.15 (0.41, 34) |
| v4 t=2 vs 6 | [20, 20] | B2F | latency (s) | 230 -> 98 | -132 [-265, +0.535], p = 0.051, Holm 0.87 | -23.2 [-263, +11.6], p = 0.3, Holm 1 | +2.41 [-4.48, +9.3], p = 0.48 | +0.26 (0.1, 40) |
| v4 t=2 vs 6 | [20, 20] | single | bouts/min | 0.96 -> 1.42 | +0.46 [+0.0484, +0.872], p = 0.029, Holm 0.59 | +0.5 [+0.1, +1], p = 0.024, Holm 0.49 | +0.415 [-1.61, +2.44], p = 0.68 | +0.10 (0.53, 40) |
| v4 t=2 vs 6 | [19, 20] | single | mean bout duration (s) | 26.8 -> 18.5 | -8.32 [-15.9, -0.768], p = 0.032, Holm 0.6 | -7.79 [-14.9, -1.25], p = 0.025, Holm 0.49 | -0.24 [-0.9, +0.419], p = 0.46 | -0.12 (0.45, 39) |
| v4 t=2 vs 6 | [20, 20] | single | latency (s) | 91.4 -> 35.5 | -55.9 [-123, +11.3], p = 0.099, Holm 1 | -16.6 [-41.8, +5.2], p = 0.16, Holm 1 | +2.41 [-4.48, +9.3], p = 0.48 | +0.44 (0.0048, 40) |
| v4 t=2 vs 6 | [20, 20] | double | bouts/min | 0.3 -> 0.575 | +0.275 [-0.0331, +0.583], p = 0.078, Holm 1 | +0.2 [+0, +0.5], p = 0.083, Holm 1 | +0.415 [-1.61, +2.44], p = 0.68 | -0.14 (0.4, 40) |
| v4 t=2 vs 6 | [20, 20] | double | total time (%) | 9.44 -> 16.7 | +7.27 [-1.73, +16.3], p = 0.11, Holm 1 | +4.18 [+0, +15.8], p = 0.07, Holm 1 | +1.53 [-9.79, +12.8], p = 0.79 | +0.51 (0.00068, 40) |
| v4 t=2 vs 6 | [20, 20] | double | latency (s) | 359 -> 198 | -160 [-319, -1.06], p = 0.049, Holm 0.87 | -102 [-406, +0], p = 0.084, Holm 1 | +2.41 [-4.48, +9.3], p = 0.48 | +0.29 (0.065, 40) |
| v4_infested t=2 vs 6 | [8, 13] | B2F | latency (s) | 171 -> 305 | +134 [-118, +385], p = 0.27, Holm 1 | +69.6 [+0, +551], p = 0.071, Holm 1 | +4.09 [-11.5, +19.7], p = 0.59 | +0.26 (0.25, 21) |
| v4_infested t=2 vs 6 | [8, 13] | or | bouts/min | 0.6 -> 0.323 | -0.277 [-0.545, -0.00917], p = 0.044, Holm 0.87 | -0.3 [-0.6, +0], p = 0.034, Holm 0.69 | +0.416 [-2.81, +3.64], p = 0.79 | +0.30 (0.18, 21) |
| v4_infested t=2 vs 6 | [8, 13] | or | latency (s) | 113 -> 210 | +96.3 [-98.1, +291], p = 0.31, Holm 1 | +94.3 [-5, +245], p = 0.082, Holm 1 | +4.09 [-11.5, +19.7], p = 0.59 | +0.32 (0.16, 21) |
| C1 infested vs normal colony, t=2 | [11, 5] | double | mean bout duration (s) | 21.3 -> 32.6 | +11.3 [-2.54, +25.2], p = 0.097, Holm 1 | +13.1 [-2.07, +25.2], p = 0.11, Holm 1 | -0.685 [-1.41, +0.0419], p = 0.064 | +0.32 (0.23, 16) |
| C2 infested vs normal colony, t=6 | [20, 13] | Y2F | bouts/min | 0.8 -> 0.269 | -0.531 [-0.816, -0.246], p = 0.00066, Holm 0.012 **Holm < 0.05** | -0.5 [-0.8, -0.2], p = 0.0011, Holm 0.021 | -2.98 [-5.5, -0.461], p = 0.023 | +0.51 (0.0024, 33) |
| C2 infested vs normal colony, t=6 | [20, 13] | Y2F | total time (%) | 35.7 -> 19.4 | -16.4 [-31.8, -0.917], p = 0.039, Holm 0.23 | -19.2 [-33.5, -4.1], p = 0.031, Holm 0.19 | -25 [-36.3, -13.8], p = 0.00012 | +0.75 (4.7e-07, 33) |
| C2 infested vs normal colony, t=6 | [20, 13] | Y2F | latency (s) | 79.9 -> 247 | +167 [+23.9, +310], p = 0.025, Holm 0.22 | +121 [+30.8, +260], p = 0.0089, Holm 0.11 | +5.67 [-9.43, +20.8], p = 0.44 | +0.33 (0.061, 33) |
| C2 infested vs normal colony, t=6 | [20, 13] | B2F | bouts/min | 0.645 -> 0.208 | -0.437 [-0.677, -0.197], p = 0.0008, Holm 0.014 **Holm < 0.05** | -0.4 [-0.7, -0.1], p = 0.0016, Holm 0.024 | -2.98 [-5.5, -0.461], p = 0.023 | +0.26 (0.15, 33) |
| C2 infested vs normal colony, t=6 | [20, 13] | B2F | total time (%) | 33.9 -> 15.5 | -18.4 [-32.2, -4.64], p = 0.011, Holm 0.14 | -19.2 [-34.4, -1.83], p = 0.015, Holm 0.12 | -25 [-36.3, -13.8], p = 0.00012 | +0.61 (0.00019, 33) |
| C2 infested vs normal colony, t=6 | [19, 8] | B2F | mean bout duration (s) | 32.4 -> 49 | +16.6 [-2.91, +36.1], p = 0.088, Holm 0.44 | +13.7 [+0.4, +38.3], p = 0.045, Holm 0.22 | -0.744 [-1.16, -0.331], p = 0.0011 | -0.17 (0.4, 27) |
| C2 infested vs normal colony, t=6 | [20, 13] | B2F | latency (s) | 98 -> 305 | +207 [+43.2, +371], p = 0.016, Holm 0.18 **Holm < 0.05** | +146 [+26.8, +486], p = 0.0035, Holm 0.049 | +5.67 [-9.43, +20.8], p = 0.44 | +0.15 (0.39, 33) |
| C2 infested vs normal colony, t=6 | [20, 13] | single | bouts/min | 1.42 -> 0.469 | -0.951 [-1.35, -0.55], p = 3.5e-05, Holm 0.00069 **Holm < 0.05** | -0.9 [-1.5, -0.5], p = 0.00026, Holm 0.0052 | -2.98 [-5.5, -0.461], p = 0.023 | +0.46 (0.0073, 33) |
| C2 infested vs normal colony, t=6 | [20, 13] | single | total time (%) | 36.2 -> 24.5 | -11.8 [-25.9, +2.43], p = 0.098, Holm 0.44 | -14.7 [-27.8, +0.667], p = 0.058, Holm 0.23 | -25 [-36.3, -13.8], p = 0.00012 | +0.60 (0.00021, 33) |
| C2 infested vs normal colony, t=6 | [20, 11] | single | mean bout duration (s) | 18.5 -> 34.4 | +15.9 [+2.28, +29.5], p = 0.025, Holm 0.22 | +15.4 [+3.32, +27.8], p = 0.0099, Holm 0.11 | -0.744 [-1.16, -0.331], p = 0.0011 | -0.43 (0.017, 31) |
| C2 infested vs normal colony, t=6 | [20, 13] | single | latency (s) | 35.5 -> 210 | +174 [+53.3, +295], p = 0.0083, Holm 0.13 **Holm < 0.05** | +121 [+47.4, +223], p = 0.0013, Holm 0.023 | +5.67 [-9.43, +20.8], p = 0.44 | +0.33 (0.062, 33) |
| C2 infested vs normal colony, t=6 | [20, 13] | double | bouts/min | 0.575 -> 0.154 | -0.421 [-0.721, -0.122], p = 0.0074, Holm 0.12 | -0.3 [-0.7, -0.1], p = 0.008, Holm 0.1 | -2.98 [-5.5, -0.461], p = 0.023 | +0.25 (0.16, 33) |
| C2 infested vs normal colony, t=6 | [20, 13] | double | total time (%) | 16.7 -> 5.19 | -11.5 [-20.3, -2.78], p = 0.011, Holm 0.14 | -11 [-23.5, -0.833], p = 0.011, Holm 0.11 | -25 [-36.3, -13.8], p = 0.00012 | +0.64 (6.8e-05, 33) |
| C2 infested vs normal colony, t=6 | [20, 13] | double | latency (s) | 198 -> 404 | +205 [+20.9, +390], p = 0.031, Holm 0.22 | +115 [+5.6, +558], p = 0.0091, Holm 0.11 | +5.67 [-9.43, +20.8], p = 0.44 | +0.21 (0.24, 33) |
| C2 infested vs normal colony, t=6 | [20, 13] | or | bouts/min | 0.87 -> 0.323 | -0.547 [-0.809, -0.285], p = 0.00019, Holm 0.0035 **Holm < 0.05** | -0.5 [-0.7, -0.2], p = 0.00036, Holm 0.0067 | -2.98 [-5.5, -0.461], p = 0.023 | +0.51 (0.0023, 33) |
| C2 infested vs normal colony, t=6 | [20, 13] | or | total time (%) | 52.9 -> 29.7 | -23.3 [-42, -4.53], p = 0.018, Holm 0.18 | -28.1 [-43.4, -4.67], p = 0.017, Holm 0.12 | -25 [-36.3, -13.8], p = 0.00012 | +0.75 (6.2e-07, 33) |
| C2 infested vs normal colony, t=6 | [20, 13] | or | latency (s) | 35.5 -> 210 | +174 [+53.3, +295], p = 0.0083, Holm 0.13 **Holm < 0.05** | +121 [+47.4, +223], p = 0.0013, Holm 0.023 | +5.67 [-9.43, +20.8], p = 0.44 | +0.33 (0.062, 33) |
| C3 infested vs normal, t=2+6 pooled, arm covariate | [40, 21] | Y2F | bouts/min | 0.668 -> 0.324 | -0.359 [-0.589, -0.129], p = 0.0028, Holm 0.05 | -0.359 [-0.589, -0.129], p = 0.0028, Holm 0.05 | -2.98 [-4.76, -1.21], p = 0.0014 | +0.37 (0.0037, 61) |
| C3 infested vs normal, t=2+6 pooled, arm covariate | [40, 21] | Y2F | total time (%) | 31.4 -> 22.1 | -9.7 [-21, +1.61], p = 0.091, Holm 0.64 | -9.7 [-21, +1.61], p = 0.091, Holm 0.63 | -22.6 [-31.7, -13.6], p = 5.4e-06 | +0.68 (1.6e-09, 61) |
| C3 infested vs normal, t=2+6 pooled, arm covariate | [40, 21] | Y2F | latency (s) | 131 -> 227 | +102 [-9.05, +214], p = 0.071, Holm 0.64 | +102 [-9.05, +214], p = 0.07, Holm 0.63 | +4.96 [-2.69, +12.6], p = 0.2 | +0.34 (0.0072, 61) |
| C3 infested vs normal, t=2+6 pooled, arm covariate | [40, 21] | B2F | bouts/min | 0.54 -> 0.262 | -0.289 [-0.483, -0.0956], p = 0.0041, Holm 0.069 | -0.289 [-0.483, -0.0956], p = 0.0049, Holm 0.084 | -2.98 [-4.76, -1.21], p = 0.0014 | +0.15 (0.24, 61) |
| C3 infested vs normal, t=2+6 pooled, arm covariate | [40, 21] | B2F | total time (%) | 30.5 -> 18.9 | -11.8 [-22.7, -0.92], p = 0.034, Holm 0.37 | -11.8 [-22.7, -0.92], p = 0.038, Holm 0.41 | -22.6 [-31.7, -13.6], p = 5.4e-06 | +0.51 (3.2e-05, 61) |
| C3 infested vs normal, t=2+6 pooled, arm covariate | [40, 21] | single | bouts/min | 1.19 -> 0.576 | -0.639 [-0.965, -0.313], p = 0.00023, Holm 0.0046 **Holm < 0.05** | -0.639 [-0.965, -0.313], p = 0.00025, Holm 0.005 | -2.98 [-4.76, -1.21], p = 0.0014 | +0.33 (0.0084, 61) |
| C3 infested vs normal, t=2+6 pooled, arm covariate | [40, 21] | single | total time (%) | 35.7 -> 27.5 | -7.99 [-16.8, +0.819], p = 0.075, Holm 0.64 | -7.99 [-16.8, +0.819], p = 0.076, Holm 0.63 | -22.6 [-31.7, -13.6], p = 5.4e-06 | +0.55 (4.2e-06, 61) |
| C3 infested vs normal, t=2+6 pooled, arm covariate | [39, 18] | single | mean bout duration (s) | 22.6 -> 31 | +8.78 [+0.974, +16.6], p = 0.028, Holm 0.34 | +8.78 [+0.974, +16.6], p = 0.027, Holm 0.33 | -0.719 [-1.2, -0.241], p = 0.0039 | -0.19 (0.15, 57) |
| C3 infested vs normal, t=2+6 pooled, arm covariate | [40, 21] | single | latency (s) | 63.5 -> 174 | +111 [+31.6, +190], p = 0.0069, Holm 0.11 | +111 [+31.6, +190], p = 0.0055, Holm 0.088 | +4.96 [-2.69, +12.6], p = 0.2 | +0.36 (0.0043, 61) |
| C3 infested vs normal, t=2+6 pooled, arm covariate | [40, 21] | double | bouts/min | 0.438 -> 0.157 | -0.302 [-0.528, -0.0761], p = 0.0097, Holm 0.14 | -0.302 [-0.528, -0.0761], p = 0.009, Holm 0.13 | -2.98 [-4.76, -1.21], p = 0.0014 | +0.12 (0.34, 61) |
| C3 infested vs normal, t=2+6 pooled, arm covariate | [40, 21] | double | total time (%) | 13.1 -> 6.75 | -6.75 [-13.8, +0.257], p = 0.059, Holm 0.59 | -6.75 [-13.8, +0.257], p = 0.059, Holm 0.59 | -22.6 [-31.7, -13.6], p = 5.4e-06 | +0.59 (4.7e-07, 61) |
| C3 infested vs normal, t=2+6 pooled, arm covariate | [28, 10] | double | mean bout duration (s) | 18.8 -> 26.5 | +6.97 [-0.843, +14.8], p = 0.079, Holm 0.64 | +6.97 [-0.843, +14.8], p = 0.085, Holm 0.63 | -0.719 [-1.2, -0.241], p = 0.0039 | +0.27 (0.11, 38) |
| C3 infested vs normal, t=2+6 pooled, arm covariate | [40, 21] | or | bouts/min | 0.77 -> 0.429 | -0.346 [-0.557, -0.136], p = 0.0017, Holm 0.032 **Holm < 0.05** | -0.346 [-0.557, -0.136], p = 0.0015, Holm 0.029 | -2.98 [-4.76, -1.21], p = 0.0014 | +0.42 (0.00075, 61) |
| C3 infested vs normal, t=2+6 pooled, arm covariate | [40, 21] | or | total time (%) | 48.8 -> 34.3 | -14.7 [-27.2, -2.28], p = 0.021, Holm 0.28 | -14.7 [-27.2, -2.28], p = 0.021, Holm 0.27 | -22.6 [-31.7, -13.6], p = 5.4e-06 | +0.71 (1.5e-10, 61) |
| C3 infested vs normal, t=2+6 pooled, arm covariate | [40, 21] | or | latency (s) | 62.5 -> 173 | +111 [+31.2, +190], p = 0.0072, Holm 0.11 | +111 [+31.2, +190], p = 0.0061, Holm 0.091 | +4.96 [-2.69, +12.6], p = 0.2 | +0.40 (0.0013, 61) |
| C4 DiD: (infested t6-t2) - (normal t6-t2) | [40, 21] | Y2F | bouts/min | 0.668 -> 0.324 | -0.408 [-0.866, +0.0499], p = 0.08, Holm 0.96 | -0.408 [-0.866, +0.0499], p = 0.091, Holm 1 | +0.00135 [-3.63, +3.63], p = 1 | +0.37 (0.0037, 61) |
| C4 DiD: (infested t6-t2) - (normal t6-t2) | [40, 21] | B2F | bouts/min | 0.54 -> 0.262 | -0.352 [-0.737, +0.0323], p = 0.072, Holm 0.93 | -0.352 [-0.737, +0.0323], p = 0.083, Holm 1 | +0.00135 [-3.63, +3.63], p = 1 | +0.15 (0.24, 61) |
| C4 DiD: (infested t6-t2) - (normal t6-t2) | [40, 21] | B2F | latency (s) | 164 -> 254 | +266 [+18.8, +513], p = 0.035, Holm 0.57 | +266 [+18.8, +513], p = 0.04, Holm 0.64 | +1.68 [-14, +17.3], p = 0.83 | +0.26 (0.042, 61) |
| C4 DiD: (infested t6-t2) - (normal t6-t2) | [40, 21] | single | bouts/min | 1.19 -> 0.576 | -0.741 [-1.38, -0.104], p = 0.023, Holm 0.47 | -0.741 [-1.38, -0.104], p = 0.035, Holm 0.62 | +0.00135 [-3.63, +3.63], p = 1 | +0.33 (0.0084, 61) |
| C4 DiD: (infested t6-t2) - (normal t6-t2) | [39, 18] | single | mean bout duration (s) | 22.6 -> 31 | +16.9 [+1.65, +32.2], p = 0.031, Holm 0.55 | +16.9 [+1.65, +32.2], p = 0.03, Holm 0.57 | -0.0596 [-1.04, +0.918], p = 0.9 | -0.19 (0.15, 57) |
| C4 DiD: (infested t6-t2) - (normal t6-t2) | [40, 21] | single | latency (s) | 63.5 -> 174 | +150 [-6.9, +307], p = 0.061, Holm 0.91 | +150 [-6.9, +307], p = 0.073, Holm 1 | +1.68 [-14, +17.3], p = 0.83 | +0.36 (0.0043, 61) |
| C4 DiD: (infested t6-t2) - (normal t6-t2) | [40, 21] | double | latency (s) | 279 -> 347 | +309 [+27.5, +591], p = 0.032, Holm 0.55 | +309 [+27.5, +591], p = 0.034, Holm 0.62 | +1.68 [-14, +17.3], p = 0.83 | +0.25 (0.056, 61) |
| C4 DiD: (infested t6-t2) - (normal t6-t2) | [40, 21] | or | bouts/min | 0.77 -> 0.429 | -0.477 [-0.888, -0.0656], p = 0.024, Holm 0.47 | -0.477 [-0.888, -0.0656], p = 0.025, Holm 0.5 | +0.00135 [-3.63, +3.63], p = 1 | +0.42 (0.00075, 61) |
| C4 DiD: (infested t6-t2) - (normal t6-t2) | [40, 21] | or | latency (s) | 62.5 -> 173 | +150 [-7.35, +308], p = 0.061, Holm 0.91 | +150 [-7.35, +308], p = 0.073, Holm 1 | +1.68 [-14, +17.3], p = 0.83 | +0.40 (0.0013, 61) |
| C5 infested vs normal, day F only, arm covariate | [14, 7] | single | bouts/min | 1.12 -> 0.443 | -0.69 [-1.45, +0.0699], p = 0.073, Holm 1 | -0.69 [-1.45, +0.0699], p = 0.083, Holm 1 | -2.44 [-5.49, +0.606], p = 0.11 | +0.27 (0.24, 21) |
| C5 infested vs normal, day F only, arm covariate | [13, 6] | single | mean bout duration (s) | 17.3 -> 32.9 | +15.2 [-0.909, +31.3], p = 0.063, Holm 1 | +15.2 [-0.909, +31.3], p = 0.098, Holm 1 | -0.651 [-1.84, +0.539], p = 0.27 | -0.02 (0.92, 19) |
| C5 infested vs normal, day F only, arm covariate | [14, 7] | double | bouts/min | 0.479 -> 0.114 | -0.439 [-0.948, +0.0713], p = 0.088, Holm 1 | -0.439 [-0.948, +0.0713], p = 0.094, Holm 1 | -2.44 [-5.49, +0.606], p = 0.11 | -0.09 (0.71, 21) |

Per-video Spearman #33 (rate-matched) vs human grooming-to-focal (or), all 212 annotated videos: bouts/min rho +0.30 (p 1.2e-05); total time (%) rho +0.87 (p 6.8e-67); mean bout duration (s) rho +0.54 (p 3e-16); latency (s) rho +0.32 (p 1.7e-06); mean_activation_vs_or_bouts rho +0.58 (p 1e-20)

## Meta-analysis (pre-declared): v2 1v2 + v3 2v6 + v4 2v6 (main), and with v4_infested 2v6 (separate infested colony)

### Human labels

- main, or, bouts_per_min: FE +0.169 [+0.0413, +0.296] p = 0.0095; DL +0.169 [+0.0413, +0.296] p = 0.0095; Q = 0.13 (p = 0.94), I2 = 0%; per study +0.18, +0.143, +0.2
- main, single, bouts_per_min: FE +0.252 [+0.079, +0.424] p = 0.0043; DL +0.252 [+0.079, +0.424] p = 0.0043; Q = 1.35 (p = 0.51), I2 = 0%; per study +0.228, +0.181, +0.46
- main, double, bouts_per_min: FE +0.0561 [-0.013, +0.125] p = 0.11; DL +0.0585 [-0.0179, +0.135] p = 0.13; Q = 2.21 (p = 0.33), I2 = 9%; per study +0.0442, +0.0421, +0.275
- main, Y2F, bouts_per_min: FE +0.152 [+0.0269, +0.277] p = 0.017; DL +0.152 [+0.0269, +0.277] p = 0.017; Q = 1.35 (p = 0.51), I2 = 0%; per study +0.0683, +0.181, +0.265
- main, B2F, bouts_per_min: FE +0.113 [+0.0269, +0.198] p = 0.01; DL +0.112 [-0.00357, +0.228] p = 0.058; Q = 3.25 (p = 0.2), I2 = 38%; per study +0.156, +0.00356, +0.21
- main, or, time_pct: FE +7.97 [+1.15, +14.8] p = 0.022; DL +7.97 [+1.15, +14.8] p = 0.022; Q = 0.22 (p = 0.9), I2 = 0%; per study +6.25, +10.1, +8.24
- with_v4_infested, or, bouts_per_min: FE +0.0725 [-0.0405, +0.185] p = 0.21; DL +0.0641 [-0.147, +0.275] p = 0.55; Q = 10.28 (p = 0.016), I2 = 71%; per study +0.18, +0.143, +0.2, -0.277
- with_v4_infested, single, bouts_per_min: FE +0.147 [-0.00809, +0.301] p = 0.063; DL +0.144 [-0.123, +0.411] p = 0.29; Q = 8.56 (p = 0.036), I2 = 65%; per study +0.228, +0.181, +0.46, -0.281
- with_v4_infested, double, bouts_per_min: FE +0.0481 [-0.0166, +0.113] p = 0.15; DL +0.0481 [-0.0166, +0.113] p = 0.15; Q = 2.63 (p = 0.45), I2 = 0%; per study +0.0442, +0.0421, +0.275, -0.00865
- with_v4_infested, Y2F, bouts_per_min: FE +0.0944 [-0.0179, +0.207] p = 0.1; DL +0.0918 [-0.064, +0.248] p = 0.25; Q = 5.53 (p = 0.14), I2 = 46%; per study +0.0683, +0.181, +0.265, -0.143
- with_v4_infested, B2F, bouts_per_min: FE +0.0862 [+0.00508, +0.167] p = 0.037; DL +0.0695 [-0.0633, +0.202] p = 0.31; Q = 6.77 (p = 0.08), I2 = 56%; per study +0.156, +0.00356, +0.21, -0.142
- with_v4_infested, or, time_pct: FE +6.15 [-0.356, +12.7] p = 0.064; DL +6.05 [-0.756, +12.9] p = 0.081; Q = 3.23 (p = 0.36), I2 = 7%; per study +6.25, +10.1, +8.24, -12.1

### #33

- #33 rate-matched events/min, first 10 min, main: FE +0.83 [-0.368, +2.03] p = 0.17; DL +0.83 [-0.368, +2.03] p = 0.17; Q = 0.62 (p = 0.73), I2 = 0%; per study +1.72, +0.762, +0.415
- #33 rate-matched events/min, first 10 min, with_v4_infested: FE +0.679 [-0.381, +1.74] p = 0.21; DL +0.679 [-0.381, +1.74] p = 0.21; Q = 0.90 (p = 0.83), I2 = 0%; per study +1.72, +0.762, +0.415, +0.138
- #33 (grooming-to-focal (behaviour neuron, v2.7 pick)), main, full window mean: FE +0.162 [-0.13, +0.455] p = 0.28; DL +0.15 [-0.205, +0.506] p = 0.41; Q = 2.93 (p = 0.23), I2 = 32%; per study +0.283, +0.343, -0.26; rank 1528 by pooled p
- #33 (grooming-to-focal (behaviour neuron, v2.7 pick)), main, human window mean: FE +0.315 [-0.00672, +0.637] p = 0.055; DL +0.315 [-0.00672, +0.637] p = 0.055; Q = 0.86 (p = 0.65), I2 = 0%; per study +0.283, +0.479, +0.0679; rank 391 by pooled p
- #33 (grooming-to-focal (behaviour neuron, v2.7 pick)), with_v4_infested, full window mean: FE +0.0668 [-0.187, +0.321] p = 0.61; DL +0.0559 [-0.259, +0.371] p = 0.73; Q = 4.59 (p = 0.2), I2 = 35%; per study +0.283, +0.343, -0.26, -0.226; rank 2616 by pooled p
- #33 (grooming-to-focal (behaviour neuron, v2.7 pick)), with_v4_infested, human window mean: FE +0.178 [-0.106, +0.462] p = 0.22; DL +0.166 [-0.166, +0.498] p = 0.33; Q = 4.01 (p = 0.26), I2 = 25%; per study +0.283, +0.479, +0.0679, -0.305; rank 1141 by pooled p

### All neurons ranked by the fixed-effect pooled p (Bonferroni over tested neurons)

| pool | window | n tested | Bonferroni threshold | passing | top 3 (FE effect, p, I2) |
|---|---|---|---|---|---|
| main | full window mean | 4077 | 1.2e-05 | #2239 (head of the unpainted focal ant (rare: 0.27% of frames; single token)) | #2239 -0.00352 p=1.1e-05 I2=0%; #2124 -0.000307 p=0.00011 I2=0%; #195 -0.000339 p=0.00047 I2=0% |
| main | human window mean | 4071 | 1.2e-05 | none | #574 -0.0482 p=0.0002 I2=0%; #2158 +0.000615 p=0.00021 I2=0%; #2723 +0.0309 p=0.00033 I2=0% |
| with_v4_infested | full window mean | 4077 | 1.2e-05 | none | #195 -0.000339 p=0.00047 I2=0%; #3683 -0.0126 p=0.0011 I2=0%; #2239 -0.00221 p=0.0015 I2=74% |
| with_v4_infested | human window mean | 4068 | 1.2e-05 | none | #1622 -0.0705 p=0.0004 I2=18%; #195 -0.000339 p=0.00047 I2=11%; #1572 -0.0542 p=0.00063 I2=0% |

Named NES hits pooled over the treatment contrasts: #52 main full: FE +0.429 p 0.21 I2 0%; #59 main full: FE -0.11 p 0.35 I2 23%; #77 main full: FE -0.106 p 0.46 I2 15%; #113 main full: FE +0.00733 p 0.97 I2 27%; #256 main full: FE +0.107 p 0.022 I2 60%; #1399 main full: FE -0.00029 p 0.98 I2 54%; #3922 main full: FE -0.0274 p 0.5 I2 0%; #52 main human: FE +0.27 p 0.43 I2 0%; #59 main human: FE -0.248 p 0.045 I2 0%; #77 main human: FE -0.304 p 0.042 I2 59%; #113 main human: FE -0.181 p 0.34 I2 16%; #256 main human: FE +0.043 p 0.26 I2 0%; #1399 main human: FE +0.00914 p 0.51 I2 15%; #3922 main human: FE -0.0359 p 0.42 I2 0%; #52 with_v4_infested full: FE +0.169 p 0.52 I2 0%; #59 with_v4_infested full: FE +0.0247 p 0.81 I2 62%; #77 with_v4_infested full: FE -0.0573 p 0.66 I2 0%; #113 with_v4_infested full: FE -0.0121 p 0.94 I2 0%; #256 with_v4_infested full: FE +0.0963 p 0.03 I2 46%; #1399 with_v4_infested full: FE +0.00134 p 0.9 I2 32%; #3922 with_v4_infested full: FE -0.00308 p 0.94 I2 50%; #52 with_v4_infested human: FE +0.228 p 0.43 I2 0%; #59 with_v4_infested human: FE -0.0949 p 0.39 I2 61%; #77 with_v4_infested human: FE -0.201 p 0.14 I2 63%; #113 with_v4_infested human: FE -0.0793 p 0.63 I2 16%; #256 with_v4_infested human: FE +0.0485 p 0.17 I2 0%; #1399 with_v4_infested human: FE +0.00455 p 0.71 I2 0%; #3922 with_v4_infested human: FE -0.0107 p 0.8 I2 38%

## POST HOC / EXPLORATORY (not pre-declared; suggested by the clip gallery after the plan): #33 and DOUBLE grooming

- Frame AUROC of #33 raw code (annotated frames, n = 636000): any grooming 0.869; double 0.906; single 0.792; double vs single among grooming frames 0.772.
- Double-matched threshold 7.359 (human double fraction 0.0649, #33 achieved 0.0648).
- Spearman #33 (double-matched) vs human double, all annotated videos: bouts/min +0.66 (p 1.2e-27); total time (%) +0.70 (p 2.9e-32); mean bout duration (s) +0.23 (p 0.018); latency (s) +0.40 (p 1.3e-09)

| contrast | summary | human double diff [95% CI], p | #33 double-matched diff [95% CI], p | rho (p, n) |
|---|---|---|---|---|
| v2 (ISTAnt) 1 vs 2 | bouts/min | +0.0442 [-0.0443, +0.133], p = 0.32 | +0.456 [-1.35, +2.26], p = 0.61 | +0.55 (0.00012, 44) |
| v2 (ISTAnt) 1 vs 2 | total time (%) | +1.05 [-1.56, +3.67], p = 0.42 | +0.612 [-1.8, +3.03], p = 0.61 | +0.61 (9.9e-06, 44) |
| v3 t=2 vs 6 | bouts/min | +0.0421 [-0.0907, +0.175], p = 0.53 | +1.46 [-0.656, +3.57], p = 0.17 | +0.72 (9.7e-13, 72) |
| v3 t=2 vs 6 | total time (%) | +2 [-2.92, +6.93], p = 0.42 | +1.78 [-1.02, +4.57], p = 0.21 | +0.70 (7.2e-12, 72) |
| v3 t=2 vs 8 (day-confounded) | bouts/min | -0.0265 [-0.142, +0.0887], p = 0.65 | -0.393 [-2.42, +1.63], p = 0.7 | +0.69 (1.2e-11, 73) |
| v3 t=2 vs 8 (day-confounded) | total time (%) | -0.862 [-5.18, +3.46], p = 0.69 | +0.761 [-2.18, +3.7], p = 0.61 | +0.69 (2.1e-11, 73) |
| v4 t=2 vs 6 | bouts/min | +0.275 [-0.0331, +0.583], p = 0.078 | -0.75 [-3.9, +2.4], p = 0.63 | +0.47 (0.0021, 40) |
| v4 t=2 vs 6 | total time (%) | +7.27 [-1.73, +16.3], p = 0.11 | -0.427 [-5.62, +4.77], p = 0.87 | +0.63 (1.3e-05, 40) |
| v4_infested t=2 vs 6 | bouts/min | -0.00865 [-0.205, +0.188], p = 0.93 | -1.16 [-3.63, +1.3], p = 0.34 | +0.55 (0.0094, 21) |
| v4_infested t=2 vs 6 | total time (%) | -4.08 [-13.9, +5.69], p = 0.38 | -2.23 [-6.7, +2.24], p = 0.3 | +0.57 (0.0067, 21) |
| C1 infested vs normal colony, t=2 | bouts/min | -0.137 [-0.346, +0.0712], p = 0.19 | -4.67 [-7.88, -1.46], p = 0.006 | +0.39 (0.038, 28) |
| C1 infested vs normal colony, t=2 | total time (%) | -0.168 [-10.1, +9.8], p = 0.97 | -6.16 [-11.9, -0.388], p = 0.037 | +0.55 (0.0024, 28) |
| C2 infested vs normal colony, t=6 | bouts/min | -0.421 [-0.721, -0.122], p = 0.0074 | -5.08 [-7.43, -2.72], p = 0.00014 | +0.73 (1.3e-06, 33) |
| C2 infested vs normal colony, t=6 | total time (%) | -11.5 [-20.3, -2.78], p = 0.011 | -7.96 [-11.4, -4.47], p = 5.8e-05 | +0.72 (1.9e-06, 33) |
| C3 infested vs normal, t=2+6 pooled, arm covariate | bouts/min | -0.302 [-0.528, -0.0761], p = 0.0097 | -4.91 [-7.22, -2.59], p = 8.1e-05 | +0.57 (1.9e-06, 61) |
| C3 infested vs normal, t=2+6 pooled, arm covariate | total time (%) | -6.75 [-13.8, +0.257], p = 0.059 | -7.2 [-11, -3.4], p = 0.00035 | +0.63 (3.9e-08, 61) |
| C4 DiD: (infested t6-t2) - (normal t6-t2) | bouts/min | -0.284 [-0.739, +0.172], p = 0.22 | -0.411 [-5.14, +4.32], p = 0.86 | +0.57 (1.9e-06, 61) |
| C4 DiD: (infested t6-t2) - (normal t6-t2) | total time (%) | -11.4 [-25.4, +2.65], p = 0.11 | -1.8 [-9.55, +5.95], p = 0.64 | +0.63 (3.9e-08, 61) |
| C5 infested vs normal, day F only, arm covariate | bouts/min | -0.439 [-0.948, +0.0713], p = 0.088 | -4.15 [-9.42, +1.11], p = 0.11 | +0.62 (0.0027, 21) |
| C5 infested vs normal, day F only, arm covariate | total time (%) | -10 [-24.2, +4.14], p = 0.15 | -5.83 [-13.9, +2.22], p = 0.15 | +0.70 (0.00042, 21) |

Post hoc meta (same pools):

- main, human double bouts/min: FE +0.0561 [-0.013, +0.125] p = 0.11; DL +0.0585 [-0.0179, +0.135] p = 0.13; Q = 2.21 (p = 0.33), I2 = 9%; per study +0.0442, +0.0421, +0.275
- main, human double time %: FE +1.63 [-0.532, +3.78] p = 0.14; DL +1.63 [-0.532, +3.78] p = 0.14; Q = 1.84 (p = 0.4), I2 = 0%; per study +1.05, +2, +7.27
- main, #33 double-matched events/min: FE +0.606 [-0.617, +1.83] p = 0.33; DL +0.606 [-0.617, +1.83] p = 0.33; Q = 1.45 (p = 0.49), I2 = 0%; per study +0.456, +1.46, -0.75
- main, #33 double-matched time %: FE +0.931 [-0.748, +2.61] p = 0.28; DL +0.931 [-0.748, +2.61] p = 0.28; Q = 0.72 (p = 0.7), I2 = 0%; per study +0.612, +1.78, -0.427
- main, #33 or-matched time %: FE +5.53 [+0.305, +10.7] p = 0.038; DL +5.53 [+0.305, +10.7] p = 0.038; Q = 1.06 (p = 0.59), I2 = 0%; per study +4.81, +8.6, +1.53
- with_v4_infested, human double bouts/min: FE +0.0481 [-0.0166, +0.113] p = 0.15; DL +0.0481 [-0.0166, +0.113] p = 0.15; Q = 2.63 (p = 0.45), I2 = 0%; per study +0.0442, +0.0421, +0.275, -0.00865
- with_v4_infested, human double time %: FE +1.31 [-0.79, +3.4] p = 0.22; DL +1.36 [-1.08, +3.81] p = 0.27; Q = 3.35 (p = 0.34), I2 = 10%; per study +1.05, +2, +7.27, -4.08
- with_v4_infested, #33 double-matched events/min: FE +0.0481 [-0.964, +1.06] p = 0.93; DL +0.0507 [-1.14, +1.24] p = 0.93; Q = 3.98 (p = 0.26), I2 = 25%; per study +0.456, +1.46, -0.75, -1.16
- with_v4_infested, #33 double-matched time %: FE +0.25 [-1.21, +1.71] p = 0.74; DL +0.227 [-1.34, +1.8] p = 0.78; Q = 3.36 (p = 0.34), I2 = 11%; per study +0.612, +1.78, -0.427, -1.91
- with_v4_infested, #33 or-matched time %: FE +3.31 [-1.26, +7.88] p = 0.16; DL +3.16 [-2.17, +8.49] p = 0.25; Q = 4.03 (p = 0.26), I2 = 26%; per study +4.81, +8.6, +1.53, -3.98

