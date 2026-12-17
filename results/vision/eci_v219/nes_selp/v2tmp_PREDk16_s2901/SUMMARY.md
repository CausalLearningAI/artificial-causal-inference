# NES summary: v2tmp_PREDk16_s2901

Selection: each round adds the significant neuron with the smallest p (ties by |t|), not the largest |tau| (--select p).

Video-level Neural Effect Search on mice v1. Primary: codes_max pooling, outcome = per-video mean activation, t-test, Bonferroni alpha 0.05, full stage (habituation: its last 15 min) window. Family A = paired stage transition within genotype (unit = pool, tau > 0 = increase from stage a to b); family B = het vs wt within stage (unit = video, tau > 0 = higher in het). Prefix k = first k Matryoshka latents; neuron ids are shared across prefixes. No nuisance conditioning.

Robustness columns: Y = the neuron is also selected (any round) under that single change from primary (same prefix); N = not; "-" = not applicable. "other prefix" = selected in the same analysis at another prefix that contains the neuron ("-" = none does). size-adj = round-1 neuron still significant (same sign, p below its round-1 threshold) with the per-video mean foreground patch count as a covariate.

Stage durations (frames at 5 fps): stage 1: 9000, stage 2: 4500, stage 3: 4500, stage 4: 9000, stage 5: 4500, stage 6: 4500

## A_het_1to2
- prefix 256: 1 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 67 | up | 2.461 | 4.24e-19 |  | Y | Y |  |

- prefix 4096: 1 selected (6 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 67 | up | 2.461 | 4.24e-19 |  | Y | Y |  |

## A_het_2to3
- prefix 256: 1 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 67 | down | -2.407 | 5.57e-17 |  | N | Y |  |

- prefix 4096: 1 selected (4 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 2814 | down | -0.3478 | 1.75e-18 |  | - | Y |  |

## A_het_4to5
- prefix 256: 1 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 67 | up | 2.53 | 4.25e-18 |  | Y | Y |  |

- prefix 4096: 1 selected (4 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 67 | up | 2.53 | 4.25e-18 |  | Y | Y |  |

## A_het_5to6
- prefix 256: 1 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 67 | down | -1.409 | 3.40e-13 |  | Y | Y |  |

- prefix 4096: 1 selected (4 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 67 | down | -1.409 | 3.40e-13 |  | Y | Y |  |

## A_wt_1to2
- prefix 256: 1 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 67 | up | 2.569 | 1.08e-20 |  | Y | Y |  |

- prefix 4096: 1 selected (3 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 67 | up | 2.569 | 1.08e-20 |  | Y | Y |  |

## A_wt_2to3
- prefix 256: 1 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 67 | down | -2.594 | 4.72e-22 |  | N | Y |  |

- prefix 4096: 1 selected (6 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 1379 | down | -1.114 | 3.62e-22 |  | - | Y |  |

## A_wt_4to5
- prefix 256: 1 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 203 | up | 1.388 | 4.56e-23 |  | Y | Y |  |

- prefix 4096: 1 selected (3 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 203 | up | 1.388 | 4.56e-23 |  | Y | Y |  |

## A_wt_5to6
- prefix 256: 1 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 67 | down | -1.26 | 4.90e-15 |  | Y | Y |  |

- prefix 4096: 1 selected (3 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 67 | down | -1.26 | 4.90e-15 |  | Y | Y |  |

## B_stage1
- prefix 256: nothing selected (0 near-constant neurons dropped)
- prefix 4096: nothing selected (3 near-constant neurons dropped)

## B_stage2
- prefix 256: nothing selected (0 near-constant neurons dropped)
- prefix 4096: nothing selected (19 near-constant neurons dropped)

## B_stage3
- prefix 256: 1 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 26 | het>wt | 0.9938 | 5.44e-05 |  | N | N |  |

- prefix 4096: nothing selected (2 near-constant neurons dropped)

## B_stage4
- prefix 256: nothing selected (0 near-constant neurons dropped)
- prefix 4096: nothing selected (3 near-constant neurons dropped)

## B_stage5
- prefix 256: 1 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 119 | het>wt | 1.096 | 9.42e-05 |  | N | N |  |

- prefix 4096: nothing selected (5 near-constant neurons dropped)

## B_stage6
- prefix 256: 1 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 122 | het>wt | 1.885 | 3.13e-07 |  | Y | N |  |

- prefix 4096: 1 selected (2 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 122 | het>wt | 1.885 | 3.13e-07 |  | Y | N |  |

## Genotype balance across recording fields (pool level, 36 het / 36 wt)

- line (het/wt): ash1l: 12/12, kdm6b: 12/12, kmt5b: 12/12; chi-square p = 1
- sex (het/wt): f: 18/18, m: 18/18; chi-square p = 1
- seed (het/wt): 1: 6/6, 2: 6/6, 3: 6/6, 4: 6/6, 5: 6/6, 6: 6/6; chi-square p = 1
- cage_pos (het/wt): 1: 4/12, 2: 10/11, 3: 7/7, none: 15/6; chi-square p = 0.048
- month (het/wt): 2024-07: 0/1, 2024-08: 2/0, 2024-09: 0/2, 2024-10: 2/1, 2024-11: 2/2, 2024-12: 2/1, 2025-01: 4/0, 2025-02: 2/0, 2025-03: 2/0, 2025-08: 3/0, 2025-09: 0/5, 2025-10: 4/2, 2025-11: 4/6, 2025-12: 6/10, 2026-01: 2/6, 2026-06: 1/0; chi-square p = 0.031
- hour (het/wt): 09: 2/1, 10: 2/4, 11: 2/9, 13: 3/1, 14: 7/8, 15: 14/12, 16: 6/1; chi-square p = 0.115
- annotator (het/wt): MB: 1/2, MF: 3/0, MR: 1/0, SD: 3/2, SG: 10/2, none: 18/30; chi-square p = 0.0247

## Sanity checks

- Genotype labels shuffled across pools (stage 2, primary, prefix 256), 20 shuffles: NES selected [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]; naive first-round Bonferroni [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2]
- Genotype labels shuffled across pools (stage 2, primary, prefix 4096), 20 shuffles: NES selected [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]; naive first-round Bonferroni [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
- size check (round-1 neurons, full + trim30): 16/20 survive the per-video mean n_fg covariate (size_adjusted.csv)
