# NES summary: matryoshka_btk_1024_k16_fg448al_s0

Selection: each round adds the significant neuron with the smallest p (ties by |t|), not the largest |tau| (--select p).

Video-level Neural Effect Search on mice v1. Primary: codes_max pooling, outcome = per-video mean activation, t-test, Bonferroni alpha 0.05, full stage (habituation: its last 15 min) window. Family A = paired stage transition within genotype (unit = pool, tau > 0 = increase from stage a to b); family B = het vs wt within stage (unit = video, tau > 0 = higher in het). Prefix k = first k Matryoshka latents; neuron ids are shared across prefixes. No nuisance conditioning.

Robustness columns: Y = the neuron is also selected (any round) under that single change from primary (same prefix); N = not; "-" = not applicable. "other prefix" = selected in the same analysis at another prefix that contains the neuron ("-" = none does). size-adj = round-1 neuron still significant (same sign, p below its round-1 threshold) with the per-video mean foreground patch count as a covariate.

Stage durations (frames at 5 fps): stage 1: 9000, stage 2: 4500, stage 3: 4500, stage 4: 9000, stage 5: 4500, stage 6: 4500

## A_het_1to2
- prefix 256: 1 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 169 | up | 1.808 | 6.59e-16 |  | N | Y |  |

- prefix 1024: 1 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 662 | up | 0.7584 | 1.79e-18 |  | - | Y |  |

## A_het_2to3
- prefix 256: 1 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 150 | down | -1.515 | 1.08e-16 |  | N | Y |  |

- prefix 1024: 1 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 662 | down | -0.8756 | 3.34e-17 |  | - | Y |  |

## A_het_4to5
- prefix 256: 1 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 176 | up | 1.3 | 8.17e-16 |  | N | N |  |

- prefix 1024: 1 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 662 | up | 0.9705 | 7.73e-18 |  | - | Y |  |

## A_het_5to6
- prefix 256: 1 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 234 | down | -1.202 | 1.88e-10 |  | Y | Y |  |

- prefix 1024: 1 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 234 | down | -1.202 | 1.88e-10 |  | Y | Y |  |

## A_wt_1to2
- prefix 256: 1 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 169 | up | 2.236 | 3.27e-16 |  | N | Y |  |

- prefix 1024: 1 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 662 | up | 0.8348 | 5.16e-18 |  | - | Y |  |

## A_wt_2to3
- prefix 256: 1 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 232 | down | -1.612 | 5.33e-18 |  | N | Y |  |

- prefix 1024: 1 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 394 | down | -1.624 | 1.33e-23 |  | - | Y |  |

## A_wt_4to5
- prefix 256: 1 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 217 | up | 2.284 | 1.13e-20 |  | N | N |  |

- prefix 1024: 1 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 514 | up | 0.5819 | 3.80e-21 |  | - | Y |  |

## A_wt_5to6
- prefix 256: 2 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 130 | down | -1.26 | 3.68e-09 |  | N | Y |  |
| 2 | 225 | down | -0.8478 | 5.33e-05 |  | N | - |  |

- prefix 1024: 1 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 662 | down | -0.4707 | 5.54e-12 |  | - | Y |  |

## B_stage1
- prefix 256: 3 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 216 | het>wt | 0.5108 | 8.14e-05 |  | N | Y |  |
| 2 | 9 | het<wt | -2.375 | 5.67e-05 |  | N | - |  |
| 3 | 228 | het>wt | 1.021 | 9.26e-05 |  | N | - |  |

- prefix 1024: 1 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 337 | het>wt | 0.7483 | 1.33e-06 |  | - | Y |  |

## B_stage2
- prefix 256: 1 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 177 | het>wt | 0.7163 | 5.26e-06 |  | Y | Y |  |

- prefix 1024: 1 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 177 | het>wt | 0.7163 | 5.26e-06 |  | Y | Y |  |

## B_stage3
- prefix 256: 1 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 216 | het>wt | 0.496 | 7.64e-06 |  | N | Y |  |

- prefix 1024: 1 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 731 | het>wt | 0.4633 | 4.73e-06 |  | - | Y |  |

## B_stage4
- prefix 256: 1 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 70 | het>wt | 1.153 | 1.45e-04 |  | N | N |  |

- prefix 1024: nothing selected (0 near-constant neurons dropped)

## B_stage5
- prefix 256: 1 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 201 | het<wt | -0.6194 | 5.36e-05 |  | N | N |  |

- prefix 1024: 1 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 337 | het>wt | 0.694 | 3.32e-06 |  | - | Y |  |

## B_stage6
- prefix 256: 1 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 38 | het>wt | 1.637 | 1.28e-06 |  | N | Y |  |

- prefix 1024: 1 selected (0 dropped)

| round | neuron | direction | tau | p |  | other prefix | size-adj | artefact flag |
|---|---|---|---|---|---|---|---|
| 1 | 731 | het>wt | 0.5853 | 6.26e-07 |  | - | Y |  |

## Genotype balance across recording fields (pool level, 36 het / 36 wt)

- line (het/wt): ash1l: 12/12, kdm6b: 12/12, kmt5b: 12/12; chi-square p = 1
- sex (het/wt): f: 18/18, m: 18/18; chi-square p = 1
- seed (het/wt): 1: 6/6, 2: 6/6, 3: 6/6, 4: 6/6, 5: 6/6, 6: 6/6; chi-square p = 1
- cage_pos (het/wt): 1: 4/12, 2: 10/11, 3: 7/7, none: 15/6; chi-square p = 0.048
- month (het/wt): 2024-07: 0/1, 2024-08: 2/0, 2024-09: 0/2, 2024-10: 2/1, 2024-11: 2/2, 2024-12: 2/1, 2025-01: 4/0, 2025-02: 2/0, 2025-03: 2/0, 2025-08: 3/0, 2025-09: 0/5, 2025-10: 4/2, 2025-11: 4/6, 2025-12: 6/10, 2026-01: 2/6, 2026-06: 1/0; chi-square p = 0.031
- hour (het/wt): 09: 2/1, 10: 2/4, 11: 2/9, 13: 3/1, 14: 7/8, 15: 14/12, 16: 6/1; chi-square p = 0.115
- annotator (het/wt): MB: 1/2, MF: 3/0, MR: 1/0, SD: 3/2, SG: 10/2, none: 18/30; chi-square p = 0.0247

## Sanity checks

- Genotype labels shuffled across pools (stage 2, primary, prefix 256), 20 shuffles: NES selected [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]; naive first-round Bonferroni [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
- Genotype labels shuffled across pools (stage 2, primary, prefix 1024), 20 shuffles: NES selected [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]; naive first-round Bonferroni [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
- size check (round-1 neurons, full + trim30): 23/27 survive the per-video mean n_fg covariate (size_adjusted.csv)
