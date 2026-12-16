# ECI v2.16: VPk16 (PREDk16 + V motion input) vs PREDk16 on the public benchmarks

Pre-registration: scripts/eci/v2/v216_bench_prereg.md. delta = mean over 3 VPk16 seeds - mean over 3 PREDk16 seeds (each seed = mean over behaviours of the mean over directions), R1 readout (centred 5-frame mean, v2.12t), neuron budget 512; 95% CI = paired video bootstrap (1,000 replicates, the v2.12t draws, same counts for both arms).

## Primary: R1 deltas VPk16 - PREDk16 [95% CI]

| benchmark | d event F1 | d VA2_excess | d VA2 | VPk16 event F1 / PREDk16 | VPk16 VA2_excess / PREDk16 |
|---|---|---|---|---|---|
| CalMS21 | -0.0130 [-0.0264, +0.0069] | -0.0320 [-0.0860, +0.0323] | -0.0300 [-0.0830, +0.0332] | 0.6290 / 0.6421 | 0.6559 / 0.6879 |
| MABe22 mouse triplets | +0.0005 [-0.0054, +0.0067] | -0.0111 [-0.0284, +0.0122] | -0.0114 [-0.0287, +0.0118] | 0.0756 / 0.0751 | 0.1430 / 0.1541 |
| CRIM13 | -0.0090 [-0.0156, -0.0023] | -0.0376 [-0.0542, -0.0134] | -0.0343 [-0.0509, -0.0101] | 0.2342 / 0.2432 | 0.2410 / 0.2786 |
| **benchmark-equal mean** | **-0.0072 [-0.0123, +0.0001]** | **-0.0269 [-0.0472, -0.0027]** | **-0.0252 [-0.0450, -0.0009]** | | |

**Verdict (pre-registered): WORSE / NOT SHOWN NON-INFERIOR** - CI lower bounds: event F1 -0.0123, VA2_excess -0.0472 (HELPS needs both > 0; NON-INFERIOR needs both > -0.03).

## Secondary (reported, not in the rule): point values, R0 = raw code (the v2.12 metrics), R1 = centred mean5

| benchmark | readout | arm | AUROC | AP | top3/video | event F1 | VA2 | VA2_excess | achieved/target rate |
|---|---|---|---|---|---|---|---|---|---|
| CalMS21 | R0 | PREDk16 | 0.8885 | 0.6397 | 0.8278 | 0.3727 | 0.5882 | 0.5831 | 0.1310/0.1343 |
| CalMS21 | R0 | VPk16 | 0.8697 | 0.6274 | 0.7834 | 0.3409 | 0.5469 | 0.5379 | 0.1342/0.1343 |
| CalMS21 | R1 | PREDk16 | 0.9367 | 0.7440 | 0.8439 | 0.6421 | 0.7028 | 0.6879 | 0.1343/0.1343 |
| CalMS21 | R1 | VPk16 | 0.9305 | 0.7344 | 0.8189 | 0.6290 | 0.6729 | 0.6559 | 0.1343/0.1343 |
| MABe22 mouse triplets | R0 | PREDk16 | 0.7631 | 0.0387 | 0.1643 | 0.0634 | 0.0103 | 0.1675 | 0.0180/0.0180 |
| MABe22 mouse triplets | R0 | VPk16 | 0.7865 | 0.0381 | 0.1465 | 0.0664 | 0.0225 | 0.1678 | 0.0180/0.0180 |
| MABe22 mouse triplets | R1 | PREDk16 | 0.7988 | 0.0447 | 0.1795 | 0.0751 | -0.0083 | 0.1541 | 0.0180/0.0180 |
| MABe22 mouse triplets | R1 | VPk16 | 0.8159 | 0.0438 | 0.1613 | 0.0756 | -0.0197 | 0.1430 | 0.0180/0.0180 |
| CRIM13 | R0 | PREDk16 | 0.7754 | 0.1809 | 0.3285 | 0.1601 | 0.2465 | 0.2325 | 0.0392/0.0393 |
| CRIM13 | R0 | VPk16 | 0.7884 | 0.1544 | 0.2883 | 0.1522 | 0.2292 | 0.2145 | 0.0388/0.0393 |
| CRIM13 | R1 | PREDk16 | 0.8184 | 0.2203 | 0.3713 | 0.2432 | 0.2819 | 0.2786 | 0.0393/0.0393 |
| CRIM13 | R1 | VPk16 | 0.8376 | 0.2013 | 0.3352 | 0.2342 | 0.2476 | 0.2410 | 0.0390/0.0393 |

## VPk16 per seed (R1)

| benchmark | seed | event F1 | VA2_excess | AUROC | AP | top3/video |
|---|---|---|---|---|---|---|
| CalMS21 | 3001 | 0.6002 | 0.6586 | 0.9404 | 0.7464 | 0.8262 |
| CalMS21 | 3002 | 0.6617 | 0.6982 | 0.9405 | 0.7575 | 0.7925 |
| CalMS21 | 3003 | 0.6252 | 0.6109 | 0.9105 | 0.6991 | 0.8381 |
| MABe22 mouse triplets | 3001 | 0.0654 | 0.1540 | 0.8188 | 0.0428 | 0.1572 |
| MABe22 mouse triplets | 3002 | 0.0826 | 0.1557 | 0.8265 | 0.0485 | 0.1655 |
| MABe22 mouse triplets | 3003 | 0.0789 | 0.1192 | 0.8023 | 0.0400 | 0.1613 |
| CRIM13 | 3001 | 0.2463 | 0.2511 | 0.8421 | 0.2119 | 0.3485 |
| CRIM13 | 3002 | 0.2368 | 0.2379 | 0.8414 | 0.1979 | 0.3365 |
| CRIM13 | 3003 | 0.2194 | 0.2339 | 0.8293 | 0.1939 | 0.3206 |

## Checks and training health

- CalMS21: T2 codes {'dom': 'cal', 'rows': 6997, 'equal': True, 'nonzero_rows_ref': 6997}; T3 R0 reproduction PASS; baseline R1 points reproduced {'F1': [0.6420808832663029, 0.6420808832663029], 'VA2_excess': [0.6879414505868904, 0.6879414505868904], 'VA2': [0.7028388733624729, 0.7028388733624729]}; same halves as baseline: True
  - VPk16_s3001: eval FVE 0.8037, L0 16.14, dead 1, never-fire 0.0010, |c|/|x| 0.33360761404037476, 7.80 steps/s on ['NVIDIA GeForce RTX 2080 Ti', 'NVIDIA GeForce RTX 2080 Ti']
  - VPk16_s3002: eval FVE 0.8033, L0 16.15, dead 0, never-fire 0.0020, |c|/|x| 0.33360761404037476, 7.80 steps/s on ['NVIDIA GeForce RTX 2080 Ti', 'NVIDIA GeForce RTX 2080 Ti']
  - VPk16_s3003: eval FVE 0.8024, L0 16.17, dead 0, never-fire 0.0010, |c|/|x| 0.33360761404037476, 7.80 steps/s on ['NVIDIA GeForce RTX 2080 Ti', 'NVIDIA GeForce RTX 2080 Ti']
- MABe22 mouse triplets: T2 codes {'dom': 'mab', 'rows': 602, 'equal': True, 'nonzero_rows_ref': 602}; T3 R0 reproduction PASS; baseline R1 points reproduced {'F1': [0.07511615392920551, 0.07511615392920551], 'VA2_excess': [0.154089939529684, 0.154089939529684], 'VA2': [-0.008276302831241165, -0.008276302831241165]}; same halves as baseline: True
  - VPk16_s3001: eval FVE 0.8271, L0 16.02, dead 1, never-fire 0.0017, |c|/|x| 0.12886688858270645, 3.31 steps/s on ['NVIDIA GeForce RTX 2080 Ti', 'NVIDIA GeForce RTX 2080 Ti']
  - VPk16_s3002: eval FVE 0.8273, L0 16.03, dead 3, never-fire 0.0017, |c|/|x| 0.12886688858270645, 3.31 steps/s on ['NVIDIA GeForce RTX 2080 Ti', 'NVIDIA GeForce RTX 2080 Ti']
  - VPk16_s3003: eval FVE 0.8280, L0 16.01, dead 1, never-fire 0.0027, |c|/|x| 0.12886688858270645, 3.31 steps/s on ['NVIDIA GeForce RTX 2080 Ti', 'NVIDIA GeForce RTX 2080 Ti']
- CRIM13: T2 codes {'dom': 'crim', 'rows': 4033, 'equal': True, 'nonzero_rows_ref': 4033}; T3 R0 reproduction PASS; baseline R1 points reproduced {'F1': [0.24317263948726991, 0.24317263948726991], 'VA2_excess': [0.2785643516133278, 0.2785643516133278], 'VA2': [0.28186039396853585, 0.28186039396853585]}; same halves as baseline: True
  - VPk16_s3001: eval FVE 0.7844, L0 16.01, dead 4, never-fire 0.0129, |c|/|x| 0.30003513395786285, 6.46 steps/s on ['NVIDIA GeForce RTX 2080 Ti', 'NVIDIA GeForce RTX 2080 Ti']
  - VPk16_s3002: eval FVE 0.7847, L0 15.95, dead 1, never-fire 0.0166, |c|/|x| 0.30003513395786285, 6.46 steps/s on ['NVIDIA GeForce RTX 2080 Ti', 'NVIDIA GeForce RTX 2080 Ti']
  - VPk16_s3003: eval FVE 0.7847, L0 15.96, dead 2, never-fire 0.0132, |c|/|x| 0.30003513395786285, 6.46 steps/s on ['NVIDIA GeForce RTX 2080 Ti', 'NVIDIA GeForce RTX 2080 Ti']
- T1 (loader + V switch, MABe22 101 steps): {'reference': 'results/vision/eci_v216/train/mab_T1_ref.json', 'common_steps': 3, 'fields': ['loss', 'L0', 'L1', 'aux', 'n_dead', 'fve', 'l0'], 'mismatches': [], 'pass': True}
