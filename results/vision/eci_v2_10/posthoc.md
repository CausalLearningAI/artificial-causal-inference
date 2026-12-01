# ECI v2.10 POST HOC - seed stability and label-free health vs acceptance

Not pre-registered (asked after the v2.10 results). Reads existing JSON only; no model fitting.

## (a) Seed-to-seed range (max - min over 3 dictionaries) per behaviour

Benchmarks: P(on) readout for AUROC / AP, raw code for precision@top3/video, neuron picked on the selection half.

| benchmark | behaviour | prevalence | AUROC range V | AUROC range PREDk16 | AP range V | AP range PREDk16 | precision@top3/video range V | precision@top3/video range PREDk16 |
|---|---|---|---|---|---|---|---|---|
| cal | attack | 0.0482 | 0.004 | 0.012 | 0.011 | 0.082 | 0.044 | 0.044 |
| cal | investigation | 0.2331 | 0.019 | 0.064 | 0.056 | 0.036 | 0.053 | 0.017 |
| cal | mount | 0.1215 | 0.013 | 0.016 | 0.166 | 0.053 | 0.081 | 0.086 |
| mab | oral_oral_contact | 0.0023 | 0.027 | 0.008 | 0.002 | 0.018 | 0.019 | 0.066 |
| mab | oral_genital_contact | 0.0023 | 0.038 | 0.010 | 0.002 | 0.008 | 0.011 | 0.053 |
| mab | oral_ear_contact | 0.0008 | 0.046 | 0.048 | 0.001 | 0.003 | 0.002 | 0.046 |
| mab | approaches | 0.0039 | 0.035 | 0.036 | 0.003 | 0.003 | 0.042 | 0.021 |
| mab | huddles | 0.0807 | 0.022 | 0.019 | 0.040 | 0.033 | 0.028 | 0.035 |
| crim | approach | 0.0339 | 0.046 | 0.025 | 0.007 | 0.032 | 0.105 | 0.124 |
| crim | attack | 0.0332 | 0.085 | 0.052 | 0.242 | 0.110 | 0.279 | 0.166 |
| crim | copulation | 0.0424 | 0.120 | 0.097 | 0.189 | 0.123 | 0.068 | 0.092 |
| crim | chase | 0.0100 | 0.028 | 0.009 | 0.035 | 0.113 | 0.070 | 0.090 |
| crim | circle | 0.0032 | 0.008 | 0.014 | 0.022 | 0.028 | 0.065 | 0.093 |
| crim | drink | 0.0029 | 0.024 | 0.119 | 0.040 | 0.093 | 0.096 | 0.078 |
| crim | eat | 0.0162 | 0.040 | 0.133 | 0.024 | 0.018 | 0.014 | 0.028 |
| crim | clean | 0.0737 | 0.056 | 0.056 | 0.075 | 0.095 | 0.070 | 0.042 |
| crim | sniff | 0.1448 | 0.039 | 0.035 | 0.063 | 0.102 | 0.091 | 0.068 |
| crim | up | 0.0386 | 0.050 | 0.008 | 0.014 | 0.025 | 0.015 | 0.095 |
| crim | walk_away | 0.0337 | 0.029 | 0.033 | 0.003 | 0.009 | 0.046 | 0.082 |

Count of behaviours where the PREDk16 range is wider / V range is wider (of 19): AUROC 9 / 10, AP 12 / 7, precision@top3/video 12 / 6

Mice (lab, k = 16 PRED-contact, 9 dictionaries; held-out = 12 non-SG pools, rule-sgap picks, v2.9):

| metric | nose-nose range | nose-tail range |
|---|---|---|
| AUROC | 0.197 (0.651 to 0.847, n 6) | 0.074 (0.776 to 0.850, n 6) |
| AP | 0.241 (0.031 to 0.271, n 6) | 0.112 (0.130 to 0.242, n 6) |
| precision@top3/video | 0.532 (0.056 to 0.588, n 6) | 0.132 (0.286 to 0.418, n 6) |

## (b) Label-free health vs accepted (mice, 9 k = 16 PRED-contact dictionaries)

Health from the training JSONs (eval = 1.5M training-window tokens, rng 8). Accepted = met all v2.9 numeric criteria.

| dictionary | accepted | eval FVE | L0 / token | dead latents (train) | never-firing fraction (eval) | theta* | held-out nose-nose AP | held-out nose-tail AP |
|---|---|---|---|---|---|---|---|---|
| PREDk16_s2901 | yes | 0.86409 | 15.93 | 44 | 0.0425 | 1.7248 | 0.271 | 0.237 |
| PREDk_s2702 | yes | 0.86329 | 16.01 | 44 | 0.0339 | 1.7514 | 0.190 | 0.219 |
| PREDk_s2703 | yes | 0.86361 | 15.95 | 52 | 0.0432 | 1.7431 | 0.230 | 0.206 |
| PREDk16_s2902 | no | 0.86383 | 15.94 | 34 | 0.0383 | 1.7384 | 0.036 | 0.242 |
| PREDk16_s2903 | no | 0.86398 | 15.96 | 38 | 0.0471 | 1.7276 | 0.036 | 0.130 |
| PREDk16_s2904 | no | 0.86363 | 15.93 | 42 | 0.0410 | 1.7273 | no pick | no pick |
| PREDk16_s2905 | no | 0.86413 | 15.97 | 52 | 0.0437 | 1.7216 | no pick | no pick |
| PREDk16_s2906 | no | 0.86348 | 15.94 | 63 | 0.0415 | 1.7502 | no pick | no pick |
| PREDk_s2701 | no | 0.86340 | 15.94 | 45 | 0.0383 | 1.7417 | 0.031 | 0.240 |

| statistic | accepted (range, n 3) | rejected (range, n 6) | ranges overlap |
|---|---|---|---|
| eval_fve | 0.86329 to 0.86409 | 0.8634 to 0.86413 | yes |
| eval_l0 | 15.928 to 16.012 | 15.931 to 15.97 | yes |
| dead_train | 44 to 52 | 34 to 63 | yes |
| never_fire_eval_frac | 0.033936 to 0.043213 | 0.03833 to 0.047119 | yes |
| theta_star | 1.7248 to 1.7514 | 1.7216 to 1.7502 | yes |
