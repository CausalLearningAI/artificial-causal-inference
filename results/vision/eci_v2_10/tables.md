# ECI v2.10 - PRED-contact (PREDk16) vs recipe V on the validation benchmarks

Pre-registration: scripts/eci/v2/v210_prereg.md. Readout P(on) for AUROC / AP, raw code for precision@top3/video. Neuron picked on the selection half, measured on the other half, mean over directions. best = max over the 3 dictionaries of an arm; spread = the larger seed range (max - min) of the two arms; PASS = best PREDk >= best V - spread. v1 has no benchmark dictionaries (not compared).

## CalMS21 (19 scored videos, 43,691 scored 5 fps frames; directions per behaviour = 10)

| behaviour | prevalence | metric (chance) | V s2001 / s2002 / s2003 | PREDk16 s3001 / s3002 / s3003 | best V | best PREDk | spread | verdict |
|---|---|---|---|---|---|---|---|---|
| attack | 0.0482 | AUROC (0.5) | 0.982 / 0.981 / 0.985 | 0.972 / 0.971 / 0.983 | 0.985 | 0.983 | 0.012 | PASS |
| attack | 0.0482 | AP (0.0464) | 0.757 / 0.764 / 0.768 | 0.664 / 0.701 / 0.746 | 0.768 | 0.746 | 0.082 | PASS |
| attack | 0.0482 | precision@top3/video (0.1281) | 0.922 / 0.967 / 0.939 | 0.894 / 0.928 / 0.939 | 0.967 | 0.939 | 0.044 | PASS |
| investigation | 0.2331 | AUROC (0.5) | 0.904 / 0.885 / 0.899 | 0.858 / 0.829 / 0.893 | 0.904 | 0.893 | 0.064 | PASS |
| investigation | 0.2331 | AP (0.2380) | 0.691 / 0.637 / 0.693 | 0.625 / 0.630 / 0.661 | 0.693 | 0.661 | 0.056 | PASS |
| investigation | 0.2331 | precision@top3/video (0.2422) | 0.667 / 0.614 / 0.634 | 0.732 / 0.749 / 0.733 | 0.667 | 0.749 | 0.053 | PASS |
| mount | 0.1215 | AUROC (0.5) | 0.987 / 0.974 / 0.983 | 0.970 / 0.986 / 0.982 | 0.987 | 0.986 | 0.016 | PASS |
| mount | 0.1215 | AP (0.1184) | 0.847 / 0.692 / 0.858 | 0.849 / 0.902 / 0.903 | 0.858 | 0.903 | 0.166 | PASS |
| mount | 0.1215 | precision@top3/video (0.1659) | 0.867 / 0.786 / 0.833 | 0.819 / 0.881 / 0.905 | 0.867 | 0.905 | 0.086 | PASS |

Behaviours "at least as good" (all three metrics PASS): **3/3** -> at least as good.

| mean over behaviours | V AUROC | V AP | V precision@top3/video | PREDk16 AUROC | PREDk16 AP | PREDk16 precision@top3/video |
|---|---|---|---|---|---|---|
| dictionary 1 (V s2001, PREDk16 s3001) | 0.958 | 0.765 | 0.819 | 0.933 | 0.713 | 0.815 |
| dictionary 2 (V s2002, PREDk16 s3002) | 0.947 | 0.698 | 0.789 | 0.928 | 0.744 | 0.853 |
| dictionary 3 (V s2003, PREDk16 s3003) | 0.955 | 0.773 | 0.802 | 0.953 | 0.770 | 0.859 |

## MABe22 mouse triplets (1828 scored videos, 548,400 scored 5 fps frames; directions per behaviour = 10)

| behaviour | prevalence | metric (chance) | V s2001 / s2002 / s2003 | PREDk16 s3001 / s3002 / s3003 | best V | best PREDk | spread | verdict |
|---|---|---|---|---|---|---|---|---|
| oral_oral_contact | 0.0023 | AUROC (0.5) | 0.854 / 0.827 / 0.842 | 0.841 / 0.837 / 0.845 | 0.854 | 0.845 | 0.027 | PASS |
| oral_oral_contact | 0.0023 | AP (0.0023) | 0.011 / 0.013 / 0.013 | 0.013 / 0.031 / 0.014 | 0.013 | 0.031 | 0.018 | PASS |
| oral_oral_contact | 0.0023 | precision@top3/video (0.0150) | 0.062 / 0.076 / 0.081 | 0.068 / 0.133 / 0.073 | 0.081 | 0.133 | 0.066 | PASS |
| oral_genital_contact | 0.0023 | AUROC (0.5) | 0.845 / 0.883 / 0.846 | 0.876 / 0.867 / 0.877 | 0.883 | 0.877 | 0.038 | PASS |
| oral_genital_contact | 0.0023 | AP (0.0023) | 0.026 / 0.025 / 0.025 | 0.035 / 0.027 / 0.035 | 0.026 | 0.035 | 0.008 | PASS |
| oral_genital_contact | 0.0023 | precision@top3/video (0.0153) | 0.127 / 0.121 / 0.116 | 0.154 / 0.100 / 0.149 | 0.127 | 0.154 | 0.053 | PASS |
| oral_ear_contact | 0.0008 | AUROC (0.5) | 0.864 / 0.818 / 0.855 | 0.844 / 0.826 / 0.874 | 0.864 | 0.874 | 0.048 | PASS |
| oral_ear_contact | 0.0008 | AP (0.0008) | 0.005 / 0.005 / 0.006 | 0.004 / 0.002 / 0.005 | 0.006 | 0.005 | 0.003 | PASS |
| oral_ear_contact | 0.0008 | precision@top3/video (0.0107) | 0.061 / 0.059 / 0.059 | 0.062 / 0.033 / 0.079 | 0.061 | 0.079 | 0.046 | PASS |
| approaches | 0.0039 | AUROC (0.5) | 0.827 / 0.838 / 0.803 | 0.809 / 0.794 / 0.830 | 0.838 | 0.830 | 0.036 | PASS |
| approaches | 0.0039 | AP (0.0039) | 0.020 / 0.017 / 0.017 | 0.015 / 0.013 / 0.012 | 0.020 | 0.015 | 0.003 | FAIL |
| approaches | 0.0039 | precision@top3/video (0.0196) | 0.171 / 0.130 / 0.141 | 0.114 / 0.093 / 0.099 | 0.171 | 0.114 | 0.042 | FAIL |
| huddles | 0.0807 | AUROC (0.5) | 0.718 / 0.696 / 0.696 | 0.704 / 0.723 / 0.713 | 0.718 | 0.723 | 0.022 | PASS |
| huddles | 0.0807 | AP (0.0807) | 0.130 / 0.112 / 0.152 | 0.140 / 0.127 / 0.160 | 0.152 | 0.160 | 0.040 | PASS |
| huddles | 0.0807 | precision@top3/video (0.4347) | 0.348 / 0.362 / 0.376 | 0.378 / 0.401 / 0.413 | 0.376 | 0.413 | 0.035 | PASS |

Behaviours "at least as good" (all three metrics PASS): **4/5** -> NOT at least as good on every behaviour.

| mean over behaviours | V AUROC | V AP | V precision@top3/video | PREDk16 AUROC | PREDk16 AP | PREDk16 precision@top3/video |
|---|---|---|---|---|---|---|
| dictionary 1 (V s2001, PREDk16 s3001) | 0.822 | 0.039 | 0.154 | 0.814 | 0.041 | 0.155 |
| dictionary 2 (V s2002, PREDk16 s3002) | 0.812 | 0.034 | 0.149 | 0.809 | 0.040 | 0.152 |
| dictionary 3 (V s2003, PREDk16 s3003) | 0.808 | 0.043 | 0.155 | 0.828 | 0.045 | 0.162 |

## CRIM13 (236 scored videos, 725,094 scored 5 fps frames; directions per behaviour = 2)

| behaviour | prevalence | metric (chance) | V s2001 / s2002 / s2003 | PREDk16 s3001 / s3002 / s3003 | best V | best PREDk | spread | verdict |
|---|---|---|---|---|---|---|---|---|
| approach | 0.0339 | AUROC (0.5) | 0.795 / 0.795 / 0.841 | 0.844 / 0.826 / 0.851 | 0.841 | 0.851 | 0.046 | PASS |
| approach | 0.0339 | AP (0.0340) | 0.122 / 0.124 / 0.129 | 0.184 / 0.176 / 0.152 | 0.129 | 0.184 | 0.032 | PASS |
| approach | 0.0339 | precision@top3/video (0.0337) | 0.159 / 0.055 / 0.065 | 0.379 / 0.332 / 0.254 | 0.159 | 0.379 | 0.124 | PASS |
| attack | 0.0332 | AUROC (0.5) | 0.822 / 0.907 / 0.864 | 0.903 / 0.852 / 0.882 | 0.907 | 0.903 | 0.085 | PASS |
| attack | 0.0332 | AP (0.0334) | 0.136 / 0.377 / 0.152 | 0.193 / 0.252 / 0.303 | 0.377 | 0.303 | 0.242 | PASS |
| attack | 0.0332 | precision@top3/video (0.0827) | 0.487 / 0.766 / 0.611 | 0.590 / 0.756 / 0.646 | 0.766 | 0.756 | 0.279 | PASS |
| copulation | 0.0424 | AUROC (0.5) | 0.730 / 0.850 / 0.744 | 0.836 / 0.739 / 0.820 | 0.850 | 0.836 | 0.120 | PASS |
| copulation | 0.0424 | AP (0.0422) | 0.410 / 0.329 / 0.221 | 0.326 / 0.342 / 0.449 | 0.410 | 0.449 | 0.189 | PASS |
| copulation | 0.0424 | precision@top3/video (0.0829) | 0.539 / 0.522 / 0.471 | 0.421 / 0.511 / 0.513 | 0.539 | 0.513 | 0.092 | PASS |
| chase | 0.0100 | AUROC (0.5) | 0.919 / 0.947 / 0.942 | 0.926 / 0.919 / 0.928 | 0.947 | 0.928 | 0.028 | PASS |
| chase | 0.0100 | AP (0.0097) | 0.155 / 0.150 / 0.185 | 0.237 / 0.124 / 0.193 | 0.185 | 0.237 | 0.113 | PASS |
| chase | 0.0100 | precision@top3/video (0.0167) | 0.247 / 0.237 / 0.307 | 0.331 / 0.240 / 0.306 | 0.307 | 0.331 | 0.090 | PASS |
| circle | 0.0032 | AUROC (0.5) | 0.946 / 0.942 / 0.938 | 0.930 / 0.941 / 0.926 | 0.946 | 0.941 | 0.014 | PASS |
| circle | 0.0032 | AP (0.0032) | 0.056 / 0.078 / 0.067 | 0.099 / 0.105 / 0.077 | 0.078 | 0.105 | 0.028 | PASS |
| circle | 0.0032 | precision@top3/video (0.0258) | 0.125 / 0.190 / 0.167 | 0.144 / 0.213 / 0.120 | 0.190 | 0.213 | 0.093 | PASS |
| drink | 0.0029 | AUROC (0.5) | 0.866 / 0.874 / 0.850 | 0.868 / 0.979 / 0.860 | 0.874 | 0.979 | 0.119 | PASS |
| drink | 0.0029 | AP (0.0030) | 0.029 / 0.015 / 0.055 | 0.304 / 0.211 / 0.246 | 0.055 | 0.304 | 0.093 | PASS |
| drink | 0.0029 | precision@top3/video (0.0160) | 0.097 / 0.026 / 0.123 | 0.360 / 0.282 / 0.351 | 0.123 | 0.360 | 0.096 | PASS |
| eat | 0.0162 | AUROC (0.5) | 0.685 / 0.646 / 0.646 | 0.675 / 0.641 / 0.774 | 0.685 | 0.774 | 0.133 | PASS |
| eat | 0.0162 | AP (0.0165) | 0.042 / 0.050 / 0.027 | 0.026 / 0.024 / 0.041 | 0.050 | 0.041 | 0.024 | PASS |
| eat | 0.0162 | precision@top3/video (0.0327) | 0.065 / 0.064 / 0.050 | 0.078 / 0.063 / 0.091 | 0.065 | 0.091 | 0.028 | PASS |
| clean | 0.0737 | AUROC (0.5) | 0.763 / 0.785 / 0.819 | 0.859 / 0.804 / 0.856 | 0.819 | 0.859 | 0.056 | PASS |
| clean | 0.0737 | AP (0.0739) | 0.314 / 0.388 / 0.387 | 0.449 / 0.354 / 0.377 | 0.388 | 0.449 | 0.095 | PASS |
| clean | 0.0737 | precision@top3/video (0.0682) | 0.325 / 0.341 / 0.394 | 0.420 / 0.429 / 0.387 | 0.394 | 0.429 | 0.070 | PASS |
| sniff | 0.1448 | AUROC (0.5) | 0.872 / 0.911 / 0.875 | 0.885 / 0.883 / 0.918 | 0.911 | 0.918 | 0.039 | PASS |
| sniff | 0.1448 | AP (0.1441) | 0.504 / 0.546 / 0.482 | 0.533 / 0.511 / 0.613 | 0.546 | 0.613 | 0.102 | PASS |
| sniff | 0.1448 | precision@top3/video (0.1553) | 0.464 / 0.508 / 0.418 | 0.585 / 0.568 / 0.636 | 0.508 | 0.636 | 0.091 | PASS |
| up | 0.0386 | AUROC (0.5) | 0.769 / 0.784 / 0.734 | 0.771 / 0.777 / 0.769 | 0.784 | 0.777 | 0.050 | PASS |
| up | 0.0386 | AP (0.0387) | 0.265 / 0.272 / 0.258 | 0.304 / 0.279 / 0.300 | 0.272 | 0.304 | 0.025 | PASS |
| up | 0.0386 | precision@top3/video (0.0414) | 0.385 / 0.396 / 0.382 | 0.524 / 0.478 / 0.573 | 0.396 | 0.573 | 0.095 | PASS |
| walk_away | 0.0337 | AUROC (0.5) | 0.805 / 0.800 / 0.829 | 0.797 / 0.808 / 0.829 | 0.829 | 0.829 | 0.033 | PASS |
| walk_away | 0.0337 | AP (0.0337) | 0.109 / 0.107 / 0.110 | 0.122 / 0.121 / 0.129 | 0.110 | 0.129 | 0.009 | PASS |
| walk_away | 0.0337 | precision@top3/video (0.0337) | 0.122 / 0.119 / 0.076 | 0.254 / 0.195 / 0.172 | 0.122 | 0.254 | 0.082 | PASS |

Behaviours "at least as good" (all three metrics PASS): **11/11** -> at least as good.

| mean over behaviours | V AUROC | V AP | V precision@top3/video | PREDk16 AUROC | PREDk16 AP | PREDk16 precision@top3/video |
|---|---|---|---|---|---|---|
| dictionary 1 (V s2001, PREDk16 s3001) | 0.816 | 0.195 | 0.274 | 0.845 | 0.252 | 0.371 |
| dictionary 2 (V s2002, PREDk16 s3002) | 0.840 | 0.221 | 0.293 | 0.834 | 0.227 | 0.370 |
| dictionary 3 (V s2003, PREDk16 s3003) | 0.826 | 0.188 | 0.279 | 0.856 | 0.262 | 0.368 |

## Health per dictionary

| set | dictionary | FVE (own eval tokens) | L0 / token | dead latents (train) | FVE on V held-out eval tokens | L0 there | never fire there |
|---|---|---|---|---|---|---|---|
| cal | V_s2001 | 0.8160 | 15.56 | 0 | 0.8160 | 15.56 | - |
| cal | V_s2002 | 0.8158 | 15.53 | 0 | 0.8158 | 15.53 | - |
| cal | V_s2003 | 0.8156 | 15.56 | 0 | 0.8156 | 15.56 | - |
| cal | PREDk16_s3001 | 0.8416 | 16.06 | 0 | 0.8330 | 16.08 | 0.000732421875 |
| cal | PREDk16_s3002 | 0.8406 | 16.08 | 0 | 0.8320 | 16.07 | 0.0009765625 |
| cal | PREDk16_s3003 | 0.8409 | 16.06 | 0 | 0.8320 | 16.06 | 0.00048828125 |
| mab | V_s2001 | 0.8195 | 15.79 | 0 | 0.8195 | 15.79 | - |
| mab | V_s2002 | 0.8189 | 15.78 | 0 | 0.8189 | 15.78 | - |
| mab | V_s2003 | 0.8191 | 15.80 | 0 | 0.8191 | 15.80 | - |
| mab | PREDk16_s3001 | 0.8495 | 16.00 | 6 | 0.8237 | 15.69 | 0.0205078125 |
| mab | PREDk16_s3002 | 0.8502 | 16.00 | 7 | 0.8241 | 15.68 | 0.021728515625 |
| mab | PREDk16_s3003 | 0.8508 | 15.98 | 9 | 0.8244 | 15.73 | 0.01611328125 |
| crim | V_s2001 | 0.8028 | 16.51 | 0 | 0.8028 | 16.51 | - |
| crim | V_s2002 | 0.8028 | 16.47 | 0 | 0.8028 | 16.47 | - |
| crim | V_s2003 | 0.8035 | 16.45 | 0 | 0.8035 | 16.45 | - |
| crim | PREDk16_s3001 | 0.8267 | 16.01 | 0 | 0.8169 | 15.67 | 0.004150390625 |
| crim | PREDk16_s3002 | 0.8261 | 16.00 | 0 | 0.8164 | 15.67 | 0.005859375 |
| crim | PREDk16_s3003 | 0.8267 | 16.00 | 0 | 0.8171 | 15.69 | 0.007080078125 |
| frogs | PREDk16_s3001 | MISSING | | | | | |
| frogs | PREDk16_s3002 | MISSING | | | | | |
| frogs | PREDk16_s3003 | MISSING | | | | | |

Frogs dictionaries: /mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_10/frogs/sae/<key>/sae_theta.pt; codes /mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_10/frogs/codes/<key>.npy (rows.parquet: series, obs, k).
