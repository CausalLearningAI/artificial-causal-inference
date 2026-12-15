# ECI v2.12 - temporal variants vs PREDk16 on CalMS21 / MABe22 / CRIM13

Pre-registration: scripts/eci/v2/v212_prereg.md (+ Amendments 1, 2). delta = seed-mean(arm) - seed-mean(PREDk16); P(on) readout for AUROC / AP, raw (pooled for R arms) code for precision@top3/video and the video-level agreement; benchmark-equal mean = mean over the 3 benchmarks of the mean over behaviours. CalMS21 VA is low-powered (~9-10 held-out videos per direction). Identity checks: training (cal PREDk16_s3001, 5,001 steps) PASS, codes (cal PREDk16_s3001, 3 videos) PASS, scorer (cal PREDk16_s3001) PASS

**Primary neuron budget: 512 (latents 0-511; user decision 2026-12-15 09:06, before the report was read).**

## Amendment 2, budget (a) latents 0-511: C1-C6 (VA2 and VA2_excess), winner by delta VA2_excess

| arm | dAUROC | dAP | dprecision@top3/video | dVA2 | dVA2_excess | per benchmark dAP (cal / mab / crim) | per benchmark dtop3 | per benchmark dVA2 | per benchmark dVA2_excess | positive AP+top3 cells | non-inferiority fails | criteria | STRONGER |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PB | +0.0040 | +0.0033 | -0.0049 | +0.0092 | +0.0077 | -0.0057 / +0.0027 / +0.0127 | -0.0319 / +0.0068 / +0.0104 | +0.0178 / +0.0113 / -0.0014 | +0.0084 / +0.0138 / +0.0008 | 21/38 | 1/57 | nYYnYY | no |
| TSr03 | -0.0015 | -0.0090 | -0.0134 | -0.0275 | -0.0311 | -0.0303 / +0.0010 / +0.0024 | -0.0158 / -0.0103 / -0.0141 | -0.0566 / -0.0078 / -0.0181 | -0.0690 / -0.0064 / -0.0177 | 18/38 | 0/57 | nYnnYn | no |
| TSr10 | +0.0039 | -0.0177 | -0.0113 | -0.0286 | -0.0331 | -0.0566 / +0.0003 / +0.0030 | -0.0297 / +0.0086 / -0.0129 | -0.0909 / +0.0121 / -0.0069 | -0.1099 / +0.0132 / -0.0025 | 20/38 | 0/57 | nYnnYn | no |
| TSr30 | +0.0017 | +0.0168 | +0.0035 | -0.0121 | -0.0125 | +0.0289 / +0.0004 / +0.0211 | +0.0147 / -0.0124 / +0.0083 | -0.0305 / -0.0032 / -0.0026 | -0.0361 / -0.0035 / +0.0021 | 24/38 | 2/57 | YYYYYn | no |
| R-mean3 | -0.0072 | -0.0037 | +0.0219 | +0.0334 | +0.0349 | +0.0063 / +0.0005 / -0.0179 | +0.0226 / +0.0134 / +0.0298 | +0.1074 / -0.0167 / +0.0096 | +0.0990 / -0.0098 / +0.0153 | 23/38 | 1/57 | nnYnYY | no |
| R-mean5 | -0.0038 | -0.0022 | +0.0187 | +0.0460 | +0.0484 | +0.0120 / +0.0022 / -0.0208 | +0.0135 / +0.0153 / +0.0275 | +0.1501 / -0.0134 / +0.0013 | +0.1403 / -0.0073 / +0.0121 | 26/38 | 2/57 | nYYYYY | no |
| R-mean11 | -0.0039 | -0.0097 | -0.0065 | +0.0364 | +0.0371 | -0.0040 / +0.0026 / -0.0276 | +0.0026 / -0.0059 / -0.0163 | +0.1476 / -0.0302 / -0.0083 | +0.1345 / -0.0312 / +0.0079 | 15/38 | 6/57 | nYnnnn | no |
| R-mean21 | -0.0123 | -0.0316 | -0.0388 | +0.0341 | +0.0334 | -0.0507 / +0.0009 / -0.0451 | -0.0425 / -0.0289 / -0.0449 | +0.1417 / -0.0401 / +0.0007 | +0.1268 / -0.0493 / +0.0227 | 7/38 | 16/57 | nnnnnY | no |
| R-max3 | -0.0049 | -0.0146 | -0.0092 | +0.0120 | +0.0137 | -0.0128 / -0.0042 / -0.0268 | -0.0139 / -0.0058 / -0.0080 | +0.0937 / -0.0537 / -0.0039 | +0.0872 / -0.0460 / +0.0000 | 13/38 | 4/57 | nYnnnn | no |
| R-max5 | -0.0036 | -0.0259 | -0.0330 | +0.0034 | +0.0027 | -0.0337 / -0.0061 / -0.0379 | -0.0602 / -0.0210 / -0.0178 | +0.0884 / -0.0688 / -0.0094 | +0.0722 / -0.0613 / -0.0029 | 8/38 | 5/57 | nYnnnn | no |
| R-max11 | -0.0103 | -0.0571 | -0.1013 | +0.0048 | +0.0045 | -0.1011 / -0.0099 / -0.0604 | -0.1569 / -0.0582 / -0.0889 | +0.1206 / -0.0816 / -0.0247 | +0.1055 / -0.0815 / -0.0105 | 1/38 | 21/57 | nnnnnn | no |
| R-max21 | -0.0264 | -0.0928 | -0.2350 | +0.0007 | -0.0017 | -0.1845 / -0.0117 / -0.0823 | -0.4969 / -0.0689 / -0.1391 | +0.1170 / -0.0772 / -0.0376 | +0.0991 / -0.0865 / -0.0177 | 1/38 | 38/57 | nnnnnn | no |

Winner (largest benchmark-equal delta VA2_excess among STRONGER arms): overall **None**; trained **None**; readout **None**. None = keep PREDk16.

## Amendment 2, budget (b) all 4,096 latents: C1-C6 (VA2 and VA2_excess), winner by delta VA2_excess

INCOMPLETE - missing baseline inputs: [('mab', 'PREDk16_s3001'), ('mab', 'PREDk16_s3002'), ('mab', 'PREDk16_s3003')]

## Amendment 1 as written (superseded by Amendment 2): latents 0-511, C1-C6 on VA, winner by delta VA

| arm | dAUROC | dAP | dprecision@top3/video | dVA | per benchmark dAP (cal / mab / crim) | per benchmark dtop3 | per benchmark dVA | positive AP+top3 cells | non-inferiority fails | criteria | STRONGER |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PB | +0.0040 | +0.0033 | -0.0049 | +0.0096 | -0.0057 / +0.0027 / +0.0127 | -0.0319 / +0.0068 / +0.0104 | +0.0240 / +0.0090 / -0.0041 | 21/38 | 1/57 | nYYnYY | no |
| TSr03 | -0.0015 | -0.0090 | -0.0134 | -0.0268 | -0.0303 / +0.0010 / +0.0024 | -0.0158 / -0.0103 / -0.0141 | -0.0535 / -0.0076 / -0.0194 | 18/38 | 0/57 | nYnnYn | no |
| TSr10 | +0.0039 | -0.0177 | -0.0113 | -0.0230 | -0.0566 / +0.0003 / +0.0030 | -0.0297 / +0.0086 / -0.0129 | -0.0831 / +0.0110 / +0.0030 | 20/38 | 0/57 | nYnnYn | no |
| TSr30 | +0.0017 | +0.0168 | +0.0035 | -0.0068 | +0.0289 / +0.0004 / +0.0211 | +0.0147 / -0.0124 / +0.0083 | -0.0296 / +0.0046 / +0.0047 | 24/38 | 2/57 | YYYYYn | no |
| R-mean3 | -0.0072 | -0.0037 | +0.0219 | +0.0408 | +0.0063 / +0.0005 / -0.0179 | +0.0226 / +0.0134 / +0.0298 | +0.1071 / -0.0032 / +0.0185 | 23/38 | 1/57 | nnYnYY | no |
| R-mean5 | -0.0038 | -0.0022 | +0.0187 | +0.0565 | +0.0120 / +0.0022 / -0.0208 | +0.0135 / +0.0153 / +0.0275 | +0.1502 / +0.0028 / +0.0163 | 26/38 | 2/57 | nYYYYY | no |
| R-mean11 | -0.0039 | -0.0097 | -0.0065 | +0.0512 | -0.0040 / +0.0026 / -0.0276 | +0.0026 / -0.0059 / -0.0163 | +0.1534 / -0.0102 / +0.0105 | 15/38 | 6/57 | nYnnnY | no |
| R-mean21 | -0.0123 | -0.0316 | -0.0388 | +0.0457 | -0.0507 / +0.0009 / -0.0451 | -0.0425 / -0.0289 / -0.0449 | +0.1370 / -0.0262 / +0.0263 | 7/38 | 16/57 | nnnnnY | no |
| R-max3 | -0.0049 | -0.0146 | -0.0092 | +0.0229 | -0.0128 / -0.0042 / -0.0268 | -0.0139 / -0.0058 / -0.0080 | +0.0862 / -0.0269 / +0.0094 | 13/38 | 4/57 | nYnnnY | no |
| R-max5 | -0.0036 | -0.0259 | -0.0330 | +0.0211 | -0.0337 / -0.0061 / -0.0379 | -0.0602 / -0.0210 / -0.0178 | +0.0932 / -0.0399 / +0.0099 | 8/38 | 5/57 | nYnnnY | no |
| R-max11 | -0.0103 | -0.0571 | -0.1013 | +0.0235 | -0.1011 / -0.0099 / -0.0604 | -0.1569 / -0.0582 / -0.0889 | +0.1319 / -0.0650 / +0.0038 | 1/38 | 21/57 | nnnnnY | no |
| R-max21 | -0.0264 | -0.0928 | -0.2350 | +0.0185 | -0.1845 / -0.0117 / -0.0823 | -0.4969 / -0.0689 / -0.1391 | +0.1358 / -0.0769 / -0.0035 | 1/38 | 38/57 | nnnnnn | no |

Winner (largest benchmark-equal delta VA among STRONGER arms): overall **None**; trained **None**; readout **None**. None = keep PREDk16.

## Original rule (superseded by Amendment 1): all 4,096 latents, C1-C5, winner by delta precision@top3/video

| arm | dAUROC | dAP | dprecision@top3/video | per benchmark dAP (cal / mab / crim) | per benchmark dtop3 | positive AP+top3 cells | non-inferiority fails | criteria | STRONGER |
|---|---|---|---|---|---|---|---|---|---|
| PB | INCOMPLETE - missing [('crim', 'PB_s3001'), ('crim', 'PB_s3002'), ('crim', 'PB_s3003')] |
| TSr03 | INCOMPLETE - missing [('crim', 'TSr03_s3001'), ('crim', 'TSr03_s3002'), ('crim', 'TSr03_s3003')] |
| TSr10 | INCOMPLETE - missing [('crim', 'TSr10_s3001'), ('crim', 'TSr10_s3002'), ('crim', 'TSr10_s3003')] |
| TSr30 | INCOMPLETE - missing [('crim', 'TSr30_s3001'), ('crim', 'TSr30_s3002'), ('crim', 'TSr30_s3003')] |
| R-mean3 | -0.0085 | -0.0138 | +0.0151 | -0.0003 / -0.0005 / -0.0405 | +0.0132 / +0.0127 / +0.0195 | 22/38 | 7/57 | nnnnn | no |
| R-mean5 | -0.0084 | -0.0138 | +0.0126 | +0.0027 / +0.0012 / -0.0453 | +0.0035 / +0.0171 / +0.0171 | 23/38 | 8/57 | nnYnn | no |
| R-mean11 | -0.0083 | -0.0213 | -0.0130 | -0.0087 / +0.0021 / -0.0574 | -0.0128 / -0.0003 / -0.0259 | 14/38 | 12/57 | nnnnn | no |
| R-mean21 | -0.0168 | -0.0441 | -0.0481 | -0.0563 / +0.0004 / -0.0764 | -0.0647 / -0.0232 / -0.0564 | 7/38 | 21/57 | nnnnn | no |
| R-max3 | -0.0064 | -0.0148 | -0.0103 | -0.0128 / -0.0039 / -0.0279 | -0.0351 / +0.0009 / +0.0033 | 15/38 | 3/57 | nnnnn | no |
| R-max5 | -0.0059 | -0.0255 | -0.0332 | -0.0293 / -0.0060 / -0.0412 | -0.0790 / -0.0103 / -0.0104 | 9/38 | 6/57 | nnnnn | no |
| R-max11 | -0.0136 | -0.0632 | -0.1328 | -0.1080 / -0.0099 / -0.0717 | -0.2505 / -0.0483 / -0.0997 | 0/38 | 19/57 | nnnnn | no |
| R-max21 | -0.0297 | -0.0991 | -0.2116 | -0.1867 / -0.0120 / -0.0988 | -0.4141 / -0.0619 / -0.1587 | 1/38 | 37/57 | nnnnn | no |

Winner (largest benchmark-equal delta top3vid among STRONGER arms): overall **None**; trained **None**; readout **None**. None = keep PREDk16.

