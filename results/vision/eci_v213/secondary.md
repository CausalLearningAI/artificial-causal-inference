# v2.13 SECONDARY analyses (Amendment 2; the pre-declared PRIMARY result is in tables.md)

Event F1 = bout F1 at +-1 s (v2.12s definition). Picks: Amendment-1 rule (rate validity, gate = highest of 0.60/0.55/0.50 where v1 is valid, robust arm-median selector).

## S1 SG-only 2-fold cross-fit (folds by sorted pool id, alternating: A = ['het_ash1l_f_3', 'het_ash1l_m_2', 'het_kdm6b_f_1', 'het_kdm6b_m_3', 'het_kmt5b_f_2', 'wt_kmt5b_f_1'], B = ['het_ash1l_m_1', 'het_ash1l_m_3', 'het_kdm6b_m_2', 'het_kmt5b_f_1', 'wt_ash1l_f_1'])

Declared leak: disc gate, rate validity and thresholds use full-SG statistics; the selection objective and the outcome (event F1) are fold-clean.

| direction | gate | selected (readout, nose-nose # / nose-tail #) | v1 (readout, # / #) | nose-nose F1 sel / v1 | nose-tail F1 sel / v1 |
|---|---|---|---|---|---|
| A->B | 0.6 | C1_s2502 (R0, #344 / #409) | v1_s0 (R1, #439 / #414) | 0.254 / 0.070 | 0.213 / 0.249 |
| B->A | 0.55 | V_s1006 (R0, #404 / #437) | v1_s0 (R0, #164 / #414) | 0.345 / 0.217 | 0.168 / 0.215 |

| behaviour | cross-fit event F1 selected [CI] | v1 [CI] | diff [95% CI, SG-pool bootstrap] |
|---|---|---|---|
| nose-nose | 0.304 [0.265, 0.345] | 0.177 [0.090, 0.245] | +0.127 [+0.080, +0.200] |
| nose-tail | 0.188 [0.134, 0.240] | 0.224 [0.170, 0.278] | -0.037 [-0.074, -0.005] |

## S2 non-SG held-out videos per annotator (V_s1001 #222 / #453 vs v1 #164 / #414)

| annotator | videos (pools) | prevalence nose-nose / nose-tail | videos without nose-tail | nose-nose F1 sel / v1, diff [CI] | nose-tail F1 sel / v1, diff [CI] |
|---|---|---|---|---|---|
| CP | 3 (1) | 0.0186 / 0.0095 | 0 | 0.450 / 0.185, +0.265 [+0.265, +0.265] | 0.166 / 0.341, -0.176 [-0.176, -0.176] |
| MB | 18 (4) | 0.0149 / 0.0190 | 0 | 0.272 / 0.137, +0.134 [+0.105, +0.190] | 0.258 / 0.315, -0.057 [-0.144, +0.005] |
| MF | 18 (3) | 0.0163 / 0.0029 | 5 | 0.323 / 0.135, +0.188 [+0.146, +0.224] | 0.067 / 0.087, -0.021 [-0.021, +0.006] |
| MR | 3 (1) | 0.0195 / 0.0092 | 0 | 0.262 / 0.097, +0.165 [+0.165, +0.165] | 0.084 / 0.096, -0.012 [-0.012, -0.012] |
| SD | 30 (5) | 0.0152 / 0.0053 | 4 | 0.312 / 0.144, +0.169 [+0.120, +0.228] | 0.140 / 0.110, +0.030 [+0.001, +0.055] |

## S3 SG per-pool prevalence (frame fraction, eval frames)

| SG pool | fold | nose-nose | nose-tail |
|---|---|---|---|
| het_ash1l_f_3 | A | 0.0360 | 0.0116 |
| het_ash1l_m_1 | B | 0.0220 | 0.0184 |
| het_ash1l_m_2 | A | 0.0211 | 0.0208 |
| het_ash1l_m_3 | B | 0.0188 | 0.0342 |
| het_kdm6b_f_1 | A | 0.0173 | 0.0058 |
| het_kdm6b_m_2 | B | 0.0534 | 0.0036 |
| het_kdm6b_m_3 | A | 0.0234 | 0.0067 |
| het_kmt5b_f_1 | B | 0.0423 | 0.0193 |
| het_kmt5b_f_2 | A | 0.0175 | 0.0092 |
| wt_ash1l_f_1 | B | 0.0169 | 0.0026 |
| wt_kmt5b_f_1 | A | 0.0165 | 0.0089 |
