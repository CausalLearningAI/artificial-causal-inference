# v2.11 iSAE (Nelson et al., identifiable SAE): stability gain vs alignment cost

Arms: ISAE s2901-s2906 against BASE = the frozen v2 recipe PREDk16 s2901-s2906. Same recipe otherwise; models were already trained.
Pre-registrations: scripts/eci/v2/v211_prereg.md (D1-D3) and scripts/eci/v2/v211_amend_v218.md (v2.18 protocol, committed before scoring).
Full tables: results/vision/eci_v2_11/v218/tables.md.

**Verdict: iSAE does not make the dictionary more stable. Paper DCS drops by 0.15 (mice) and 0.27 (ants), although code
IoU rises by 0.06 / 0.14. It makes the nose-nose neuron recur across seeds at no alignment cost, but not the nose-tail
neuron. It costs about 0.02 eval FVE. Do not adopt; PREDk16 stays frozen.**

## Pre-registered decisions (v2.11 prereg; 15 seed pairs, medians)
- **D1 "stabilises the dictionary": FAILS** in both domains. The rule needs a DCS gain of at least +0.005 AND a code IoU
  gain of at least +0.03. DCS = paper dictionary cosine similarity, from a one-to-one Hungarian match of atoms on |cos|.

| domain | paper DCS: BASE → ISAE | code IoU: BASE → ISAE | median max-abs-cosine per atom: BASE → ISAE |
|---|---|---|---|
| mice | 0.541 → 0.387 (−0.154) | 0.431 → 0.495 (+0.064) | 0.567 → 0.330 |
| ants | 0.478 → 0.208 (−0.270) | 0.333 → 0.473 (+0.140) | 0.477 → 0.146 |

  ISAE DCS is lower at every Matryoshka level (for example mice L1 0.786 vs 0.816). ISAE-ME (mice, 3 seeds): DCS −0.362,
  code IoU −0.066.
- **D2 (behaviour neurons, v2.9 sgap rule): NOT MEASURED.** The v2.11 sgap scoring, P(on) caches and dict jsons were never
  produced. v211_summary.py counts missing dictionaries as "0/6 accepted"; that output was discarded, not reported. The
  v2.18-protocol check below replaces D2.
- **D3 "costs quality": YES, from eval FVE alone** (threshold: a drop above 0.01). Mice 0.864 → 0.846 (−0.018); ants
  0.858 → 0.834 (−0.024); ISAE-ME −0.030. The AP and precision parts of D3 were not measured.

## Mice, v2.18 protocol
Setup: the pick is made on SG pools only; held-out = 12 non-SG pools (431,712 frames); metric = event F1 at ±1 s;
CIs = 2,000 pool-bootstrap draws.

Disclosure: iSAE gets 1,024 signed channels as candidates, against 512 for PREDk16. The encoder matches the native
signed iSAE exactly (max abs diff 0.0). The frozen PREDk16 picks are reproduced exactly (held-out event F1 0.287 / 0.235).

**SG pick: ISAE_s2903.**

| behaviour | readout | held-out event F1 [CI] | minus v1 [CI] | minus frozen PREDk16_s2901 [CI] |
|---|---|---|---|---|
| nose-nose | C12/raw #194 | 0.291 [0.262, 0.321] | +0.155 [+0.119, +0.191] | +0.004 [−0.006, +0.013] |
| nose-tail | WC/raw #877 | 0.229 [0.123, 0.334] | +0.049 [−0.001, +0.107] | −0.007 [−0.040, +0.034] |

The v2.18 win rule vs v1 gives WIN (PREDk16 got STRONG WIN). Cross-fit nose-tail minus v1: +0.006 [−0.020, +0.043].

Precision at the top held-out events: nose-nose P@200 0.30 vs PREDk16 0.21 (P@50 0.30 vs 0.24); nose-tail P@200 0.14 vs
0.26 (P@50 0.16 vs 0.22).

Seed spread (each seed's own SG pick, 6 seeds per arm):

| behaviour | arm | held-out event F1: median [range], SD | decoder cosine between per-seed picks, 15 pairs: median [min, max] |
|---|---|---|---|
| nose-nose | ISAE | 0.290 [0.286, 0.292], SD 0.002 | 0.83 [0.73, 0.98] |
| nose-nose | PREDk16 | 0.290 [0.277, 0.310], SD 0.011 | 0.34 [0.12, 0.97] |
| nose-tail | ISAE | 0.158 [0.103, 0.229], SD 0.042 | 0.01 [−0.13, 0.83] |
| nose-tail | PREDk16 | 0.181 [0.130, 0.237], SD 0.044 | 0.11 [−0.08, 0.94] |

Sign of the picks: every iSAE nose-nose pick is a positive channel and every nose-tail pick is a negative channel.

Declared rules (amendment):
- **Costs alignment: NO.** The pick is within 0.03 of the frozen picks on both behaviours. The seed medians differ by
  0.000 (nose-nose) and −0.023 (nose-tail).
- **Improves behaviour stability: NO.** The rule needs both behaviours to improve. Nose-nose does (SD 0.002 vs 0.011,
  cosine 0.83 vs 0.34). Nose-tail does not: the cosine falls (0.01 vs 0.11) and the SD is about the same (0.042 vs 0.044).
  Five of six iSAE seeds lose 0.06-0.13 nose-tail event F1 against the frozen pick, and their CIs exclude 0.

## Ants
Not scored for alignment. The v2.9 rule needs merged codes and P(on) caches; only s2901 / s2902 were merged, and
rebuilding all six seeds would take several CPU-hours. Stability only: see D1. The ants dictionary is less reproducible
under iSAE (DCS −0.270).
