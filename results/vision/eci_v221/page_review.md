# Adversarial review of the do-pilot explorer, v2 discoveries (2026-12-17)

Page reviewed: the published do-pilot page, artifact version 1797518147-0079 (`atlas/index.html`, byte-identical to
`atlas/draft_v220_explorer/index.html`). Data read from the page's own inlined config (`const ALL`, the `window.V2F`
box) and the data files of the full site build `results/vision/eci_atlas_v220/site/assets/data/` (the same files the
page fetches). Nothing below comes from memory or from the summaries except where cited.

Reproduce: `python results/vision/eci_v221/page_inventory.py` (every row of every NES / NESS result file the page
loads -> `page_inventory.json`), `neuron_stats.py` (firing rate, clips, reviewed interpretation per discovered
neuron), `page_table.py` (the tables below; `BUDGET=128` for the second budget). All quick reads, login node.

## 1. What the page shows (counts, rows the page lists as "found")

Primary budget = first 256 neurons (page default). One row = one (contrast, readout, method, round) pick.

| domain | v2 NES | v2 NESS | v1 NES | v1 NESS |
|---|---|---|---|---|
| mice (full cohort) | 35 | 5 | 38 | 14 |
| ants | 13 | 6 | 11 | 4 |
| frogs (juveniles + tadpoles for v2; juveniles only for v1) | 10 | 4 | 3 | 0 |

At budget 128: v2 mice 37 / 7, ants 14 / 6, frogs 11 / 5 (NES / NESS); v1 mice 31 / 13, ants 12 / 3, frogs 3 / 0. v1 also shows 11 gene-line x sex subgroups
(3-21 rows each); v2 has none (every subgroup reads NOT RUN YET).

v2 total at 256: 73 rows = 56 distinct (domain, contrast, neuron) findings, carried by 41 distinct (domain, neuron) ids.
The data files also hold a pooled ants contrast `v3_2_vs_6_8` (#169, NES and NESS, both readouts) that the page does
not list (v1 files too: 3 NES + 4 NESS rows at 256, excluded from the v1 counts above); it mixes t=6 with the day-confounded t=8 and should be dropped from the build.

## 2. Verdict rules (mechanical, then read by hand)

- **uninterpretable**: latency readout (censoring-driven; see 4.3), or NESS "undetermined", or the neuron fires on
  < 5% of frames.
- **confound**: the contrast carries a page confound flag (ants v3 t=2 vs 8: recording day; infested vs healthy:
  colony + day; every frogs contrast: recording session), or mice het vs wt (camera period unbalanced by genotype,
  stated in the page's own experiment details, but NOT checked or flagged for v2, see 4.2).
- **duplicate**: the same neuron already listed for the same contrast under another readout or method.
- **plausible**: everything else.

### Verdict buckets, v2, budget 256 (rows; distinct findings in brackets)

| domain | plausible | confound | duplicate | uninterpretable |
|---|---|---|---|---|
| mice NES (35) | 13 | 6 | 4 | 12 |
| mice NESS (5) | 0 | 1 | 3 | 1 |
| ants NES (13) | 0 | 10 | 1 | 2 |
| ants NESS (6) | 0 | 0 | 4 | 2 |
| frogs NES (10) | 0 | 6 | 1 | 3 |
| frogs NESS (4) | 0 | 1 | 0 | 3 |
| **distinct findings (56)** | **13 (mice)** | **24** (ants 10, frogs 7, mice 7) | - | **19** (mice 13, ants 3, frogs 3) |

Read by hand:
- The 13 "plausible" rows are all mice phase transitions and they are TWO neurons in substance: #67 (mean activation
  first pick in 7 of 8 transitions; bout rate in both 5->6; up at every odour onset, down at every removal) and #203
  (bout rate in 4 of 8, mean activation wt 4->5), plus one-off bout-rate onsets #180 (het social 1->2) and #234 (wt
  social 1->2). v2.20 (`results/vision/eci_v220/summary.md`) describes #67 as an odour-corner neuron (P(code > 0) 82%
  with a mouse at the top-right corner vs 50% without; AUROC 0.725 for "mouse at the corner"). These are real
  phase effects, but not odour-specific: odour placement disturbance, within-recording decay and the change of visible
  animal area are not separated (summary: 8 of 11 mice v2 round-1 picks survive the animal-size adjustment).
- Plausible-but-confounded and worth keeping: frogs FoxP1 juveniles #122 (mean activation +12.5 code units,
  p 2.8e-15; separates all 14 FoxP1 from all 13 WT per the box), and the ants infested-colony "more spread out"
  neurons (#244 bout rate +11.3 bouts/min, #5 +10 bouts/min), which the box says hold on the shared day F.
- Most likely false positives: every mice het vs wt row (9 NES + 5 NESS rows; all but one have p between 1.2e-5 and 1.9e-4 against a
  Bonferroni threshold of 1.95e-4; the exception is #122 mean activation phase 6, p 3.1e-7; scattered neurons #8 #141 #26 #238 #119 #122 #163 #120 #220 #229; only #122 at phase 6 recurs
  across two readouts), the NESS "undetermined" rows (#156 ants p 0.006 / 0.009; tadpole #39 p 0.03), the tadpole
  FoxP1 rows (#64, #27; the box itself says the paper reports no FoxP1 tadpole phenotype) and juvenile En1 #93
  (p 1.3e-4, threshold 2e-4).
- Near-silent neurons listed as discoveries: #178 (fires on 1.5% of frames; latency wt 1->2) and #220 (3.8%; latency
  het 1->2 and NESS bout rate het vs wt phase 6). This is one concrete source of "almost no activation" in the clips.
- No v2 discovery is a behaviour neuron. Of the 41 neuron ids, one appears in any top-5 behaviour-alignment list
  (ants #75: on the lid in v4, R~ 0.061, AUROC 0.81; mice #163: nose-nose directional R~ 0.006, AUROC 0.53).

## 3. Full inventory, v2, budget 256

tau units: bout rate = bouts/min, mean activation = code units, latency = s. "thr" = Bonferroni threshold of that
round. Firing rate = share of frames with code > 0 (page `firing_rate`); blank = frogs (no clips, no rate on the page).
Names: the explorer shows "interpretation: tbd" for EVERY neuron (v1 and v2); the only names on the page are in the
"v2 (frozen)" box and refer mostly to other neurons (section 4.1).

| domain | method | contrast | readout | round | neuron | tau | p | Bonferroni thr | confound flag | NESS status / censoring | firing rate | top-5 behaviour alignment | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ants | NES | infested_vs_healthy_t2 | boutrate | 1 | #195 | +10.2 bouts/min | 8.7e-09 | 0.0002 | yes |  | 0.532 | - | confound |
| ants | NES | infested_vs_healthy_t2 | meanactivation | 1 | #237 | +1.21 code units | 1.2e-08 | 0.0002 | yes |  | 0.460 | - | confound |
| ants | NES | infested_vs_healthy_t2_6 | boutrate | 1 | #244 | +11.3 bouts/min | 8.9e-19 | 0.0002 | yes |  | 0.522 | - | confound |
| ants | NES | infested_vs_healthy_t2_6 | meanactivation | 1 | #237 | +1.23 code units | 4.6e-19 | 0.0002 | yes |  | 0.460 | - | confound |
| ants | NES | infested_vs_healthy_t2_6 | xlatencyx | 1 | #100 | -690 s | 6e-07 | 0.0002 | yes | ; cens healthy t=2+6 13/40, infested t=2+6 1/41 | 0.201 | - | uninterpretable |
| ants | NESS | infested_vs_healthy_t2_6 | boutrate | 1 | #156 | -0.453 bouts/min | 0.0059 | 0.0002 | yes | undetermined | 0.601 | - | uninterpretable |
| ants | NESS | infested_vs_healthy_t2_6 | meanactivation | 1 | #156 | +0.071 code units | 0.0089 | 0.0002 | yes | undetermined | 0.601 | - | uninterpretable |
| ants | NES | infested_vs_healthy_t6 | boutrate | 1 | #5 | +10 bouts/min | 4.8e-12 | 0.0002 | yes |  | 0.675 | - | confound |
| ants | NES | infested_vs_healthy_t6 | meanactivation | 1 | #237 | +1.26 code units | 1.4e-11 | 0.0002 | yes |  | 0.460 | - | confound |
| ants | NES | infested_vs_healthy_t6 | xlatencyx | 1 | #100 | -888 s | 3.3e-06 | 0.0002 | yes | ; cens healthy t=6 8/20, infested t=6 0/23 | 0.201 | - | uninterpretable |
| ants | NESS | infested_vs_healthy_t6 | boutrate | 1 | #5 | +10 bouts/min | 1e-06 | 0.0002 | yes | kept | 0.675 | - | duplicate |
| ants | NESS | infested_vs_healthy_t6 | meanactivation | 1 | #5 | +1.66 code units | 1.8e-05 | 0.0002 | yes | kept | 0.675 | - | duplicate |
| ants | NES | v3_2_vs_8 | boutrate | 1 | #75 | +8.67 bouts/min | 2.4e-06 | 0.0002 | yes |  | 0.942 | ants_v4:BOL R~0.0614 AUROC 0.8059; ants_v4:onlid_any R~0.0614 AUROC 0.8059 | confound |
| ants | NES | v3_2_vs_8 | boutrate | 2 | #160 | -4.09 bouts/min | 1.3e-05 | 0.0002 | yes |  | 0.456 | - | confound |
| ants | NES | v3_2_vs_8 | meanactivation | 1 | #75 | +1.74 code units | 4.9e-06 | 0.0002 | yes |  | 0.942 | ants_v4:BOL R~0.0614 AUROC 0.8059; ants_v4:onlid_any R~0.0614 AUROC 0.8059 | duplicate |
| ants | NES | v3_2_vs_8 | meanactivation | 2 | #93 | -0.542 code units | 0.00016 | 0.0002 | yes |  | 0.818 | - | confound |
| ants | NES | v3_2_vs_8 | meanactivation | 3 | #193 | +0.591 code units | 0.00018 | 0.0002 | yes |  | 0.568 | - | confound |
| ants | NESS | v3_2_vs_8 | boutrate | 1 | #75 | +8.67 bouts/min | 7.3e-07 | 0.0002 | yes | kept | 0.942 | ants_v4:BOL R~0.0614 AUROC 0.8059; ants_v4:onlid_any R~0.0614 AUROC 0.8059 | duplicate |
| ants | NESS | v3_2_vs_8 | meanactivation | 1 | #75 | +1.74 code units | 1.6e-06 | 0.0002 | yes | kept | 0.942 | ants_v4:BOL R~0.0614 AUROC 0.8059; ants_v4:onlid_any R~0.0614 AUROC 0.8059 | duplicate |
| frogs | NES | En1_vs_WT | meanactivation | 1 | #93 | +0.941 code units | 0.00013 | 0.0002 | yes |  |  | - | confound |
| frogs | NESS | En1_vs_WT | xlatencyx | 1 | #230 | +1.92e+03 s | 1.7e-05 | 0.0002 | yes | kept; cens WT 3/13, En1 6/8 |  | - | uninterpretable |
| frogs | NES | FoxP1_vs_WT | boutrate | 1 | #86 | +8.55 bouts/min | 4.4e-07 | 0.0002 | yes |  |  | - | confound |
| frogs | NES | FoxP1_vs_WT | meanactivation | 1 | #122 | +12.5 code units | 2.8e-15 | 0.0002 | yes |  |  | - | confound |
| frogs | NES | FoxP1_vs_WT | xlatencyx | 1 | #122 | -3.4e+03 s | 1.1e-15 | 0.0002 | yes | ; cens WT 13/13, FoxP1 0/14 |  | - | uninterpretable |
| frogs | NES | tad_En1_vs_WT | boutrate | 1 | #39 | +10.3 bouts/min | 6.6e-10 | 0.0002 | yes |  |  | - | confound |
| frogs | NES | tad_En1_vs_WT | boutrate | 2 | #9 | +8.64 bouts/min | 2.7e-07 | 0.0002 | yes |  |  | - | confound |
| frogs | NES | tad_En1_vs_WT | meanactivation | 1 | #9 | +5.27 code units | 9.4e-15 | 0.0002 | yes |  |  | - | duplicate |
| frogs | NES | tad_En1_vs_WT | xlatencyx | 1 | #115 | +2.47e+03 s | 3.9e-18 | 0.0002 | yes | ; cens WT 0/0, En1 0/0 |  | - | uninterpretable |
| frogs | NES | tad_En1_vs_WT | xlatencyx | 2 | #155 | -1.32e+03 s | 2.1e-09 | 0.0002 | yes | ; cens WT 0/0, En1 0/0 |  | - | uninterpretable |
| frogs | NESS | tad_En1_vs_WT | meanactivation | 1 | #9 | +5.27 code units | 0.0046 | 0.0002 | yes | undetermined |  | - | uninterpretable |
| frogs | NESS | tad_En1_vs_WT | meanactivation | 2 | #39 | +2.27 code units | 0.03 | 0.0002 | yes | undetermined |  | - | uninterpretable |
| frogs | NES | tad_FoxP1_vs_WT | meanactivation | 1 | #64 | +1.43 code units | 4.2e-05 | 0.0002 | yes |  |  | - | confound |
| frogs | NESS | tad_FoxP1_vs_WT | meanactivation | 1 | #27 | +3.48 code units | 1.4e-06 | 0.0002 | yes | kept |  | - | confound |
| mice | NES | A_het_1to2 | boutrate | 1 | #180 | +13.3 bouts/min | 6.2e-17 | 0.0002 | no |  | 0.480 | - | plausible |
| mice | NES | A_het_1to2 | meanactivation | 1 | #67 | +2.46 code units | 4.2e-19 | 0.0002 | no |  | 0.346 | - | plausible |
| mice | NES | A_het_1to2 | xlatencyx | 1 | #220 | +568 s | 2.2e-12 | 0.0002 | no | ; cens stage 1 0/36, stage 2 16/36 | 0.038 | - | uninterpretable |
| mice | NES | A_het_2to3 | boutrate | 1 | #203 | -11.1 bouts/min | 3.1e-18 | 0.0002 | no |  | 0.353 | - | plausible |
| mice | NES | A_het_2to3 | meanactivation | 1 | #67 | -2.41 code units | 5.6e-17 | 0.0002 | no |  | 0.346 | - | plausible |
| mice | NES | A_het_2to3 | xlatencyx | 1 | #80 | -361 s | 6.7e-09 | 0.0002 | no | ; cens stage 2 7/36, stage 3 1/36 | 0.447 | - | uninterpretable |
| mice | NES | A_het_2to3 | xlatencyx | 2 | #238 | -452 s | 3.7e-07 | 0.0002 | no | ; cens stage 2 14/36, stage 3 3/36 | 0.240 | - | uninterpretable |
| mice | NES | A_het_4to5 | boutrate | 1 | #203 | +7.88 bouts/min | 5.6e-17 | 0.0002 | no |  | 0.353 | - | plausible |
| mice | NES | A_het_4to5 | meanactivation | 1 | #67 | +2.53 code units | 4.3e-18 | 0.0002 | no |  | 0.346 | - | plausible |
| mice | NES | A_het_4to5 | xlatencyx | 1 | #198 | -651 s | 4.8e-14 | 0.0002 | no | ; cens stage 4 24/36, stage 5 0/36 | 0.451 | - | uninterpretable |
| mice | NES | A_het_5to6 | boutrate | 1 | #67 | -4.41 bouts/min | 5.3e-12 | 0.0002 | no |  | 0.346 | - | plausible |
| mice | NES | A_het_5to6 | meanactivation | 1 | #67 | -1.41 code units | 3.4e-13 | 0.0002 | no |  | 0.346 | - | duplicate |
| mice | NES | A_het_5to6 | xlatencyx | 1 | #247 | +21.2 s | 1.6e-06 | 0.0002 | no | ; cens stage 5 0/36, stage 6 0/36 | 0.371 | - | uninterpretable |
| mice | NES | A_wt_1to2 | boutrate | 1 | #234 | +17.5 bouts/min | 6.7e-19 | 0.0002 | no |  | 0.756 | - | plausible |
| mice | NES | A_wt_1to2 | meanactivation | 1 | #67 | +2.57 code units | 1.1e-20 | 0.0002 | no |  | 0.346 | - | plausible |
| mice | NES | A_wt_1to2 | xlatencyx | 1 | #178 | +439 s | 4.4e-10 | 0.0002 | no | ; cens stage 1 1/36, stage 2 9/36 | 0.015 | - | uninterpretable |
| mice | NES | A_wt_1to2 | xlatencyx | 2 | #248 | -220 s | 5.9e-05 | 0.0002 | no | ; cens stage 1 2/36, stage 2 0/36 | 0.544 | - | uninterpretable |
| mice | NES | A_wt_2to3 | boutrate | 1 | #203 | -11.2 bouts/min | 5.9e-20 | 0.0002 | no |  | 0.353 | - | plausible |
| mice | NES | A_wt_2to3 | meanactivation | 1 | #67 | -2.59 code units | 4.7e-22 | 0.0002 | no |  | 0.346 | - | plausible |
| mice | NES | A_wt_2to3 | xlatencyx | 1 | #13 | -424 s | 2.9e-10 | 0.0002 | no | ; cens stage 2 23/36, stage 3 4/36 | 0.866 | - | uninterpretable |
| mice | NES | A_wt_4to5 | boutrate | 1 | #203 | +7.34 bouts/min | 1.4e-21 | 0.0002 | no |  | 0.353 | - | plausible |
| mice | NES | A_wt_4to5 | meanactivation | 1 | #203 | +1.39 code units | 4.6e-23 | 0.0002 | no |  | 0.353 | - | duplicate |
| mice | NES | A_wt_4to5 | xlatencyx | 1 | #198 | -730 s | 1.4e-16 | 0.0002 | no | ; cens stage 4 30/36, stage 5 0/36 | 0.451 | - | uninterpretable |
| mice | NES | A_wt_5to6 | boutrate | 1 | #67 | -3.66 bouts/min | 1.6e-14 | 0.0002 | no |  | 0.346 | - | plausible |
| mice | NES | A_wt_5to6 | meanactivation | 1 | #67 | -1.26 code units | 4.9e-15 | 0.0002 | no |  | 0.346 | - | duplicate |
| mice | NES | A_wt_5to6 | xlatencyx | 1 | #243 | +25.7 s | 3.5e-06 | 0.0002 | no | ; cens stage 5 0/36, stage 6 0/36 | 0.671 | - | uninterpretable |
| mice | NES | B_stage2 | boutrate | 1 | #8 | +4.31 bouts/min | 2.9e-05 | 0.0002 | camera period (not flagged) |  | 0.985 | - | confound |
| mice | NES | B_stage2 | boutrate | 2 | #141 | -6.03 bouts/min | 0.00011 | 0.0002 | camera period (not flagged) |  | 0.417 | - | confound |
| mice | NESS | B_stage2 | boutrate | 1 | #8 | +4.31 bouts/min | 4e-05 | 0.0002 | camera period (not flagged) | kept | 0.985 | - | duplicate |
| mice | NES | B_stage3 | meanactivation | 1 | #26 | +0.994 code units | 5.4e-05 | 0.0002 | camera period (not flagged) |  | 0.427 | - | confound |
| mice | NESS | B_stage3 | meanactivation | 1 | #26 | +0.994 code units | 0.00018 | 0.0002 | camera period (not flagged) | kept | 0.427 | - | duplicate |
| mice | NES | B_stage4 | xlatencyx | 1 | #163 | -327 s | 0.00019 | 0.0002 | camera period (not flagged) | ; cens het 8/36, wt 23/36 | 0.603 | mice:np R~0.0057 AUROC 0.5347 | uninterpretable |
| mice | NES | B_stage5 | boutrate | 1 | #238 | -1.95 bouts/min | 4.4e-05 | 0.0002 | camera period (not flagged) |  | 0.240 | - | confound |
| mice | NES | B_stage5 | meanactivation | 1 | #119 | +1.1 code units | 9.4e-05 | 0.0002 | camera period (not flagged) |  | 0.799 | - | confound |
| mice | NES | B_stage5 | xlatencyx | 1 | #120 | +249 s | 4.1e-05 | 0.0002 | camera period (not flagged) | ; cens het 12/36, wt 2/36 | 0.761 | - | uninterpretable |
| mice | NESS | B_stage5 | boutrate | 1 | #238 | -1.95 bouts/min | 1.9e-05 | 0.0002 | camera period (not flagged) | kept | 0.240 | - | duplicate |
| mice | NES | B_stage6 | boutrate | 1 | #122 | +3.05 bouts/min | 1.2e-05 | 0.0002 | camera period (not flagged) |  | 0.790 | - | confound |
| mice | NES | B_stage6 | meanactivation | 1 | #122 | +1.88 code units | 3.1e-07 | 0.0002 | camera period (not flagged) |  | 0.790 | - | duplicate |
| mice | NESS | B_stage6 | boutrate | 1 | #220 | -3.89 bouts/min | 9.5e-05 | 0.0002 | camera period (not flagged) | kept | 0.038 | - | uninterpretable |
| mice | NESS | B_stage6 | meanactivation | 1 | #229 | +0.753 code units | 0.00015 | 0.0002 | camera period (not flagged) | kept | 0.418 | - | confound |

## 4. Where the page is wrong, stale or stronger than its evidence

### 4.1 The "Discoveries on the frozen v2" box describes a different search than the explorer
The box (button "v2 (frozen)", tag RANKED) was written for NES over the FULL 4,096-neuron dictionary with the old
largest-|tau| pick rule (its own preamble: "Bonferroni 0.05 over all tested neurons"; evidence lines say "rank 756 by
p of 4093"). The explorer shows the first 128 / 256 neurons with the smallest-p rule. Neurons the box names vs what
the explorer lists at 256 (`page_table.py` cross-check):
- M1 (fear vs social onset): #5 #6 #14 #15 #24 -> none on the explorer at 256 (the fear-minus-social contrast is not
  on the explorer at all).
- M2 (odour raises activity / rearing at the odour wall): #5 #17 #24 #66 #70 #73 + 6 neurons above 256 -> none on the
  explorer at 256. The explorer's odour-onset neuron is #67, which the box never names.
- M3 (huddle): #50 -> only at budget 128 on latency; #120 appears at 256 but in a het vs wt latency row.
- F1 (frogs FoxP1): #122 matches; #1069 is outside 256 (explorer shows #86 instead).
- A2 (ants v3 t=2 vs 8): #75 matches; #778 #2532 #415 are outside 256 (explorer: #160 #93 #193).
- A3 (infested colony): #5 #244 match; #84 #13 do not (explorer: #195 #237 #100).
Also stale: several evidence lines say "NES round 1" for picks the p rule no longer makes (#73, #24, #66, #50); M2
quotes "NESS: undetermined" for #70 although NESS is blocked on every phase transition; the mice positive control
still uses #3461 / #1780 / #241 / #135, not the frozen #127 / #287; the box's readouts "rate-matched time" and
"events/min" do not exist on the explorer; the representation table puts "WT 0.22-2.86 (v2 #122)" in the v1 column.
v2.20 already listed the box as not updated. A reader who opens the box and then the explorer sees two unrelated
discovery lists. This alone explains much of "looks messy".

### 4.2 Missing confound flags on v2 mice genotype contrasts
The page's mice experiment details say "camera period unbalanced by genotype (affects het vs wt)". For v1 the page
carries a per-neuron camera-period check (`period` in the v1 config; at budget 256 it puts the warning chip on v1
#177, phase 1 bout rate). The v2 mice entries have no `period` data and their het vs wt analyses carry
no `confound` string, so all 14 v2 het vs wt rows display as clean. These are the rows most likely to be false
positives (near-threshold p, a different neuron in almost every phase, no recurrence across readouts except #122).
Same gap for frogs: v1 has a per-neuron recording-session check (`session`), v2 frogs does not (the contrast-level
flag is there).

### 4.3 The latency readout produces most of the noise
- Mice v2 latency: 7 different first picks in 8 transitions (mean activation: 2; bout rate: 4). Habituation -> fear
  odour effects of -651 s and -730 s (#198) come from 24 and 30 of 36 pools censored at the 900 s window in
  habituation and 0 in odour, i.e. "the neuron never fires in habituation".
- #178 (fires on 1.5% of frames) and #220 (3.8%) are latency picks: a near-silent neuron's first bout.
- Frogs: FoxP1 #122 latency -3,400 s with 13 of 13 WT censored (a duplicate of the mean-activation finding);
  tadpole latency rows show "censored WT 0/0, En1 0/0", a broken censoring count in the build.
- The box itself says latency outcomes on frogs are "degenerate ... not interpreted", but the explorer lists them
  as discoveries with no warning.

### 4.4 NESS cannot show the odour-box effect by design, and says so only in a NOT RUN tooltip
For every mice phase transition the NESS result is `blocked` ("in the paired design every neuron that changes
consistently predicts the stage ... Use NES for phase transitions"). So the mice NESS view only shows het vs wt rows
(5 at 256, all near threshold, unflagged, one on the near-silent #220). The PI's "with NESS I don't spot the sniffing
to the box" is expected: the box / odour-corner effect is a transition effect and lives only in NES (#67). The page
should say this on the NESS view itself, not in a hover text.

### 4.5 No names anywhere in the explorer
`interpretation: tbd` is shown for every v1 and v2 neuron (no neuron file has a reviewed `interp`). The only names
are in the box and belong mostly to neurons the explorer does not list. For v2 frogs there are no clips at all
(`noclip`), so frogs discoveries show only per-video values. Readers judge interpretability from clips alone.

### 4.6 Default view hides v2 and its best evidence
- Default model for every domain is v1; default readout is bout rate (first outcome), not mean activation, where v2's
  consistency is clearest.
- Default clip length is 1 s; v2.20's context crop (which fixed the "tiny hot patch" problem: share of mice top tiles
  with hot area < 100 px2 22.9% -> 0.0%) applies only to single-frame clips (amendment A1). So the default v2 clip
  view is whole-frame 1 s clips with small heat on small animals; v2 maps are also smaller by nature (median
  effective area 0.9% of the grid vs v1 2.9%, v2.20). This is the most likely cause of "almost no activation".
- The "active" share shown per neuron is about 0.05 for almost every neuron of both models (it is the q0.95 threshold
  by construction), so it carries no information.

### 4.7 Budget toggling changes the answer
Switching 128 <-> 256 changes the mice first pick in 6 of 8 transitions for v2 bout rate, 6 of 8 for v2 latency,
1 of 8 for v2 mean activation (v1: 6, 1 and 8 of 8). Under the smallest-p rule a larger budget simply admits a
lower-noise neuron. The 128 view is labelled "descriptive", but it sits one click away with equal weight.

### 4.8 Smaller clutter
Readout names differ between places: "Bout rate (max-pool)" / "event rate" / "bouts/min" / "events/min";
"Mean activation (max-pool)" / "average time". Greyed-out options that will never be used (average pooling, SOMP:
"not available in this version"; method axis still marks NESS as "coming"). Subgroup chips (gene line, sex) are
active on v2 but every combination reads NOT RUN YET; v2 also lacks v1's family C (het minus wt change in a
transition). NESS "undetermined" rows are listed as found (p up to 0.1 at budget 128: tadpole #39).
The page's own analysis list has no pooled ants v3 t=6+8 contrast, but the data files still ship one (`v3_2_vs_6_8`).

## 5. Is v2 really less consistent than v1? Measured on the page's own data (mice, NES, budget 256, round-1 picks)

| readout | model | distinct first picks over 8 transitions | wt and het pick the same neuron (of 4 transitions) | first pick changes 128 -> 256 |
|---|---|---|---|---|
| mean activation | v1 | 8 | 0 | 8 of 8 |
| mean activation | v2 | 2 (#67 x7, #203) | 3 | 1 of 8 |
| bout rate | v1 | 7 | 1 | 6 of 8 |
| bout rate | v2 | 4 (#203 x4, #67 x2, #180, #234) | 3 | 6 of 8 |
| latency | v1 | 4 (#49 = odour bag x4) | 3 | 1 of 8 |
| latency | v2 | 7 | 1 | 6 of 8 |

On mean activation and bout rate v2 is clearly MORE consistent than v1 on the page as published. v1 looks consistent
only on latency, and there through #49 (the odour bag, a setup artefact per v2.19 / v2.20). The PI's impression comes
from presentation and from the weak parts of the page, not from the dictionary: (a) the box lists other neurons,
(b) latency and het vs wt rows are noisy and unflagged, (c) the default view lands on v1 / bout rate / whole-frame
1 s clips, (d) nothing is named. Genuine v2 weaknesses that remain: NESS adds almost nothing for mice (blocked on
transitions; 5 near-threshold genotype rows), v2 maps are smaller, and v2 lacks the camera-period, session and
subgroup checks v1 has. Interpretability against labels is poor for BOTH models (best nose-nose (either direction) alignment at
256: v1 R~ 0.036, v2 R~ 0.042; neither model's discoveries are behaviour neurons).

## 6. Clean-up proposal (presentation; no new searches needed except where marked)

1. **One primary view.** Default: model v2, readout mean activation, budget 256, NES. Show bout rate as a secondary
   readout. Move latency behind an "exploratory readouts" toggle with a degenerate-censoring warning (hide any latency
   row where > 50% of one arm is censored), and drop the 128 budget from the main control (keep it in a details row).
2. **Group findings, not rows.** One card per (neuron, direction) with the contrasts it is found in as chips, e.g.
   "#67 up at all 4 odour onsets, down at all 4 removals, wt and het (mean activation; bout rate in 2)". The 73 v2
   rows at 256 would collapse to about 15 cards; same-neuron duplicates across readouts / methods disappear.
3. **Three tiers per domain.** (a) Consistent findings (recur in >= 2 matched contrasts, or both readouts): mice #67,
   #203; frogs #122. (b) Single-contrast hits. (c) Confounded or weak: every row in a flagged contrast, every het vs
   wt mice row until a v2 camera-period check exists (marked), NESS "undetermined", near-silent neurons (< 5% firing).
   Tier (c) collapsed by default.
4. **Fix the flags (small compute):** run the camera-period check for v2 mice and the session check for v2 frogs (the
   v1 scripts exist); add `confound` text to the mice het vs wt analyses; fix the tadpole censoring counts; drop
   `v3_2_vs_6_8` from the build.
5. **Rewrite or remove the "Discoveries on the frozen v2" box.** Rebuild it from the explorer's own p-rule, budget-256
   lists so every neuron it names is clickable in the explorer. Until then, label it "full-dictionary |tau|-rule
   analysis, superseded" or hide it.
6. **Names on the cards.** Put the box's by-eye names (and the v2.20 corner test for #67) on the matching neurons as
   "unreviewed name (single observer)", instead of "tbd" everywhere. Pick #67, #203, #122, #5, #244, #75 first.
7. **NESS view for mice:** replace the empty transition cells with one sentence on the view ("NESS is not defined
   for paired phase transitions; see NES") and show NESS only where it adds something (between-group contrasts).
8. **Clips:** default v2 clip length to the cropped single frame; keep 1 s clips one click away.
9. **Remove dead UI:** average pooling / SOMP, "NESS coming", subgroup chips on models without subgroup runs, the
   "active" share.

## Appendix: v2 rows at budget 128 (same columns and rules)

| domain | method | contrast | readout | round | neuron | tau | p | Bonferroni thr | confound flag | NESS status / censoring | firing rate | top-5 behaviour alignment | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ants | NES | infested_vs_healthy_t2 | boutrate | 1 | #73 | +4.63 bouts/min | 5e-07 | 0.00039 | yes |  |  | - | confound |
| ants | NES | infested_vs_healthy_t2 | boutrate | 2 | #104 | +4.25 bouts/min | 9.4e-05 | 0.00039 | yes |  |  | - | confound |
| ants | NES | infested_vs_healthy_t2 | meanactivation | 1 | #91 | +2.31 code units | 1.2e-06 | 0.00039 | yes |  |  | - | confound |
| ants | NES | infested_vs_healthy_t2 | meanactivation | 2 | #127 | -0.929 code units | 0.00035 | 0.00039 | yes |  |  | - | confound |
| ants | NES | infested_vs_healthy_t2_6 | boutrate | 1 | #5 | +8.55 bouts/min | 4.2e-15 | 0.00039 | yes |  | 0.675 | - | confound |
| ants | NES | infested_vs_healthy_t2_6 | meanactivation | 1 | #5 | +1.41 code units | 1.2e-16 | 0.00039 | yes |  | 0.675 | - | duplicate |
| ants | NES | infested_vs_healthy_t2_6 | xlatencyx | 1 | #100 | -690 s | 6e-07 | 0.00039 | yes | ; cens healthy t=2+6 13/40, infested t=2+6 1/41 | 0.201 | - | uninterpretable |
| ants | NESS | infested_vs_healthy_t2_6 | boutrate | 1 | #5 | +8.55 bouts/min | 3.7e-05 | 0.00039 | yes | kept | 0.675 | - | duplicate |
| ants | NES | infested_vs_healthy_t6 | boutrate | 1 | #5 | +10 bouts/min | 4.8e-12 | 0.00039 | yes |  | 0.675 | - | confound |
| ants | NES | infested_vs_healthy_t6 | meanactivation | 1 | #5 | +1.66 code units | 2.2e-11 | 0.00039 | yes |  | 0.675 | - | duplicate |
| ants | NES | infested_vs_healthy_t6 | xlatencyx | 1 | #100 | -888 s | 3.3e-06 | 0.00039 | yes | ; cens healthy t=6 8/20, infested t=6 0/23 | 0.201 | - | uninterpretable |
| ants | NESS | infested_vs_healthy_t6 | boutrate | 1 | #5 | +10 bouts/min | 1e-06 | 0.00039 | yes | kept | 0.675 | - | duplicate |
| ants | NESS | infested_vs_healthy_t6 | meanactivation | 1 | #5 | +1.66 code units | 1.8e-05 | 0.00039 | yes | kept | 0.675 | - | duplicate |
| ants | NES | v3_2_vs_8 | boutrate | 1 | #75 | +8.67 bouts/min | 2.4e-06 | 0.00039 | yes |  | 0.942 | ants_v4:BOL R~0.0614 AUROC 0.8059; ants_v4:onlid_any R~0.0614 AUROC 0.8059 | confound |
| ants | NES | v3_2_vs_8 | boutrate | 2 | #93 | -6.25 bouts/min | 5.1e-05 | 0.00039 | yes |  | 0.818 | - | confound |
| ants | NES | v3_2_vs_8 | meanactivation | 1 | #75 | +1.74 code units | 4.9e-06 | 0.00039 | yes |  | 0.942 | ants_v4:BOL R~0.0614 AUROC 0.8059; ants_v4:onlid_any R~0.0614 AUROC 0.8059 | duplicate |
| ants | NES | v3_2_vs_8 | meanactivation | 2 | #93 | -0.542 code units | 0.00016 | 0.00039 | yes |  | 0.818 | - | duplicate |
| ants | NESS | v3_2_vs_8 | boutrate | 1 | #75 | +8.67 bouts/min | 5.1e-06 | 0.00039 | yes | kept | 0.942 | ants_v4:BOL R~0.0614 AUROC 0.8059; ants_v4:onlid_any R~0.0614 AUROC 0.8059 | duplicate |
| ants | NESS | v3_2_vs_8 | boutrate | 2 | #95 | -2.4 bouts/min | 0.00012 | 0.00039 | yes | kept |  | - | confound |
| ants | NESS | v3_2_vs_8 | meanactivation | 1 | #75 | +1.74 code units | 1.6e-06 | 0.00039 | yes | kept | 0.942 | ants_v4:BOL R~0.0614 AUROC 0.8059; ants_v4:onlid_any R~0.0614 AUROC 0.8059 | duplicate |
| frogs | NES | En1_vs_WT | meanactivation | 1 | #93 | +0.941 code units | 0.00013 | 0.00039 | yes |  |  | - | confound |
| frogs | NESS | En1_vs_WT | boutrate | 1 | #46 | -3.9 bouts/min | 0.00017 | 0.0004 | yes | kept |  | - | confound |
| frogs | NES | FoxP1_vs_WT | boutrate | 1 | #86 | +8.55 bouts/min | 4.4e-07 | 0.00039 | yes |  |  | - | confound |
| frogs | NES | FoxP1_vs_WT | meanactivation | 1 | #122 | +12.5 code units | 2.8e-15 | 0.00039 | yes |  |  | - | confound |
| frogs | NES | FoxP1_vs_WT | xlatencyx | 1 | #122 | -3.4e+03 s | 1.1e-15 | 0.00039 | yes | ; cens WT 13/13, FoxP1 0/14 |  | - | uninterpretable |
| frogs | NES | tad_En1_vs_WT | boutrate | 1 | #39 | +10.3 bouts/min | 6.6e-10 | 0.00039 | yes |  |  | - | confound |
| frogs | NES | tad_En1_vs_WT | boutrate | 2 | #9 | +8.64 bouts/min | 2.7e-07 | 0.00039 | yes |  |  | - | confound |
| frogs | NES | tad_En1_vs_WT | meanactivation | 1 | #9 | +5.27 code units | 9.4e-15 | 0.00039 | yes |  |  | - | duplicate |
| frogs | NES | tad_En1_vs_WT | xlatencyx | 1 | #115 | +2.47e+03 s | 3.9e-18 | 0.00039 | yes | ; cens WT 0/0, En1 0/0 |  | - | uninterpretable |
| frogs | NES | tad_En1_vs_WT | xlatencyx | 2 | #64 | -1.43e+03 s | 8.5e-09 | 0.00039 | yes | ; cens WT 0/0, En1 0/0 |  | - | uninterpretable |
| frogs | NES | tad_En1_vs_WT | xlatencyx | 3 | #103 | -776 s | 0.00021 | 0.0004 | yes | ; cens WT 0/0, En1 0/0 |  | - | uninterpretable |
| frogs | NESS | tad_En1_vs_WT | meanactivation | 1 | #9 | +5.27 code units | 0.0048 | 0.00039 | yes | undetermined |  | - | uninterpretable |
| frogs | NESS | tad_En1_vs_WT | meanactivation | 2 | #39 | +2.27 code units | 0.1 | 0.00039 | yes | undetermined |  | - | uninterpretable |
| frogs | NES | tad_FoxP1_vs_WT | meanactivation | 1 | #64 | +1.43 code units | 4.2e-05 | 0.00039 | yes |  |  | - | confound |
| frogs | NESS | tad_FoxP1_vs_WT | boutrate | 1 | #64 | +3.56 bouts/min | 0.0003 | 0.00039 | yes | kept |  | - | duplicate |
| frogs | NESS | tad_FoxP1_vs_WT | meanactivation | 1 | #27 | +3.48 code units | 1.4e-06 | 0.00039 | yes | kept |  | - | confound |
| mice | NES | A_het_1to2 | boutrate | 1 | #40 | +14.8 bouts/min | 6.3e-17 | 0.00039 | no |  |  | - | plausible |
| mice | NES | A_het_1to2 | meanactivation | 1 | #67 | +2.46 code units | 4.2e-19 | 0.00039 | no |  | 0.346 | - | plausible |
| mice | NES | A_het_1to2 | xlatencyx | 1 | #50 | +505 s | 6.7e-11 | 0.00039 | no | ; cens stage 1 1/36, stage 2 15/36 |  | - | uninterpretable |
| mice | NES | A_het_1to2 | xlatencyx | 2 | #25 | +558 s | 4.5e-06 | 0.00039 | no | ; cens stage 1 11/36, stage 2 28/36 |  | - | uninterpretable |
| mice | NES | A_het_2to3 | boutrate | 1 | #121 | -12.7 bouts/min | 4.8e-17 | 0.00039 | no |  |  | - | plausible |
| mice | NES | A_het_2to3 | meanactivation | 1 | #67 | -2.41 code units | 5.6e-17 | 0.00039 | no |  | 0.346 | - | plausible |
| mice | NES | A_het_2to3 | xlatencyx | 1 | #80 | -361 s | 6.7e-09 | 0.00039 | no | ; cens stage 2 7/36, stage 3 1/36 | 0.447 | - | uninterpretable |
| mice | NES | A_het_2to3 | xlatencyx | 2 | #5 | +16.5 s | 8.9e-06 | 0.00039 | no | ; cens stage 2 0/36, stage 3 0/36 |  | - | uninterpretable |
| mice | NES | A_het_4to5 | boutrate | 1 | #121 | +8.02 bouts/min | 8.6e-16 | 0.00039 | no |  |  | - | plausible |
| mice | NES | A_het_4to5 | meanactivation | 1 | #67 | +2.53 code units | 4.3e-18 | 0.00039 | no |  | 0.346 | - | plausible |
| mice | NES | A_het_4to5 | xlatencyx | 1 | #88 | -651 s | 4.4e-13 | 0.00039 | no | ; cens stage 4 24/36, stage 5 0/36 |  | - | uninterpretable |
| mice | NES | A_het_5to6 | boutrate | 1 | #67 | -4.41 bouts/min | 5.3e-12 | 0.00039 | no |  | 0.346 | - | plausible |
| mice | NES | A_het_5to6 | meanactivation | 1 | #67 | -1.41 code units | 3.4e-13 | 0.00039 | no |  | 0.346 | - | duplicate |
| mice | NES | A_het_5to6 | xlatencyx | 1 | #91 | +21.6 s | 1.9e-05 | 0.00039 | no | ; cens stage 5 0/36, stage 6 0/36 |  | mice:nn R~0.0207 AUROC 0.6904 | uninterpretable |
| mice | NES | A_wt_1to2 | boutrate | 1 | #17 | +21.5 bouts/min | 2e-18 | 0.00039 | no |  |  | - | plausible |
| mice | NES | A_wt_1to2 | meanactivation | 1 | #67 | +2.57 code units | 1.1e-20 | 0.00039 | no |  | 0.346 | - | plausible |
| mice | NES | A_wt_1to2 | xlatencyx | 1 | #27 | +298 s | 2e-09 | 0.00039 | no | ; cens stage 1 0/36, stage 2 3/36 |  | - | uninterpretable |
| mice | NES | A_wt_2to3 | boutrate | 1 | #19 | -19.2 bouts/min | 2.1e-18 | 0.00039 | no |  |  | - | plausible |
| mice | NES | A_wt_2to3 | meanactivation | 1 | #67 | -2.59 code units | 4.7e-22 | 0.00039 | no |  | 0.346 | - | plausible |
| mice | NES | A_wt_2to3 | xlatencyx | 1 | #13 | -424 s | 2.9e-10 | 0.00039 | no | ; cens stage 2 23/36, stage 3 4/36 | 0.866 | - | uninterpretable |
| mice | NES | A_wt_4to5 | boutrate | 1 | #67 | +5.78 bouts/min | 1.6e-18 | 0.00039 | no |  | 0.346 | - | plausible |
| mice | NES | A_wt_4to5 | meanactivation | 1 | #67 | +2.11 code units | 1.3e-21 | 0.00039 | no |  | 0.346 | - | duplicate |
| mice | NES | A_wt_4to5 | xlatencyx | 1 | #105 | -706 s | 1.7e-15 | 0.00039 | no | ; cens stage 4 28/36, stage 5 1/36 |  | - | uninterpretable |
| mice | NES | A_wt_5to6 | boutrate | 1 | #67 | -3.66 bouts/min | 1.6e-14 | 0.00039 | no |  | 0.346 | - | plausible |
| mice | NES | A_wt_5to6 | meanactivation | 1 | #67 | -1.26 code units | 4.9e-15 | 0.00039 | no |  | 0.346 | - | duplicate |
| mice | NES | A_wt_5to6 | xlatencyx | 1 | #101 | +27 s | 1.9e-05 | 0.00039 | no | ; cens stage 5 0/36, stage 6 0/36 |  | - | uninterpretable |
| mice | NES | A_wt_5to6 | xlatencyx | 2 | #108 | +43.5 s | 0.0002 | 0.00039 | no | ; cens stage 5 0/36, stage 6 0/36 |  | - | uninterpretable |
| mice | NES | B_stage1 | boutrate | 1 | #32 | +7.57 bouts/min | 0.00028 | 0.00039 | camera period (not flagged) |  |  | - | confound |
| mice | NESS | B_stage1 | boutrate | 1 | #32 | +7.57 bouts/min | 0.00032 | 0.00039 | camera period (not flagged) | kept |  | - | duplicate |
| mice | NES | B_stage2 | boutrate | 1 | #8 | +4.31 bouts/min | 2.9e-05 | 0.00039 | camera period (not flagged) |  | 0.985 | - | confound |
| mice | NES | B_stage2 | boutrate | 2 | #17 | -8.17 bouts/min | 0.00013 | 0.00039 | camera period (not flagged) |  |  | - | confound |
| mice | NESS | B_stage2 | boutrate | 1 | #8 | +4.31 bouts/min | 3.5e-06 | 0.00039 | camera period (not flagged) | kept | 0.985 | - | duplicate |
| mice | NESS | B_stage2 | meanactivation | 1 | #29 | -0.237 code units | 0.00012 | 0.00039 | camera period (not flagged) | kept |  | - | confound |
| mice | NES | B_stage3 | meanactivation | 1 | #26 | +0.994 code units | 5.4e-05 | 0.00039 | camera period (not flagged) |  | 0.427 | - | confound |
| mice | NESS | B_stage3 | meanactivation | 1 | #26 | +0.994 code units | 0.00018 | 0.00039 | camera period (not flagged) | kept | 0.427 | - | duplicate |
| mice | NES | B_stage5 | boutrate | 1 | #8 | +3.87 bouts/min | 0.00023 | 0.00039 | camera period (not flagged) |  | 0.985 | - | confound |
| mice | NES | B_stage5 | meanactivation | 1 | #119 | +1.1 code units | 9.4e-05 | 0.00039 | camera period (not flagged) |  | 0.799 | - | confound |
| mice | NES | B_stage5 | xlatencyx | 1 | #120 | +249 s | 4.1e-05 | 0.00039 | camera period (not flagged) | ; cens het 12/36, wt 2/36 | 0.761 | - | uninterpretable |
| mice | NESS | B_stage5 | boutrate | 1 | #8 | +3.87 bouts/min | 0.00029 | 0.00039 | camera period (not flagged) | kept | 0.985 | - | duplicate |
| mice | NESS | B_stage5 | meanactivation | 1 | #119 | +1.1 code units | 0.00036 | 0.00039 | camera period (not flagged) | kept | 0.799 | - | duplicate |
| mice | NES | B_stage6 | boutrate | 1 | #122 | +3.05 bouts/min | 1.2e-05 | 0.00039 | camera period (not flagged) |  | 0.790 | - | confound |
| mice | NES | B_stage6 | meanactivation | 1 | #122 | +1.88 code units | 3.1e-07 | 0.00039 | camera period (not flagged) |  | 0.790 | - | duplicate |
| mice | NES | B_stage6 | xlatencyx | 1 | #120 | +226 s | 0.00037 | 0.00039 | camera period (not flagged) | ; cens het 6/36, wt 1/36 | 0.761 | - | uninterpretable |
| mice | NESS | B_stage6 | meanactivation | 1 | #80 | -1.37 code units | 0.0002 | 0.00039 | camera period (not flagged) | kept | 0.447 | - | confound |
