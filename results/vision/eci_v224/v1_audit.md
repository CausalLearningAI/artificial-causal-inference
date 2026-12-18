# v1 audit: did the v1 rows on the public do-pilot page change? (2026-12-18)

Read-only audit. Frozen reference = published page v64 (commit ac869d6, 2026-10-22). Pages v65 to v70 (12-16/12-17, commits f74e154, f4ac89e, eddc2d3) carry byte-identical v1 data files (same file names fg448alv37_r_*, antsfg_r_*, frogsfg_r_*; md5 of the copies in results/vision/eci_atlas_v2f equals eci_atlas_v37). Current = v76 (commit 0f001ce).

Method: the v1 discovery rows are not inline in index.html. index.html holds `const ALL` (list of models, `rfiles` per model) and each model's rows sit in assets/data/*_r_<outcome>.json (not tracked in git). I read the files each snapshot points to, from the build dirs results/vision/eci_atlas_v37 (frozen, v64 to v70), eci_atlas_v220 (published as v72) and eci_atlas_v223 (published as v76; v74 reads the same file names, v76's data equals v222/v223 builds). A row = (model, method, readout, contrast, budget, round, neuron, tau, p). Contrast = analysis id, budget = 128/256, readout = bout rate / mean activation / latency. A row is 'unchanged' if the same neuron is in the same cell with the same tau and p (1e-6 relative); 'changed' = same neuron in the same cell but tau, p or round differ; removed/added otherwise.
Counts below are rows in the data files. They do NOT reproduce the earlier quoted '197 to 182 NES' and '68 to 8 NESS' (those came from another counting rule I could not locate; likely they pool v1 and v2 or count differently). Direction and cause agree.

## Answer in short

1. Yes, the v1 numbers on the page changed, in two published steps: v72 (2026-12-17 15:35, v2.20) and v74/v76 (2026-12-18, v2.22/v2.23). Until v70 they were byte-identical to the 2026-10-22 page.
2. The v1 model did not change. SAE checkpoints are untouched since training (mice dataset/mice/v1/eci/sae/matryoshka_btk_1024_k16_fg448al_s0/sae.pt, mtime 2026-10-02 17:45, sha256 db0556a4...a71a6; ants dataset/ants/eci/sae/matryoshka_btk_1024_k16_antsfg_s0/sae.pt mtime 2026-09-30, sha256 e549efac...3597f; frogs dataset/frogs/eci/sae/matryoshka_btk_1024_k16_frogsfg_s0/sae.pt mtime 2026-10-03, sha256 117bc1a8...acf1f). The v2.20 rerun symlinks the original per-video caches (video_summaries_*.npz, latency.npz, bout_*.npz, all mtime 2026-10-02) and reads the same codes. No older hash exists on disk to compare against, so this rests on mtimes plus no writer after them; nothing in git or the scripts retrains v1.
3. What changed is the statistics layer on top of the same codes: (a) the NES pick rule, (b) the NES code version, (c) the window for mice habituation, (d) page rules that hide rows. Round-1 t-statistics are identical to the published ones (v2.20 summary: max |t diff| 0.0 over 67k to 141k tests per run); picks differ because the rule orders neurons differently.
4. Restoring frozen v1 is cheap: no rerun. Point the v1 rfiles back to the v37 files (fg448alv37_*, antsfg_*, frogsfg_*, fg448aldines_*, antsfgdines_*, frogsfgdines_*, all still on disk in results/vision/eci_atlas_v37/site/assets/data) and drop the v220/v222 hiding rules for v1 (R1 to R4, R7 in scripts/eci/v2/v222_prereg.md). Their clips and per-video values: v1 clips for the 20 mice neurons first picked under the p rule do not exist, but the frozen rows need only the old clips, which are in the v37 asset set. Option B (keep fixes, label them) is described at the end.

## Counts: frozen v1 (v64) vs current (v76), main contrasts (all-animals analyses)

| domain | method | rows frozen | rows v76 | unchanged | same neuron, numbers changed | removed | added |
|---|---|---|---|---|---|---|---|
| mice | NES | 120 | 53 | 13 | 7 | 100 | 33 |
| mice | NESS | 27 | 19 | 19 | 0 | 8 | 0 |
| ants | NES | 41 | 20 | 2 | 3 | 36 | 15 |
| ants | NESS | 14 | 6 | 6 | 0 | 8 | 0 |
| frogs | NES | 14 | 4 | 0 | 0 | 14 | 4 |
| frogs | NESS | 0 | 0 | 0 | 0 | 0 | 0 |

Mice NES subgroup analyses (sex / line subsets, not on the default view): frozen 332, v76 295, unchanged 56, changed 25, removed 251, added 214. Row list: v1_audit_subsets.csv.

In round-1 terms (first pick of each cell): mice 66 cells had a pick frozen; 52 in v76; of the 50 cells in both, 16 keep the same first neuron. Ants: 23 cells frozen, 17 in v76, 2 keep the same first neuron. Frogs: 6 and 4, 0 keep it.

## Step by step (which publish changed what)

| step | domain | method | rows before | rows after | unchanged | changed | removed | added |
|---|---|---|---|---|---|---|---|---|
| v72 (v2.20) | mice | NES | 120 | 69 | 25 | 6 | 89 | 38 |
| v72 (v2.20) | mice | NESS | 27 | 27 | 27 | 0 | 0 | 0 |
| v72 (v2.20) | ants | NES | 41 | 30 | 9 | 4 | 28 | 17 |
| v72 (v2.20) | ants | NESS | 14 | 14 | 14 | 0 | 0 | 0 |
| v72 (v2.20) | frogs | NES | 14 | 6 | 2 | 0 | 12 | 4 |
| v74/v76 (v2.22, v2.23) | mice | NES | 69 | 53 | 32 | 9 | 28 | 12 |
| v74/v76 (v2.22, v2.23) | mice | NESS | 27 | 19 | 19 | 0 | 8 | 0 |
| v74/v76 (v2.22, v2.23) | ants | NES | 30 | 20 | 20 | 0 | 10 | 0 |
| v74/v76 (v2.22, v2.23) | ants | NESS | 14 | 6 | 6 | 0 | 8 | 0 |
| v74/v76 (v2.22, v2.23) | frogs | NES | 6 | 4 | 4 | 0 | 2 | 0 |

## Causes

- **C1. NES pick rule, largest |tau| to smallest p (commit 65afff3, v2.20, PI-approved 2026-12-17; env ATLAS_V1_NES in scripts/eci/build_atlas_v37.py, runner scripts/eci/v2/v220_nes.sh with `--select p`).** This is the main cause. v72 replaced every v1 NES file (fg448alv37 -> fg448alv220, antsfg -> antsfgv220, frogsfg -> frogsfgv220). Frozen to v72 on mice NES (window unchanged: the v220 build relabelled the old whole-30-min habituation rows to the page window): 66 cells have a first pick in both versions and only 26 keep the same neuron (of the window-affected cells only 5 of 28, of the others 21 of 38). Ants: 7 of 23. Frogs: 2 of 6. The v2.20 summary says the published rows were also made by NES code from before the 2026-10-04 overlap fix, so code version and pick rule are confounded here; the audit did not rerun the |tau| rule on current code to separate them (v2.20 K3 did that for mice mean activation: #49 picked 7/8 published, 5/8 current code |tau|, no neuron over 2/8 under p).
- **C2. Mice habituation window (v2.22 rule R4, env ATLAS_V1_WINDOW=full).** v1 mice NES rows for transitions 1to2, 4to5 and stages 1, 4 moved from the whole 30 min to the last 15 min. From v72 to v76, window-affected cells keep the first neuron in 10 of 20 cells; the others (30 of 30) are untouched. Example: A_wt_1to2, mean activation, budget 256: frozen #49, v72 #225, v76 #169. B_stage4 mean activation 256 had no pick frozen and now shows #70.
- **C3. Hiding rules on v1 rows (v2.22 R1 activity floor, R2 later-round picks must pass Bonferroni on their own, R3 NESS undetermined rows, R7 latency with more than half censored and pooled ants contrast removed).** Removed from v72 to v76: mice NES 28 removed/12 added/9 changed, ants NES 10 removed (8 on the pooled v3_2_vs_6_8, 2 others: v3_2_vs_8 bout rate #37 and infested_vs_healthy_t2 bout rate), frogs NES 2 removed (FoxP1_vs_WT latency). R2 hides round >= 2 picks (e.g. A_wt_2to3 mean activation 256 had picks #123, #49, #53, #48, now only #232). R7 removed the pooled ants contrast v3_2_vs_6_8 (7 NES rows and 7 NESS rows frozen); this pooled contrast violates the project rule that t=2 vs 6 and t=2 vs 8 are never pooled.
- **C4. NESS hidden, not recomputed (v2.22 R3/R4/R8).** The v1 NESS numbers are the very same rows (all 27 mice, 14 ants, 0 frogs unchanged between frozen and v72; the files are the same). From v74 the page hides: mice NESS 8 rows (B_stage1 and B_stage4, whole-30-min only, so no last-15-min equivalent: R4; plus the latency row of B_stage1), and ants NESS 8 rows (7 of the pooled v3_2_vs_6_8 contrast, R7, plus latency #249 on v3_2_vs_8 at 256, R7 censoring or R3 undetermined; not separated here). NESS is also blocked on paired transitions (R8). No NESS number was altered; 8 + 8 rows were hidden.
- **C5. Latency cells.** Latency NES files were rebuilt under the p rule like the other readouts (C1). Frozen ants/frogs latency came from antsfg_x.json / frogsfg_x.json (these also hold other outcomes, which I excluded here); current rows come from the v220 files.

Net: the v1 numbers that changed are NES rows (rule + code + window + hiding) and the hiding of NESS rows. Nothing in the v1 dictionary or its per-video codes changed.

## Most visible changed rows (budget 256 unless stated)

| model, readout, contrast | frozen v1 (v64) | v72 (v2.20, p rule) | v76 (current) | cause |
|---|---|---|---|---|
| mice NES, mean activation, wt 1to2 | #49 (p 6e-9), then #11, #93 | #225 (p 2e-13) | #169 (p 3e-16) | C1 then C2, C3 |
| mice NES, mean activation, het 4to5 | #123 (p 3e-12) | #176 (p 3e-15) | #176 | C1 |
| mice NES, mean activation, wt 2to3 | #123, #49, #53, #48 | #232 | #232 | C1 (rounds >= 2 gone) |
| mice NES, bout rate, het 1to2 | #223 then #83 | #48 | #53 (p 3e-15) | C1 then C2 |
| mice NES, mean activation, stage 1 | #84 | #177 | #216 | C1 then C2 |
| mice NES, mean activation, stage 4 | none | none | #70 | C2 |
| mice NESS, mean activation, stage 1 | #163 (p 2e-6) | same | hidden | C4 (R4, R8) |
| mice NESS, bout rate, stage 1 | #164 | same | hidden | C4 |
| ants NES, v3 2 vs 6_8 (pooled), mean activation | #80 (128), #113 (256) | #113 (both budgets) | removed | C1 then C3 (R7) |
| ants NESS, mean act., v3 2 vs 8 | #240, #133 | same | same | unchanged |

(Contrast ids: A_wt_1to2 = wild type, odour onset 1 to 2; B_stageN = het vs wt within phase N.)

## Restoring the frozen v1 page

Option A, restore exactly (recommended for the PI's request): v1 rows revert to the v37 files for all six v1 entries (NES and NESS x mice, ants, frogs), with no hiding rules applied to v1 (R1 to R4, R7). Cost: a rebuild of the explorer with ATLAS_V1_NES unset and ATLAS_V1_WINDOW unset, and no v220/v222 rule layers on `online` entries; the v37 data and v1 clips are on disk (results/vision/eci_atlas_v37, asset_map). No model rerun and no new compute. Side effects: it brings back the known issues the later rounds fixed (the |tau| rule, old NES code, whole-30-min mice habituation, ants pooled 6_8 contrast, later-round conditional picks). These would need a visible note on the page. v1 NESS rows come back for stages 1 and 4 and for the ants pooled contrast.

Option B, keep correctness fixes and label them: keep (i) deletion of the pooled ants 6_8 contrast, (ii) the paired-transition NESS block, (iii) the Bonferroni hide of later-round picks (R2), the activity floor (R1), but show them as a clearly labelled 'v1 as originally published' toggle plus a 'v1 revised (p rule, last 15 min)' view. The published numbers stay one click away and the page states which rows changed and why. Option B needs a second v1 entry per domain and about the same rebuild.

## Appendix: full row diff, main contrasts, frozen v1 (v64) vs v76

Format: row = readout / contrast / budget / round / neuron / tau / p. 'changed' lists frozen then v76.

### mice NES (140 differing rows)

| change | readout | contrast | budget | frozen | v76 |
|---|---|---|---|---|---|
| added | bout rate | A_het_1to2 | 128 |  | #53 r1 tau=13.79 p=3.4e-15 |
| removed | bout rate | A_het_1to2 | 128 | #40 r1 tau=10.49 p=1.9e-10 |  |
| removed | bout rate | A_het_1to2 | 128 | #49 r2 tau=9.836 p=2.2e-07 |  |
| added | bout rate | A_het_1to2 | 256 |  | #53 r1 tau=13.79 p=3.4e-15 |
| removed | bout rate | A_het_1to2 | 256 | #223 r1 tau=10.86 p=1.1e-12 |  |
| removed | bout rate | A_het_1to2 | 256 | #83 r2 tau=12.28 p=4e-07 |  |
| removed | bout rate | A_het_2to3 | 128 | #49 r2 tau=-12.84 p=5.7e-06 |  |
| added | bout rate | A_het_2to3 | 256 |  | #223 r1 tau=-14.22 p=1.5e-17 |
| removed | bout rate | A_het_2to3 | 256 | #150 r1 tau=-16.14 p=8.8e-16 |  |
| removed | bout rate | A_het_2to3 | 256 | #3 r2 tau=4.569 p=0.0001 |  |
| changed | bout rate | A_het_4to5 | 128 | #71 r1 tau=10.82 p=1.4e-15 | #71 r1 tau=12.15 p=7.1e-17 |
| added | bout rate | A_het_4to5 | 256 |  | #225 r1 tau=10.04 p=2.8e-18 |
| removed | bout rate | A_het_4to5 | 256 | #71 r1 tau=10.82 p=1.4e-15 |  |
| added | bout rate | A_het_5to6 | 128 |  | #53 r1 tau=-5.713 p=1.9e-09 |
| removed | bout rate | A_het_5to6 | 128 | #17 r1 tau=-6.331 p=9.8e-07 |  |
| removed | bout rate | A_het_5to6 | 128 | #49 r2 tau=-5.302 p=1e-06 |  |
| changed | bout rate | A_wt_1to2 | 128 | #49 r2 tau=7.817 p=2.9e-06 | #49 r1 tau=8.5 p=4.2e-17 |
| removed | bout rate | A_wt_1to2 | 128 | #53 r1 tau=11.05 p=9.5e-14 |  |
| changed | bout rate | A_wt_1to2 | 256 | #49 r3 tau=7.453 p=3.3e-05 | #49 r1 tau=8.5 p=4.2e-17 |
| removed | bout rate | A_wt_1to2 | 256 | #169 r1 tau=11.93 p=8.3e-12 |  |
| removed | bout rate | A_wt_1to2 | 256 | #234 r2 tau=10.77 p=3.2e-06 |  |
| added | bout rate | A_wt_2to3 | 128 |  | #60 r1 tau=-13.48 p=1.2e-18 |
| removed | bout rate | A_wt_2to3 | 128 | #17 r1 tau=-17.44 p=8.1e-18 |  |
| removed | bout rate | A_wt_2to3 | 128 | #49 r2 tau=-11.37 p=6.9e-07 |  |
| added | bout rate | A_wt_2to3 | 256 |  | #150 r1 tau=-14.58 p=8.1e-19 |
| removed | bout rate | A_wt_2to3 | 256 | #17 r1 tau=-17.44 p=8.1e-18 |  |
| removed | bout rate | A_wt_2to3 | 256 | #234 r2 tau=-17.79 p=2e-06 |  |
| removed | bout rate | A_wt_2to3 | 256 | #223 r3 tau=-17.6 p=1.3e-05 |  |
| added | bout rate | A_wt_4to5 | 128 |  | #95 r1 tau=7.657 p=1.8e-17 |
| removed | bout rate | A_wt_4to5 | 128 | #17 r1 tau=9.356 p=1.8e-11 |  |
| removed | bout rate | A_wt_4to5 | 128 | #49 r2 tau=5.448 p=2.5e-06 |  |
| added | bout rate | A_wt_4to5 | 256 |  | #244 r1 tau=10.31 p=2e-20 |
| removed | bout rate | A_wt_4to5 | 256 | #17 r1 tau=9.356 p=1.8e-11 |  |
| removed | bout rate | A_wt_4to5 | 256 | #143 r2 tau=7.385 p=4.4e-07 |  |
| removed | bout rate | A_wt_4to5 | 256 | #124 r3 tau=6.761 p=8.1e-05 |  |
| changed | bout rate | A_wt_5to6 | 128 | #79 r2 tau=-5.621 p=6.1e-09 | #79 r1 tau=-4.35 p=1e-10 |
| removed | bout rate | A_wt_5to6 | 128 | #17 r1 tau=-6.676 p=3.1e-08 |  |
| removed | bout rate | A_wt_5to6 | 256 | #2 r2 tau=-6.668 p=6.6e-06 |  |
| removed | bout rate | B_stage1 | 128 | #97 r1 tau=6.276 p=0.00012 |  |
| added | bout rate | B_stage1 | 256 |  | #216 r1 tau=3.772 p=3.1e-05 |
| removed | bout rate | B_stage1 | 256 | #177 r1 tau=8.564 p=6.4e-05 |  |
| added | bout rate | B_stage2 | 256 |  | #177 r1 tau=8.252 p=3.6e-05 |
| removed | bout rate | B_stage2 | 256 | #183 r1 tau=-10.16 p=5.5e-05 |  |
| removed | bout rate | B_stage3 | 128 | #46 r2 tau=-3.778 p=0.00033 |  |
| removed | bout rate | B_stage3 | 256 | #124 r2 tau=-4.031 p=5.6e-05 |  |
| removed | bout rate | B_stage3 | 256 | #209 r3 tau=-6.911 p=8.4e-05 |  |
| added | bout rate | B_stage6 | 256 |  | #38 r1 tau=2.33 p=2e-05 |
| removed | bout rate | B_stage6 | 256 | #164 r1 tau=4.141 p=0.00018 |  |
| removed | latency | A_het_1to2 | 128 | #105 r1 tau=284.1 p=0.00019 |  |
| removed | latency | A_het_1to2 | 128 | #46 r2 tau=261 p=0.00019 |  |
| removed | latency | A_het_1to2 | 256 | #173 r1 tau=390.7 p=2e-06 |  |
| removed | latency | A_het_1to2 | 256 | #57 r2 tau=-21.63 p=0.00011 |  |
| removed | latency | A_het_2to3 | 128 | #49 r1 tau=856.8 p=1.5e-28 |  |
| removed | latency | A_het_2to3 | 256 | #49 r1 tau=856.8 p=1.5e-28 |  |
| removed | latency | A_het_4to5 | 128 | #118 r1 tau=419 p=1.9e-09 |  |
| removed | latency | A_het_4to5 | 256 | #118 r1 tau=419 p=1.9e-09 |  |
| removed | latency | A_het_5to6 | 128 | #49 r1 tau=817.3 p=3.6e-23 |  |
| removed | latency | A_het_5to6 | 128 | #69 r2 tau=441.6 p=1.3e-05 |  |
| removed | latency | A_het_5to6 | 256 | #49 r1 tau=817.3 p=3.6e-23 |  |
| removed | latency | A_het_5to6 | 256 | #69 r2 tau=441.6 p=1.3e-05 |  |
| removed | latency | A_het_5to6 | 256 | #184 r3 tau=779.4 p=6.2e-05 |  |
| removed | latency | A_wt_1to2 | 128 | #46 r1 tau=226.6 p=9.2e-06 |  |
| removed | latency | A_wt_1to2 | 128 | #22 r2 tau=279.7 p=0.00015 |  |
| removed | latency | A_wt_1to2 | 128 | #53 r3 tau=-36.78 p=0.00012 |  |
| changed | latency | A_wt_1to2 | 256 | #173 r1 tau=351.1 p=1.2e-06 | #173 r1 tau=393.9 p=5.8e-09 |
| removed | latency | A_wt_1to2 | 256 | #46 r2 tau=292.3 p=4.7e-05 |  |
| removed | latency | A_wt_1to2 | 256 | #71 r3 tau=-38.77 p=3.6e-06 |  |
| removed | latency | A_wt_2to3 | 128 | #49 r1 tau=852.8 p=2e-35 |  |
| removed | latency | A_wt_2to3 | 256 | #49 r1 tau=852.8 p=2e-35 |  |
| removed | latency | A_wt_2to3 | 256 | #171 r2 tau=-768.1 p=6.4e-07 |  |
| removed | latency | A_wt_2to3 | 256 | #83 r3 tau=1709 p=5.9e-06 |  |
| removed | latency | A_wt_4to5 | 128 | #49 r1 tau=-352.9 p=0.00017 |  |
| removed | latency | A_wt_4to5 | 128 | #19 r2 tau=380.2 p=0.00025 |  |
| removed | latency | A_wt_4to5 | 256 | #49 r1 tau=-352.9 p=0.00017 |  |
| removed | latency | A_wt_4to5 | 256 | #28 r2 tau=367 p=9.5e-06 |  |
| removed | latency | A_wt_5to6 | 128 | #49 r1 tau=816.5 p=1.9e-23 |  |
| removed | latency | A_wt_5to6 | 256 | #49 r1 tau=816.5 p=1.9e-23 |  |
| removed | latency | A_wt_5to6 | 256 | #209 r2 tau=422.3 p=0.00011 |  |
| added | mean activation | A_het_1to2 | 128 |  | #53 r1 tau=2.51 p=5.9e-15 |
| removed | mean activation | A_het_1to2 | 128 | #49 r1 tau=5.105 p=8.6e-11 |  |
| removed | mean activation | A_het_1to2 | 128 | #82 r2 tau=2.978 p=2.3e-05 |  |
| added | mean activation | A_het_1to2 | 256 |  | #169 r1 tau=1.808 p=6.6e-16 |
| removed | mean activation | A_het_1to2 | 256 | #49 r1 tau=5.105 p=8.6e-11 |  |
| removed | mean activation | A_het_1to2 | 256 | #82 r2 tau=2.978 p=2.3e-05 |  |
| added | mean activation | A_het_2to3 | 128 |  | #53 r1 tau=-3.114 p=4e-13 |
| removed | mean activation | A_het_2to3 | 128 | #49 r1 tau=-6.123 p=8.7e-12 |  |
| removed | mean activation | A_het_2to3 | 128 | #7 r2 tau=2.718 p=0.0002 |  |
| added | mean activation | A_het_2to3 | 256 |  | #150 r1 tau=-1.515 p=1.1e-16 |
| removed | mean activation | A_het_2to3 | 256 | #49 r1 tau=-6.123 p=8.7e-12 |  |
| removed | mean activation | A_het_2to3 | 256 | #169 r2 tau=-2.211 p=1.8e-05 |  |
| added | mean activation | A_het_4to5 | 128 |  | #75 r1 tau=9.595 p=3.7e-15 |
| removed | mean activation | A_het_4to5 | 128 | #123 r1 tau=11.49 p=2.6e-12 |  |
| added | mean activation | A_het_4to5 | 256 |  | #176 r1 tau=1.3 p=8.2e-16 |
| removed | mean activation | A_het_4to5 | 256 | #123 r1 tau=11.49 p=2.6e-12 |  |
| removed | mean activation | A_het_5to6 | 128 | #79 r2 tau=-1.513 p=0.00022 |  |
| added | mean activation | A_het_5to6 | 256 |  | #234 r1 tau=-1.202 p=1.9e-10 |
| removed | mean activation | A_het_5to6 | 256 | #49 r1 tau=-3.714 p=1.2e-08 |  |
| removed | mean activation | A_het_5to6 | 256 | #225 r2 tau=-1.013 p=9.1e-05 |  |
| added | mean activation | A_wt_1to2 | 128 |  | #53 r1 tau=2.885 p=4.7e-12 |
| removed | mean activation | A_wt_1to2 | 128 | #49 r1 tau=4.26 p=6.2e-09 |  |
| removed | mean activation | A_wt_1to2 | 128 | #11 r2 tau=-4.413 p=7.1e-05 |  |
| removed | mean activation | A_wt_1to2 | 128 | #93 r3 tau=-4.928 p=0.00013 |  |
| added | mean activation | A_wt_1to2 | 256 |  | #169 r1 tau=2.236 p=3.3e-16 |
| removed | mean activation | A_wt_1to2 | 256 | #49 r1 tau=4.26 p=6.2e-09 |  |
| removed | mean activation | A_wt_1to2 | 256 | #11 r2 tau=-4.413 p=7.1e-05 |  |
| removed | mean activation | A_wt_1to2 | 256 | #93 r3 tau=-4.928 p=0.00013 |  |
| changed | mean activation | A_wt_2to3 | 128 | #53 r3 tau=-2.411 p=4.7e-05 | #53 r1 tau=-3.502 p=1.2e-17 |
| removed | mean activation | A_wt_2to3 | 128 | #123 r1 tau=-7.774 p=5.6e-12 |  |
| removed | mean activation | A_wt_2to3 | 128 | #49 r2 tau=-6.857 p=5.7e-05 |  |
| removed | mean activation | A_wt_2to3 | 128 | #48 r4 tau=2.817 p=6.3e-05 |  |
| added | mean activation | A_wt_2to3 | 256 |  | #232 r1 tau=-1.612 p=5.3e-18 |
| removed | mean activation | A_wt_2to3 | 256 | #123 r1 tau=-7.774 p=5.6e-12 |  |
| removed | mean activation | A_wt_2to3 | 256 | #49 r2 tau=-6.857 p=5.7e-05 |  |
| removed | mean activation | A_wt_2to3 | 256 | #53 r3 tau=-2.411 p=4.7e-05 |  |
| removed | mean activation | A_wt_2to3 | 256 | #48 r4 tau=2.817 p=6.3e-05 |  |
| added | mean activation | A_wt_4to5 | 128 |  | #75 r1 tau=10.12 p=3.1e-20 |
| removed | mean activation | A_wt_4to5 | 128 | #123 r1 tau=12.61 p=2.1e-15 |  |
| added | mean activation | A_wt_4to5 | 256 |  | #217 r1 tau=2.284 p=1.1e-20 |
| removed | mean activation | A_wt_4to5 | 256 | #123 r1 tau=12.61 p=2.1e-15 |  |
| removed | mean activation | A_wt_4to5 | 256 | #169 r2 tau=1.029 p=0.00012 |  |
| removed | mean activation | A_wt_4to5 | 256 | #49 r3 tau=6.235 p=4.9e-05 |  |
| added | mean activation | A_wt_5to6 | 128 |  | #53 r1 tau=-1.918 p=1e-08 |
| removed | mean activation | A_wt_5to6 | 128 | #123 r1 tau=-6.375 p=7.6e-08 |  |
| removed | mean activation | A_wt_5to6 | 128 | #49 r2 tau=-3.175 p=6.9e-05 |  |
| added | mean activation | A_wt_5to6 | 256 |  | #130 r1 tau=-1.26 p=3.7e-09 |
| added | mean activation | A_wt_5to6 | 256 |  | #225 r2 tau=-0.8478 p=5.3e-05 |
| removed | mean activation | A_wt_5to6 | 256 | #123 r1 tau=-6.375 p=7.6e-08 |  |
| removed | mean activation | A_wt_5to6 | 256 | #49 r2 tau=-3.175 p=6.9e-05 |  |
| removed | mean activation | A_wt_5to6 | 256 | #169 r3 tau=-1.003 p=8.2e-05 |  |
| changed | mean activation | B_stage1 | 128 | #84 r1 tau=-1.501 p=0.00015 | #84 r1 tau=-2.059 p=9.4e-05 |
| added | mean activation | B_stage1 | 256 |  | #216 r1 tau=0.5108 p=8.1e-05 |
| removed | mean activation | B_stage1 | 256 | #84 r1 tau=-1.501 p=0.00015 |  |
| added | mean activation | B_stage3 | 128 |  | #24 r1 tau=1.586 p=0.00022 |
| removed | mean activation | B_stage3 | 128 | #89 r1 tau=4.002 p=0.00031 |  |
| added | mean activation | B_stage4 | 128 |  | #70 r1 tau=1.153 p=0.00014 |
| added | mean activation | B_stage4 | 256 |  | #70 r1 tau=1.153 p=0.00014 |
| added | mean activation | B_stage6 | 128 |  | #38 r1 tau=1.637 p=1.3e-06 |
| removed | mean activation | B_stage6 | 128 | #89 r1 tau=5.109 p=3.6e-05 |  |
| added | mean activation | B_stage6 | 256 |  | #38 r1 tau=1.637 p=1.3e-06 |
| removed | mean activation | B_stage6 | 256 | #89 r1 tau=5.109 p=3.6e-05 |  |

### mice NESS (8 differing rows)

| change | readout | contrast | budget | frozen | v76 |
|---|---|---|---|---|---|
| removed | bout rate | B_stage1 | 128 | #97 r1 tau=6.276 p=3.3e-05 |  |
| removed | bout rate | B_stage1 | 128 | #124 r2 tau=-3.881 p=6.3e-05 |  |
| removed | bout rate | B_stage1 | 256 | #164 r1 tau=5.166 p=1.3e-06 |  |
| removed | latency | B_stage1 | 256 | #232 r1 tau=-10.37 p=0.00015 |  |
| removed | mean activation | B_stage1 | 128 | #84 r1 tau=-1.501 p=1.2e-05 |  |
| removed | mean activation | B_stage1 | 256 | #163 r1 tau=0.3026 p=1.5e-06 |  |
| removed | mean activation | B_stage4 | 128 | #70 r1 tau=0.9195 p=5e-05 |  |
| removed | mean activation | B_stage4 | 256 | #70 r1 tau=0.9195 p=5e-05 |  |

### ants NES (54 differing rows)

| change | readout | contrast | budget | frozen | v76 |
|---|---|---|---|---|---|
| added | bout rate | infested_vs_healthy_t2 | 128 |  | #107 r1 tau=4.858 p=1.1e-06 |
| removed | bout rate | infested_vs_healthy_t2 | 128 | #86 r1 tau=8.768 p=2.6e-05 |  |
| removed | bout rate | infested_vs_healthy_t2 | 128 | #62 r2 tau=3.771 p=4.2e-06 |  |
| removed | bout rate | infested_vs_healthy_t2 | 128 | #22 r3 tau=3.577 p=0.0002 |  |
| added | bout rate | infested_vs_healthy_t2 | 256 |  | #143 r1 tau=6.444 p=6.9e-07 |
| removed | bout rate | infested_vs_healthy_t2 | 256 | #86 r1 tau=8.768 p=2.6e-05 |  |
| removed | bout rate | infested_vs_healthy_t2 | 256 | #62 r2 tau=3.771 p=4.2e-06 |  |
| removed | bout rate | infested_vs_healthy_t2 | 256 | #22 r3 tau=3.577 p=0.0002 |  |
| added | bout rate | infested_vs_healthy_t2_6 | 128 |  | #45 r1 tau=9.163 p=4.7e-15 |
| removed | bout rate | infested_vs_healthy_t2_6 | 128 | #99 r1 tau=9.344 p=1.7e-09 |  |
| removed | bout rate | infested_vs_healthy_t2_6 | 128 | #2 r2 tau=5.055 p=2.4e-05 |  |
| removed | bout rate | infested_vs_healthy_t2_6 | 128 | #86 r3 tau=4.557 p=9.2e-05 |  |
| added | bout rate | infested_vs_healthy_t2_6 | 256 |  | #45 r1 tau=9.163 p=4.7e-15 |
| removed | bout rate | infested_vs_healthy_t2_6 | 256 | #99 r1 tau=9.344 p=1.7e-09 |  |
| removed | bout rate | infested_vs_healthy_t2_6 | 256 | #193 r2 tau=-11.32 p=6.6e-05 |  |
| removed | bout rate | infested_vs_healthy_t2_6 | 256 | #80 r3 tau=5.626 p=2.3e-06 |  |
| added | bout rate | infested_vs_healthy_t6 | 128 |  | #86 r1 tau=9.572 p=4.2e-10 |
| removed | bout rate | infested_vs_healthy_t6 | 128 | #99 r1 tau=11 p=8e-09 |  |
| removed | bout rate | infested_vs_healthy_t6 | 128 | #81 r2 tau=4.79 p=0.00017 |  |
| added | bout rate | infested_vs_healthy_t6 | 256 |  | #86 r1 tau=9.572 p=4.2e-10 |
| removed | bout rate | infested_vs_healthy_t6 | 256 | #99 r1 tau=11 p=8e-09 |  |
| removed | bout rate | infested_vs_healthy_t6 | 256 | #81 r2 tau=4.79 p=0.00017 |  |
| removed | bout rate | v3_2_vs_6_8 | 128 | #80 r1 tau=6.134 p=8e-06 |  |
| removed | bout rate | v3_2_vs_6_8 | 128 | #2 r2 tau=-3.589 p=0.0002 |  |
| removed | bout rate | v3_2_vs_6_8 | 256 | #80 r1 tau=6.134 p=8e-06 |  |
| removed | bout rate | v3_2_vs_8 | 128 | #37 r2 tau=4.76 p=4.4e-05 |  |
| added | bout rate | v3_2_vs_8 | 256 |  | #74 r1 tau=10.05 p=6.6e-08 |
| changed | bout rate | v3_2_vs_8 | 256 | #133 r2 tau=-4.272 p=8e-07 | #133 r2 tau=-3.797 p=1.4e-05 |
| removed | bout rate | v3_2_vs_8 | 256 | #240 r1 tau=10.82 p=3.1e-07 |  |
| removed | latency | v3_2_vs_6_8 | 128 | #40 r1 tau=70.35 p=5.9e-05 |  |
| removed | latency | v3_2_vs_6_8 | 256 | #40 r1 tau=70.35 p=5.9e-05 |  |
| added | mean activation | infested_vs_healthy_t2 | 128 |  | #50 r1 tau=1.254 p=1e-06 |
| removed | mean activation | infested_vs_healthy_t2 | 128 | #123 r1 tau=5.037 p=1.8e-05 |  |
| added | mean activation | infested_vs_healthy_t2 | 256 |  | #50 r1 tau=1.254 p=1e-06 |
| removed | mean activation | infested_vs_healthy_t2 | 256 | #123 r1 tau=5.037 p=1.8e-05 |  |
| added | mean activation | infested_vs_healthy_t2_6 | 128 |  | #126 r1 tau=2.411 p=5.4e-15 |
| removed | mean activation | infested_vs_healthy_t2_6 | 128 | #123 r1 tau=5.732 p=7.1e-12 |  |
| removed | mean activation | infested_vs_healthy_t2_6 | 128 | #86 r2 tau=1.426 p=0.00011 |  |
| added | mean activation | infested_vs_healthy_t2_6 | 256 |  | #126 r1 tau=2.411 p=5.4e-15 |
| removed | mean activation | infested_vs_healthy_t2_6 | 256 | #123 r1 tau=5.732 p=7.1e-12 |  |
| removed | mean activation | infested_vs_healthy_t2_6 | 256 | #86 r2 tau=1.426 p=0.00011 |  |
| added | mean activation | infested_vs_healthy_t6 | 128 |  | #126 r1 tau=2.736 p=2.8e-10 |
| removed | mean activation | infested_vs_healthy_t6 | 128 | #123 r1 tau=6.384 p=1.1e-07 |  |
| added | mean activation | infested_vs_healthy_t6 | 256 |  | #126 r1 tau=2.736 p=2.8e-10 |
| removed | mean activation | infested_vs_healthy_t6 | 256 | #123 r1 tau=6.384 p=1.1e-07 |  |
| removed | mean activation | v3_2_vs_6_8 | 128 | #80 r1 tau=1.093 p=0.00027 |  |
| removed | mean activation | v3_2_vs_6_8 | 256 | #113 r1 tau=-0.5861 p=9.1e-05 |  |
| added | mean activation | v3_2_vs_8 | 128 |  | #113 r1 tau=-0.8136 p=1.8e-06 |
| changed | mean activation | v3_2_vs_8 | 128 | #74 r1 tau=2.117 p=4.1e-06 | #74 r2 tau=1.87 p=0.00023 |
| removed | mean activation | v3_2_vs_8 | 128 | #37 r2 tau=0.841 p=1.1e-05 |  |
| added | mean activation | v3_2_vs_8 | 256 |  | #240 r1 tau=0.8703 p=6.9e-08 |
| changed | mean activation | v3_2_vs_8 | 256 | #133 r3 tau=-0.4366 p=0.00018 | #133 r2 tau=-0.5449 p=7.4e-07 |
| removed | mean activation | v3_2_vs_8 | 256 | #74 r1 tau=2.117 p=4.1e-06 |  |
| removed | mean activation | v3_2_vs_8 | 256 | #37 r2 tau=0.841 p=1.1e-05 |  |

### ants NESS (8 differing rows)

| change | readout | contrast | budget | frozen | v76 |
|---|---|---|---|---|---|
| removed | bout rate | v3_2_vs_6_8 | 128 | #80 r1 tau=6.134 p=1.9e-09 |  |
| removed | bout rate | v3_2_vs_6_8 | 256 | #80 r1 tau=6.134 p=1.9e-09 |  |
| removed | latency | v3_2_vs_6_8 | 128 | #40 r1 tau=70.35 p=3.8e-05 |  |
| removed | latency | v3_2_vs_6_8 | 256 | #40 r1 tau=70.35 p=3.8e-05 |  |
| removed | latency | v3_2_vs_6_8 | 256 | #192 r2 tau=38.53 p=3.8e-05 |  |
| removed | latency | v3_2_vs_8 | 256 | #249 r1 tau=-558.7 p=1.7e-05 |  |
| removed | mean activation | v3_2_vs_6_8 | 128 | #80 r1 tau=1.093 p=2.5e-06 |  |
| removed | mean activation | v3_2_vs_6_8 | 256 | #80 r1 tau=1.093 p=2.5e-06 |  |

### frogs NES (18 differing rows)

| change | readout | contrast | budget | frozen | v76 |
|---|---|---|---|---|---|
| added | bout rate | FoxP1_vs_WT | 128 |  | #19 r1 tau=-10.64 p=5.9e-06 |
| removed | bout rate | FoxP1_vs_WT | 128 | #99 r1 tau=-17.45 p=4.2e-05 |  |
| removed | bout rate | FoxP1_vs_WT | 128 | #87 r2 tau=34.2 p=3e-08 |  |
| removed | bout rate | FoxP1_vs_WT | 128 | #59 r3 tau=22.44 p=0.00024 |  |
| added | bout rate | FoxP1_vs_WT | 256 |  | #165 r1 tau=-4.328 p=4.3e-06 |
| removed | bout rate | FoxP1_vs_WT | 256 | #99 r1 tau=-17.45 p=4.2e-05 |  |
| removed | bout rate | FoxP1_vs_WT | 256 | #87 r2 tau=34.2 p=3e-08 |  |
| removed | latency | FoxP1_vs_WT | 128 | #5 r1 tau=-3167 p=3.4e-11 |  |
| removed | latency | FoxP1_vs_WT | 128 | #56 r2 tau=2647 p=8.1e-05 |  |
| removed | latency | FoxP1_vs_WT | 128 | #2 r3 tau=2455 p=8.3e-05 |  |
| removed | latency | FoxP1_vs_WT | 128 | #38 r4 tau=-9291 p=3.3e-08 |  |
| removed | latency | FoxP1_vs_WT | 256 | #5 r1 tau=-3167 p=3.4e-11 |  |
| removed | latency | FoxP1_vs_WT | 256 | #56 r2 tau=2647 p=8.1e-05 |  |
| removed | latency | FoxP1_vs_WT | 256 | #235 r3 tau=2621 p=1.9e-05 |  |
| added | mean activation | FoxP1_vs_WT | 128 |  | #5 r1 tau=6.329 p=2.8e-16 |
| removed | mean activation | FoxP1_vs_WT | 128 | #81 r1 tau=7.173 p=4.4e-10 |  |
| added | mean activation | FoxP1_vs_WT | 256 |  | #5 r1 tau=6.329 p=2.8e-16 |
| removed | mean activation | FoxP1_vs_WT | 256 | #81 r1 tau=7.173 p=4.4e-10 |  |
