# scripts/eci/v2 — index of the ECI v2 code (v2.0 to v2.12)

Written 2026-12-14. This folder holds every script of the ECI v2 search, version by version. Nothing was moved or
renamed: logs and pre-registrations quote these paths, so moving a file would break them.
The plain-English story of the search is in `docs/eci/v2_summary.md`. The dated decision log (what was pre-registered, what was
post hoc, what is still open) is `docs/eci/decisions.md`.

Status words used below:
- **canonical** — needed to reproduce the current v2 pipeline, or imported by a script that is (checked with a static
  import scan of this folder, 2026-12-14).
- **record** — a finished version's code. A LOG, pre-registration, results file or commit refers to it. Keep it so the
  numbers in that version's results stay reproducible.

## Canonical entry points (the current pipeline)

| stage | entry point | notes |
|---|---|---|
| token store (DINOv3-L/16 block 20, native resolution, 5 fps, mask v5) | `v21_store.py` (+ `v21_store.sh`) | config `configs/eci_v2/store_v21.json`; store on BeeGFS `eci_tokens/v2_full/<dom>/v2.1_m5/` |
| animal mask v5 (DINOv3 token probe) | `mask5_val.py` (lab domains), `mask5_bench.py`, `mask5_kpg.py`, `mask5_tune.py` (benchmarks) | pre-registrations `mask5_*prereg.md`; results `results/vision/eci_v2_0B/mask_approval_v3/` |
| SAE training, lab (PRED-contact, 4,096 latents, k 16) | `v29_train.py` (+ `v29_train.sh`) | training loop and SAE class live in `v27_train.py` (imports `v25_train.py`, `v21_train.py`, `v20.py`) |
| SAE training, public benchmarks | `v210_train.py`; temporal arms `v212_train.py` | wrappers `v210_gpu.sh`, `v212_gpu.sh`, `v212_gpu_stage.sh` |
| codes + lab scoring | `v29_eval.py`, `v29_sgap.py` (neuron pick), `v29_summary.py` | scoring core = `v25_eval.py` / `v22_core.py` / `v24_top3.py` |
| benchmark scoring + decision | `v210_bench.py`; `v212_bench.py` (`score`, `score512` = 512-latent cap + video-level agreement, `report`) | pre-registration `v212_prereg.md` incl. Amendment 1 |
| unit tests | `v212_test.py` (T1-T7), `v211_test.py` | results `results/vision/eci_v2_12/tests.json`, `eci_v2_11/tests.json` |
| sheets and alignment cards | `v28_sheets.py`, `v28_card.py`, `v29_card.py` | |
| NES on v2 codes | `v2nes_codes.py` (full-layout codes), `v2nes_nes.sh` (runs the v1 runners `scripts/eci/run_nes*.py`), `v2nes_elig.py`, `v2nes_tables.py` | log `results/vision/eci_v2_nes/LOG.md` |
| discoveries proposal (v2.12d) | `v212d_submit.sh`, `v212d_*.py` | NESS via `scripts/eci/atlas_v37_methods.py` / `src/eci/dines.py`; log `results/vision/eci_v212d/LOG.md` |
| draft atlas pages | `v2nes_page.py`, `v212d_page.py` | output `atlas/draft_v2_temporary/` (not published) |
| v2.0 rollout library (still imported) | `run.py`, `tools.py`, `v20.py`, `v20_gate.py`, `v20_eval.py`, `v20_prox.py`, `v20_bench_store.py` | library code in `src/eci/v2/` |

Current candidate dictionaries: mice v2.9 `PREDk16_s2901` (nose-nose #3461, nose-tail #1780); ants v2.7 `PREDk_s2703`
(grooming-to-focal #33); frogs v2.10 `PREDk16_s3001` (from `results/vision/eci_v2_nes/LOG.md`, `eci_v212d/LOG.md`).

## Version index

One line per version. Numbers are copied from the LOG / results file named in the "results" column.

| version (dates) | question | key scripts | results | outcome | status |
|---|---|---|---|---|---|
| v2.0 (Oct 20-29) | DINOv3-L native-resolution tokens + thin-part mask N2 + 2,048-latent SAE: does it beat v1 per label? | `run.py`, `tools.py`, `v20.py`, `v20_gate.py`, `v20_eval.py`, `freeze.py`, `confirm.py`, `crim13/run.py`, `pair/pair.py`, `v20_*.py` | `results/vision/eci_v2/`, `eci_v2_0B/gate/gate.md` | frozen as v2.0 on 2026-10-25 (`configs/eci_v2/representation.json`); gate passes mice 4/4 cells, ants mostly fails (e.g. ants v2 grooming-any AUROC 0.911 v1 vs 0.868 v2) | library canonical, rest record |
| masks (Oct 27-31) | a cheap animal mask without SAM at inference | `mask3_*`, `mask4_*`, `mask5_*` | `eci_v2_0B/mask_approval{,_v2,_v3}/` | mask v5 = logistic probe on DINOv3-L block-20 tokens, trained on SAM masks offline; on the extended (post hoc) setting mice and frogs pass, ants fail the pre-registered rule (background 2.6 vs 0.8 tokens/frame vs the old N2 mask); approved by the user 2026-10-30 (from notes) | mask5 canonical, mask3/4 imported by mask5 |
| v2.1 (Oct 30-Nov 3) | full token store with mask v5; four input arms (static S, motion V / W, ...) vs v1 | `v21_store.py`, `v21_train.py`, `v21_ladder.py`, `v21_freeze.py`, `v21_*` | `eci_v2_1/wrapup.md`, `report.md` | mice mean AUROC 0.674 (v1) -> 0.812 (V); ants not better than v1 on any step; freeze not signed off | store + train + ladder canonical (imported), rest record |
| v2.2 (Nov 4) | separate nose-nose and nose-tail neurons with selection rules / readouts | `v22_core.py`, `v22_eval.py`, `v22_full.py`, `v22_*` | `eci_v2_2/LOG.md` | no pre-registered variant adopted (all fail on nose-nose AUROC) | core canonical (imported), rest record |
| v2.3 (Nov 4) | train on ALL tokens (Vall) | `v23_train.py`, `v23_ants.py`, `v23_*` | `eci_v2_3/LOG.md` | not adopted: nose-nose AUROC -0.036 [-0.069, -0.004] vs V; more data did not help | train/ants canonical (imported), rest record |
| v2.4 (Nov 4) | 2x2 / 4x4 pooled tokens + weighted motion; new metric precision@top3/video | `v24_train.py`, `v24_pool.py`, `v24_top3.py`, `v24_*` | `eci_v2_4/LOG.md` | no arm adopted; weighted motion hurts (nose-tail precision@top3/video -0.069); 4x4 pooling bad everywhere | train/pool/top3 canonical (imported), rest record |
| v2.5 (Nov 5) | native-resolution temporal context (+-0.4 s motion arms), wide 4,096-latent static N0w | `v25_train.py`, `v25_eval.py`, `v25_*` | `eci_v2_5/LOG.md`, `tables.md` | no arm passes; every motion arm below static on ants AUROC (W1 -0.075, Wh -0.024, C1 -0.030); N0w best post hoc | train/eval/sheet canonical (imported), rest record |
| v2.6 (Nov 5-6) | static input, time only in the loss: PRED (2nd decoder predicts x_{t+2}) | `v26_train.py`, `v26_eval.py`, `v26_*` | `eci_v2_6/LOG.md`, `tables.md` | PRED passes the temporal test: nose-tail precision@top3/video +0.277 [+0.161, +0.376] vs static; nose-nose weak (0.164 vs V 0.272); N0w did not replicate (nose-nose AUROC 0.773 vs 0.822) | train/eval canonical (imported), rest record |
| v2.7 (Nov 8-23) | confirm PRED on fresh seeds + "emergence" arms incl. PRED-contact (PREDk) | `v27_train.py`, `v27_eval.py`, `v27_*` | `eci_v2_7/LOG.md` | PRED not confirmed; no deploy pick by the pre-registered rule | train/eval canonical (imported), rest record |
| v2.8 (Nov 24-25, post hoc) | per-dictionary audit, "sgap" pick (AP on annotator SG pools), sheets, cards, random splits | `v28_audit_neurons.py`, `v28_sheets.py`, `v28_card.py`, `v28_split_*` | commits 42d36f4, 2f981fd, 16a94ac | candidate PREDk s2703: nose-nose AP 0.040 (v1) -> 0.230, nose-tail AP 0.047 -> 0.206 | sheets/card/audit canonical (imported), rest record |
| v2.9 (Nov 25) | confirm sgap on 6 fresh PREDk seeds; sparsity k 8 / 16 / 32 | `v29_train.py`, `v29_eval.py`, `v29_sgap.py`, `v29_summary.py`, `v29_*` | `eci_v2_9/LOG.md`, `tables.md` | 1 of 6 fresh k 16 dictionaries accepted (s2901); rule picks k 8 (PREDk8_s2901), but PREDk16_s2901 has the best SG AP sum (0.401) | canonical (current lab training / scoring) |
| v2nes (Nov 26-Dec 1) | rerun the v1 atlas NES with v2 dictionaries | `v2nes_*` | `eci_v2_nes/LOG.md`, `tables.md` | v2 nose-nose #3461 does not follow the human social-odour phase effects; v1 #611 does (4/4 signs) | canonical |
| v2.10 (Dec 1) | PREDk16 vs recipe V on public benchmarks (CalMS21, MABe22 mice, CRIM13) | `v210_train.py`, `v210_bench.py`, `v210_*` | `eci_v2_10/LOG.md`, `tables.md` | at least as good on CalMS21 3/3 and CRIM13 11/11 behaviours; MABe22 4/5 ("approaches" fails AP and precision@top3/video) | canonical (benchmark path) |
| v2.11 (Dec 1-, running) | seed stability with identifiable SAEs (iSAE, Nelson et al.) | `v211_*` | `eci_v2_11/` (only tests / counts so far) | toy test T7 did not meet its expectation; lab chain resumed 2026-12-14, jobs pending | canonical (in use) |
| v2.12 (Dec 14, running) | temporal arms on public benchmarks: bidirectional PRED, temporal contrastive (3 strengths), readout pooling | `v212_train.py`, `v212_bench.py`, `v212_test.py`, `v212_*.sh` | `eci_v2_12/` (tests T1-T7 pass; scores pending) | pre-registered rule + Amendment 1 (512-latent cap, video-level agreement) | canonical (in use) |
| v2.12a (Dec 14, running) | audit: v1 vs v2 alignment by neuron budget; per-video phase summaries | `v212a_*` | `eci_v212a/` | no results yet | canonical (in use) |
| v2.12d (Dec 14) | discoveries proposal on the candidate dictionaries | `v212d_*` | `eci_v212d/LOG.md`, `proposal.md` | in progress (draft, not published) | canonical (in use) |

## Every other file in this folder

- `freeze.py`, `freeze.sh`, `confirm.py`, `confirm.sh`, `pair/`, `crim13/`, `sensitivity.py`, `discoveries.py`, `nes.sh`,
  `nes_mice.sh`, `nes_mice_dispatch.py`, `nes_v2_dispatch.py`, `chain.sh`, `run.sh`, `mice_v2_setup.*`,
  `frog_neuron_check.*`, `frogs_paper/`, `bimodality_raw.py`, `v3_2v8.sh`: the v2.0 rollout and checks before the
  v2.0 freeze (Oct 20-25). Record. `nes_mice_dispatch.py` and `nes.sh` are also referenced by
  `scripts/eci/build_atlas_v37.py`.
- `*_prereg.md`: pre-registrations of their versions. Record (never edit after results exist).
- `*_cpu.sh`, `*_gpu.sh`, `*_post.sh`, `*_submit*.sh`, `*_score_submit.sh`, `*_tags.sh`, `*_train.sh`: Slurm wrappers of
  their version. Record (they show how each result was launched).

## Other folders in scripts/eci (not v2.x, for orientation)

- v1 pipeline still used by the atlas and by v2 NES: `run_nes.py`, `run_nes_bouts.py`, `run_nes_latency.py` (+ `.sh`),
  `build_atlas_v37.py`, `atlas_v37_methods.py` (NESS), `build_explorer.py` + `explorer_template*.html`, `period_check.py`,
  `session_check.py`, `fg_*` and `train_sae_fg.*` (v1 tokens and SAEs), domain preparation (`ants_prepare.py`,
  `frogs_*`, `tadpole*`). Canonical for v1 / the published atlas.
- v1-era and v0 experiments, each with its own results folder: `v0/`, `v0_audit/`, `nnnt/`, `nnnt_analysis/`,
  `probe/`, `resolution/`, `temporal/`, `diag_r4bg/`, `v2_attr/`, `v2_behav/`, `v2_diag/`, `v2_eval/`, `v2_mask/`,
  `v2_mask2/`, `v2_prob/`, `v2_temporal/` and the loose experiment scripts (`rollout_*`, `contact_sae*`, `sae_levers*`,
  `quick_repr*`, `sparsity_test*`, `vjepa*`, `motion_t3.py`, ...). Record. Several are imported by v2 code
  (`v2_diag/diag.py`, `v2_prob/analysis.py`, `nnnt/r2.py`, `nnnt/r3.py`, `temporal/temporal.py`, `v2_mask2/validate.py`).

## Clean-up done on 2026-12-14

- Removed 15 stale `__pycache__` folders (111 untracked, git-ignored `.pyc` files, none newer than one day) under
  `scripts/eci/` (top level, `v0`, `v0_audit`, `nnnt`, `probe`, `resolution`, `temporal`, `diag_r4bg`, `v2_diag`,
  `v2_mask`, `v2_mask2`, `v2_behav`, `v2_eval`, `v2_temporal`, `v2/crim13`).
- Kept on purpose: `v2/__pycache__` and `v2_prob/__pycache__`. They hold numba compile caches that running jobs wrote
  today; deleting them while jobs run is not zero-risk. Delete them once the queue is empty.
- No other junk was found: no tracked `.pyc`, no backups (`*~`, `*.bak`, `*.orig`, `*.swp`), no empty files, no
  byte-identical duplicate files among the 450 tracked files of `scripts/eci/`.
- Syntax check (compile only, no execution, no `.pyc` written): 256 Python files compiled, 0 failures; `bash -n` on
  177 shell scripts, 0 failures.

## Removed files (approved by the user 2026-12-14, commit after ac8005e)

Method (2026-12-14): for every tracked file of `scripts/eci/` I searched its file name in all tracked text files of
`scripts/`, `src/`, `docs/`, `atlas/`, `configs/`, `tests/`, the LOG / pre-registration / table markdown files under
`results/vision/eci*`, and all commit messages; for Python files I also searched the module name in all Python and
shell code (imports). 76 of 450 files have zero hits. Most of those are Slurm wrappers or analysis scripts whose
output a commit recorded, so they are records and stay. The files below had zero hits AND produced no recorded
result AND were superseded or one-off helpers. Nothing imported them. They were deleted on 2026-12-14 after the
user approved; recover any of them with `git show <commit>^:<path>`.

| file | what it is | evidence |
|---|---|---|
| `scripts/eci/v2/v21_gpu100.sh` | prepared switch of the v2.1 store jobs to H100 | its own header says "NOT RUN"; 0 references |
| `scripts/eci/v2/heat_style_alpha.py` | demo of a single-colour heat-map style | 0 references; demo images only (commit 3a44527) |
| `scripts/eci/v2/heat_style_test.py` | demo comparing two heat-map styles | 0 references; demo only (commit e30f8bd) |
| `scripts/eci/v2/v24_stopper.sh` | helper that cancelled v2.4 training jobs once checkpoints existed | 0 references; one-off job helper |
| `scripts/eci/v2/v21_probecheck.py` | 18-line ad-hoc check of the mask v5 probe before the store | 0 references; no output file it writes is cited |
| `scripts/eci/v0/v0_domains_cpusmoke.sh` | CPU smoke test of `v0_domains.py` (outputs tagged `_smoke`) | 0 references |

Candidates I did NOT propose, and why: the other 70 zero-hit files are launch wrappers or analysis scripts of finished
versions (for example `v23_train.sh`, `v20_dynsae.py`, `v2_diag/p1_discovery.py`, `v2_eval/v2_identity.py`) whose
results were committed. Removing them would make those results harder to reproduce for very little space saved
(the whole of `scripts/eci/` is a few MB).
