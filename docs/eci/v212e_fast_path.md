# v2.12e: the fastest correct path to lab codes and lab training under slow BeeGFS (2026-12-14)

Goal: deliver ECI v2 by Wed 2026-12-16. The v2.12 decision (temporal arm vs the PREDk16 baseline) comes Tue ~01:00-04:00.
Storage facts: `docs/eci/storage_slowdown_2026-12-14.md` (one BeeGFS stream ~3 MB/s; 24 streams on 6 nodes 33.6 MB/s;
total throughput grows with the number of streams, each stream stays at ~1.4-3 MB/s).

## What has to be read
| set | NES videos | store bytes (one read) | frames |
|---|---|---|---|
| mice v1 | 432 | 1.451 TB | 2,592,000 |
| ants (training-rule videos) | 232 | 0.319 TB | 1,824,000 |
| frogs (juveniles + tadpoles) | 153 | 0.173 TB | 2,756,014 |

Reading is the only real cost. Encoding is cheap (2 x 1,024 x 4,096 FLOP per token per dictionary), so **all dictionaries
(3 seeds, any arms) are encoded from ONE read**, and CPU nodes (many, free) are enough.

## Lab codes: `scripts/eci/v2/v212e_codes.{py,sh}`, `v212e_submit_codes.sh`
- `plan`: the domain's NES videos split into N tasks of equal bytes (mice 24 tasks = 60.2-60.5 GB each).
- one array task per node (`defaultp`, 16 CPUs): copies its own videos from BeeGFS to `/localhome` with P streams
  (default 2; many nodes x few streams, see the storage note) while the encoder works through them as they arrive
  (`.staged` marker per video), then deletes each staged video.
- encoding = the reference loop, per domain, imported logic unchanged:
  mice / ants = `v25_train.cmd_codes` as used by `v2nes_codes.py` (frames 2..T-3 in 100-frame windows, token batches of
  32,768, edge frames copy the nearest frame); frogs = `v210_bench.cmd_codes` (every frame, 600-frame windows, batches of 65,536).
- written: only latents 0-511 of the per-frame max code (fp16) + n_fg per frame. Mice 2.65 GB per dictionary instead of
  21 GB. NES then runs on the existing runners with `CODES_ROOT=<v2_12e>/<dom>/nes_codes PREFIXES=128,256,512`
  (`scripts/eci/v2/v212d_nes.sh`); NES builds its per-video summaries (mean, bouts, latency) from these per-frame codes.
  Cost of this choice: no NES at the 2,048 / 4,096 levels (`CAP=4096` restores them, 8x more to write).
- `LATER=`: dictionaries that do not exist yet (e.g. the v2.12 winner still training on the lab data). The task keeps its
  staged videos, encodes the `SAE=` dictionaries at once, then waits for each `LATER` dictionary's `train.json` and
  encodes it from the local copy. **So the store read can start before the decision and before training ends.**
  If the baseline wins, `touch <v2_12e>/<dom>/sae/SKIP_LATER` ends the wait (the LATER layout jobs then fail harmlessly).
- `layout` (one small job per dictionary): shards -> the NES layout (`codes_max.npy`, `n_fg.npy`, `config.json`, `DONE`)
  under `/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_12e/<mice|ants|frogs|tadpoles>/nes_codes/v2tmp_<key>/`,
  built on `/localhome`, copied once.

## Lab training: `scripts/eci/v2/v212e_train.py`
- Training code = `v212_train.cmd_train`, imported and called unchanged; only the store root, the output roots
  (`eci_codes/v2_12e`, `results/vision/eci_v212e`) and, in subsample mode, the window list and the plan are patched.
- `stage --mode subsample --budget 16000000`: the first windows of the pass-0 window order (a uniform random sample of all
  windows of the domain) up to 16M M_t tokens (the v2 SAEs were first trained on ~16M tokens). Only the byte ranges those
  windows read are copied (sparse files, ~46 GB for mice), plus all index files (mice 4.5 GB). Training then makes as many
  passes over the subsample as the step count needs (the v2.10 multi-pass mechanism of the small benchmarks).
  Step count: the domain's own schedule by default (mice 120,000, ants 25,561, frogs 28,950); `--steps` overrides.
  **Decision for the user:** mice at 120,000 steps = 30 passes over 16M tokens and ~4 h of GPU; 25,561 steps would take ~50 min.
- `stage --mode identity --max_steps S` + `train --ref <history>`: stages exactly the windows the first S steps of the
  full-store schedule read and checks the history against an existing run (test: ants PREDk16 seed 2901 vs v2.9).

## Estimated wall time under today's storage (reading is the bound)
Planning rate: 34 MB/s total (measured with 24 streams). Unknown above that: more streams may give more, or may not.
| what | bytes | at 34 MB/s | at 20 MB/s |
|---|---|---|---|
| mice codes, all seeds / arms in one read | 1.451 TB | 11.9 h | 20.2 h |
| ants codes | 0.319 TB | 2.6 h | 4.4 h |
| frogs codes (only for a new recipe: PREDk16 frogs codes exist for s3001-3003) | 0.173 TB | 1.4 h | 2.4 h |
| all three | 1.943 TB | 15.9 h | 27.0 h |
| training staging per domain (16M tokens + index), one node | ~46-50 GB | ~25-40 min at 20-30 MB/s on one node | |
These three domains share one storage, so running them at the same time does not make the sum shorter unless total
throughput keeps growing with streams. Writes (latents 0-511, 3 dictionaries): mice 8 GB, ants 5.6 GB, frogs 8.5 GB of
layout files at ~4 MB/s per write stream (1 GiB direct-write test) = ~10 min per 2.65 GB file, one job per file in parallel.

## Recommended order
1. Now (Monday evening): reduce our own BeeGFS load (stop or throttle stream-heavy jobs that are not on the critical path).
2. As soon as possible, before the decision: start the mice codes array (24 tasks x 2 streams) with `SAE=` the existing
   PREDk16 lab dictionaries and, if a temporal arm may win, `LATER=` its future lab dictionary paths. Ants the same.
3. After the decision: if a temporal arm wins, `v212e_train.py stage --mode subsample` + `train` per domain (3 seeds, one GPU job
   each); the codes tasks pick the new dictionaries up when their `train.json` appears.
4. NES / NESS on the 512-column layouts (`v212d_nes.sh` with `CODES_ROOT`, `PREFIXES=128,256,512`).
