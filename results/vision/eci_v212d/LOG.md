# ECI v2.12d log: discoveries proposal on the v2 representation (deadline 2026-12-16)

Goal: a ranked DISCOVERIES PROPOSAL (proposal.md) on the frozen v2 representation, staged as a draft atlas section; NOT
published. Representation: mice v2.9 PREDk16_s2901 (nose-nose #3461, nose-tail #1780); ants v2.7 PREDk_s2703
(grooming-to-focal #33); frogs v2.10 PREDk16 (frogs-trained).

## Coverage (2026-12-14)
- mice: full-layout v2 codes for all 432 v1 videos (eci_codes/v2_nes/mice/nes_codes/v2tmp_PREDk16_s2901) -> every phase
  transition (72 pools x 6 stages). No gap.
- ants: all 232 released videos (v2 44, v3 107, v4 40, v4_infested 41). No gap.
- frogs: the v2.10 codes job (3517121, COMPLETED) holds every frame of all 153 frogs store videos (juveniles 35 = WT 13,
  FoxP1 14, En1 8; tadpoles 118 = WT 46, FoxP1 37, En1 35; no Scrambled in the store) for 3 seeds. Reordered into the NES
  layouts by v212d_frogs_codes.py. Tadpoles: the r4 QC exclusion (FoxP1_275_3, WT_206_5) applies as in the r4 runs.

## Decisions
- Primary search = NES with the v1 atlas settings (as the v2nes runs, commits 093bf48 / 4707728 / 8314592); NES-f (POST
  HOC filter) and NESS (= DINES via atlas_v37_methods.py, settings of 2026-10-16) are secondary columns. NESS IS runnable
  (src/eci/dines.py); it uses the size covariate n_fg in W, which changes with phase in mice (see results).
- Frogs dictionary: v2.10 PREDk16_s3001 as primary, declared BEFORE any frogs NES result; s3002 / s3003 = seed
  replication. Why: it is the only frogs dictionary trained with the same recipe as the frozen mice / ants v2 dictionaries
  (PREDk16, 4096 latents, all 153 frogs videos); the mice / ants dictionaries never saw frogs; the older v2 frogs
  dictionary (v2_frogs_c0_w2048_s6, neuron #52) is from a superseded recipe. Health is identical across seeds (eval FVE
  0.8310 / 0.8306 / 0.8304, L0 15.9, dead 3 / 6 / 0 of 4096), so the lowest seed is as good as any label-free pick.
  Caveat: the PRED-contact proxy weight (W_C 10.85) has no social meaning for single frogs.
- Mice odour specificity: added the within-pool fear-minus-social difference in differences (v212d_odour_did.py), because
  per-transition significance in one odour and not the other is not evidence of a difference. Odour order is FIXED (social
  first), so this contrast is also session 2 minus session 1.
- Ants human-label control (v212d_ants_human.py): annotated grooming-to-focal (single / double / or) per contrast.

## Jobs
- NESS mice 5537345 (COMPLETED, 3.5 min): results/vision/eci_v212d/ness/mice/v2tmp_PREDk16_s2901.
- NESS ants 5537663 (latency NES for ants first, then NESS; earlier tries 5537346 / 5537422 died / hung on node eta295).
- frogs codes 5537347_0 (s3001); _1 / _2 (s3002 / s3003) CANCELLED: BeeGFS read was 5 MB/s (dd test), three parallel
  21.5 GB reads stalled; resubmit the replication seeds after s3001.
- frogs NES + NESS s3001: 5537423 (juveniles), 5537424 (tadpoles), after 5537347_0.
- mice sheets for the odour-DiD neurons: 5537625 (v28_sheets --name v212d_PREDk16_s2901_m0).

## Results so far
- NESS on mice phase transitions keeps NO neuron (4096 latents): with W = n_fg, the visible-animal area changes with
  phase, and on wt / het social onset the forward set fills with 'undetermined' atoms (phase almost predictable).
- NES size check (sanity.json of the v2nes run): of the selected mice phase neurons only #50 (huddle, wt social onset)
  survives the n_fg adjustment.
- Odour DiD (4096): onset 521 (wt) / 490 (het) of 4095 neurons pass Bonferroni, about 80% larger under fear; NES picks
  #14 (tails) in both genotypes; #50 huddle is NOT different between odours (p 0.30, all pools).
- Ants human labels: no arm difference in annotated grooming-to-focal (or) bouts/min, p 0.12-0.43; v4_infested p 0.044
  (lower in t=6, 8 vs 13 annotated videos).
