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

## 2026-12-14 evening: jobs done, frogs added, audit folded in

Jobs: 5537663 ants latency NES + NESS COMPLETED (4.4 h; fallback 5554621 cancelled, not needed); 5554281 mice DiD sheets
COMPLETED (10 sheets, staged cache 36 MB/s); 5554603 frogs s3001 (codes, NES + NESS juveniles + tadpoles, per-arm sheets)
COMPLETED (4.9 h). 5554604 / 5554605 (frogs s3002 / s3003 replication) on HOLD (slow storage). No errors in the logs;
NES identity checks 0 failures.

- Names: 10 mice DiD neurons, 2 juvenile frog and 4 tadpole neurons named by eye (neuron_names.json).
- Ants NESS: nothing kept on mean / bout rate in any target; latency NESS keeps #3569 (v3 2v8), #1912 (v4 2v6),
  #879 (v4_infested 2v6), not selected by NES, unnamed; not proposed.
- Frogs (s3001): juvenile FoxP1 #122 (hind-limb region) separates all 14 FoxP1 (9.97-16.06) from all 13 WT (0.22-2.86)
  and 8 En1 (0.34-2.62), p 2.8e-15 -> candidate F1 (rank 4). Juvenile En1: nothing. Tadpoles En1 #9 higher in every En1
  session but En1 filmed later / other substage (confounded). Tadpoles FoxP1: only NESS #27 / latency #3745 (paper: no
  phenotype). Latency outcomes degenerate (censoring), not interpreted.
- Audit (e836472) folded in: new scripts/eci/v2/v212d_readouts.py -> readouts_s2901.{json,md}: mean / rate-matched time /
  rate-matched events/min per cell, day split (24 annotated-day vs 48 other-day pools), human reference. Identity: #50 wt
  social onset mean -5.6748 p 2.5e-9 = NES; #14 DiD all mean +8.79 p 3.4e-16 = odour DiD. No candidate FLIPS.
  #3461 social onset events +0.28 (p 0.6) / -1.47 (p 2e-5) vs human +1.09; #241 agrees with humans in all 4 nose-nose
  cells on both day sets. Changes: M1 rewritten (fear 'larger' only in mean activation; #14 is mean-only; #6/#15 robust;
  activity neurons #24/#5 gain more events at the SOCIAL onset); M3: #50 robust; DiD events/min +4.75 p 2e-5 (social
  drop larger), mean n.s.; #120 points the other way. Mice positive-control reading rewritten around #241.
- Pages NOT built (freeze decision pending with the user).

## 2026-12-17: ants rows on the FROZEN ants dictionary PREDk16_s2903

Jobs: rows 5744736, codes 5744737 (58 tasks), layout 5744738, NES mean / bouts / latency 5744739-41, NESS 5744742 (all
COMPLETED; NESS identity checks 81 settings, 0 failed); sheets 5751686 (v28_sheets --ver 29 via v212d_sheets_staged.sh,
results/vision/eci_v2_9/sheets/ants/v212d_PREDk16_s2903/, 15 neurons incl. grooming #49); day-F colony check
(v212d_ants_dayF.py, srun 5751749; identity: all-day mean differences reproduce the runner's round-1 tau).
Code: v212d_collect.py now takes the ants targets infested_vs_healthy_t2 / _t6 / _t2_6, the per-dictionary grooming pick
(ANTS_BEH) and per-dictionary names (section "ants:PREDk16_s2903" of neuron_names.json replaces the generic ants names);
v212d_proposal.py adds evidence kind ants_dayF and the same per-dictionary names.
- A1: nothing selected by NES (mean, bouts, latency; every budget) or NESS in v2 1v2, v3 2v6, v4 2v6, v4_infested 2v6.
  #49 largest move v3 2v6 mean +0.535 p 0.038 (rank 125). Same conclusion as PREDk_s2703.
- A2 (v3 2v8, day-confounded): #75 mean +1.74 p 4.9e-6 (also NESS), #778 bouts +9.88 p 2.9e-6, #2532 bouts -2.51; floor
  patches next to ants -> lighting / floor class.
- A3 (NEW, infested vs healthy colony): #84 three-ant cluster -4.03 (t6, p 1.1e-9) / -2.91 (t2, p 2.1e-5); #13 lone ant
  +2.57 (t2, p 1.2e-6); #244 bouts +10.4 / +12.1 bouts/min; #49 grooming -1.79 / -2.02. Day F only (15 / 14 videos):
  #84 -2.98 p 5.9e-4, #244 +9.4 bouts/min p 8.0e-8. One colony per arm.
