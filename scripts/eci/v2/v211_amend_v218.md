# v2.11 amendment: iSAE alignment cost under the CURRENT (v2.18) protocol

Written 2026-12-16 ~23:45, BEFORE any iSAE code was encoded or scored under v2.18. Committed before the scoring job.
No training, no new embeddings. Seen before writing: the v2.11 stability files (stab/mice_ISAE.json, ants_ISAE.json:
median code IoU mice 0.426 -> 0.495, ants 0.334 -> 0.473), the v2.18 tables (PREDk16_s2901 pick, all six PREDk16 seeds).
No iSAE behaviour statistic of any kind has been seen (the pre-registered v2.9-rule sgap scoring of v2.11 was never run:
the per-dictionary P(on) caches and dict jsons do not exist).

## Why
The v2.11 pre-registration measured alignment cost with the v2.9 rule (sgap, AP, precision@top3/video). The frozen v2
recipe is now judged by the v2.18 protocol (event F1 at +-1 s, SG-only pick, 12 held-out non-SG pools). The question
"does iSAE buy seed stability without losing much alignment?" is answered on the current protocol.

## Mice (v2.18 protocol unchanged except the dictionaries)
- Dictionaries: ISAE_s2901 ... s2906 (the trained v2.11 main arm; ISAE-ME not scored).
- Codes: v2.17 encoder (v217_encode.py, imported unchanged) on all 863,424 eval frames, first 512 SIGNED latents =
  the first Matryoshka levels as for PREDk16, exposed as 1,024 non-negative channels (2i = relu(z_i), 2i+1 = relu(-z_i)),
  through the stored exact split view sae_theta.pt (plain 8,192-latent SAE; split_vs_plain_max_abs_diff 0.0 in training).
  Readouts WC / C12 / C13 x raw / R1 as v2.18.
- **Disclosure: the candidate pool per dictionary is doubled (1,024 channels vs 512)** - a mild selection advantage.
- Rule: v2.18 pick() and admissibility unchanged; seed = highest SG score over the six ISAE seeds.
- Reported: SG pick and held-out event F1 vs v1 #164 / #414 and vs the frozen PREDk16_s2901 picks (nose-nose C12/raw
  #127, nose-tail C13/R1 #287), 2,000 pool-bootstrap draws (same draws for all comparisons); SG cross-fit; held-out event
  F1 of every seed's pick (seed spread: median, range, SD) next to the same for the six PREDk16 seeds (v2.18 report.json);
  decoder cosine (signed by channel sign) between the per-seed picks for each behaviour, ISAE and PREDk16.
- Win rule vs v1: the v2.18 rule. **Cost rule (declared now):** iSAE "costs alignment" if the held-out event F1 of its SG
  pick is below the frozen PREDk16_s2901 pick by more than 0.03 on either behaviour, or if the median held-out event F1
  over the six seeds is below the PREDk16 median by more than 0.03 on either behaviour. "Improves behaviour stability" if the
  seed SD of held-out event F1 is lower on both behaviours AND the median decoder cosine between per-seed picks is higher
  on both behaviours.

## Ants (v2.9 rule)
The v2.9 ants rule needs HMM P(on) caches; for v2.11 ants only s2901 / s2902 frame codes were merged (the merge job hit its
time limit) and no cache exists. Rebuilding merge + cache for six seeds is several hours of CPU and is out of tonight's
budget: ants alignment is NOT scored; ants is reported with stability only, stated as missing.
