# ECI v2.13 (mice) - morning summary, 2026-12-15

**Outcome: NO WIN over v1, by the pre-declared rule (a win needed both behaviours).** v2.13 is clearly better for nose-nose and slightly worse for nose-tail.

- **Picks:** both selectors chose dictionary V_s1001 (motion-difference input), raw readout R0, with nose-nose neuron #222 and nose-tail neuron #453. Under the same rule, v1 picks #164 (nose-nose) and #414 (nose-tail).
- **Held-out event F1, 12 non-SG pools** (95% bootstrap CI):
  - nose-nose: 0.305 vs v1 0.136, difference +0.169 [+0.137, +0.202];
  - nose-tail: 0.146 vs v1 0.180, difference -0.034 [-0.069, +0.010].
- **Phase-correlation (PC; Pearson r between neuron and human within-pool phase changes, events/min, held-out):** nose-nose #222 +0.49 [+0.27, +0.69]; nose-tail #453 +0.24 [-0.67, +0.66] (uninformative).
- **Robustness:**
  - 5 of 6 V seeds reach a held-out event F1 sum (nose-nose + nose-tail) of 0.45-0.48, vs v1 0.316.
  - SG-only 2-fold cross-fit, held-out event F1 difference vs v1: nose-nose +0.127 [+0.080, +0.200]; nose-tail -0.037 [-0.074, -0.005].
- **Distinct neurons:** #222 and #453 are different neurons. Held-out disc (AUROC, nose-nose-only vs nose-tail-only frames): 0.536 for #222 and 0.746 for #453.
- **Clips (top-8 gallery precision, i.e. clips labelled with the behaviour):**
  - nose-nose #222: 4/8 (chance 0.4/8); it fires where the heads meet;
  - nose-tail #453: 0/8 (chance 0.2/8); it looks like a tail detector, not a nose-tail detector;
  - v1 #164: 2/8; v1 #414: 1/8.
- **Day split (1 fps; annotated-day vs other-day pools):** sign agreement with the human phase effects (of 4 cells: social/fear x H->O/O->P, rate-matched events/min), annotated-day / other-day pools: nose-nose #222 4/4 / 4/4 vs v1 #164 3/4 / 3/4; nose-tail #453 3/4 / 3/4 vs v1 #414 2/4 / 2/4; no significant sign flips between day sets. #222 overshoots the human magnitudes (e.g. social H->O +1.00 vs human +0.17 events/min at 1 fps). Recompute identity: 1 of 259,008 values differs (max 0.002). Details: daysplit.md.
- Review page updated: results/vision/eci_review.html now shows the V_s1001 picks next to v1 under the same rule.

**Caveats (honest):**
1. Amendment 1 (the rate-validity bounds and the disc-gate fallback) was written AFTER seeing the unamended rule degenerate (readout R3 was "on" for 90-97% of frames, and v1 had no valid pair). It was committed before the rerun, but it is not blind. The unamended outputs are kept (tables_unamended.md).
2. Nose-tail labels depend on the annotator: prevalence is MB 0.019, MF 0.0029, SD 0.0053, and SG pools range from 0.0026 to 0.0342. Nose-tail results are weak evidence either way. Per annotator, the nose-tail difference is MB -0.057, MF -0.021 and SD +0.030 (held-out event F1).
3. The SG cross-fit has a declared leak: dictionaries were trained on all videos, including the scoring folds.
4. Event F1 counts a hit within +-5 frames (1 s) and is lenient for long bouts. It is the only metric that passed the C-input check in v2.12s.
