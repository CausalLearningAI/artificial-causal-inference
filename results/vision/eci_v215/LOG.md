# ECI v2.15 log (overnight 2026-12-15/16)

Pre-registration: scripts/eci/v2/v215_prereg.md (P1 commit 2738444, P2 commit 0f8e637).

## P1 V arm on ants (results/vision/eci_v215/ants_v.md, .json; job 5608701)
- Identity: picks equal the v2.9 tags for all 10 keys; held-out AUROC any equals v2.9 section 5 to 3 decimals for every key.
- Pre-declared V ants dictionary: V_s1001 fails the v2.9 ants criteria (B2A precision@top3/video 0.700 < 0.75), so the rule
  takes the V seed with the best selection-half A AUROC: V_s1002 (#45).
- Decision: V_s1002 - PREDk_s2703 (mean of directions): AUROC any +0.001 [-0.015, +0.016] (pass, > -0.02); precision@top3/video
  -0.072 [-0.127, -0.017] (FAIL, lower bound < -0.05); event F1 -0.009 [-0.029, +0.010] (pass, > -0.03).
  -> "V is worse than PREDk_s2703 on ants" (precision of the top frames per video). V arm mean over 6 seeds: precision@top3/video
  -0.080 [-0.126, -0.032], AUROC double -0.042 [-0.060, -0.025].
- Context (not a decision): PREDk_s2703 is not better than v1_s0 on ants: AUROC any -0.005 [-0.019, +0.009],
  precision@top3/video +0.038 [-0.017, +0.093], event F1 -0.005 [-0.026, +0.015].
## P2 VPk16 infrastructure
- T1 training identity (V215_PLAIN=1 VPk16 vs PREDk16, ants, steps 0/50/100, 7 fields): PASS (train/ants_T1_identity.json).
- Encoder identity (mice V_s1001, 1 video test + array tasks): bit-identical to eci_codes/v2_12s/first512/V_s1001.npy.
- v212a_align on 512 columns (V_s1001): all 39 arrays identical to the stored eci_v212a/align arrays.
- Training moved to partition 'visualize' (2080 Ti): gpu / gpu100 queues estimated start 2026-12-16 18:53 / 2026-12-17.
  Mice chunk size V25_CW = 32 windows (96 ran out of the 11 GB GPU memory), ants 96 (default 256): changes only the
  data order granularity, declared here.
