# Representation page: draft update (NOT published)

Base: live artifact RJ6hBuBjswbYYZDsbzJhnS, version 1797494231-588b (snapshot atlas/repr_page_draft/index.html, commit 6eab682).
Goal: go back to the October page's structure and voice (header, figure, objectives, ...) and change only what is different now.
Build: `python atlas/draft_repr_page/build_draft.py` (every edit asserted). Full text diff: text_diff.txt.

## Files to publish (patch mode; every other artifact file unchanged)
index.html, fig_pipeline_v2.webp, crop_a_v2.webp, crop_b_v2.webp, crop_c_v2.webp, crop_d_v2.webp

## Text edits
- T1 Byline: "describes v2 FROZEN on 2026-12-16 (git tag ...): one recipe, PREDk16 ... being re-run" -> "describes the model v2. Blocks marked October model show the earlier 2048-neuron model of 2026-10-25." (the PI asked: v2, not "v2 (frozen)")
- T2 Removed the "Frozen v2 at a glance" section (forest plot, recipe line, "Which data decided what" table, Caveats box). The October page went header -> figure -> objectives. Facts from it that were not elsewhere were moved to the place they belong: T4, T11, T12.
- T3 Figure caption rewritten in the October wording, with the facts updated: mask v5, 4096 neurons, no smoothing, neurons #49 / #127 / #122. The "October model" warning is dropped because the figure now shows v2.
- T4 "Tried and discarded": new row, motion input (VPk16), benchmark event F1 −0.007 [−0.012, +0.000].
- T5 Prior "Local temporal context", where it enters: "0.6 s smoothing and bouts (3-state model) after training" -> "bouts after training".
- T6, T7, T8, T16, T17 Dropped "frozen" from: the Data test block, the v1-vs-v2 definition, the gallery labels, Transfer and the footer. Footer "ants NES rerun ... running" -> "Discoveries on v2 (do-pilot explorer)". Added the figure script to Code.
- T9 Step-by-step intro: "This is v2 (fixed on 2026-12-16, git tag eci-v2.0; training code ...)". Dropped "the October model's steps a, c and d ...".
- T10 Temporal-context summary: "At readout, a 0.6 s smoothing" -> "No smoothing at readout (step d)".
- T11 Mask "Open" box: added the keypoint-gated benchmark mask caveat (moved from the removed Caveats box).
- T12 Dictionary "v2" box: added that s2901 already looked good in v2.17, before the v2.18 rule was written (moved from Caveats).
- T13 Levels box: behaviour neurons are picked in the first 512; the search reads the first 128 or 256. Dropped the history of the earlier picks.
- T14 Step d: summary, Smoothing, Per-video summaries and Search paragraphs now say what v2 does. Search reads the raw frame values with no smoothing. R1 (centred 5-frame mean) is used only in alignment (nose-tail #287). NES picks the smallest p with Bonferroni. NESS runs forward by p plus a backward check, with an animal-size covariate, and is not used on paired transitions. Budgets are 128 / 256.
- T15 Limitations: "a precise nose-nose neuron and a precise nose-tail neuron" -> "... that beat v1 on held-out event F1". Top-50 precision is 0.24 / 0.22, which does not support "precise".
- T18 Chips "0.6 s kept" (2 rows) -> "superseded"; the legend now reads "belong to v1 or the October model". Removed "(v2)" from the row "Smoothed, no threshold" in an October-model table.
- T19 Alt text of crop b: "DINOv2 token strips" -> "DINOv3 token"; crop d: "time" -> "mean".

## Figure edits (script scripts/eci/v2/fig_pipeline_v2f.py, a copy of scripts/eci/fig_pipeline_v2.py: same layout, sizes, fonts, colours, 4322 x 1835 px)
Each edit, with the fact behind it:
1. Data source: October SAE (2048, pixel-cue mask) -> v2 PREDk16 (mice s2901, ants s2903, frogs s3001) on the stored DINOv3 tokens (eci_tokens/v2_full, never re-extracted). Fact: v2 = PREDk16 (v2.18 / tag eci-v2.0).
2. Mask outline in b and c: the October 25% pixel-cue mask -> mask v5 (store flag bit 0 = M_t). Fact: mask v5, approved 2026-10-30.
3. SAE glyph: "d = 2048, k = 16" -> "d = 4096, k = 16". Prefix ticks at 128 / 256 / 512 / 2048. Only 256 and 2048 are labelled, because 128 and 512 overlap 256 at 4096 rows. Fact: v27_train.py PREFIXES = (128, 256, 512, 2048, 4096), k 16.
4. Neurons: ants #99 -> #49 (grooming-to-focal, v2.9 rule); mice #161 -> #127 (nose-nose, v2.18 rule); frogs #52 -> #122 (the smallest-p NES pick, juveniles FoxP1 vs WT, v2.20 selected_neurons.json, p 2.8e-15). Mice title "nose-nose contact" -> "nose-nose".
5. Trace in c: the grey raw line and the pink 0.6 s smoothed line -> one pink line of raw frame values. The band marks frame t only ("t"; was "t−1, t, t+1"). The strip shows raw values. Fact: the v2 search reads codes_max with no smoothing (v220_nes.sh -> run_nes*.py --primary-pooling max).
6. d: "d = 3 × 2048" -> "d = 3 × 4096". The note "s > pooled 95th pct" -> "c > pooled 95th pct" (c = frame value, defined in the caption). Values recomputed from the raw codes.
7. a: the source size now comes from the example video's own ffprobe (ants example is a v4 video, 812×812, used 816×816). Before, it was the first entry of a per-domain table.
8. Zoom in b/c: centred on the animal piece that holds the chosen token, not on all animals. Without this, the mice zoom spans two far-apart groups and the token and heat are unreadable. The pink arc bends down when the token is at the top of the zoom, so it does not cross the "SAE (Matryoshka)" label.
Example frame = the neuron's peak frame (argmax of its stored frame value over the domain's search layout), as in October. It is restricted to videos the search reads whole.

Checks (fig_facts.json, fig_readout.json; log results/vision/eci_v2/logs/eci_v2f_pipefig_5837995.out):
- SAE on stored tokens vs stored codes_max, t−1..t+1, all 4096 neurons: max abs diff 0 (ants, mice), 0.002 (frogs).
- Decoded canonical frame t through DINOv3-L (CPU float32) vs stored tokens: cosine min 0.9995 / 0.9984 / 0.9999.
- Mean / bout count / latency vs the v2 NES runner caches: count and latency exact, mean diff ≤ 6e-5.
- The run was on CPU (defaultp, zeta245) because the gpu queue was estimated at more than 24 h. gpu241 does not see BeeGFS.

Screenshots (headless chromium, defaultp job 5838090): screens/before_figure.png, screens/after_figure.png, screens/*_page_top.png.
The "before" page uses results/vision/eci_v2/fig/fig_pipeline_v2.webp, the local copy of the October figure.
