# ECI v2.21: why the frozen-v2 discoveries look like "almost no activation" (2026-12-17)

Question from the PI: on the do-pilot page (draft_v220_explorer), the frozen-v2 (PREDk16, 4096 latents, k = 16) heat maps and clips show
almost no activation, unlike v1. Is that a property of the picked neurons or a rendering problem?

Discovery sets = page discoveries at budget <= 256: NES p rule (results/vision/eci_v220/measure.json) plus NESS (dines summary.csv).
Mice v2: 34 NES (69 with NESS), mice v1: 33 NES; ants v2: 13 NES (15 with NESS), ants v1: 14 NES; frogs: 3 + 3.

## Short answer

It is a real property of the v2 neurons, plus two display choices that make it worse. Nothing on the page is broken.
- **In time, v2 neurons are as active as v1.** Share of frames where the frame code is > 0 (median over discoveries): mice v2 0.69, v1 0.72;
  ants v2 0.56, v1 0.71. Every discovery fires in every video. The code size when active is the same (mice median 5.1 for both). The top 5
  videos hold 2.4% of a v2 neuron's activation (v1 2.3%; 1.2% if spread evenly). No neuron is near-dead, and none is driven by a few videos.
- **In space, v2 neurons cover about 8x less of the frame.** Top frames as rendered on the page (mice, median over discoveries):
  v1 lights 33 of 1024 cells (3.3% of the frame); v2 lights 18 of 4096 cells (0.43% of the frame). Visible heat on a 224 px whole-frame tile
  (opacity >= 0.25): v1 1152 px², v2 144 px². Ants: 1.3% vs 0.28% of the frame, 1000 vs 189 px². Three causes multiply:
  1. **Smaller cells.** v2 has 64 x 64 tokens on the 512 px mice frame (8 px each, 3.5 px on the tile); v1 has 32 x 32 (16 px). Each v2
     token is 1/4 of the area.
  2. **More specific neurons.** k = 16 active out of 4096 latents (v2) instead of 1024 (v1), so each latent wins fewer tokens. On top
     frames, v2 fires on 18 of 209 mask tokens (8.9%); v1 fires on 30 of 177 foreground cells (17%). On 43,200 sampled frames (all 432
     mice videos), a v2 discovery fires on a median of only **8 of 197 animal tokens (3.8%)** when it fires at all. In 11.5% of its active
     frames it fires on a **single token**. Ants: 2 of 56 tokens, and a single token in 33% of active frames.
  3. **v1's "activation" was partly off the animals.** v1's foreground mask covers 17% of the frame (177 cells x 256 px²). That is 3.4x
     the area of the v2 animal mask (5.1%), which hugs the mice. Mean pixel brightness under the heat: v1 164 (bright bedding), v2 66 (dark
     fur). So v1 heat sits mostly on bright bedding, where it is easy to see. v2 heat sits on black mice, where dark-blue/cyan turbo
     colours vanish. In the figure, v1 #49's second top frame is heat over the whole bedding, and v1 #123 traces bedding along a mouse's
     path. Note that once the heat has been laid on the frame, the pixel colour changes by the same amount for v1 and v2 (summed |ΔRGB|
     86–104).
- **Colour scale, frames and alignment are correct.** Peak of a top tile / heat scale max: v2 1.02, v1 0.97. Average heat opacity on active
  cells is the same (0.37 vs 0.36). Heat maps match the stored frame codes exactly (max |diff| 0.0 at build). This audit's re-encode of
  43,200 + 23,200 frames gives max |diff| 0.0078. The turn of every mice video matches v1, as checked at build.

![v1 vs v2 top-frame tiles](fig_tiles_v1_v2.png)

*Top row: v1 top frames as rendered (#49 twice, #123). Bottom row: v2 #67 on the whole frame (as in the page's 1 s clips), the page's 192 px
crop (frame clips), the proposed 320 px crop with an outline around every active token, and v2 #91 on the whole frame.*

## Bugs / questionable readouts found

- **No rendering bug found** (scale, heat-to-code identity, crop on frame clips, rotation, frame box all check out).
- **Two near-dead latency discoveries (mice v2).** #178 (picked on A_wt_1to2, latency, tau +439 s) fires in 1.2% of frames. #220 (picked on
  A_het_1to2, latency, tau +568 s) fires in 3.3% of frames. When they fire, it is on a median of 1 token, and more than half of their active
  frames are single-token. Their 0.95-quantile bout threshold is 0. That makes "latency" mean "time to the first frame where any single
  token fires", so the effect is how soon a one-token flicker first appears. Treat both as likely false positives. No v1 discovery has a
  zero threshold.
- **Mean activation of a frame max counts single-token flickers.** It is not dominated by zeros: v2 picks fire in 69–80% of frames. But
  11.5% (mice) and 33% (ants) of the active frames come from one token. So the readout partly measures how often any single token crosses
  threshold. That grows with the number of animal tokens, and it explains why the size adjustment matters (eci_v220 I2: 8 of 11 survive).
- **"Top" frames are single-token peaks.** The page ranks frames by the frame max, which is the largest single token. On the 43,200-frame
  sample, ranking by the sum of codes over tokens (activation mass) gives top frames with **35.5 active tokens instead of 20.5** (mice;
  ants 11.5 vs 6.5). The peak code drops a little (10.6 vs 13.3). Only a median of 1 of the 8 top videos is shared between the two rankings
  (ants 2), so the page is showing different moments from the ones where the neuron covers the most animal.
- **The page's "activation: 94% frames" label misleads for v2.** It counts frames where any one of about 200 tokens fires. The same
  neuron (#91) covers only a few tokens of one mouse.

## Recommended fixes and measured effect

1. **Crop the 1 s clips too, with a looser crop.** A1 left 1 s clips whole-frame because a 192 px crop lost the peak on 11% of frames.
   Measured on the v2 discoveries' rendered 1 s clips (mice 1480 frames, ants 600):

   | crop (px of 512) | peak inside crop | activation mass inside (10th percentile) | median hot area (px²) | tiles < 100 px² |
   |---|---|---|---|---|
   | mice: whole frame (now) | 100% | 1.00 | 184 | 23.9% |
   | mice: 320 | 95.5% | 0.63 | 470 | 3.9% |
   | mice: 384 | 98.6% | 0.80 | 327 | 7.2% |
   | ants: whole frame (now) | 100% | 1.00 | 227 | 6.8% |
   | ants: 320 | 94.0% | 0.59 | 582 | 1.0% |

   Recommendation: 320 px crop for 1 s clips, and state on the page how often the peak falls outside the crop. The 10th-percentile mass
   column shows that one frame in ten splits its activation across mice that are far apart. Those clips should stay whole-frame
   (rule: keep the crop only if >= 80% of each frame's mass is inside).
2. **Outline every active token** (white contour, figure bottom row, third tile), so 1–8-token activations on black fur stay visible
   whatever the colour. Alternatively, use the existing single-colour 'alpha' style with a light colour on mice. Turbo's low end
   (dark blue) is invisible on dark fur.
3. **Rank top frames by activation mass (sum of codes over tokens), not by the frame max.** Measured: 1.7x more active tokens on the
   shown frames (mice 35.5 vs 20.5; ants 11.5 vs 6.5). This needs per-token codes for every frame, or at least for a sampled set. The
   v221_activity job encodes 43,200 mice frames in about 1 minute per shard on 16 CPU shards, so a 1-in-10 frame sample per video is
   affordable.
4. **Declared minimum-activity filter on discoveries**, applied before NES or flagged on the page. Candidate rule: fires in >= 5% of
   frames AND the 0.95-quantile bout threshold is > 0. It removes exactly mice v2 #178 and #220 (2 of 34 NES discoveries), and no v1, ants
   or frogs discovery. A stricter rule (median >= 3 active tokens when active) would remove 6 of 34 mice and 6 of 13 ants v2 NES
   discoveries. That is too aggressive to adopt without a pre-registration.
5. **Show token coverage next to the frame firing rate** ("fires in 80% of frames, on a median of 8 of 197 animal tokens"). Add a
   per-neuron montage of 16 top-by-mass crops. That is what a reader needs to judge a k = 16 / 4096 neuron.
6. Longer term: the readout "mean of frame max" could become the mean token code over animal tokens (mass / mask tokens). That removes
   most of the animal-size dependence and the single-token noise. It needs per-token sums for every frame (one re-encode pass through
   the store, no new DINOv3 extraction).

## Files

- Token-level audit: scripts/eci/v2/v221_activity.py / .sh (Slurm jobs 5813340 mice, 5813341 ants; 16 CPU shards each).
  Output: activity_mice.json, activity_ants.json (per neuron: firing, tokens when active, single-token share, top-8 by max vs by mass).
- Frame-level stats from the NES video summaries: v221_framestats.py -> framestats.json.
- Rendered top-tile coverage: v221_patchstats.py -> patchstats.json. Share of animal tokens: v221_animalshare.py -> animalshare.json.
- Pixel brightness under the heat: v221_contrast.py -> contrast.json. 1 s crop options: v221_crop1s.py -> crop1s.json.
- Figure: v221_fig.py -> fig_tiles_v1_v2.png.
- Caveats: v1 token counts exist only on the rendered top frames (cached v1 patch maps; no v1 per-token re-encode, which would need
  DINOv2 on GPU). Some v1 p-rule discoveries have no cached maps (26 of 33 mice, 10 of 14 ants measured). Frogs have no heat maps on
  the page.
