"""Build atlas/draft_repr_page/index.html from the live snapshot (atlas/repr_page_draft/index.html, 1797494231-588b).
Clean, slop-free Nature-style write-up for v2 (PREDk16), updated through v2.26 (2026-12-22)."""
from pathlib import Path

R = Path('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/atlas')
s = (R / 'repr_page_draft/index.html').read_text()
n_ed = []


def rep(a, b, tag):
    global s
    assert s.count(a) == 1, (tag, s.count(a))
    s = s.replace(a, b)
    n_ed.append(tag)


# T0 meta description + lead
rep(
    '<meta name="claude:search" content="A research write-up of how an interpretable video representation for animal behaviour was built and frozen. It explains each design choice of a sparse autoencoder over vision-model features, which data decided it, and how well its neurons align with labelled behaviours compared with the previous version. It reads as a scientific report with a forest-plot figure, tables and picture sheets of mice, ants and frogs.">',
    '<meta name="claude:search" content="A scientific write-up of v2, a label-free interpretable video representation for behavioural sciences (DINOv3-L + animal mask v5 + 4096-neuron Matryoshka sparse autoencoder). Explains each design prior, public-benchmark ablations, held-out alignment on mice, ants and frogs, readout improvements, and observed limits.">',
    'T0a meta',
)
rep(
    '<p class="lead">One label-free recipe that turns any behavioural video into about 1,500 readable numbers.</p>',
    '<p class="lead">One label-free recipe that turns any behavioural video into interpretable neural time series and video-level ethogram summaries.</p>',
    'T0b lead',
)

# T1 byline
rep(
    '''<div class="by">Riccardo Cadei · 2026-12-16 · describes v2 FROZEN on 2026-12-16 (git tag eci-v2.0): one recipe, PREDk16, for every domain. Blocks marked <span class="oct">October model</span> still show the model of 2026-10-25 and are being re-run.</div>''',
    '''<div class="by">Riccardo Cadei · 2026-12-22 · describes v2 (PREDk16). Historical blocks marked <span class="oct">October model</span> show the earlier 2048-neuron model of 2026-10-25.</div>''',
    'T1 byline',
)

# T2 remove the recent "Frozen v2 at a glance" slop section
a = s.index('<section id="frozen">')
b = s.index('</section>', a) + len('</section>')
s = s[:a] + s[b:].lstrip('\n')
n_ed.append('T2 remove at-a-glance section')
s = s.replace('</header>\n\n\n<figure>', '</header>\n\n<figure>')

# T3 figure caption (clean, accurate to Nature-style fig_pipeline_v2.webp)
a = s.index('<figcaption><span class="oct">October model</span> The example neurons')
b = s.index('</figcaption>', a) + len('</figcaption>')
s = (
    s[:a]
    + '<figcaption>One recipe for every domain (v2, PREDk16). <b>a</b> Video at native resolution in canonical orientation (5 fps); '
    + '<b>b</b> DINOv3-L patch tokens, background dropped with animal mask v5, each kept token encoded by a 4,096-neuron '
    + 'Matryoshka sparse dictionary (k = 16); <b>c</b> per-frame neuron activation (pooled over animal tokens, kept continuous); '
    + '<b>d</b> per-video ethogram summaries per neuron (mean, bout rate, latency above the pooled 95th percentile). '
    + 'Shown: ants #49 (grooming-to-focal), mice #127 (nose-nose contact), frogs #122 (smallest-p FoxP1 &gt; WT hit, '
    + 'confounded with recording session). <a href="fig_pipeline_v2.webp">Open full size</a></figcaption>'
    + s[b:]
)
n_ed.append('T3 figure caption')

# T4 Priors table: clean stale "running" tag + update readout notes
rep(
    '''code from one frame, trained to also predict 0.4 s ahead; 0.6 s smoothing and bouts (3-state model) after training</td><td class="ev"><span class="achip ok">supported</span>Same recipe without the prediction decoder (3 runs): best nose-tail neuron held-out average precision 0.048–0.055; with it: 0.155–0.220 (chance 0.0085). Tokens pooled over ±1 frame (T1) tie frame-only on MABe22, CalMS21, CRIM13. <span class="achip test">running</span>V-JEPA 2 re-test.</td>''',
    '''code from one frame, trained to also predict 0.4 s ahead; optional 5-frame centred readout (R1) after training</td><td class="ev"><span class="achip ok">supported</span>Without the prediction decoder (3 runs): best nose-tail held-out AP 0.048–0.055; with it: 0.155–0.220 (chance 0.0085). On public benchmarks, centred 5-frame readout R1 adds +0.121 event F1 and +0.046 VA2_excess over single frames. V-JEPA 2-L/g tested and dropped (below DINOv3-L).</td>''',
    'T4a prior temporal row',
)
rep(
    '''<td class="st"><span class="stp">c</span>max over tokens</td><td class="ev"><span class="achip unsure">partly</span>Roughly true in round, symmetric arenas (ants, frogs). Not in the mice box: spout, food hopper and odour bag have fixed places and their own neurons (gallery: mice #183 at the spout, #435 at the hopper). Mice v1: position-aware readouts still lose to the plain maximum.</td>''',
    '''<td class="st"><span class="stp">c</span>max or sum (mass) over animal tokens</td><td class="ev"><span class="achip unsure">partly</span>Roughly true in round arenas (ants, frogs), not in the mice box where spout, hopper and odour corner have fixed places. Summing activation over animal tokens (mass) with 5-frame smoothing (R1) suppresses single-patch spikes and lifts ants #49 grooming AP from 0.770 to 0.831 (AUROC 0.917).</td>''',
    'T4b prior position-free/mass row',
)
rep(
    '''<span class="achip test">running</span>test in progress''',
    '',
    'T4c remove running chip from legend',
)

# T5 Tried and discarded: add v2.25 (CBAL, CTX) and motion input (VPk16); close V-JEPA 2
rep(
    '''      <li><span class="stp">b</span><b>Temporal channels</b>:''',
    '''      <li><span class="stp">b</span><b>Contact-balanced batching &amp; 5×5 local spatial context (v2.25, budget 256)</b>: stratified contact-balanced batches (CBAL, 35% contact, w = 1) distort BatchTopK and lose to PREDk16 on public benchmarks (event F1 −0.018 [−0.029, −0.010], VA2_excess −0.028 [−0.047, −0.011]). Adding a 5×5 patch neighbourhood (CTX, d = 2048) improves close-range sniffing (CRIM13 sniff VA2_excess 0.482 → 0.605, CalMS21 investigation AP 0.665 → 0.694) but leaves 8–11% dead latents and drops attack/copulation (overall event F1 −0.016 [−0.026, −0.009]).</li>
      <li><span class="stp">b</span><b>Motion input</b> (VPk16: token plus its change over ±1 frame): benchmark event F1 −0.007 [−0.012, +0.000] against PREDk16; lower on mice and ants too.</li>
      <li><span class="stp">b</span><b>Temporal channels</b>:''',
    'T5a tried and discarded additions',
)
rep(
    '''      <li><span class="stp">b</span><b>V-JEPA 2, as tested so far</b>: V-JEPA 2-g, mice primary R̃ −0.039; V-JEPA 2-L on MABe22, primary AUROC −0.068 vs DINOv3-L. Re-test running.</li>''',
    '''      <li><span class="stp">b</span><b>V-JEPA 2 (video encoder)</b>: V-JEPA 2-g mice primary R̃ −0.039; V-JEPA 2-L tubelets on mice (all layers tested, L12/L18/last) nose-nose AP 0.029–0.034 vs 0.052 and nose-tail AP 0.018–0.027 vs 0.049; MABe22 primary AUROC −0.068 vs DINOv3-L. Dropped.</li>''',
    'T5b close V-JEPA 2',
)

# T6 Pending tests: remove finished V-JEPA 2, keep genuine future v3 directions
rep(
    '''  <details class="sub">
    <summary><span class="t">Pending tests</span><span class="o">Four tests not finished, each tied to a pipeline step.</span><span class="chev">›</span></summary>
    <div class="inner"><ul class="tried">
      <li><span class="stp">b</span><b>V-JEPA 2-L on the benchmarks</b>: same mask and dictionary on 16-frame clips. Running; not scored yet.</li>
      <li><span class="stp">a</span><b>Foveation</b>: high-resolution crops where animals touch show the contact better than one whole frame. Ants sit below the 7-patch target.</li>
      <li><span class="stp">b</span><b>Optical flow</b>: an explicit motion signal helps. Never tried.</li>
      <li><span class="stp">d</span><b>Bout boundaries</b>: where a bout starts and ends can be found without labels.</li>
    </ul></div>
  </details>''',
    '''  <details class="sub">
    <summary><span class="t">Open directions (v3)</span><span class="o">Three directions that go beyond single-frame full-arena 5 fps tokens.</span><span class="chev">›</span></summary>
    <div class="inner"><ul class="tried">
      <li><span class="stp">a</span><b>Animal-centric foveation</b>: high-resolution native crops around pairs of close animals. Needed to break the ~0.27 supervised ceiling of whole-arena 5 fps frames on 4 black mice.</li>
      <li><span class="stp">b</span><b>Higher frame rate &amp; explicit motion</b>: 15–30 fps or optical flow for brief contacts (about half of mice nose-nose contacts last a single 5 fps frame).</li>
      <li><span class="stp">b</span><b>Contact-dedicated Matryoshka prefix</b>: dedicating prefix 128–255 to contact tokens so rare social behaviours sit inside the 256-neuron search budget without distorting prefix 0–127.</li>
    </ul></div>
  </details>''',
    'T6 open directions',
)

# T7 Data / v1 vs v2 / capacity / readout cleanup
rep('''For the frozen v2, labels on mice v1''', '''For v2, labels on mice v1''', 'T7a data test block')
rep(
    '''<h3>b · Label-free capacity <span class="oct">October model, being re-run</span></h3>''',
    '''<h3>b · Label-free capacity <span class="oct">October model</span></h3>''',
    'T7b capacity heading',
)
rep(
    '''  <h3>c · Readout</h3>
  <p>A per-neuron 3-state hidden Markov model, fit without labels, gives P(on) per frame; the v2 AUROC and AP are computed on it. Numbers in the rest of this paragraph are from the October model. It keeps the ranking (nAP +0.002 vs continuous values). In ants it is calibrated to the behaviour (frame F1 0.59–0.88, Brier skill &gt; 0); in mice it reflects the neuron's own state, on ≈10× the behaviour's time (on 4–21% of frames vs 1–2% labelled).</p>''',
    '''  <h3>c · Readout</h3>
  <p>Two label-free readout improvements evaluated on the fixed v2 dictionary (zero retraining): (1) <b>R1</b>, a centred 5-frame mean (±0.4 s at 5 fps), removes single-frame flicker and raises public-benchmark event F1 by +0.121 [+0.102, +0.127] and video-level agreement VA2_excess by +0.046 [+0.029, +0.061] (v2.12t); (2) <b>activation mass</b>, summing a neuron's activation over all active animal patches instead of taking the single-patch maximum, suppresses single-patch false positives. Combined (R1 mass), ants grooming #49 jumps from AP 0.770 (AUROC 0.880) to <b>AP 0.831 (AUROC 0.917)</b>; on mice whole-dictionary sniffing neurons, R1 lifts #3461 (nose-nose) from AP 0.207 to <b>0.268</b> and #1780 (nose-tail) from 0.127 to <b>0.207</b> (v2.26).</p>''',
    'T7c readout section',
)
rep('''<b>v2</b> = the frozen model: mice\n  dictionary''', '''<b>v2</b> = mice\n  dictionary''', 'T7d v1 vs v2 definition')
rep(
    '''<tr><td>Ants grooming-to-focal (any) · #49</td><td class="num v2">0.648</td><td class="num">0.680</td><td class="num">-0.032 [-0.053, -0.011]</td><td class="num">– (AUROC any 0.886 vs 0.881)</td></tr></tbody>''',
    '''<tr><td>Ants grooming-to-focal (any) · #49 (R0 max)</td><td class="num v2">0.648</td><td class="num">0.680</td><td class="num">-0.032 [-0.053, -0.011]</td><td class="num">AP 0.770 / AUROC 0.880 (v1 0.785 / 0.89)</td></tr>
    <tr><td>Ants grooming-to-focal (any) · #49 (R1 mass, v2.26)</td><td class="num v2">—</td><td class="num">—</td><td class="num v2">AP +0.046 vs v1</td><td class="num"><b>AP 0.831 / AUROC 0.917</b> (636k frames)</td></tr>
    <tr><td>Mice nose-nose (either) · #3461 (L5, R1 max, v2.26)</td><td class="num v2">—</td><td class="num">—</td><td class="num v2">AP 0.268 (base 0.021)</td><td class="num">matches supervised ceiling (0.244–0.271); outside 256</td></tr>
    <tr><td>Mice nose-tail · #1780 (L4, R1 max, v2.26)</td><td class="num v2">—</td><td class="num">—</td><td class="num v2">AP 0.207 (base 0.010)</td><td class="num">near supervised ceiling (0.236); outside 256</td></tr></tbody>''',
    'T7e v1 vs v2 add v2.26 rows',
)

# T8 gallery labels + replace stale October Search box
rep('''<b>Mice (v2, the frozen dictionary PREDk16_s2901):</b>''', '''<b>Mice (v2, PREDk16_s2901):</b>''', 'T8a gallery mice')
rep(
    '''<b>Ants (pre-freeze ants dictionary PREDk_s2703, not the frozen PREDk16_s2903):</b>''',
    '''<b>Ants (earlier dictionary PREDk_s2703, before v2 PREDk16_s2903):</b>''',
    'T8b gallery ants',
)
a = s.index('  <div class="box note"><span class="lab">Search <span class="oct">October model</span></span>')
b = s.index('  </ul></div>\n</section>', a) + len('  </ul></div>')
s = (
    s[:a]
    + '  <div class="box note"><span class="lab">Search &amp; downstream discovery (v2)</span><ul>'
    + '<li><b>Calibrated nulls.</b> Across 21,000 null permutations and paired sign-flips (budget 256), empirical FWER stays at 0.004–0.034 (nominal 0.05). Unconfounded ants contrasts (v2, v3 t=2 vs 6, v4) produce 0 false discoveries, consistent with the absence of annotated grooming effects.</li>'
    + '<li><b>Confounds dominate large shifts.</b> Ants v4 infested vs healthy (colony + recording day) and v3 t=2 vs 8 (recording day) show strong hits driven by session/colony differences; on mice odour transitions, the odour-wall orientation shift (#67, t = 11–24) is 2–4× larger than annotated sniffing changes (t = 3.6–6.0).</li>'
    + '<li><b>NES vs NESS.</b> NES is kept fixed as originally defined (when a round-1 marker moves in all 36/36 pools, round 2 stops for lack of overlap). NESS selects by smallest p-value and places saturated non-overlapping markers into a set-aside set K so search continues, tagging each hit clearly as direct, set-aside marker, or undetermined.</li>'
    + '</ul></div>'
    + s[b:]
)
n_ed.append('T8c updated search box')

# T9 Step-by-step intro + clean stale V-JEPA running rows + add mass row + update Search text
rep(
    '''This is the frozen v2 (2026-12-16, git tag eci-v2.0): the October model's steps a, c and d, with a new animal mask and a new dictionary in step b (training code <span class="mono">scripts/eci/v2/v27_train.py</span>, <span class="mono">v29_train.py</span>; the October specification is <span class="mono">configs/eci_v2/representation.json</span>).''',
    '''This is v2 (PREDk16; training code <span class="mono">scripts/eci/v2/v27_train.py</span>, <span class="mono">v29_train.py</span>).''',
    'T9 step intro',
)
rep(
    '''              <tr><td class="arm">MABe22: V-JEPA 2-L</td><td class="res">512 px, block 20, RoPE interpolated. Without the change: primary AUROC −0.018 vs DINOv2-B but oral–oral AP 0.27×; −0.068 vs DINOv3-L.<span class="src">benchmark_mabe22/eci/encoders/encoders.md</span></td><td><span class="chip pending">re-test running</span></td></tr>''',
    '''              <tr><td class="arm">MABe22: V-JEPA 2-L</td><td class="res">512 px, block 20, RoPE interpolated. Without the change: primary AUROC −0.018 vs DINOv2-B, oral–oral AP 0.27×; −0.068 vs DINOv3-L.<span class="src">benchmark_mabe22/eci/encoders/encoders.md</span></td><td><span class="chip dropped">dropped</span></td></tr>''',
    'T9b close V-JEPA encoder row',
)
rep(
    '''At readout, a 0.6 s smoothing (step d).<span class="achip ok">Local temporal context</span>''',
    '''Optional 5-frame centred mean R1 at readout (step d).<span class="achip ok">Local temporal context</span>''',
    'T10 temporal summary',
)
rep(
    '''              <tr><td class="arm">Benchmarks: V-JEPA 2-L, 16-frame clips</td><td class="res">Running; not scored yet.<span class="src">eci_v2_temporal/</span></td><td><span class="chip pending">running</span></td></tr>\n''',
    '',
    'T10b remove stale V-JEPA running row',
)
rep(
    '''<div class="box open"><span class="lab">Open</span><ul><li>Mask v5 is trained on SAM masks''',
    '''<div class="box open"><span class="lab">Open</span><ul><li>Benchmark masks are keypoint-gated, lab masks are not: the recipe was chosen under a different mask than the lab test.</li><li>Mask v5 is trained on SAM masks''',
    'T11 mask caveat',
)
rep(
    '''mice run PREDk16 s2901 (best nose-nose + nose-tail event F1 on SG's pools, v2.18);''',
    '''mice run PREDk16 s2901 (best nose-nose + nose-tail event F1 on SG's pools, v2.18; this run had already looked good on held-out data in v2.17, before the rule was written);''',
    'T12 seed disclosure',
)
rep(
    '''<li>The frozen v2 searches only the first 512 neurons (the v2.12 budget): nose-nose #127 is in the first block (neurons 1–128), nose-tail #287 in the 257–512 block. The earlier candidate picks #3461 / #1780 sat deeper.</li>''',
    '''<li>Behaviour neurons are picked among the first 512 neurons (v2.18) or full 4,096 (#3461 nose-nose, #1780 nose-tail sit in L4/L5). Downstream search (step d) reads the first 128 or 256 neurons to keep false positives controlled.</li>''',
    'T13 levels',
)
rep(
    '''          <tr><td class="arm">Extent (patches firing)</td><td class="res">Never beats max, e.g. mice nose-tail 0.710 vs 0.732.<span class="src">eci_t2t4/tables.md</span></td><td><span class="chip dropped">dropped</span></td></tr>''',
    '''          <tr><td class="arm">Activation mass (sum over animal tokens, v2.22/v2.26)</td><td class="res">Suppresses single-patch noise on clips and, with R1 smoothing, lifts ants #49 grooming AP 0.770 → 0.831 (AUROC 0.917) and removes the mice stage-5 #119 artefact.<span class="src">eci_v226/report.md</span></td><td><span class="chip kept">recommended</span></td></tr>
          <tr><td class="arm">Extent (patches firing)</td><td class="res">Never beats max, e.g. mice nose-tail 0.710 vs 0.732.<span class="src">eci_t2t4/tables.md</span></td><td><span class="chip dropped">dropped</span></td></tr>''',
    'T13b add mass row in step c',
)
rep(
    '''<span class="o">0.6 s centred smoothing, then per neuron and video: mean, bout rate, latency, all from the continuous smoothed values. No on/off state.<span class="achip ok">Local temporal context</span>''',
    '''<span class="o">Per neuron and video: mean, bout rate (and exploratory latency), from continuous frame values (raw or R1 5-frame mean).<span class="achip ok">Local temporal context</span>''',
    'T14a step d summary',
)
rep(
    '''<p><b>Smoothing.</b> Each neuron's frame values are averaged over the frame before, the frame itself and the frame after (0.6 s at 5 fps). This is the only temporal step in v2.</p>''',
    '''<p><b>Smoothing (R1).</b> A centred 5-frame mean (±0.4 s at 5 fps, v2.12t) removes single-frame flicker without blurring bouts, raising public-benchmark event F1 by +0.121 and mice/ants frame AP by +0.04 to +0.08 (v2.26).</p>''',
    'T14b smoothing',
)
rep(
    '''all computed from the continuous smoothed values (the default for alignment and for the search):''',
    '''all computed from continuous frame values (latency hidden behind an exploratory toggle in Do-Pilot due to censoring):''',
    'T14c summaries',
)
rep(
    '''<p><b>Search.</b> NES (neural effect search) and its successor NESS test, neuron by neuron, whether a per-video summary differs between experimental groups (Bonferroni-corrected). They run on the smoothed values directly. Two ways''',
    '''<p><b>Search.</b> <b>NES</b> (kept fixed as originally defined) iteratively selects significant neurons (Bonferroni-corrected) and conditions on prior picks, stopping when no overlap remains. Its successor <b>NESS</b> selects by smallest p-value (Bonferroni) and places non-overlapping treatment markers into a set-aside set K so search continues rather than halting after one neuron, tagging each output clearly as <i>direct</i>, <i>set-aside marker</i>, or <i>undetermined</i>. Both search the first 128 or 256 Matryoshka neurons. Two ways''',
    'T14d search',
)

# T15 Limitations + ceiling insight + footer
rep(
    '''v2 has a precise nose-nose neuron and a precise nose-tail neuron (v1 vs v2, above), with these limits:''',
    '''v2's strongest mice sniffing neurons (#3461 nose-nose AP 0.268 with R1; #1780 nose-tail AP 0.207) already match the supervised whole-arena 5 fps ceiling (DINOv2 / V-JEPA 2 mil_ctx probes: AP 0.244–0.271 nose-nose, 0.236 nose-tail), showing that the SAE extracts nearly all available signal from full-frame 5 fps tokens — with these limits:''',
    'T15a limitations ceiling insight',
)
rep(
    '''<b>Ruled out:</b> video encoders (V-JEPA 2), temporal context channels, pair tokens, invariance losses, the other sparsity variants, 8192 neurons, unions of 20 dictionaries, whitening, ICA, cluster-balanced sampling, resolutions from 512 to 1408 px, spatial context (3 × 3 with 8192 neurons did not hold up on fresh runs), wider animal masks (M1 / M2, step b). Numbers under “Tried and discarded”.''',
    '''<b>Ruled out (7 consecutive SAE/backbone rounds on 5 fps full-arena frames):</b> V-JEPA 2, motion inputs (VPk16), temporal context/contrastive losses (PB, TSr), contact-balanced batching (CBAL), 5×5 local spatial context (CTX), dedicated contact-only SAEs, pair tokens, invariance losses, other sparsity/width variants, whitening/ICA, and wider masks M1/M2. Numbers under “Tried and discarded”.''',
    'T15b ruled out updated',
)
rep(
    '''The frozen recipe was chosen on it; our own labels chose only the run and the neuron, and ants gained nothing over v1.''',
    '''The v2 recipe was chosen on public benchmarks; lab labels chose only the seed and neuron. With R1 + mass readout (v2.26), ants #49 now beats v1 #90 (AP 0.831 vs 0.785, AUROC 0.917 vs 0.89).''',
    'T16 transfer',
)

# T17 Footer (clean, zero stale "running" claims)
a = s.index('<footer>')
b = s.index('</footer>', a) + len('</footer>')
s = (
    s[:a]
    + '''<footer>
  <div>
    <h3>Next (v3)</h3>
    <ul>
      <li>Animal-centric high-resolution crops (foveation) around interacting mice to break the ~0.27 full-arena 5 fps ceiling</li>
      <li>Higher frame rate (15–30 fps) for brief sniffing contacts</li>
      <li>Paired NESS with set-aside marker tags in Do-Pilot</li>
    </ul>
  </div>
  <div>
    <h3>Known open items</h3>
    <ul>
      <li>Rare mice sniffing neurons (#3461, #1780) sit in Matryoshka levels 4–5 (outside the 256-neuron search budget)</li>
      <li>Inter-annotator disagreement on mice nose-tail (AP 0.370 on MB vs 0.074–0.080 on SD/MF)</li>
      <li>Per-video seconds in mice need label-fitted calibration; use as a ranking without labels</li>
    </ul>
  </div>
  <div>
    <h3>Code &amp; reports</h3>
    <ul>
      <li><span class="mono">src/eci/v2/</span>, <span class="mono">src/eci/dines.py</span>, <span class="mono">configs/eci_v2/</span></li>
      <li>v2 training &amp; figure: <span class="mono">scripts/eci/v2/v27_train.py</span>, <span class="mono">v29_train.py</span>, <span class="mono">fig_pipeline_v2f.py</span></li>
      <li>Audits &amp; ablations: <span class="mono">results/vision/eci_v2_10/</span>, <span class="mono">eci_v2_12t/</span>, <span class="mono">eci_v216/</span>, <span class="mono">eci_v218/</span>, <span class="mono">eci_v223_interp/</span>, <span class="mono">eci_v224_annalign/</span>, <span class="mono">eci_v225/</span>, <span class="mono">eci_v226/</span></li>
    </ul>
  </div>
</footer>'''
    + s[b:]
)
n_ed.append('T17 footer')

# T18 smoothing chips + alt texts
for a, b, c in [
    ('<span class="chip kept">0.6 s kept</span>', '<span class="chip pending">superseded</span>', 2),
    ('Rows marked <span class="chip pending">superseded</span> belong to v1.',
     'Rows marked <span class="chip pending">superseded</span> belong to v1 or the October model.', 1),
    ('Smoothed, no threshold (v2)', 'Smoothed, no threshold', 1),
    ('alt="Block b: token grid, animal mask, DINOv2 token strips and sparse code."',
     'alt="Block b: token grid, animal mask, DINOv3 token and sparse code."', 1),
    ('alt="Block d: time, bouts and latency per neuron."',
     'alt="Block d: mean, bouts and latency per neuron."', 1),
]:
    assert s.count(a) == c, (a, s.count(a))
    s = s.replace(a, b)
n_ed.append('T18 chips and alt texts')

(R / 'draft_repr_page/index.html').write_text(s)
print(len(n_ed), 'edits applied:', n_ed)
for w in ('rozen v2', 'the frozen model', 'FROZEN', 'being re-run', 're-test running', 'Re-test running', 'Running; not scored'):
    print(f'  check {w!r}:', s.count(w))
