"""Build atlas/draft_repr_page/index.html from the live snapshot (atlas/repr_page_draft/index.html, 1797494231-588b)."""
import re
from pathlib import Path
R = Path('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/atlas')
s = (R / 'repr_page_draft/index.html').read_text()
n_ed = []
def rep(a, b, tag):
    global s
    assert s.count(a) == 1, (tag, s.count(a))
    s = s.replace(a, b); n_ed.append(tag)

# T1 byline
rep('''<div class="by">Riccardo Cadei · 2026-12-16 · describes v2 FROZEN on 2026-12-16 (git tag eci-v2.0): one recipe, PREDk16, for every domain. Blocks marked <span class="oct">October model</span> still show the model of 2026-10-25 and are being re-run.</div>''',
    '''<div class="by">Riccardo Cadei · 2026-12-18 · describes the model v2. Blocks marked <span class="oct">October model</span> show the earlier 2048-neuron model of 2026-10-25.</div>''', 'T1 byline')
# T2 remove the "Frozen v2 at a glance" section
a = s.index('<section id="frozen">'); b = s.index('</section>', a) + len('</section>')
s = s[:a] + s[b:].lstrip('\n'); n_ed.append('T2 remove at-a-glance section')
s = s.replace('</header>\n\n\n<figure>', '</header>\n\n<figure>')
# T3 figure caption
a = s.index('<figcaption><span class="oct">October model</span> The example neurons'); b = s.index('</figcaption>', a) + len('</figcaption>')
s = s[:a] + ('<figcaption>Same recipe for every domain. <b>a</b> the video at native resolution in canonical orientation; '
             '<b>b</b> DINOv3-L tokens of a frame, tokens outside the animal mask (mask v5) dropped, each kept token encoded by a '
             '4096-neuron sparse dictionary; <b>c</b> one neuron\'s activation, the maximum over kept tokens per frame, kept '
             'continuous; <b>d</b> the video representation: for every neuron, the mean, bout rate and latency of its frame '
             'values (bouts and latency: frame value c above the neuron\'s pooled 95th percentile). Neurons shown, picked by a fixed rule: ants #49 and mice #127, '
             'the v2 neurons for grooming-to-focal and nose-nose (v1 vs v2, below); frogs #122, the search hit with the smallest '
             'p (FoxP1 &gt; WT, confounded with recording session). <a href="fig_pipeline_v2.webp">Open full size</a></figcaption>') + s[b:]
n_ed.append('T3 figure caption')
# T4 Tried and discarded: motion input (was only in the removed forest plot / table)
rep('''      <li><span class="stp">b</span><b>Temporal channels</b>:''',
    '''      <li><span class="stp">b</span><b>Motion input</b> (VPk16: token plus its change over ±1 frame): benchmark event F1 −0.007 [−0.012, +0.000] against PREDk16; lower on mice and ants too.</li>
      <li><span class="stp">b</span><b>Temporal channels</b>:''', 'T4 motion input row')
# T5 priors row "Local temporal context": where it enters
rep('''code from one frame, trained to also predict 0.4 s ahead; 0.6 s smoothing and bouts (3-state model) after training''',
    '''code from one frame, trained to also predict 0.4 s ahead; bouts after training''', 'T5 prior temporal row')
# T6 data / test block
rep('''For the frozen v2, labels on mice v1''', '''For v2, labels on mice v1''', 'T6 data test block')
# T7 v1 vs v2 paragraph
rep('''<b>v2</b> = the frozen model: mice
  dictionary''', '''<b>v2</b> = mice
  dictionary''', 'T7 v1 vs v2 definition')
# T8 other interpretable neurons
rep('''<b>Mice (v2, the frozen dictionary PREDk16_s2901):</b>''', '''<b>Mice (v2, PREDk16_s2901):</b>''', 'T8a gallery mice')
rep('''<b>Ants (pre-freeze ants dictionary PREDk_s2703, not the frozen PREDk16_s2903):</b>''',
    '''<b>Ants (an earlier dictionary, PREDk_s2703, not the v2 PREDk16_s2903):</b>''', 'T8b gallery ants')
# T9 step-by-step intro
rep('''This is the frozen v2 (2026-12-16, git tag eci-v2.0): the October model's steps a, c and d, with a new animal mask and a new dictionary in step b (training code <span class="mono">scripts/eci/v2/v27_train.py</span>, <span class="mono">v29_train.py</span>; the October specification is <span class="mono">configs/eci_v2/representation.json</span>).''',
    '''This is v2 (fixed on 2026-12-16, git tag eci-v2.0; training code <span class="mono">scripts/eci/v2/v27_train.py</span>, <span class="mono">v29_train.py</span>).''', 'T9 step intro')
# T10 temporal context summary
rep('''At readout, a 0.6 s smoothing (step d).<span class="achip ok">Local temporal context</span>''',
    '''No smoothing at readout (step d).<span class="achip ok">Local temporal context</span>''', 'T10 temporal summary')
# T11 mask open box: benchmark mask caveat (was in the removed caveats box)
rep('''<div class="box open"><span class="lab">Open</span><ul><li>Mask v5 is trained on SAM masks''',
    '''<div class="box open"><span class="lab">Open</span><ul><li>Benchmark masks are keypoint-gated, lab masks are not: the recipe was chosen under a different mask than the lab test.</li><li>Mask v5 is trained on SAM masks''', 'T11 mask caveat')
# T12 sparse dictionary v2 box: disclosure (was in the removed caveats box)
rep('''mice run PREDk16 s2901 (best nose-nose + nose-tail event F1 on SG's pools, v2.18);''',
    '''mice run PREDk16 s2901 (best nose-nose + nose-tail event F1 on SG's pools, v2.18; this run had already looked good on held-out data in v2.17, before the rule was written);''', 'T12 seed disclosure')
# T13 levels box
rep('''<li>The frozen v2 searches only the first 512 neurons (the v2.12 budget): nose-nose #127 is in the first block (neurons 1–128), nose-tail #287 in the 257–512 block. The earlier candidate picks #3461 / #1780 sat deeper.</li>''',
    '''<li>Behaviour neurons are picked among the first 512 neurons (the v2.12 budget): nose-nose #127 is in the first block (neurons 1–128), nose-tail #287 in the 257–512 block. The search (step d) reads the first 128 or 256.</li>''', 'T13 levels')
# T14 step d summary + smoothing + summaries + search
rep('''<span class="o">0.6 s centred smoothing, then per neuron and video: mean, bout rate, latency, all from the continuous smoothed values. No on/off state.<span class="achip ok">Local temporal context</span>''',
    '''<span class="o">Per neuron and video: mean, bout rate, latency, all from the continuous frame values. No smoothing, no on/off state.<span class="achip ok">Local temporal context</span>''', 'T14a step d summary')
rep('''<p><b>Smoothing.</b> Each neuron's frame values are averaged over the frame before, the frame itself and the frame after (0.6 s at 5 fps). This is the only temporal step in v2.</p>''',
    '''<p><b>Smoothing.</b> None in the search: the per-video summaries read the frame values as they are. Alignment may read a neuron through a centred 5-frame mean (±0.4 s, R1), chosen on the public benchmarks; the nose-tail neuron #287 is read this way.</p>''', 'T14b smoothing')
rep('''all computed from the continuous smoothed values (the default for alignment and for the search):''',
    '''all computed from the continuous frame values:''', 'T14c summaries')
rep('''<p><b>Search.</b> NES (neural effect search) and its successor NESS test, neuron by neuron, whether a per-video summary differs between experimental groups (Bonferroni-corrected). They run on the smoothed values directly. Two ways''',
    '''<p><b>Search.</b> NES (neural effect search) adds, round by round, the neuron whose per-video summary differs most clearly between experimental groups (smallest p, Bonferroni-corrected). Its successor NESS adds neurons forward by p and then checks each one backward given the others, with the animals' size per video as a covariate; it is not used for paired phase transitions, where the phase itself changes that size. Both read the first 128 or 256 neurons. Two ways''', 'T14d search')
# T15 limitations wording
rep('''v2 has a precise nose-nose neuron and a precise nose-tail neuron (v1 vs v2, above), with these limits:''',
    '''v2 has a nose-nose neuron and a nose-tail neuron that beat v1 on held-out event F1 (v1 vs v2, above), with these limits:''', 'T15 limitations')
rep('''The frozen recipe was chosen on it;''', '''The v2 recipe was chosen on it;''', 'T16 transfer')
# T17 footer
rep('''<li>Discoveries on the frozen v2 (ants NES rerun on PREDk16 s2903 running)</li>''', '''<li>Discoveries on v2 (do-pilot explorer)</li>''', 'T17a footer next')
rep('''<li>frozen v2: <span class="mono">scripts/eci/v2/v218_prereg.md</span>''',
    '''<li>v2: <span class="mono">scripts/eci/v2/v218_prereg.md</span>''', 'T17b footer code')
rep('''<span class="mono">v28_sheets.py</span></li>''', '''<span class="mono">v28_sheets.py</span>; figure: <span class="mono">scripts/eci/v2/fig_pipeline_v2f.py</span></li>''', 'T17c figure script')
# T18 smoothing rows that the v2 search no longer uses; one table label
for a, b, c in [('<span class="chip kept">0.6 s kept</span>', '<span class="chip pending">superseded</span>', 2),
                ('Rows marked <span class="chip pending">superseded</span> belong to v1.',
                 'Rows marked <span class="chip pending">superseded</span> belong to v1 or the October model.', 1),
                ('Smoothed, no threshold (v2)', 'Smoothed, no threshold', 1)]:
    assert s.count(a) == c, (a, s.count(a))
    s = s.replace(a, b)
n_ed.append('T18 smoothing chips')
# T19 alt texts of the step crops
for a, b in [('alt="Block b: token grid, animal mask, DINOv2 token strips and sparse code."',
              'alt="Block b: token grid, animal mask, DINOv3 token and sparse code."'),
             ('alt="Block d: time, bouts and latency per neuron."', 'alt="Block d: mean, bouts and latency per neuron."')]:
    assert s.count(a) == 1, a
    s = s.replace(a, b)
n_ed.append('T19 crop alt texts')
(R / 'draft_repr_page/index.html').write_text(s)
print(len(n_ed), 'edits:', n_ed)
for w in ('rozen v2', 'the frozen model', 'FROZEN', '0.6 s smoothing (step'):
    print(w, s.count(w))
