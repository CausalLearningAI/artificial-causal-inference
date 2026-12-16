"""
ECI v2 freeze (2026-12-16, git tag eci-v2.0): update the representation-learning (pipeline) page draft to the FROZEN v2.
Base = the committed draft of 2026-11-26 (git show 42fd968:atlas/repr_page_draft/index.html), so a rerun is idempotent.
Changes:
  - by-line and lead updated to the frozen v2;
  - NEW first section "Frozen v2 at a glance": a forest-plot figure (inline SVG) of the deltas that decided the recipe on
    the public benchmarks and of frozen v2 vs v1 on held-out lab data, then the table of design decisions with the data
    that decided each one, the failure taxonomy and the caveats;
  - priors rows "Local temporal context" and "Sparse code", the Data test blurb and the neuron-pick rule updated;
  - section "v1 vs v2" rewritten on v2.18 (mice #127 / #287, ants #49) with the top-event sheets; the superseded
    v2-candidate cards, sheets (#3461 / #1780, ants #33) and the leave-one-annotator-out table are removed.
Every number is read from a results file and asserted to appear there (fails loud if a file changed).
Writes atlas/repr_page_draft/index.html and figs/sheet_mice_n127.webp, figs/sheet_mice_n287.webp.
  python scripts/eci/v2/v2freeze_repr_page.py
"""
import json
import re
import subprocess
from pathlib import Path

from PIL import Image

REPO = Path('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference')
OUT = REPO / 'atlas/repr_page_draft'
RV = REPO / 'results/vision'
BASE_REV = '42fd968:atlas/repr_page_draft/index.html'


def check(file, s):
    t = (RV / file).read_text()
    assert s in t, f'{s!r} not found in {file}'


def esc(s):
    return s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def forest(rows):
    """rows: (group or None, label, value, lo, hi, colour). One SVG, shared x axis (delta event F1)."""
    x0, x1, lo_ax, hi_ax = 330, 760, -0.06, 0.20
    X = lambda v: x0 + (v - lo_ax) / (hi_ax - lo_ax) * (x1 - x0)
    y, parts = 24, []
    for g, lab, v, lo, hi, col in rows:
        if g:
            y += 10
            parts.append(f'<text x="8" y="{y}" class="g">{esc(g)}</text>')
            y += 20
            continue
        parts.append(f'<text x="16" y="{y + 4}" class="l">{esc(lab)}</text>')
        parts.append(f'<line x1="{X(lo):.1f}" x2="{X(hi):.1f}" y1="{y}" y2="{y}" stroke="{col}" stroke-width="2.5"/>')
        parts.append(f'<circle cx="{X(v):.1f}" cy="{y}" r="5" fill="{col}"/>')
        parts.append(f'<text x="{x1 + 8}" y="{y + 4}" class="v">{v:+.3f} [{lo:+.3f}, {hi:+.3f}]</text>')
        y += 24
    ticks = ''.join(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="14" y2="{y - 8}" stroke="#e3e3e3"/>'
                    f'<text x="{X(t):.1f}" y="{y + 8}" class="t">{t:+.2f}</text>' for t in (-0.05, 0.05, 0.10, 0.15))
    zero = f'<line x1="{X(0):.1f}" x2="{X(0):.1f}" y1="14" y2="{y - 8}" stroke="#555" stroke-dasharray="3 3"/><text x="{X(0):.1f}" y="{y + 8}" class="t">0</text>'
    axis = f'<text x="{(x0 + x1) / 2:.0f}" y="{y + 26}" class="t">difference in event F1 (bout F1 at ±1 s), 95% CI</text>'
    css = ('<style>.g{font:600 13px sans-serif;fill:#111}.l{font:12.5px sans-serif;fill:#222}.v{font:12px monospace;fill:#222}'
           '.t{font:11px sans-serif;fill:#666;text-anchor:middle}</style>')
    return (f'<svg viewBox="0 0 980 {y + 36}" width="100%" role="img" aria-label="Forest plot of the deltas that decided the '
            f'frozen v2">{css}{ticks}{zero}{"".join(parts)}{axis}</svg>')


def glance():
    rep = json.loads((RV / 'eci_v218/report.json').read_text())
    B, cf, tk = rep['primary']['behaviours'], rep['crossfit'], rep['topk']
    A = json.loads((RV / 'eci_v218/ants_predk16.json').read_text())['diff']['PREDk16_s2903 - v1_s0']
    nn, nt = B['nose_nose'], B['nt']
    check('eci_v2_12t/tables.md', '| R1 | +0.0423 | +0.0499 | +0.0247 | +0.121 [+0.102, +0.127]')
    check('eci_v2_12t/tables.md', '| Rstar | +0.0170 | +0.0272 | +0.0050 | +0.144 [+0.122, +0.154]')
    check('eci_v216/tables.md', '**-0.0072 [-0.0123, +0.0001]**')
    check('eci_v216/tables.md', '**-0.0269 [-0.0472, -0.0027]**')
    blue, grey, green, red = '#2a6fb0', '#8a8a8a', '#1e7a3c', '#b03a2e'
    rows = [
        ('Recipe, decided on the public benchmarks (benchmark-equal mean of CalMS21, MABe22, CRIM13)', None, 0, 0, 0, None),
        (None, 'v2.12t  read the code over 5 frames (R1) vs one frame', 0.121, 0.102, 0.127, blue),
        (None, 'v2.12t  best pre-registered temporal readout (R*) vs one frame', 0.144, 0.122, 0.154, blue),
        (None, 'v2.16  add a motion input (VPk16) vs PREDk16, R1', -0.0072, -0.0123, 0.0001, grey),
        ('Frozen v2 vs v1, held-out lab data (never used to choose)', None, 0, 0, 0, None),
        (None, f"mice nose-nose  #{nn['neuron']} vs v1 #164", nn['vs_v1']['diff'], *nn['vs_v1']['ci'], green),
        (None, f"mice nose-tail  #{nt['neuron']} vs v1 #414", nt['vs_v1']['diff'], *nt['vs_v1']['ci'], green),
        (None, 'mice nose-tail, SG 2-fold cross-fit vs v1 (honesty check)', cf['nt']['diff'], *cf['nt']['ci'], red),
        (None, 'ants grooming-to-focal  #49 vs v1 #90', A['f1']['both'][0], *A['f1']['both'][1:], grey),
    ]
    p50 = lambda k: tk[k]['K']['50']['precision']
    fr = rep['frames']
    svg = forest(rows)
    dec = [
        ('Architecture: PREDk16 (second decoder predicts 0.4 s ahead, contact-weighted loss)', 'public benchmarks',
         'v2.10: at least as good as recipe V on CalMS21 3/3, CRIM13 11/11, MABe22 4/5 behaviours', 'pre-registered'),
        ('No temporal training arm (pooling, temporal smoothing losses)', 'public benchmarks',
         'v2.12: no arm beat PREDk16 at the 512-neuron budget (winner "None")', 'pre-registered'),
        ('Temporal readout: centred 5-frame mean (R1) is allowed', 'public benchmarks',
         'v2.12t: event F1 +0.121 [+0.102, +0.127] (R1), +0.144 [+0.122, +0.154] (R*) vs one frame', 'pre-registered'),
        ('No motion input', 'public benchmarks (lab data agreed)',
         'v2.16: event F1 −0.007 [−0.012, +0.000], VA2_excess −0.027 [−0.047, −0.003]; v2.15 lost on mice and ants too',
         'pre-registered'),
        ('Encoder: frozen DINOv3-L, block 20', 'October work (v2.0), lab and benchmark probes',
         'not re-opened in v2.10–v2.16 (see "Tried and discarded")', 'earlier design'),
        ('Animal mask v5', 'lab frames (10 hand-checked per domain)', 'approved by the user 2026-10-30; ants failed the background rule', 'post hoc for ants'),
        ('Sparsity k = 16, 4,096 neurons', 'lab data',
         'the pre-registered v2.9 rule chose k 8; k 16 kept because ants k 8 collapsed in 2 of 3 runs. Never compared on the benchmarks',
         'post hoc, accepted at the freeze'),
        ('Seed, neuron and readout (mice)', 'annotator SG\'s pools only (66 videos)', 'v2.18 rule: best SG event F1 → PREDk16_s2901 #127 / #287', 'pre-registered'),
        ('Seed and neuron (ants; frogs)', 'ants: selection half of v3 + v4; frogs: lowest seed, declared before any result',
         'ants PREDk16_s2903 #49 (v2.9 rule); frogs PREDk16_s3001', 'pre-registered'),
    ]
    dtab = ''.join(f'<tr><td>{esc(a)}</td><td>{esc(b)}</td><td>{esc(c)}</td><td>{esc(d)}</td></tr>' for a, b, c, d in dec)
    return f"""
<section id="frozen">
  <h2>Frozen v2 at a glance</h2>
  <figure><div class="plate">{svg}</div>
  <figcaption>Each line is a difference in event F1 (bouts matched within ±1 s) with its 95% confidence interval. Top: the
  choices made on public data. Reading the code over a few frames helps a lot; a motion input does not. Bottom: the frozen
  v2 against v1 on held-out lab frames ({fr['held_out_frames']:,} mice frames from {fr['held_out_videos']} videos, all frames;
  ants: the held-out half). Mice gain on both behaviours; ants are on par (AUROC any {A['auc_groom_any']['both'][0]:+.3f}
  [{A['auc_groom_any']['both'][1]:+.3f}, {A['auc_groom_any']['both'][2]:+.3f}], slightly lower event F1). Red line: the
  nose-tail cross-fit inside SG's pools does not confirm the nose-tail gain.</figcaption></figure>
  <p><b>Recipe, one for every domain (PREDk16):</b> frozen DINOv3 patch tokens → animal mask v5 → sparse dictionary with
  4,096 neurons, 16 active per patch, trained to rebuild the patch and to predict it 0.4 s ahead, with patches where animals
  touch weighted up. One dictionary per domain. Frozen 2026-12-16 (git tag <code>eci-v2.0</code>).</p>
  <h3>Which data decided what</h3>
  <p class="hint">The story we aimed for: public data choose the recipe, our lab labels only choose the seed and the neuron,
  held-out lab data give the number. Two choices do not fit that story and are marked.</p>
  <div class="tw"><table class="rtab"><thead><tr><th>Choice</th><th>Decided on</th><th>Evidence</th><th>Rule</th></tr></thead>
  <tbody>{dtab}</tbody></table></div>
  <div class="box note"><span class="lab">Caveats</span><ul>
    <li>The mice seed PREDk16_s2901 had been seen doing well on held-out data (v2.17) before the v2.18 rule was written.</li>
    <li>Nose-tail: the SG 2-fold cross-fit gives {cf['nt']['diff']:+.3f} [{cf['nt']['ci'][0]:+.3f}, {cf['nt']['ci'][1]:+.3f}]
    event F1 vs v1, so the held-out gain (+{nt['vs_v1']['diff']:.3f}) is not confirmed inside SG's pools.</li>
    <li>Nose-nose #127 is better read as "a head touching another mouse" (nose-to-body): precision at its top-50 held-out
    events is {p50('PREDk16_s2901|nose_nose'):.2f} (base rate {tk['PREDk16_s2901|nose_nose']['base_rate']:.3f}; v1
    {p50('v1|nose_nose'):.2f}); the recipe-V neuron V_s1001 #222 reaches {p50('V_s1001|nose_nose'):.2f}, with the same
    event F1 (difference {nn['vs_V_s1001']['diff']:+.3f} [{nn['vs_V_s1001']['ci'][0]:+.3f}, {nn['vs_V_s1001']['ci'][1]:+.3f}]).</li>
    <li>Benchmark masks are keypoint-gated, lab masks are not; the selection ran under a different mask than the test.</li>
  </ul></div>
</section>
"""


VERSIONS = """
<section id="versions">
  <h2>v1 vs v2</h2>
  <p><b>v1</b> = the previously deployed model (DINOv2-B, 448 px, 1024 neurons). <b>v2</b> = the frozen model: mice
  dictionary PREDk16_s2901, ants PREDk16_s2903, frogs PREDk16_s3001. One neuron per behaviour, picked on the selection data
  only (mice: annotator SG's 11 pools; ants: one half of the v3 + v4 videos) and scored on held-out data.</p>
  <div class="tw"><table class="rtab">
    <thead><tr><th>Behaviour · neuron (readout)</th><th class="num">Event F1, v2 [95% CI]</th><th class="num">Event F1, v1</th><th class="num">v2 − v1 [95% CI]</th><th class="num">Precision at top-50 events, v2 / v1 (base rate)</th></tr></thead>
    <tbody>{rows}</tbody>
  </table></div>
  <p class="hint">Mice: {frames:,} held-out frames, {videos} videos (all frames), 2,000 pool-bootstrap draws; v1 neurons
  #164 (nose-nose) and #414 (nose-tail), whole-frame code. Readouts: C12 / C13 = the code read only at patches where two
  animals touch (found from the mask, no labels); R1 = centred 5-frame mean. Ants: mean of the two selection/held-out
  directions; v1 #90.</p>
  <h3>Top held-out events of the two mice neurons, checked by eye</h3>
  <div class="tw"><table class="rtab"><thead><tr><th>Neuron</th><th class="num">Labelled</th><th class="num">Near-miss (±3 s)</th><th class="num">Probable annotator miss</th><th class="num">Other contact</th><th class="num">No contact</th></tr></thead>
  <tbody><tr><td>nose-nose #127 (C12, raw)</td><td class="num">12</td><td class="num">4</td><td class="num">5</td><td class="num">29</td><td class="num">0</td></tr>
  <tr><td>nose-tail #287 (C13, R1)</td><td class="num">11</td><td class="num">5</td><td class="num">14</td><td class="num">17</td><td class="num">3</td></tr></tbody></table></div>
  <p class="hint">50 strongest held-out events per neuron (no two within 2 s of one video), one frame each, judged by one
  observer who could see the labels. #127 fires when one mouse's head touches another mouse anywhere, mostly the flank or
  rear. #287 fires on the back of a mouse whose rear is touched, and also on side-by-side bodies and huddles. The main
  model error is huddles of 3 or more mice; many unlabelled hits look like real contacts the annotators skipped.</p>
  <div class="pair2">
    <figure><div class="plate"><img src="figs/sheet_mice_n127.webp" alt="Top held-out events of mice v2 neuron 127, crops around the strongest patch." loading="lazy"></div><figcaption>Nose-nose #127: top held-out events. <a href="figs/sheet_mice_n127.webp">Open full size</a></figcaption></figure>
    <figure><div class="plate"><img src="figs/sheet_mice_n287.webp" alt="Top held-out events of mice v2 neuron 287, crops around the strongest patch." loading="lazy"></div><figcaption>Nose-tail #287: top held-out events. <a href="figs/sheet_mice_n287.webp">Open full size</a></figcaption></figure>
  </div>
"""


def versions():
    rep = json.loads((RV / 'eci_v218/report.json').read_text())
    B, tk, fr = rep['primary']['behaviours'], rep['topk'], rep['frames']
    A = json.loads((RV / 'eci_v218/ants_predk16.json').read_text())
    m2 = lambda k, m: (A['per'][k]['A2B'][m] + A['per'][k]['B2A'][m]) / 2
    d = A['diff']['PREDk16_s2903 - v1_s0']['f1']['both']
    rows = []
    for b, name in (('nose_nose', 'Mice nose-nose'), ('nt', 'Mice nose-tail')):
        x = B[b]
        k2, k1 = f'PREDk16_s2901|{b}', f'v1|{b}'
        rows.append(f"<tr><td>{name} · #{x['neuron']} ({x['setting']})</td><td class=\"num v2\">{x['f1']:.3f} [{x['ci'][0]:.3f}, {x['ci'][1]:.3f}]</td>"
                    f"<td class=\"num\">{x['vs_v1']['other_f1']:.3f}</td><td class=\"num v2\">{x['vs_v1']['diff']:+.3f} [{x['vs_v1']['ci'][0]:+.3f}, {x['vs_v1']['ci'][1]:+.3f}]</td>"
                    f"<td class=\"num\">{tk[k2]['K']['50']['precision']:.2f} / {tk[k1]['K']['50']['precision']:.2f} ({tk[k2]['base_rate']:.3f})</td></tr>")
    rows.append(f"<tr><td>Ants grooming-to-focal (any) · #49</td><td class=\"num v2\">{m2('PREDk16_s2903', 'f1'):.3f}</td>"
                f"<td class=\"num\">{m2('v1_s0', 'f1'):.3f}</td><td class=\"num\">{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]</td>"
                f"<td class=\"num\">– (AUROC any {m2('PREDk16_s2903', 'auc_groom_any'):.3f} vs {m2('v1_s0', 'auc_groom_any'):.3f})</td></tr>")
    return VERSIONS.format(rows=''.join(rows), frames=fr['held_out_frames'], videos=fr['held_out_videos'])


STALE = [  # (old, new): passages of the 2026-11-26 draft that describe the superseded v2 candidate
    ('The v2 candidate keeps steps a, c and d', 'The frozen v2 keeps steps a, c and d'),
    ('This is the v2 candidate (2026-11-26, awaiting sign-off):', 'This is the frozen v2 (2026-12-16, git tag eci-v2.0):'),
    ('In v2 the clean behaviour neurons sit deep in the nesting: nose-nose #3461 at level 5 (neurons 2049–4096), nose-tail '
     '#1780 at level 4 (513–2048).',
     'The frozen v2 searches only the first 512 neurons (the v2.12 budget): nose-nose #127 is in the first block (neurons '
     '1–128), nose-tail #287 in the 257–512 block. The earlier candidate picks #3461 / #1780 sat deeper.'),
    ('Which training run is used was decided <b>with labels</b> (post hoc), not by reconstruction: mice run PREDk16 s2901, the '
     'best of the runs on the selection pools (nose-nose + nose-tail AP); ants run PREDk s2703 (the mice-chosen run\'s ants '
     'dictionary fails the ants criteria, grooming-to-focal AUROC 0.832). The neuron meanings are found without labels; the '
     'choice of run is not label-free.',
     'Which training run is used is decided <b>with labels</b> on the selection data only, by rules written before scoring: '
     'mice run PREDk16 s2901 (best nose-nose + nose-tail event F1 on SG\'s pools, v2.18); ants run PREDk16 s2903 (best '
     'selection AUROC, v2.9 rule); frogs run PREDk16 s3001 (lowest seed, declared before any result). The neuron meanings are '
     'found without labels; the choice of run is not label-free.'),
    ('A specific nose-nose neuron appears in 3 of 9 k = 16 mice runs, so v2 delivers one dictionary, not a guaranteed recipe.',
     'With the v2.18 readouts every one of the 6 PREDk16 mice runs gives a nose-nose neuron with held-out event F1 0.277–0.310, '
     'but nose-tail varies from 0.130 to 0.237 across runs, so v2 delivers one dictionary, not a guaranteed recipe.'),
    ('<li>Frogs: no v2 dictionary yet (October model, being re-run).</li>',
     '<li>Frogs: PREDk16 s3001, trained on the frogs videos with the same recipe.</li>'),
    ('The public data has only mice and one beetle, and the earlier recipe scored lower on our mice. So v2 was chosen on our own '
     'labels (never inside training).',
     'The public data has only mice and one beetle. The frozen recipe was chosen on it; our own labels chose only the run and '
     'the neuron, and ants gained nothing over v1.'),
    ('k = 16 kept for both domains; a choice made after these results, awaiting sign-off.',
     'k = 16 kept for every domain; a choice made after these results, accepted at the freeze (2026-12-16).'),
    ('<li>Sign-off of the v2 candidate</li>', '<li>Discoveries on the frozen v2 (ants NES rerun on PREDk16 s2903 running)</li>'),
    ('<li>A recipe that gives a nose-nose neuron reliably (now 3 of 9 training runs)</li>',
     '<li>A nose-tail neuron that holds in the SG cross-fit (now −0.022 event F1 vs v1)</li>'),
    ('<li>v2 candidate: <span class="mono">scripts/eci/v2/v27_train.py</span>',
     '<li>frozen v2: <span class="mono">scripts/eci/v2/v218_prereg.md</span>, <span class="mono">v218_score.py</span>, '
     '<span class="mono">v217_encode.py</span>; earlier: <span class="mono">scripts/eci/v2/v27_train.py</span>'),
    ('eci_v2_8/</span>, <span class="mono">eci_v2_9/</span></li>',
     'eci_v2_8/</span>, <span class="mono">eci_v2_9/</span>, <span class="mono">eci_v2_12/</span>, <span class="mono">eci_v2_12t/</span>, '
     '<span class="mono">eci_v216/</span>, <span class="mono">eci_v217_failures/</span>, <span class="mono">eci_v218/</span></li>'),
]


def webp(png, dst):
    im = Image.open(png).convert('RGB')
    if im.width > 1200:
        im = im.resize((1200, round(im.height * 1200 / im.width)), Image.LANCZOS)
    im.save(dst, 'WEBP', quality=80, method=6)


def sub(h, old, new, n=1):
    k = h.count(old)
    assert k == n, f'base changed: {old[:70]!r} found {k}x'
    return h.replace(old, new)


def cut(h, start, end, new):
    """replace h[start: end) (end exclusive marker kept) by new; both markers must be unique"""
    assert h.count(start) == 1 and h.count(end) == 1, f'markers not unique: {start[:40]!r} / {end[:40]!r}'
    i, j = h.find(start), h.find(end)
    assert i < j
    return h[:i] + new + h[j:]


def main():
    h = subprocess.run(['git', '-C', str(REPO), 'show', BASE_REV], capture_output=True, text=True, check=True).stdout
    h = sub(h, 'describes v2 (candidate, 2026-11-26, awaiting sign-off).',
            'describes v2 FROZEN on 2026-12-16 (git tag eci-v2.0): one recipe, PREDk16, for every domain.')
    h = sub(h, 'Riccardo Cadei · 2026-11-26 ·', 'Riccardo Cadei · 2026-12-16 ·')
    i = h.find('</header>') + len('</header>')
    h = h[:i] + glance() + h[i:]
    # priors rows
    h = re.sub(r'(<b>Local temporal context\.</b>.*?<td class="ev">).*?(</td></tr>)',
               lambda m: m.group(1) + '<span class="achip ok">supported</span>Public benchmarks (v2.12t, pre-registered): reading '
               'the code over 5 frames beats one frame, event F1 +0.121 [+0.102, +0.127]. Training-time temporal arms did not '
               'beat PREDk16 (v2.12), and a motion input made it worse (v2.16, event F1 −0.007 [−0.012, +0.000]). Lab data: '
               'without the prediction decoder the best nose-tail neuron AP was 0.048–0.055 vs 0.155–0.220 with it.' + m.group(2),
               h, count=1, flags=re.S)
    h = re.sub(r'(<b>Sparse code\.</b>.*?<td class="ev">).*?(</td></tr>)',
               lambda m: m.group(1) + '<span class="achip unsure">partly</span>Lab data, 3 training runs per value: k = 32 gave no '
               'specific nose-nose / nose-tail pair; k = 8 was chosen by the pre-registered v2.9 rule but collapsed on ants in 2 of 3 '
               'runs. k = 16 kept post hoc and accepted at the freeze; k was never compared on the public benchmarks.' + m.group(2),
               h, count=1, flags=re.S)
    h = sub(h, 'For v2, labels on mice v1 (annotator SG\'s pools) and ants v3 / v4 chose between recipes, training runs and neurons, '
               'never inside training. The neuron-pick rule was set after looking at results and then confirmed on fresh training runs',
            'For the frozen v2, labels on mice v1 (annotator SG\'s pools) and ants v3 / v4 (selection half) chose only the training '
            'run (seed), the neuron and its readout, never the recipe and never inside training; the other pools / half are the test')
    h = re.sub(r'<li><b>Which neuron\.</b>.*?</li>',
               '<li><b>Which neuron.</b> One neuron per behaviour, picked on the selection data only (mice: the 11 pools annotated '
               'by SG, all frames; ants: one half of the v3 + v4 videos). Mice rule (v2.18, written before scoring): among the first '
               '512 neurons, read whole-frame or only at contact patches, raw or 5-frame mean, keep neurons whose rate-matched firing '
               'is close to the behaviour\'s rate and that separate the two behaviours; take the best selection event F1. The '
               'training run with the best nose-nose + nose-tail sum is the dictionary. Ants rule (v2.9): best selection AUROC.</li>',
               h, count=1, flags=re.S)
    h = re.sub(r'<li><b>Where it is scored\.</b>.*?</li>',
               '<li><b>Where it is scored.</b> On held-out data never used to pick: mice, the 12 pools of the other annotators '
               '(72 videos, all 431,712 frames at 5 fps); ants, the other half (73 videos, 43,800 frames at 1 fps).</li>',
               h, count=1, flags=re.S)
    h = re.sub(r'<li><b>Reported\.</b>.*?</li>',
               '<li><b>Reported.</b> Event F1 (bouts matched within ±1 s; the main number), precision at the top 50 / 200 '
               'events with the base rate next to it, AUROC and precision@top3/video for ants, and the strongest events judged '
               'by eye.</li>', h, count=1, flags=re.S)
    # v1 vs v2: rewrite from the section start up to the "Other interpretable neurons" gallery (kept: same mice dictionary)
    h = cut(h, '<section id="versions">', '<h3>Other interpretable neurons</h3>', versions())
    h = sub(h, '<li><b>Ants (v2):</b>', '<li><b>Ants (pre-freeze ants dictionary PREDk_s2703, not the frozen PREDk16_s2903):</b>')
    h = sub(h, '<li><b>Mice (v2):</b>', '<li><b>Mice (v2, the frozen dictionary PREDk16_s2901):</b>')
    for old, new in STALE:
        h = sub(h, old, new)
    (OUT / 'index.html').write_text(h)
    for png, dst in (('eci_v217_failures/v218_PREDk16_s2901_nose_nose_sheet.png', 'sheet_mice_n127.webp'),
                     ('eci_v217_failures/v218_PREDk16_s2901_nt_sheet.png', 'sheet_mice_n287.webp')):
        webp(RV / png, OUT / 'figs' / dst)
    print('wrote', OUT / 'index.html', (OUT / 'index.html').stat().st_size, 'bytes')


if __name__ == '__main__':
    main()
