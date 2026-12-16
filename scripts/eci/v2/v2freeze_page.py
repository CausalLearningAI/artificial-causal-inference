"""
ECI v2 freeze (2026-12-16, git tag eci-v2.0): stage the do-pilot atlas page with the FROZEN v2 section (NOT published here).
Base page = the published snapshot atlas/index.html (v1 content unchanged). If the base already holds the frozen-v2 box
(published version 65 onwards), only its script (data + renderer) is replaced. Otherwise:
  1. The old 'new' model of the interactive explorer (the v2.0 dictionaries of 2026-10-20) is relabelled
     'v2.0 (superseded)' everywhere it is named (model menu, Details table, tooltips); its data are untouched.
  2. A button 'v2 (frozen)' next to 'Alignment' opens a box with: the frozen recipe and which data decided each choice,
     the four frozen neurons vs v1 (numbers read from results/vision/eci_v218/{report,ants_predk16}.json and the frogs
     row of results/vision/eci_v212d/proposal.json), their top-event sheets, and the ranked discovery candidates of
     results/vision/eci_v212d/proposal.json (each labelled with the dictionary it was computed on) with sheets.
Images: PNG -> webp (<= 1000 px wide) in atlas/draft_v2_frozen/v2f/, referenced by relative path. The explorer clip packs
are unchanged, so atlas/asset_map.json stays valid as is.
  python scripts/eci/v2/v2freeze_page.py
"""
import hashlib
import json
import subprocess
import time
from pathlib import Path

from PIL import Image

REPO = Path('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference')
BASE = REPO / 'atlas/index.html'
OUT = REPO / 'atlas/draft_v2_frozen'
RV = REPO / 'results/vision'
PROP = RV / 'eci_v212d/proposal.json'

RELABEL = [  # (old, new, expected count) on the published page; asserted so a changed base page fails loud
    ("['new','v2']", "['new','v2.0 (superseded)']", 1),
    ("new:'v2'}, MSHORT", "new:'v2.0 (superseded)'}, MSHORT", 1),
    ("MSHORT = {v0:'v0', online:'v1', new:'v2'}", "MSHORT = {v0:'v0', online:'v1', new:'v2.0'}", 1),
    ('v1 = deployed, v2 = frozen">Model', 'v1 = deployed, v2.0 = the first v2 dictionaries (superseded on 2026-12-16; '
     'the frozen v2 is in the v2 (frozen) box)">Model', 1),
    ('<th>v2 (frozen)</th>', '<th>v2.0 (superseded)</th>', 1),
    ('"new":"v2 (frozen 2026-10-20):', '"new":"v2.0 (frozen 2026-10-20, superseded 2026-12-16 by PREDk16; see the v2 (frozen) box):', None),
]

CSS = """
/* frozen v2 section */
.v2f{max-width:none;gap:12px}
.v2f .tag{display:inline-block;font:600 11px var(--mono);letter-spacing:.06em;background:var(--ok-bg,#e6f4ea);color:var(--ok,#1e6b35);border-radius:4px;padding:1px 6px;margin-left:6px;vertical-align:middle}
.v2f .pre{display:inline-block;font:600 11px var(--mono);background:var(--warn-bg);color:var(--warn);border-radius:4px;padding:1px 6px;margin-left:6px}
.v2f .cand{border:1px solid var(--line);border-radius:6px;padding:10px 12px;margin:8px 0;background:var(--bg)}
.v2f .cand h4{margin:0 0 4px 0;font-size:14px}
.v2f .meta{color:var(--muted);font-size:12.5px;margin-bottom:6px}
.v2f ul{margin:4px 0 6px 18px;padding:0}
.v2f li{margin:2px 0;font-size:13px}
.v2f .ev li{font:12px var(--mono)}
.v2f .lab{font-weight:600;font-size:12.5px;margin-top:6px}
.v2f .sh{display:flex;flex-wrap:wrap;gap:8px;margin-top:6px}
.v2f .sh img{max-width:480px;width:100%;border:1px solid var(--line);border-radius:4px}
.v2f table.nt{border-collapse:collapse;font-size:12.5px;margin:6px 0}
.v2f table.nt th,.v2f table.nt td{border-bottom:1px solid var(--line);padding:3px 8px;text-align:left;vertical-align:top}
.v2f table.nt td.n{font-family:var(--mono);white-space:nowrap}
.v2f details>summary{cursor:pointer;font-weight:600;font-size:13px;margin:6px 0}
"""
BTN = ('<button type="button" class="dbtn" id="v2fBtn" aria-expanded="false" aria-controls="v2fBox" '
       'title="The frozen v2 representation (2026-12-16): recipe, behaviour neurons vs v1, ranked discoveries">v2 (frozen)</button>')
BOX = '<div class="xbox spec v2f" id="v2fBox" hidden></div>'
JS = r"""
(function(){
const P = window.V2F;
const $q = s => document.querySelector(s);
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const btn = $q('#v2fBtn'), box = $q('#v2fBox');
btn.addEventListener('click', () => { box.hidden = !box.hidden; btn.setAttribute('aria-expanded', String(!box.hidden)); if(!box.hidden && !box.dataset.done){ draw(); box.dataset.done = '1'; } });
const list = (xs, cls) => `<ul class="${cls||''}">` + xs.map(x => `<li>${esc(x)}</li>`).join('') + '</ul>';
const sheets = im => im.length ? '<div class="sh">' + im.map(s => `<figure><img loading="lazy" src="${esc(s.src)}" alt="${esc(s.label)}"><figcaption class="meta">${esc(s.label)}</figcaption></figure>`).join('') + '</div>' : '';
function draw(){
  const R = P.rep;
  let h = `<h3>v2 representation <span class="tag">FROZEN ${esc(R.date)} · ${esc(R.tag)}</span></h3>`;
  h += `<p>${esc(R.recipe)}</p>`;
  h += '<div class="lab">Which data decided what</div>' + list(R.decided);
  h += '<div class="lab">Behaviour neurons: frozen v2 vs v1 (scored on held-out data the pick never saw)</div>';
  h += '<table class="nt"><thead><tr><th>domain · behaviour</th><th>v2 neuron</th><th>v1 neuron</th><th>metric</th><th>v2</th><th>v1</th><th>v2 − v1 [95% CI]</th><th>caveat</th></tr></thead><tbody>';
  h += R.neurons.map(r => `<tr><td>${esc(r.beh)}</td><td class="n">${esc(r.v2)}</td><td class="n">${esc(r.v1)}</td><td>${esc(r.metric)}</td><td class="n">${esc(r.v2val)}</td><td class="n">${esc(r.v1val)}</td><td class="n">${esc(r.diff)}</td><td>${esc(r.caveat)}</td></tr>`).join('');
  h += '</tbody></table>';
  h += (R.notes||[]).map(t => `<p class="meta">${esc(t)}</p>`).join('');
  h += '<details><summary>Top held-out events of the behaviour neurons (sheets)</summary>' + sheets(R.images) + '</details>';
  const D = P.disc;
  h += `<h3>Discoveries on the frozen v2 <span class="tag">RANKED</span></h3>`;
  h += D.preamble.map(t => `<p class="meta">${esc(t)}</p>`).join('');
  for(const c of D.candidates){
    const pre = c.pre_freeze ? '<span class="pre">pre-freeze ants dictionary</span>' : '';
    h += `<div class="cand"><h4>${c.rank}. ${esc(c.title)}${pre}</h4><div class="meta">${esc(c.contrast)} · <b>confidence:</b> ${esc(c.confidence)}${c.artefact? ' · artefact check: '+esc(c.artefact):''}</div>`;
    h += `<div class="lab">Plain reading</div><p>${esc(c.interpretation)}</p>`;
    h += '<div class="lab">Confounds and caveats</div>' + list(c.confounds);
    h += '<details><summary>Measured effects</summary><ul class="ev">' + c.evidence.map(e => `<li>${esc(e)}</li>`).join('') + '</ul></details>';
    h += '<details><summary>What would confirm it</summary>' + list(c.validation) + '</details>';
    if((c.images||[]).length) h += '<details><summary>Top-frame sheets</summary>' + sheets(c.images) + '</details>';
    h += '</div>';
  }
  for(const s of (D.sections||[])) h += `<div class="cand"><details><summary>${esc(s.title)}</summary>` + list(s.lines) + '</details></div>';
  box.innerHTML = h;
}
})();
"""


def webp(png, dst):
    im = Image.open(png).convert('RGB')
    if im.width > 1000:
        im = im.resize((1000, round(im.height * 1000 / im.width)), Image.LANCZOS)
    im.save(dst, 'WEBP', quality=80, method=6)


def f3(x):
    return f'{x:.3f}'


def ci(d, c):
    return f'{d:+.3f} [{c[0]:+.3f}, {c[1]:+.3f}]'


def representation(add_image):
    rep = json.loads((RV / 'eci_v218/report.json').read_text())
    B = rep['primary']['behaviours']
    cf = rep['crossfit']
    tk = rep['topk']
    p50 = lambda k: tk[k]['K']['50']['precision']
    nn, nt = B['nose_nose'], B['nt']
    A = json.loads((RV / 'eci_v218/ants_predk16.json').read_text())
    mean2 = lambda key, m: (A['per'][key]['A2B'][m] + A['per'][key]['B2A'][m]) / 2
    dA = A['diff']['PREDk16_s2903 - v1_s0']
    both = lambda m: dA[m]['both']
    frog = next(c for c in json.loads(PROP.read_text())['candidates'] if c['id'] == 'F1')
    frog_range = next(e['text'] for e in frog['evidence_built'] if e['text'].startswith('Per-video mean activation of #122'))
    neurons = [
        {'beh': 'mice · nose-nose', 'v2': f"PREDk16_s2901 #{nn['neuron']} ({nn['setting']})", 'v1': '#164',
         'metric': f"event F1, ±1 s, {rep['frames']['held_out_frames']:,} held-out frames ({rep['frames']['held_out_videos']} videos)",
         'v2val': f3(nn['f1']), 'v1val': f3(nn['vs_v1']['other_f1']), 'diff': ci(nn['vs_v1']['diff'], nn['vs_v1']['ci']),
         'caveat': f"precision at the top-50 events {p50('PREDk16_s2901|nose_nose'):.2f} (base rate {tk['PREDk16_s2901|nose_nose']['base_rate']:.3f}; v1 "
                   f"{p50('v1|nose_nose'):.2f}); fires on a head touching another mouse anywhere (nose-to-body), not only nose-nose"},
        {'beh': 'mice · nose-tail', 'v2': f"PREDk16_s2901 #{nt['neuron']} ({nt['setting']})", 'v1': '#414',
         'metric': 'event F1, ±1 s, same held-out frames', 'v2val': f3(nt['f1']), 'v1val': f3(nt['vs_v1']['other_f1']),
         'diff': ci(nt['vs_v1']['diff'], nt['vs_v1']['ci']),
         'caveat': f"SG 2-fold cross-fit vs v1 {ci(cf['nt']['diff'], cf['nt']['ci'])} (event F1); top-50 precision "
                   f"{p50('PREDk16_s2901|nt'):.2f} vs v1 {p50('v1|nt'):.2f} (base rate {tk['PREDk16_s2901|nt']['base_rate']:.3f})"},
        {'beh': 'ants · grooming-to-focal (any)', 'v2': 'PREDk16_s2903 #49', 'v1': '#90',
         'metric': 'held-out AUROC any (mean of the 2 directions)', 'v2val': f3(mean2('PREDk16_s2903', 'auc_groom_any')),
         'v1val': f3(mean2('v1_s0', 'auc_groom_any')), 'diff': ci(both('auc_groom_any')[0], both('auc_groom_any')[1:]),
         'caveat': f"on par: precision@top3/video {ci(both('top3')[0], both('top3')[1:])}, event F1 {ci(both('f1')[0], both('f1')[1:])}"},
        {'beh': 'frogs · FoxP1 vs WT juveniles (no behaviour labels)', 'v2': 'PREDk16_s3001 #122', 'v1': '—',
         'metric': 'per-video mean activation (code units)', 'v2val': 'FoxP1 9.97-16.06', 'v1val': 'WT 0.22-2.86 (v2 #122)',
         'diff': 'all 14 FoxP1 > all 13 WT', 'caveat': 'genotype fully confounded with recording session; side not yet checked'},
    ]
    assert '9.97 to 16.06' in frog_range and '0.22 to 2.86' in frog_range, 'frogs range changed in proposal.json'
    images = []
    for png, label in (('eci_v217_failures/v218_PREDk16_s2901_nose_nose_sheet.png', 'nose-nose #127: top held-out events'),
                       ('eci_v217_failures/v218_PREDk16_s2901_nt_sheet.png', 'nose-tail #287: top held-out events'),
                       ('eci_v2_9/sheets/ants/v212d_PREDk16_s2903/n49.png', 'ants grooming-to-focal #49: 12 strongest held-out frames')):
        images.append({'src': add_image(RV / png), 'label': label})
    return {
        'date': '2026-12-16', 'tag': 'git tag eci-v2.0',
        'recipe': 'One recipe for every domain (PREDk16): frozen DINOv3 patch tokens -> animal mask v5 -> Matryoshka BatchTopK '
                  'sparse autoencoder with 4,096 neurons, 16 active per token, and a second decoder that predicts the tokens '
                  '0.4 s ahead (t+2), with a contact-weighted loss. One dictionary per domain (mice, ants, frogs).',
        'decided': [
            'Public benchmarks only (CalMS21, MABe22, CRIM13) chose the recipe: encoder, temporal handling, sparsity k, '
            'architecture. v2.10: PREDk16 at least as good as recipe V on 18 of 19 behaviours. v2.12: no temporal training '
            'arm beat PREDk16. v2.12t: reading the code over time beats single frames (benchmark-equal event F1 R1 +0.121 '
            '[+0.102, +0.127], best readout R* +0.144 [+0.122, +0.154]). v2.16: adding a motion input made it worse '
            '(event F1 -0.007 [-0.012, +0.000], VA2_excess -0.027 [-0.047, -0.003]); rejected.',
            'Lab annotations chose only the seed and the neuron (mice: one annotator\'s pools, SG; ants: selection half).',
            'Held-out lab data (never used to choose) gave the numbers below.'],
        'neurons': neurons,
        'notes': ['Honest limits: the mice seed PREDk16_s2901 had been seen doing well on held-out data (v2.17) before the '
                  'v2.18 rule was written. Top-50 event check by eye (v2.17): of 50 nose-nose #127 events 12 are labelled, '
                  '4 near-misses, 5 probable annotator misses, 29 other contact; of 50 nose-tail #287 events 11 labelled, '
                  '5 near-misses, 14 probable misses, 17 other contact, 3 no contact.',
                  'Clips for the frozen neurons are not on this page yet (they need the GPU explorer rebuild); the sheets '
                  'show one frame per event.'],
        'images': images,
    }


def discoveries(add_image):
    P = json.loads(PROP.read_text())
    sec = json.loads((PROP.parent / 'proposal_sections.json').read_text())
    cands = []
    for c in P['candidates']:
        imgs = []
        for e in c['evidence_built']:
            if e.get('png') and all(x['src'] != e['png'] for x in imgs):
                imgs.append({'src': e['png'], 'label': e['text'].split(':')[0]})
        cands.append({'rank': c['rank'], 'title': c['title'], 'contrast': c['contrast'], 'confidence': c['confidence'],
                      'artefact': c.get('artefact', ''), 'interpretation': c['interpretation'], 'confounds': c['confounds'],
                      'validation': c['validation'], 'evidence': [e['text'] for e in c['evidence_built']],
                      'pre_freeze': 'pre-freeze' in c['contrast'],
                      'images': [{'src': add_image(REPO / x['src']), 'label': x['label']} for x in imgs]})
    pre = [P['title']] if 'title' in P else []
    spec = json.loads((PROP.parent / 'proposal_spec.json').read_text())
    pre += spec['preamble'][:1]
    pre += ['Search: NES with the published v1 atlas settings (per-video summary, t-test, Bonferroni 0.05 over all tested '
            'neurons). Mice contrasts are within pool; the odour order is FIXED (social first), so fear-versus-social is '
            'also second-versus-first session. Ants v3 t=2 vs t=8 is fully confounded with recording day. Frogs genotype '
            'is confounded with recording session. Names are by eye (single observer).']
    return {'preamble': pre, 'candidates': cands, 'sections': sec}


def main():
    (OUT / 'v2f').mkdir(parents=True, exist_ok=True)
    files = {}

    def add_image(png):
        rel = 'v2f/' + str(Path(png).relative_to(RV)).replace('/', '_').replace('.png', '.webp')
        if not (OUT / rel).exists():
            webp(png, OUT / rel)
        files[rel] = (OUT / rel).stat().st_size
        return rel

    data = {'rep': representation(add_image), 'disc': discoveries(add_image)}
    html = BASE.read_text()
    payload = '\n<script>\nwindow.V2F = ' + json.dumps(data, separators=(',', ':')) + ';\n' + JS + '</script>\n'
    if 'id="v2fBtn"' in html:  # base already published with the frozen-v2 box: replace only its script (data + renderer)
        i = html.rfind('\n<script>\nwindow.V2F = ')
        assert i > 0 and html.count('window.V2F = ') == 1, 'published page: V2F script not found once'
        html = html[:i].rstrip() + payload
        return write(html, files)
    for old, new, n in RELABEL:
        k = html.count(old)
        assert k >= 1 and (n is None or k == n), f'base page changed: {old!r} found {k}x'
        html = html.replace(old, new)
    anchor = '>Alignment</button>'
    assert html.count(anchor) == 1 and html.count('id="alBox" hidden></div>') == 1, 'base page changed: re-check anchors'
    i = html.find(anchor) + len(anchor)
    html = html[:i] + BTN + html[i:]
    html = html.replace('id="alBox" hidden></div>', 'id="alBox" hidden></div>\n    ' + BOX, 1)
    html = html.replace('</style>', CSS + '</style>', 1)
    html = html.rstrip() + payload
    write(html, files)


def write(html, files):
    (OUT / 'index.html').write_text(html)
    head = subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    man = {'status': 'DRAFT, not published', 'base_page': 'atlas/index.html (published snapshot)',
           'base_sha256': hashlib.sha256(BASE.read_bytes()).hexdigest(),
           'artifact': 'https://claude.ai/artifact/JfJnP4CqjYWoprEq9dM8Qa', 'build_command': 'python scripts/eci/v2/v2freeze_page.py',
           'inputs': ['results/vision/eci_v218/report.json', 'results/vision/eci_v218/ants_predk16.json',
                      'results/vision/eci_v212d/proposal.json', 'results/vision/eci_v212d/proposal_sections.json',
                      'results/vision/eci_v212d/proposal_spec.json'],
           'code_commit_at_build': head,
           'files': {'index.html': (OUT / 'index.html').stat().st_size, **dict(sorted(files.items()))},
           'asset_map': 'unchanged: the explorer clip packs are the published ones (atlas/asset_map.json); the new files '
                        'are served as artifact files at the relative paths above (v2f/*.webp)',
           'publish_plan': 'publish index.html + v2f/*.webp to the atlas artifact (patch mode, keep existing files); then copy '
                           'index.html into atlas/ and update atlas/manifest.json',
           'time': time.strftime('%Y-%m-%dT%H:%M:%S')}
    (OUT / 'manifest.json').write_text(json.dumps(man, indent=1))
    print('wrote', OUT, 'images', len(files), 'page bytes', man['files']['index.html'])


if __name__ == '__main__':
    main()
