"""
ECI v2.12d: stage the DISCOVERIES PROPOSAL as a new, clearly marked DRAFT section of the do-pilot atlas (NOT published).
Base page = the staged v2-temporary draft (atlas/draft_v2_temporary/index.html, built by scripts/eci/v2/v2nes_page.py);
this adds one more button "Discoveries (draft)" next to "v2-temporary" and a box that renders
results/vision/eci_v212d/proposal.json (scripts/eci/v2/v212d_proposal.py): ranked candidates, each with its measured
effects (numbers filled from the result files), interpretation, confounds, validation, confidence, and the top-frame
sheet of every referenced neuron (PNG -> webp). The v2-temporary assets (v2t/*.webp) are reused by relative path.
Writes atlas/draft_v212d_discoveries/{index.html, v212d/*.webp, manifest.json}.
  python scripts/eci/v2/v212d_page.py
"""
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

from PIL import Image

REPO = Path('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference')
BASE = REPO / 'atlas/draft_v2_temporary'
OUT = REPO / 'atlas/draft_v212d_discoveries'
PROP = REPO / 'results/vision/eci_v212d/proposal.json'

CSS = """
/* discoveries proposal (draft) */
.v2d{max-width:none;gap:12px}
.v2d .tmp{display:inline-block;font:600 11px var(--mono);letter-spacing:.06em;background:var(--warn-bg);color:var(--warn);border-radius:4px;padding:1px 6px;margin-left:6px;vertical-align:middle}
.v2d .cand{border:1px solid var(--line);border-radius:6px;padding:10px 12px;margin:8px 0;background:var(--bg)}
.v2d .cand h4{margin:0 0 4px 0;font-size:14px}
.v2d .meta{color:var(--muted);font-size:12.5px;margin-bottom:6px}
.v2d ul{margin:4px 0 6px 18px;padding:0}
.v2d li{margin:2px 0;font-size:13px}
.v2d .ev li{font:12px var(--mono)}
.v2d .lab{font-weight:600;font-size:12.5px;margin-top:6px}
.v2d .sh{display:flex;flex-wrap:wrap;gap:8px;margin-top:6px}
.v2d .sh img{max-width:480px;width:100%;border:1px solid var(--line);border-radius:4px}
.v2d .stale{color:var(--warn)}
"""
BTN = ('<button type="button" class="dbtn" id="v2dBtn" aria-expanded="false" aria-controls="v2dBox" '
       'title="DRAFT: ranked discovery candidates on the v2 representation (not yet approved)">Discoveries (draft)</button>')
BOX = '<div class="xbox spec v2d" id="v2dBox" hidden></div>'
JS = r"""
(function(){
const P = window.V2D;
const $q = s => document.querySelector(s);
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const btn = $q('#v2dBtn'), box = $q('#v2dBox');
btn.addEventListener('click', () => { box.hidden = !box.hidden; btn.setAttribute('aria-expanded', String(!box.hidden)); if(!box.hidden) draw(); });
function list(xs, cls){ return `<ul class="${cls||''}">` + xs.map(x => `<li>${esc(x)}</li>`).join('') + '</ul>'; }
function draw(){
  let h = `<h3>Discoveries on the v2 representation <span class="tmp">DRAFT</span></h3><p class="meta">${esc(P.banner)}</p>`;
  h += (P.preamble||[]).map(t => `<p class="meta">${esc(t)}</p>`).join('');
  for(const c of P.candidates){
    h += `<div class="cand"><h4>${c.rank}. ${esc(c.title)}</h4><div class="meta">${esc(c.contrast)} · confidence: ${esc(c.confidence)}${c.artefact? ' · artefact check: '+esc(c.artefact):''}</div>`;
    h += '<div class="lab">Measured effects</div><ul class="ev">' + c.evidence_built.map(e => `<li class="${e.ok?'':'stale'}">${esc(e.text)}</li>`).join('') + '</ul>';
    h += `<div class="lab">Interpretation</div><p>${esc(c.interpretation)}</p>`;
    h += '<div class="lab">Confounds and caveats</div>' + list(c.confounds);
    h += '<div class="lab">What would confirm it</div>' + list(c.validation);
    const im = (c.images||[]);
    if(im.length) h += '<div class="lab">Top-frame sheets</div><div class="sh">' + im.map(s => `<figure><img loading="lazy" src="${esc(s.src)}" alt="${esc(s.label)}"><figcaption class="meta">${esc(s.label)}</figcaption></figure>`).join('') + '</div>';
    h += '</div>';
  }
  for(const s of (P.sections||[])){ h += `<div class="cand"><h4>${esc(s.title)}</h4>` + list(s.lines) + '</div>'; }
  box.innerHTML = h;
}
})();
"""


def webp(png, dst):
    im = Image.open(png).convert('RGB')
    if im.width > 1000:
        im = im.resize((1000, round(im.height * 1000 / im.width)), Image.LANCZOS)
    im.save(dst, 'WEBP', quality=80, method=6)


def main():
    P = json.loads(PROP.read_text())
    sec = json.loads((PROP.parent / 'proposal_sections.json').read_text()) if (PROP.parent / 'proposal_sections.json').exists() else []
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'v212d').mkdir(exist_ok=True)
    if (BASE / 'v2t').exists():
        shutil.copytree(BASE / 'v2t', OUT / 'v2t', dirs_exist_ok=True)
    files = {}
    for c in P['candidates']:
        c['images'] = []
        for e in c['evidence_built']:
            png = e.get('png')
            if not png:
                continue
            rel = 'v212d/' + png.replace('/', '_').replace('.png', '.webp')
            if not (OUT / rel).exists():
                webp(REPO / png, OUT / rel)
            files[rel] = (OUT / rel).stat().st_size
            if all(x['src'] != rel for x in c['images']):
                c['images'].append({'src': rel, 'label': e['text'].split(':')[0] + ' - ' + png.rsplit('/', 1)[-1]})
    data = {'banner': P.get('banner', 'DRAFT for review, not approved. Every number is filled from the result files by '
                                      'scripts/eci/v2/v212d_proposal.py; names are by eye (single observer).'),
            'preamble': P.get('preamble', []), 'candidates': P['candidates'], 'sections': sec}
    html = (BASE / 'index.html').read_text()
    anchor = 'v2-temporary</button>'
    assert html.count(anchor) == 1 and html.count('id="v2tBox" hidden></div>') == 1, 'base page changed: re-check anchors'
    i = html.find(anchor) + len(anchor)
    html = html[:i] + BTN + html[i:]
    html = html.replace('id="v2tBox" hidden></div>', 'id="v2tBox" hidden></div>\n    ' + BOX, 1)
    html = html.replace('</style>', CSS + '</style>', 1)
    html = html.rstrip() + '\n<script>\nwindow.V2D = ' + json.dumps(data, default=float, separators=(',', ':')) + ';\n' + JS + '</script>\n'
    (OUT / 'index.html').write_text(html)
    head = subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    man = {'status': 'DRAFT, not published', 'base_page': str(BASE / 'index.html'),
           'base_sha256': hashlib.sha256((BASE / 'index.html').read_bytes()).hexdigest(),
           'artifact': 'https://claude.ai/artifact/JfJnP4CqjYWoprEq9dM8Qa', 'build_command': 'python scripts/eci/v2/v212d_page.py',
           'inputs': [str(PROP)], 'code_commit_at_build': head,
           'files': {'index.html': (OUT / 'index.html').stat().st_size, **files},
           'publish_plan': 'only after user approval: publish atlas/draft_v212d_discoveries/index.html with v2t/*.webp and '
                           'v212d/*.webp to the atlas artifact; then copy into atlas/ and update atlas/manifest.json',
           'time': time.strftime('%Y-%m-%dT%H:%M:%S')}
    (OUT / 'manifest.json').write_text(json.dumps(man, indent=1))
    print('wrote', OUT, 'images', len(files), 'page bytes', man['files']['index.html'])


if __name__ == '__main__':
    main()
