"""Per-neuron page stats (firing rate, active share, clips present, concept chip) for every discovered neuron."""
import json, pathlib, statistics as st
ROOT = pathlib.Path(__file__).resolve().parents[3]
SITE = ROOT / 'results/vision/eci_atlas_v220/site'
html = (ROOT / 'atlas/index.html').read_text()
i = html.find('const ALL = ') + len('const ALL = ')
ALL, _ = json.JSONDecoder().raw_decode(html[i:])
S = {d['sae']: d for d in ALL['saes']}
X = json.load(open(pathlib.Path(__file__).with_name('page_inventory.json')))
def nstats(d, j):
    nf = d['nfile'].get('max') or {}
    k = nf.get('of', {}).get(str(j))
    if k is None:
        return None
    N = json.loads((SITE / nf['files'][k]).read_text())
    n = (N.get('neurons') or N.get('by', {}).get('max') or {}).get(str(j))
    if n is None:
        return None
    return dict(fr=n.get('firing_rate'), active=n.get('active'), clips=bool(n.get('clips')), noclip=n.get('noclip'),
                interp=bool(n.get('interp')), artefact=n.get('artefact'))
cache = {}
res = {}
for x in X:
    if x['subset'] != 'full' or x['budget'] != 256:
        continue
    sae = [s for s, d in S.items() if d['tag'] == x['tag'] and d['model']['method'] == x['method']][0]
    key = (x['model'], x['domain'], x['neuron'])
    if key not in cache:
        cache[key] = nstats(S[sae], x['neuron'])
    res.setdefault((x['model'], x['domain']), []).append((x['neuron'], cache[key]))
out = {}
for (m, dom), L in sorted(res.items()):
    u = {j: s for j, s in L}
    fr = [s['fr'] for s in u.values() if s and s['fr'] is not None]
    ac = [float(s['active']) for s in u.values() if s and s['active'] is not None]
    cl = sum(1 for s in u.values() if s and s['clips'])
    it = sum(1 for s in u.values() if s and s['interp'])
    print(m, dom, 'unique neurons', len(u), 'median firing rate', round(st.median(fr), 3) if fr else None,
          'median active share', round(st.median(ac), 4) if ac else None, 'with clips', cl, 'with reviewed interp', it)
    print('   ', sorted((j, round(s['fr'], 3) if s and s['fr'] is not None else None, s and s['active']) for j, s in u.items()))
    out[f'{m}|{dom}'] = {str(j): s for j, s in u.items()}
json.dump(out, open(pathlib.Path(__file__).with_name('neuron_stats.json'), 'w'), indent=0)
