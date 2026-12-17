"""Inventory of every NES / NESS discovery shown on the do-pilot explorer (v2.20 build).

Reads the page's own inlined config (const ALL in atlas/index.html) and the data JSONs of the full
site build (results/vision/eci_atlas_v220/site/assets/data). Writes page_inventory.json next to this file.
"""
import json, pathlib, collections
ROOT = pathlib.Path(__file__).resolve().parents[3]
SITE = ROOT / 'results/vision/eci_atlas_v220/site'
html = (ROOT / 'atlas/index.html').read_text()
i = html.find('const ALL = ') + len('const ALL = ')
ALL, _ = json.JSONDecoder().raw_decode(html[i:])
out = []
for d in ALL['saes']:
    if d['model']['model'] not in ('new', 'online'):
        continue
    ana = {a['id']: a for a in d['analyses']}
    for oid, path in d['rfiles'].items():
        res = json.loads((SITE / path).read_text())
        blocks = [('full', res['results'])] + [(k, v.get('results', v)) for k, v in (res.get('subsets') or {}).items()]
        for sub, R in blocks:
            for key, cell in R.items():
                o, aid, bud, s2 = key.split('|')
                if o != oid:
                    continue
                a = ana.get(aid, {})
                for r in cell.get('rows', []):
                    out.append(dict(model='v2' if d['model']['model'] == 'new' else 'v1', method=d['model']['method'],
                                    domain=d['domain'] if isinstance(d['domain'], str) else str(d['domain']), tag=d['tag'],
                                    outcome=oid, analysis=aid, budget=int(bud), subset=sub if sub != 'full' else s2,
                                    confound=a.get('confound', ''), n_units=a.get('n_units'), round=r.get('round'),
                                    neuron=r['neuron'], tau=r['tau'], p=r['p'], threshold=r.get('threshold'),
                                    n_tested=r.get('n_tested'), st=r.get('st'), cens=r.get('cens')))
json.dump(out, open(pathlib.Path(__file__).with_name('page_inventory.json'), 'w'), indent=0)
c = collections.Counter((x['model'], x['method'], x['tag'], x['subset'], x['budget']) for x in out)
for k, v in sorted(c.items()):
    print(k, v)
