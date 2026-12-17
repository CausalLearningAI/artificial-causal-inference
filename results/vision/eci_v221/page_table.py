"""Markdown inventory table of the v2 discoveries at a budget (env BUDGET, default 256 = primary) + verdict buckets (rules below).

Verdict rules (declared in page_review.md, applied mechanically, then a few named overrides):
  uninterpretable : latency readout (censoring-driven) OR NESS 'undetermined' OR neuron fires on < 5% of frames
  confound        : contrast carries a confound (page flag) OR mice het vs wt (camera period, unchecked for v2)
  duplicate       : same neuron already listed for the same contrast under another readout or method
  plausible       : everything else
"""
import json, pathlib, collections, os
BUDGET = int(os.environ.get('BUDGET', 256))
H = pathlib.Path(__file__).parent
X = [x for x in json.load(open(H / 'page_inventory.json')) if x['subset'] == 'full' and x['model'] == 'v2' and x['budget'] == BUDGET]
NS = json.load(open(H / 'neuron_stats.json'))
html = (H.parents[2] / 'atlas/index.html').read_text()
i = html.find('const ALL = ') + len('const ALL = ')
ALL, _ = json.JSONDecoder().raw_decode(html[i:])
AL = ALL['align']
SHOWN = {(d['tag'], a['id']) for d in ALL['saes'] for a in d['analyses']}
HIDDEN = [x for x in X if (x['tag'], x['analysis']) not in SHOWN]
X = [x for x in X if (x['tag'], x['analysis']) in SHOWN]
def align(dom, j):
    keys = ['mice'] if dom == 'mice' else ['ants_v2', 'ants_v3', 'ants_v4'] if dom == 'ants' else []
    hits = []
    for k in keys:
        for b, B in AL[k]['models']['v2|continuous|256']['beh'].items():
            if B:
                for t in B['top']:
                    if t[0] == j:
                        hits.append(f'{k}:{b} R~{t[1]} AUROC {t[2]}')
    return '; '.join(hits) or '-'
ORDER = {'NES': 0, 'NESS': 1}
X.sort(key=lambda x: (x['domain'], x['analysis'], ORDER[x['method']], x['outcome'].lstrip('d'), x['round']))
seen = set()
rows, cnt, first = [], collections.Counter(), {}
for x in X:
    o = x['outcome'].lstrip('d')
    fr = (NS.get(f"v2|{x['domain']}", {}).get(str(x['neuron'])) or {}).get('fr')
    lat = o.startswith('xlatency')
    key = (x['domain'], x['analysis'], x['neuron'])
    if lat or x['st'] == 'undetermined' or (fr is not None and fr < 0.05):
        v = 'uninterpretable'
    elif key in seen:
        v = 'duplicate'
    elif x['confound'] or (x['domain'] == 'mice' and x['analysis'].startswith('B_')):
        v = 'confound'
    else:
        v = 'plausible'
    seen.add(key)
    first.setdefault(key, (x['domain'], v))
    cnt[(x['domain'], x['method'], v)] += 1
    unit = {'boutratemaxpool': 'bouts/min', 'meanactivationma': 'code units', 'xlatencymax': 's'}[o]
    cens = '; cens ' + ', '.join(f'{a} {b}/{c}' for a, b, c in x['cens']) if x['cens'] else ''
    rows.append(f"| {x['domain']} | {x['method']} | {x['analysis']} | {o.replace('maxpool','').replace('ma','').replace('max','')} | {x['round']} | #{x['neuron']} | {x['tau']:+.3g} {unit} | {x['p']:.2g} | {x['threshold']:.2g} | {'yes' if x['confound'] else ('camera period (not flagged)' if x['domain']=='mice' and x['analysis'].startswith('B_') else 'no')} | {x['st'] or ''}{cens} | {'' if fr is None else f'{fr:.3f}'} | {align(x['domain'], x['neuron'])} | {v} |")
print('| domain | method | contrast | readout | round | neuron | tau | p | Bonferroni thr | confound flag | NESS status / censoring | firing rate | top-5 behaviour alignment | verdict |')
print('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
print('\n'.join(rows))
print()
for k in sorted(cnt):
    print(k, cnt[k])
print('unique (domain, contrast, neuron) findings by first verdict:', collections.Counter((d, v) for (d, v) in first.values()))
print('rows in data files but not on the page (contrast not in the page list):', [(x['tag'], x['method'], x['analysis'], x['neuron']) for x in HIDDEN])
