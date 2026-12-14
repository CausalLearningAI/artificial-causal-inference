"""v2.12a: why does v2 nose-nose #3461's social H->O effect flip sign between the 24 annotated pools and all 72?
Per-pool phase differences (decided window; rate-matched events/min and mean activation; part-B phase npz) for v2 #3461
and v1 #611, and the human, split by annotated / line / genotype / sex / recording date (date from observation_file)."""
import re
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

R = Path('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference')
P = R / 'results/vision/eci_v212a/phase'
e = pd.read_csv(R / 'data/mice/v1/experiment.csv')
e['fdate'] = e.observation_file.astype(str).str.extract(r'(20\d{6}|\d{4}-\d{2}-\d{2})')[0]
meta = e.drop_duplicates('pool').set_index('pool')
ann = set(e[e.annotation_file.notna()].pool)
rows = []
for nm, j in (('v1', 611), ('s2901', 3461)):
    z = np.load(P / f'{nm}.npz')
    st, pl = z['stage'], z['pool']
    for (a, b, lab) in ((1, 2, 'social H->O'), (2, 3, 'social O->P'), (4, 5, 'fear H->O'), (5, 6, 'fear O->P')):
        ia = {p: i for i, (p, s) in enumerate(zip(pl, st)) if s == a}
        ib = {p: i for i, (p, s) in enumerate(zip(pl, st)) if s == b}
        for p in sorted(ia):
            def v(k):
                wa = 'last' if a in (1, 4) else 'full'
                return float(z[k.replace('@', 'full')][ib[p]] - z[k.replace('@', wa)][ia[p]])
            rows.append({'dict': nm, 'cell': lab, 'pool': p, 'ann': p in ann, 'ev': v(f'events_nose_nose_@') if False else
                         float(z['events_nose_nose_full'][ib[p], j] - z[f'events_nose_nose_{"last" if a in (1, 4) else "full"}'][ia[p], j]),
                         'mean': float(z['mean_full'][ib[p], j] - z[f'mean_{"last" if a in (1, 4) else "full"}'][ia[p], j]),
                         'human': v('h_events_nose_nose_@') if p in ann else np.nan})
D = pd.DataFrame(rows)
for c in ('line', 'genotype', 'sex', 'fdate'):
    D[c] = D.pool.map(meta[c])
pd.set_option('display.width', 200)
for cell in ('social H->O', 'social O->P', 'fear H->O'):
    d = D[D.cell == cell]
    print(f'\n=== {cell}: mean per-pool difference (events/min rate-matched; mean activation), t-test p')
    for by in ('ann', 'line', 'genotype', 'sex'):
        for nm in ('v1', 's2901'):
            g = d[d.dict == nm].groupby(by)
            print(nm, by, {k: (round(x.ev.mean(), 2), f'p={stats.ttest_1samp(x.ev, 0).pvalue:.2g}', round(x['mean'].mean(), 3), len(x)) for k, x in g})
    h = d[(d.dict == 'v1') & d.ann]
    print('human (24 annotated) by line:', {k: round(x.human.mean(), 2) for k, x in h.groupby('line')})
    # does the neuron's per-pool difference track the human within the annotated pools?
    for nm in ('v1', 's2901'):
        x = d[(d.dict == nm) & d.ann]
        print(nm, 'r(neuron events, human events) on 24 annotated pools =', round(np.corrcoef(x.ev, x.human)[0, 1], 2))
    # date structure: annotated vs unannotated pools by recording date
    x = d[d.dict == 's2901']
    print('dates annotated:', sorted(x[x.ann].fdate.unique())[:3], '... n', x[x.ann].fdate.nunique(),
          '| unannotated n', x[~x.ann].fdate.nunique(), '| shared dates', len(set(x[x.ann].fdate) & set(x[~x.ann].fdate)))
D.to_csv(R / 'results/vision/eci_v212a/flip_pools.csv', index=False)
