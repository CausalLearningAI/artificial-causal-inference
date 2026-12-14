"""
ECI v2.12d (discoveries), mice: is the phase-transition response ODOUR-SPECIFIC? NES (v1 settings: paired t-test,
Bonferroni 0.05, selection by |tau|, no nuisance) on the within-pool DIFFERENCE IN DIFFERENCES
    onset   D = (Z_fear odour - Z_fear habituation) - (Z_social odour - Z_social habituation)   (stages 4->5 vs 1->2)
    offset  D = (Z_fear post - Z_fear odour) - (Z_social post - Z_social odour)                 (stages 5->6 vs 2->3)
per pool, as paired_effect_search(Za = social change, Zb = fear change): tau > 0 = the change is larger (more positive)
under the fear odour. Same per-video summaries and windows as the NES runners (the result set's _cache: per-video mean of
codes_max and bout rate q 0.95; habituation = its last 15 min; contrasts.paired builds the per-pool rows exactly as the
family A / C searches). Units: wt pools (36), het pools (36), all pools (72).
CAVEAT (design): the odour order is FIXED (social first in 72 / 72 pools), so 'fear minus social' is also 'second odour
session minus first'; this contrast cannot separate odour identity from order / time.
  python v212d_odour_did.py --res results/vision/eci_v2_nes/mice/nes/v2tmp_PREDk16_s2901 [--prefixes 4096]
Output: results/vision/eci_v212d/odour_did/<sae>.json (selected neurons per setting + first-round stats of all neurons)
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference')
sys.path.insert(0, str(REPO / 'src'))
OUT = REPO / 'results/vision/eci_v212d/odour_did'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', required=True)
    ap.add_argument('--prefixes', default='128,256,4096')
    a = ap.parse_args()
    from eci import contrasts as C
    from eci.nes import paired_effect_search
    import eci.domain as Dm
    spec = importlib.util.spec_from_file_location('atlas_v37_methods', REPO / 'scripts/eci/atlas_v37_methods.py')
    M = importlib.util.module_from_spec(spec)
    sys.modules['atlas_v37_methods'] = M
    spec.loader.exec_module(M)
    D = Dm.get_domain('mice', 'core')
    design = D.load_design()
    res = (REPO / a.res).resolve()
    mean, bouts, _, _ = M.load_caches(res, design, D.fps)
    out = {'res': str(res), 'design': __doc__.strip().splitlines()[1], 'caveat': 'odour order fixed (social first)', 'settings': {}}
    for oc, sm in (('mean', mean), ('bouts', bouts)):
        for P in (int(x) for x in a.prefixes.split(',')):
            for name, (s1, f1) in (('onset', ('1to2', '4to5')), ('offset', ('2to3', '5to6'))):
                parts = {}
                for g in ('wt', 'het'):
                    ch = {}
                    for tr in (s1, f1):
                        an = D.analysis(f'A_{g}_{tr}')
                        wa, wb = D.window_map(an)['full']
                        x, y = an.stages
                        pools, Za, Zb = C.paired(sm, design, g, x, y, 'v', wa, wb, P)
                        ch[tr] = (np.asarray(pools), Zb - Za)
                    assert np.array_equal(ch[s1][0], ch[f1][0]), f'{g}: pools differ between {s1} and {f1}'
                    parts[g] = (ch[s1][0], ch[s1][1], ch[f1][1])
                parts['all'] = tuple(np.concatenate([parts[g][i] for g in ('wt', 'het')]) for i in range(3))
                for g, (pools, Ds, Df) in parts.items():
                    r = paired_effect_search(Ds, Df, select='tau')
                    fr = r['first_round']
                    sel = r['rounds']
                    key = f'{oc}|p{P}|{name}|{g}'
                    out['settings'][key] = {
                        'n_pools': int(len(pools)), 'n_tested': int(r['n_tested']), 'stopped': r.get('stopped', ''),
                        'selected': [{k: (float(v) if k not in ('round', 'neuron') else int(v)) for k, v in row.items()
                                      if k in ('round', 'neuron', 'tau', 'se', 't', 'df', 'p', 'threshold')}
                                     for row in sel.to_dict('records')] if len(sel) else [],
                        'first_round': {'neuron': fr['neuron'].astype(int).tolist(), 'tau': fr['tau'].astype(float).tolist(),
                                        'se': fr['se'].astype(float).tolist(), 'df': fr['df'].astype(float).tolist(),
                                        'p': fr['p'].astype(float).tolist()}}
                    s = out['settings'][key]
                    print(key, 'n', s['n_pools'], 'selected', [(x['neuron'], round(x['tau'], 3), f"{x['p']:.1e}") for x in s['selected']],
                          s['stopped'], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'{res.name}.json').write_text(json.dumps(out))
    print('->', OUT / f'{res.name}.json')


if __name__ == '__main__':
    main()
