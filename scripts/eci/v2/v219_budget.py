"""
ECI v2.19 budget puzzle: number of NES discoveries per neuron budget (Matryoshka prefix), per contrast, for v1, v2.0
(superseded) and the frozen v2 (PREDk16). Reads only the NES result.json files (no compute on codes).
Per (model, outcome, contrast, prefix): n tested, Bonferroni threshold, n significant in round 1, n selected (greedy
rounds), selected neurons, stop reason, and the round-1 rank / p of each neuron selected at the smallest prefix.
  python v219_budget.py  -> results/vision/eci_v219/budget.json, budget.md
"""
import json
import re
from pathlib import Path

import numpy as np

RV = Path('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision')
OUT = RV / 'eci_v219'
SETS = {  # (domain, model label): [result roots]
    ('mice', 'v1 (fg448al, 1024)'): [RV / 'mice/eci/nes/matryoshka_btk_1024_k16_fg448al_s0'],
    ('mice', 'v2.0 smooth (2048)'): [RV / 'mice/eci/nes/v2_mice_c0_w2048_s7_smooth'],
    ('mice', 'v2.0 thr (2048)'): [RV / 'mice/eci/nes/v2_mice_c0_w2048_s7'],
    ('mice', 'v2 frozen PREDk16_s2901 (4096)'): [RV / 'eci_v2_nes/mice/nes/v2tmp_PREDk16_s2901'],
    ('ants', 'v1 (antsfg, 1024)'): [RV / 'ants/eci30/nes/matryoshka_btk_1024_k16_antsfg_s0',
                                    RV / 'ants/eci_c1v4_noday/nes/matryoshka_btk_1024_k16_antsfg_s0'],
    ('ants', 'v2.0 smooth (2048)'): [RV / f'ants/eci_r4v{s}p/nes/v2_ants_c0_w2048_s6_smooth' for s in (2, 3, 4)],
    ('ants', 'v2 frozen PREDk16_s2903 (4096)'): [RV / 'eci_v212d/ants/nes/v2tmp_PREDk16_s2903'],
}
CONTRASTS = {'mice': [f'A_{g}_{t}' for g in ('wt', 'het') for t in ('1to2', '2to3', '4to5', '5to6')],
             'ants': ['v2_1_vs_2', 'v3_2_vs_6', 'v3_2_vs_8', 'v4_2_vs_6', 'v4_infested_2_vs_6']}
OUTC = {'mean': ('.', re.compile(r'^p(\d+)_max_mean_t_bonferroni_full$')),
        'bouts': ('maxpool_bouts', re.compile(r'^p(\d+)_bout_rate_q0\.95_g0_t_bonferroni_full$'))}


def one(r):
    rd = r['rounds']
    fr = r.get('first_round') or {}
    p = np.asarray(fr.get('p', []), float)
    neu = np.asarray(fr.get('neuron', []), int)
    return {'n_tested': r['n_tested'], 'thr1': rd['threshold'][0] if rd.get('threshold') else None,
            'n_sig1': int(np.sum(fr.get('significant', []))), 'sel': [int(x) for x in rd.get('neuron', [])],
            'sel_p': rd.get('p', []), 'stopped': r.get('stopped', ''),
            'p_of': {int(j): float(pp) for j, pp in zip(neu, p)},
            'rank_of': {int(j): int(k) + 1 for k, j in enumerate(neu[np.argsort(p)])} if len(p) else {}}


rows = []
for (dom, lab), roots in SETS.items():
    for oc, (sub, pat) in OUTC.items():
        for a in CONTRASTS[dom]:
            f = next((rt / sub / a / 'result.json' for rt in roots if (rt / sub / a / 'result.json').exists()), None)
            if f is None:
                rows.append({'dom': dom, 'model': lab, 'outcome': oc, 'contrast': a, 'missing': True})
                continue
            R = json.loads(f.read_text())
            per = {}
            for k in R:
                m = pat.match(k)
                if m:
                    per[int(m.group(1))] = one(R[k])
            P = sorted(per)
            base = per[P[0]]['sel'] if P else []
            out = {'dom': dom, 'model': lab, 'outcome': oc, 'contrast': a, 'file': str(f), 'prefixes': {}}
            for q in P:
                x = per[q]
                out['prefixes'][q] = {k: x[k] for k in ('n_tested', 'thr1', 'n_sig1', 'sel', 'sel_p', 'stopped')}
                # where the neurons picked at the smallest budget sit at this budget (round-1 rank, p)
                out['prefixes'][q]['base_rank'] = {j: x['rank_of'].get(j) for j in base}
                out['prefixes'][q]['base_p'] = {j: x['p_of'].get(j) for j in base}
            rows.append(out)
OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'budget.json').write_text(json.dumps(rows, indent=1, default=float))
L = ['# NES discoveries per neuron budget (primary setting: frame max, per-video mean or bout rate, t-test, Bonferroni 0.05, '
     'greedy rounds)', '', 'cell = n selected (n significant in round 1) [selected neurons]; stop reason of the last '
     'prefix in the notes', '']
for dom in ('mice', 'ants'):
    for oc in OUTC:
        L += [f'## {dom}, outcome {oc}', '']
        sets = [lab for (d, lab) in SETS if d == dom]
        for lab in sets:
            rr = [r for r in rows if r['dom'] == dom and r['model'] == lab and r['outcome'] == oc]
            P = sorted({q for r in rr for q in r.get('prefixes', {})})
            L += [f'### {lab}', '', '| contrast | ' + ' | '.join(f'p{q}' for q in P) + ' |',
                  '|---|' + '---|' * len(P)]
            for r in rr:
                if r.get('missing'):
                    L.append(f"| {r['contrast']} | missing |")
                    continue
                c = []
                for q in P:
                    x = r['prefixes'].get(q)
                    c.append('-' if x is None else f"{len(x['sel'])} ({x['n_sig1']}) {x['sel']}")
                L.append(f"| {r['contrast']} | " + ' | '.join(c) + ' |')
            L.append('')
            for r in rr:
                if not r.get('missing'):
                    for q, x in r['prefixes'].items():
                        L.append(f"- {r['contrast']} p{q}: stop = {x['stopped'][:160]}")
            L.append('')
(OUT / 'budget.md').write_text('\n'.join(L))
print('\n'.join(L[:400]))
