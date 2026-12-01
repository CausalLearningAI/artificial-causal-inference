"""
ECI v2.10 POST HOC (asked after the v2.10 results were seen; not pre-registered):
 (a) seed-to-seed range (max - min over 3 dictionaries) of best-neuron AUROC / AP / precision@top3/video per benchmark
     behaviour, PREDk16 vs recipe V; next to it the mice k = 16 PRED-contact range on held-out nose-nose / nose-tail
     (v2.9 sgap picks, 9 dictionaries).
 (b) label-free training-health statistics of the 9 mice k = 16 PRED-contact dictionaries vs accepted / rejected (v2.9).
Reads JSON only. -> results/vision/eci_v2_10/posthoc.{md,json}
"""
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
O10, O9, O7 = (REPO / f'results/vision/eci_v2_{v}' for v in (10, 9, 7))
PRIM = (('AUROC', 'AUROC'), ('AP', 'AP'), ('top3vid', 'precision@top3/video'))
S = json.loads((O10 / 'summary.json').read_text())
L = ['# ECI v2.10 POST HOC - seed stability and label-free health vs acceptance', '',
     'Not pre-registered (asked after the v2.10 results). Reads existing JSON only; no model fitting.', '',
     '## (a) Seed-to-seed range (max - min over 3 dictionaries) per behaviour', '',
     'Benchmarks: P(on) readout for AUROC / AP, raw code for precision@top3/video, neuron picked on the selection half.', '',
     '| benchmark | behaviour | prevalence | AUROC range V | AUROC range PREDk16 | AP range V | AP range PREDk16 | precision@top3/video range V | precision@top3/video range PREDk16 |',
     '|---|---|---|---|---|---|---|---|---|']
J = {'a': {}, 'b': {}}
cnt = {m: [0, 0] for m, _ in PRIM}  # (PREDk wider, V wider)
for dom, B in S['benchmarks'].items():
    for b, r in B['behaviours'].items():
        row = {m: {arm: float(np.ptp(r[m][arm])) for arm in ('V', 'PREDk16')} for m, _ in PRIM}
        J['a'].setdefault(dom, {})[b] = row
        for m, _ in PRIM:
            cnt[m][0] += row[m]['PREDk16'] > row[m]['V']
            cnt[m][1] += row[m]['V'] > row[m]['PREDk16']
        L.append(f'| {dom} | {b} | {r["prevalence"]:.4f} | ' + ' | '.join(f'{row[m]["V"]:.3f} | {row[m]["PREDk16"]:.3f}' for m, _ in PRIM) + ' |')
n = sum(len(B['behaviours']) for B in S['benchmarks'].values())
L += ['', 'Count of behaviours where the PREDk16 range is wider / V range is wider (of %d): ' % n +
      ', '.join(f'{mn} {cnt[m][0]} / {cnt[m][1]}' for m, mn in PRIM), '']
J['a_counts_predk_wider_v_wider'] = cnt

# mice k = 16 PRED-contact: 6 fresh (v2.9) + 3 old (v2.7)
S9 = json.loads((O9 / 'summary.json').read_text())
acc = set(S9['Q1']['fresh_K16_accepted']) | set(S9['Q1']['old_PREDk_accepted'])
keys = S9['Q1']['fresh_K16_scored'] + S9['Q1']['old_PREDk_scored']
mice = {}
for k in keys:
    d = json.loads((O9 / 'mice' / 'dicts' / f'{k}.json').read_text())
    sg = d['picks']['sgap'] or {}
    ho = {}
    for beh, tag in (('nose_nose', 'nose_nose'), ('nt', 'nt')):
        j = sg.get(beh)
        nr = d['neurons'].get(f'{j}|{tag}') if j is not None else None
        ho[beh] = nr['ho'] if nr else None
    tr = O9 / 'train' / f'mice_{k}.json' if k.startswith('PREDk16') else O7 / 'train' / f'mice_{k}.json'
    t = json.loads(tr.read_text())
    mice[k] = {'accepted': k in acc, 'heldout_sgap': ho, 'eval_fve': t['eval_fve'], 'eval_l0': t['eval_l0'],
               'dead_train': t['dead_at_end_train'], 'never_fire_eval_frac': t.get('never_fire_on_eval_frac'),
               'theta_star': t['theta_star'], 'sg_ap_sum': S9['sg_ap_sum'].get(k) if isinstance(S9['sg_ap_sum'], dict) else None}
J['mice_k16'] = mice
L += ['Mice (lab, k = 16 PRED-contact, 9 dictionaries; held-out = 12 non-SG pools, rule-sgap picks, v2.9):', '',
      '| metric | nose-nose range | nose-tail range |', '|---|---|---|']
for m, mn in (('auc', 'AUROC'), ('ap', 'AP'), ('top3', 'precision@top3/video')):
    v = {b: [mice[k]['heldout_sgap'][b][m] for k in keys if mice[k]['heldout_sgap'][b]] for b in ('nose_nose', 'nt')}
    J['a'].setdefault('mice_k16', {})[m] = {b: [float(min(x)), float(max(x)), len(x)] for b, x in v.items()}
    L.append(f'| {mn} | {np.ptp(v["nose_nose"]):.3f} ({min(v["nose_nose"]):.3f} to {max(v["nose_nose"]):.3f}, n {len(v["nose_nose"])}) | '
             f'{np.ptp(v["nt"]):.3f} ({min(v["nt"]):.3f} to {max(v["nt"]):.3f}, n {len(v["nt"])}) |')

# (b)
L += ['', '## (b) Label-free health vs accepted (mice, 9 k = 16 PRED-contact dictionaries)', '',
      'Health from the training JSONs (eval = 1.5M training-window tokens, rng 8). Accepted = met all v2.9 numeric criteria.', '',
      '| dictionary | accepted | eval FVE | L0 / token | dead latents (train) | never-firing fraction (eval) | theta* | held-out nose-nose AP | held-out nose-tail AP |',
      '|---|---|---|---|---|---|---|---|---|']
for k in sorted(keys, key=lambda k: (not mice[k]['accepted'], k)):
    r = mice[k]
    f = lambda b: f'{r["heldout_sgap"][b]["ap"]:.3f}' if r['heldout_sgap'][b] else 'no pick'  # noqa: E731
    L.append(f'| {k} | {"yes" if r["accepted"] else "no"} | {r["eval_fve"]:.5f} | {r["eval_l0"]:.2f} | {r["dead_train"]} | '
             f'{r["never_fire_eval_frac"]:.4f} | {r["theta_star"]:.4f} | {f("nose_nose")} | {f("nt")} |')
L += ['', '| statistic | accepted (range, n 3) | rejected (range, n 6) | ranges overlap |', '|---|---|---|---|']
for s in ('eval_fve', 'eval_l0', 'dead_train', 'never_fire_eval_frac', 'theta_star'):
    a = [mice[k][s] for k in keys if mice[k]['accepted']]
    r = [mice[k][s] for k in keys if not mice[k]['accepted']]
    ov = not (max(a) < min(r) or max(r) < min(a))
    J['b'][s] = {'accepted': a, 'rejected': r, 'overlap': ov}
    L.append(f'| {s} | {min(a):.5g} to {max(a):.5g} | {min(r):.5g} to {max(r):.5g} | {"yes" if ov else "NO (separates)"} |')
(O10 / 'posthoc.md').write_text('\n'.join(L) + '\n')
(O10 / 'posthoc.json').write_text(json.dumps(J, indent=1, default=float))
print('\n'.join(L))
