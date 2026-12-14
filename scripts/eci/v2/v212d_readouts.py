"""
ECI v2.12d: the mice candidate / behaviour neurons' within-pool phase effects in three readouts, plus a day split.

Readouts per video (from the v2.12a part-B npz, scripts/eci/v2/v212a_phase.py; habituation = its last 15 min, odour /
post = their full 15 min, the same windows as the NES runners):
  mean   = mean activation of the per-frame max code (= the NES per-video mean activation)
  time   = rate-matched total time (% of frames with code >= thr), thr fixed in v212a_align so that the neuron's firing
           rate matches the human rate of ONE behaviour on SG's pools (nose-nose for every neuron except the nose-tail
           picks, which use the nose-tail threshold)
  events = rate-matched events/min (maximal runs of positive frames, the human bout rule)
Per cell (genotype x odour x transition): mean within-pool change, 95% CI, p (one-sample t over 36 pools).
Day split (2026-12-14 audit, results/vision/eci_v212a/labcheck/tables.md): per transition, both genotypes pooled,
annotated-day pools (24, the annotated pools) vs other-day pools (48; no shared recording date); FLIP = opposite signs
with p < 0.05 in both; 'sign differs' = opposite signs otherwise. Also the fear-minus-social onset difference (odour DiD).
Reads one 120 MB npz; seconds of CPU.
-> results/vision/eci_v212d/readouts_<key>.json and readouts_<key>.md
  python v212d_readouts.py [--key s2901]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference')
OUT = REPO / 'results/vision/eci_v212d'
NAMES = OUT / 'neuron_names.json'
# (neuron, role, threshold behaviour); behaviour picks first
NEURONS = [(3461, 'nose-nose pick, full budget', 'nose_nose'), (1780, 'nose-tail pick, full budget', 'nt'),
           (241, 'nose-nose pick, 512 budget', 'nose_nose'), (135, 'nose-tail pick, 512 budget', 'nt')] + \
          [(j, 'candidate', 'nose_nose') for j in
           (50, 14, 6, 66, 70, 73, 24, 17, 255, 2150, 1537, 271, 67, 3811, 5, 15, 120, 32, 63, 2154, 3363, 3584, 2082)]
CELLS = (('S', 'H', 'O', 'social H->O'), ('S', 'O', 'P', 'social O->P'), ('F', 'H', 'O', 'fear H->O'),
         ('F', 'O', 'P', 'fear O->P'))
RD = ('mean', 'time', 'events')


def ci(x):
    x = np.asarray(x, float)
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    h = stats.t.ppf(0.975, len(x) - 1) * se
    return {'n': len(x), 'mean': float(m), 'lo': float(m - h), 'hi': float(m + h), 'p': float(stats.ttest_1samp(x, 0).pvalue)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--key', default='s2901')
    a = ap.parse_args()
    zf = np.load(REPO / f'results/vision/eci_v212a/phase/{a.key}.npz')
    cols = sorted({j for j, _, _ in NEURONS})
    cpos = {j: k for k, j in enumerate(cols)}
    z = {k: zf[k][:, cols] for k in zf.files if k.startswith(('mean_', 'time_', 'events_'))}  # read each array once
    obs = list(zf['observation_id'])
    ix = {o: i for i, o in enumerate(obs)}
    e = pd.read_csv(REPO / 'data/mice/v1/experiment.csv')
    ann = set(e[e.annotation_file.notna()].pool)
    ex = e.set_index('observation_id')
    pools = sorted(set(e.pool))
    assert len(pools) == 72 and len(ann) == 24, (len(pools), len(ann))
    geno = {p: ex[ex.pool == p].genotype.iloc[0] for p in pools}

    VID = {(r.pool, r.odor, r.phase): ix[o] for o, r in ex.iterrows()}
    assert len(VID) == 432

    def vid(p, o_, ph):
        return VID[(p, o_, ph)]

    def val(i, j, r, beh, ph):
        w = 'last' if ph == 'H' else 'full'
        k = 'mean_' + w if r == 'mean' else f'{r}_{beh}_{w}'
        return float(z[k][i, cpos[j]])

    names = json.loads(NAMES.read_text()).get('mice', {}) if NAMES.exists() else {}
    res, L = {}, []
    L += ['# v2.12d mice: candidate and behaviour neurons in three readouts, with the day split\n',
          f'Dictionary PREDk16_{a.key}. Within-pool change, mean over pools [95% CI] p. mean = mean activation (code units); '
          'time = rate-matched total time (% of frames); events = rate-matched events/min. Threshold matched to the human '
          'nose-nose rate (nose-tail rate for the nose-tail picks). Day split: annotated-day pools (24) / other-day pools '
          '(48), both genotypes; FLIP = opposite signs, both p < 0.05.\n']
    for j, role, beh in NEURONS:
        nm = names.get(str(j), {}).get('name', '') if isinstance(names.get(str(j)), dict) else names.get(str(j), '')
        R = {'neuron': j, 'role': role, 'threshold_behaviour': beh, 'name': nm, 'cells': {}, 'day': {}, 'did_day': {}}
        for g in ('wt', 'het'):
            for o_, x, y, lab in CELLS:
                ps = [p for p in pools if geno[p] == g]
                R['cells'][f'{g} {lab}'] = {r: ci([val(vid(p, o_, y), j, r, beh, y) - val(vid(p, o_, x), j, r, beh, x)
                                                    for p in ps]) for r in RD}
        flips = 0
        for o_, x, y, lab in CELLS:
            R['day'][lab] = {}
            for r in RD:
                d = {p: val(vid(p, o_, y), j, r, beh, y) - val(vid(p, o_, x), j, r, beh, x) for p in pools}
                A, O = ci([d[p] for p in pools if p in ann]), ci([d[p] for p in pools if p not in ann])
                f = np.sign(A['mean']) != np.sign(O['mean']) and A['p'] < 0.05 and O['p'] < 0.05
                flips += int(f and r == 'events')
                R['day'][lab][r] = {'annotated_days': A, 'other_days': O, 'flip': bool(f),
                                    'sign_differs': bool(np.sign(A['mean']) != np.sign(O['mean']))}
        for r in RD:  # fear-minus-social onset change
            d = {p: (val(vid(p, 'F', 'O'), j, r, beh, 'O') - val(vid(p, 'F', 'H'), j, r, beh, 'H'))
                 - (val(vid(p, 'S', 'O'), j, r, beh, 'O') - val(vid(p, 'S', 'H'), j, r, beh, 'H')) for p in pools}
            A, O = ci([d[p] for p in pools if p in ann]), ci([d[p] for p in pools if p not in ann])
            R['did_day'][r] = {'all': ci(list(d.values())), 'annotated_days': A, 'other_days': O,
                               'flip': bool(np.sign(A['mean']) != np.sign(O['mean']) and A['p'] < 0.05 and O['p'] < 0.05),
                               'sign_differs': bool(np.sign(A['mean']) != np.sign(O['mean']))}
        R['n_flips_events'] = flips
        res[str(j)] = R

        L.append(f'## #{j} ({role}){": " + nm if nm else ""}\n')
        L.append('| cell | mean activation | total time (%) | events/min |')
        L.append('|---|---|---|---|')
        for c, v in R['cells'].items():
            L.append(f'| {c} | ' + ' | '.join(f'{v[r]["mean"]:+.3g} [{v[r]["lo"]:+.3g}, {v[r]["hi"]:+.3g}] p={v[r]["p"]:.1g}'
                                               for r in RD) + ' |')
        L.append('\nDay split (annotated-day / other-day pools, both genotypes):\n')
        L.append('| transition | mean activation | total time (%) | events/min |')
        L.append('|---|---|---|---|')
        for lab, v in list(R['day'].items()) + [('fear-minus-social onset', R['did_day'])]:
            L.append(f'| {lab} | ' + ' | '.join(
                f'{v[r]["annotated_days"]["mean"]:+.3g} (p={v[r]["annotated_days"]["p"]:.1g}) / '
                f'{v[r]["other_days"]["mean"]:+.3g} (p={v[r]["other_days"]["p"]:.1g})'
                + (' FLIP' if v[r]['flip'] else (' sign differs' if v[r]['sign_differs'] else '')) for r in RD) + ' |')
        L.append('')
    # human reference on the 24 annotated pools (both genotypes), same windows and readouts
    hum = {}
    L.append('## Human labels (24 annotated pools, both genotypes)\n')
    L.append('| behaviour | transition | total time (%) | events/min |')
    L.append('|---|---|---|---|')
    for beh in ('nose_nose', 'nt'):
        hum[beh] = {}
        for o_, x, y, lab in CELLS:
            hum[beh][lab] = {}
            for r in ('time', 'events'):
                hx = {w: zf[f'h_{r}_{beh}_{w}'] for w in ('full', 'last')}
                d = [hx['last' if y == 'H' else 'full'][vid(p, o_, y)] - hx['last' if x == 'H' else 'full'][vid(p, o_, x)]
                     for p in sorted(ann)]
                assert np.isfinite(d).all(), (beh, lab, r)
                hum[beh][lab][r] = ci(d)
            L.append(f'| {"nose-nose" if beh == "nose_nose" else "nose-tail"} | {lab} | ' + ' | '.join(
                f'{hum[beh][lab][r]["mean"]:+.3g} [{hum[beh][lab][r]["lo"]:+.3g}, {hum[beh][lab][r]["hi"]:+.3g}] '
                f'p={hum[beh][lab][r]["p"]:.1g}' for r in ('time', 'events')) + ' |')
    res['_human'] = hum
    (OUT / f'readouts_{a.key}.json').write_text(json.dumps(res, indent=1))
    (OUT / f'readouts_{a.key}.md').write_text('\n'.join(L) + '\n')
    print(f'{len(res)} neurons -> {OUT}/readouts_{a.key}.json, .md')


if __name__ == '__main__':
    main()
