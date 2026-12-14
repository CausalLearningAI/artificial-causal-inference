"""
v2.12a day-stability: do the behaviour neurons keep the sign of their phase-transition effects between the pools recorded
on annotated days (24 annotated pools) and on the other days (48 pools)? (The two pool sets share no recording date.)
  check    : the day-codes (v212a_daycodes) of PREDk16_s2901 vs the existing full-layout v2nes codes (same columns).
  analyse  : per neuron (part-A / lab-check picks at both budgets; v1 and s2901 from the part-B phase npz, the rest from the
             day-codes shards), readouts in the decided window (mean activation, rate-matched total time, rate-matched
             events/min; thresholds from v212a_align), per-pool phase differences for the 4 cells of its behaviour, mean
             and t-test on annotated-day vs other-day pools.
-> results/vision/eci_v212a/daycodes/{check.json, daystab.json, daystab.md}
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference')
sys.path.insert(0, str(REPO / 'scripts/eci/v2'))
from v212a_align import video_sums  # noqa: E402

OUT = REPO / 'results/vision/eci_v212a/daycodes'
BEEN = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_nes/mice')
OB = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_12a/daycodes')
NM = 4500
CELLS = (('S', 'H', 'O'), ('S', 'O', 'P'), ('F', 'H', 'O'), ('F', 'O', 'P'))
HUMAN = {('nose_nose', 'S', 'H', 'O'): 1.09, ('nose_nose', 'S', 'O', 'P'): -0.71, ('nose_nose', 'F', 'H', 'O'): 1.58,
         ('nose_nose', 'F', 'O', 'P'): -0.66, ('nt', 'S', 'H', 'O'): -0.07, ('nt', 'S', 'O', 'P'): 0.27,
         ('nt', 'F', 'H', 'O'): 0.49, ('nt', 'F', 'O', 'P'): -0.11}  # human events/min, 24 pools, decided (tables.md)
SIGC = {('nose_nose',) + c for c in CELLS} | {('nt', 'S', 'O', 'P'), ('nt', 'F', 'H', 'O')}


def shards(sub):
    d = OB / sub
    V = {}
    for ix in sorted(d.glob('index_t*.json')):
        r = json.loads(ix.read_text())
        t = r['task']
        arr = {k: np.load(d / f'{k}_t{t}.npy') for k in r['keys']}
        for ser, obs, T, r0 in r['videos']:
            V[obs] = {k: (arr[k][r0:r0 + T], r['cols'][k]) for k in r['keys']}
    return V


def cmd_check(a):
    V = shards('test')
    lay = pd.read_parquet(BEEN / 'layout.parquet')
    lo = dict(zip(lay.obs, lay.ann_lo))
    R = np.load(BEEN / 'nes_codes/v2tmp_PREDk16_s2901/codes_max.npy', mmap_mode='r')
    res = {}
    for obs, d in V.items():
        x, cols = d['PREDk16_s2901']
        ref = np.asarray(R[lo[obs]:lo[obs] + len(x)])[:, cols].astype(np.float32)
        x = x.astype(np.float32)
        res[obs] = {'frames': len(x), 'cols': cols, 'max_abs_diff': float(np.abs(x - ref).max()),
                    'frac_values_identical': float((x == ref).mean()), 'active_set_identical': bool(((x > 0) == (ref > 0)).all())}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'check.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def readouts(x, thr, phase):
    """x (T,) codes of one video -> mean, time %, events/min in the decided window."""
    w = x[-NM:] if phase == 'H' else x
    o = video_sums((w >= thr)[:, None], np.array([0, len(w)]))
    return {'mean': float(w.mean()), 'time': float(o['time'][0, 0]), 'events': float(o['events'][0, 0])}


def cmd_analyse(a):
    e = pd.read_csv(REPO / 'data/mice/v1/experiment.csv')
    ann = set(e[e.annotation_file.notna()].pool)
    ex = e.set_index('observation_id')
    lc = REPO / 'results/vision/eci_v212a/labcheck'
    AL = REPO / 'results/vision/eci_v212a/align'
    # neuron list: (label, dict key, neuron, behaviour)
    todo = []
    for key in ('v1_s0', 'PREDk16_s2901', 'PREDk16_s2905', 'PREDk_s2703'):
        r = json.loads((lc / f'{key}.json').read_text())
        for P, b in r['budgets'].items():
            for beh in ('nose_nose', 'nt'):
                todo.append((f'{key} P{P}', key, b['picks'][beh], beh))
    vals = {}  # (key, neuron, beh) -> {obs: readouts}
    ph = {'v1_s0': np.load(REPO / 'results/vision/eci_v212a/phase/v1.npz'),
          'PREDk16_s2901': np.load(REPO / 'results/vision/eci_v212a/phase/s2901.npz')}
    V = shards('full') if (OB / 'full').exists() else {}
    for lab, key, j, beh in todo:
        if (key, j, beh) in vals:
            continue
        thr = float(np.load(AL / f'{key}_neurons.npz')[f'thr_{beh}'][j])
        out = {}
        if key in ph:
            z = ph[key]
            for i, o in enumerate(z['observation_id']):
                w = 'last' if o[-1] == 'H' else 'full'
                out[o] = {'mean': float(z[f'mean_{w}'][i, j]), 'time': float(z[f'time_{beh}_{w}'][i, j]),
                          'events': float(z[f'events_{beh}_{w}'][i, j])}
        else:
            for o, d in V.items():
                x, cols = d[key]
                out[o] = readouts(x[:, cols.index(j)].astype(np.float32), thr, o[-1])
        vals[(key, j, beh)] = out
    rows, L = [], ['# v2.12a day-stability of the behaviour neurons (decided window; per-pool phase difference, mean over pools)\n',
                   'Annotated-day pools = the 24 annotated pools; other-day pools = the 48 others (no shared recording date). '
                   'Human events/min effects (24 pools) in brackets; * = cell significant in both human windows. '
                   'flip = the two pool sets give opposite signs, each with p < 0.05.\n',
                   '| dictionary / budget | neuron | behaviour | readout | social H->O | social O->P | fear H->O | fear O->P | flips (p<0.05 both) | human-sign cells, other days (of the 6 sig.) |',
                   '|---|---|---|---|---|---|---|---|---|---|']
    for lab, key, j, beh in todo:
        out = vals[(key, j, beh)]
        if len(out) != 432:
            L.append(f'| {lab} | #{j} | {beh} | (codes missing: {len(out)} of 432 videos) |||||||')
            continue
        for s in ('mean', 'time', 'events'):
            cells, flips, agree = [], 0, 0
            for o_, x, y in CELLS:
                Dn = {}
                for pool in sorted(set(e.pool)):
                    oa = ex[(ex.pool == pool) & (ex.odor == o_) & (ex.phase == x)].index[0]
                    ob = ex[(ex.pool == pool) & (ex.odor == o_) & (ex.phase == y)].index[0]
                    Dn[pool] = out[ob][s] - out[oa][s]
                da = np.array([v for p, v in Dn.items() if p in ann])
                do = np.array([v for p, v in Dn.items() if p not in ann])
                pa, po = stats.ttest_1samp(da, 0).pvalue, stats.ttest_1samp(do, 0).pvalue
                f = np.sign(da.mean()) != np.sign(do.mean()) and pa < 0.05 and po < 0.05
                flips += f
                hc = (beh, o_, x, y)
                if hc in SIGC:
                    agree += int(np.sign(do.mean()) == np.sign(HUMAN[hc]))
                rows.append({'dict': lab, 'neuron': j, 'beh': beh, 'readout': s, 'cell': f'{o_} {x}->{y}', 'ann_mean': da.mean(),
                             'ann_p': pa, 'other_mean': do.mean(), 'other_p': po, 'flip': bool(f)})
                cells.append(f'{da.mean():+.3g} (p={pa:.1g}) / {do.mean():+.3g} (p={po:.1g}) [{HUMAN[hc]:+.2f}{"*" if hc in SIGC else ""}]'
                             + (' FLIP' if f else ''))
            L.append(f'| {lab} | #{j} | {"nose-nose" if beh == "nose_nose" else "nose-tail"} | {s} | ' + ' | '.join(cells)
                     + f' | {flips} | {agree}/{4 if beh == "nose_nose" else 2} |')
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / 'daystab.csv', index=False)
    (OUT / 'daystab.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('step', choices=('check', 'analyse'))
    a = p.parse_args()
    {'check': cmd_check, 'analyse': cmd_analyse}[a.step](a)
