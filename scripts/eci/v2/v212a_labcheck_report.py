"""
v2.12a lab check v2 report (pre-declaration results/vision/eci_v212a/lab_check_v2.md): all dictionaries of
results/vision/eci_v212a/labcheck/*.json -> labcheck/tables.md, labcheck/summary.json.
Paired pool bootstrap: every dictionary used the same 2,000 resamples of the 12 non-SG pools (rng 20261214), so
differences are computed draw by draw.
"""
import json
from pathlib import Path

import numpy as np

D = Path('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v212a/labcheck')
ARMS = [('v1', 'v1 (DINOv2, 1024, published)'), ('V', 'v2.1 V: 2048, x + motion diff'), ('N0', 'v2.5 N0: 2048 static'),
        ('W1', 'v2.5 W1: x + a*Delta'), ('Wh', 'v2.5 Wh: x + a/2*Delta'), ('C1', 'v2.5 C1: [x, a*Delta]'), ('M2', 'v2.5 M2'),
        ('N0w', 'v2.5 N0w: 4096 static'), ('Whw', 'v2.5 Whw: 4096 x + a/2*Delta'), ('N0wc', 'v2.6 N0w-c: 4096 static (paired)'),
        ('PRED', 'v2.6 PRED: + predict x_{t+2}'), ('SMOOTH', 'v2.6 SMOOTH'), ('RW', 'v2.6 RW: weighted recon'),
        ('N0x', 'v2.6 N0x: 8192 static'), ('PREDc', 'v2.7 PRED-c (= PRED)'), ('PREDd', 'v2.7 PRED-Delta'),
        ('PREDh', 'v2.7 PRED-hard'), ('PREDk', 'v2.7 PRED-contact k16'), ('PREDk8', 'v2.9 PRED-contact k8'),
        ('PREDk16', 'v2.9 PRED-contact k16 (6 seeds)'), ('PREDk32', 'v2.9 PRED-contact k32')]
RD = ('events', 'mean', 'time')


def arm_of(k):
    return 'v1' if k.startswith('v1_') else k.rsplit('_s', 1)[0]


def g(x, d=2):
    return 'nan' if x is None or not np.isfinite(x) else f'{x:+.{d}f}'


def main():
    J, Bt = {}, {}
    for p in sorted(D.glob('*.json')):
        if p.name == 'summary.json':
            continue
        r = json.loads(p.read_text())
        J[r['key']] = r
        Bt[r['key']] = np.load(D / f"{r['key']}_boot.npz")
    v1 = 'v1_s0'
    L = ['# v2.12a lab check v2 (pre-declared: lab_check_v2.md, commit 0b8202c)\n',
         'PC = mean over the 6 significant human cells of the Pearson r across the 12 non-SG pools between the neuron\'s '
         'and the human\'s per-pool phase difference (decided window). Readouts: events = rate-matched events/min (PRIMARY), '
         'mean = mean activation (vs human events/min), time = rate-matched total time (vs human total time). '
         'Pick = max SG AP within the budget. guard = held-out AP above the time-shift null p95 (nn / nt). '
         'pct = percentile of the pick\'s PC (events) among eligible neurons of its dictionary (nn / nt). '
         'signs = cells (of 6) with the human sign, non-SG pools / all 24 pools. VA-null = held-out VA minus mean VA of 50 '
         'random eligible neurons (nn / nt).\n']
    summ = {'dicts': {}, 'arms': {}, 'pairs': {}}
    for bud in ('512', 'full'):
        L.append(f'## budget {bud}\n')
        L.append('| arm | key | W | picks nn / nt | guard | PC events [95% CI] | PC mean | PC time | pct events nn / nt | signs non / 24 (events) | Spearman 8 cells (24 pools, events) | VA-null nn / nt |')
        L.append('|' + '---|' * 12)
        for arm, _ in ARMS:
            for k in sorted(x for x in J if arm_of(x) == arm):
                r = J[k]
                b = r['budgets'].get(bud if bud == '512' else str(r['W']))
                if b is None:
                    continue
                m = b['readouts']
                summ['dicts'][f'{k}|{bud}'] = {s: m[s]['PC_non'] for s in RD} | {'signs_non': m['events']['signs6_non'],
                                                                                 'va_null': b['va']}
                L.append(f"| {arm} | {k} | {r['W']} | #{b['picks']['nose_nose']} / #{b['picks']['nt']} | "
                         f"{'ok' if b['guard_pass']['nose_nose'] else 'FAIL'} / {'ok' if b['guard_pass']['nt'] else 'FAIL'} | "
                         f"{g(m['events']['PC_non'])} [{g(m['events']['PC_non_ci'][0])}, {g(m['events']['PC_non_ci'][1])}] | "
                         f"{g(m['mean']['PC_non'])} | {g(m['time']['PC_non'])} | "
                         f"{m['events']['pct']['nose_nose']:.0f} / {m['events']['pct']['nt']:.0f} | "
                         f"{m['events']['signs6_non']} / {m['events']['signs6_24']} | {g(m['events']['spearman8_24'])} | "
                         f"{g(b['va']['nose_nose']['nullsub'])} / {g(b['va']['nt']['nullsub'])} |")
        L.append('')
        # arm medians and paired differences vs v1
        L.append(f'### arms at budget {bud}: seed median of PC (events / mean / time); paired bootstrap of (arm seed-median - v1) PC events\n')
        L.append('| arm | description | n seeds | PC events median [min, max] | PC mean median | PC time median | VA-null nn median | (arm - v1) PC events [95% CI] | best seed (events) - v1 [95% CI] |')
        L.append('|' + '---|' * 9)
        if v1 not in J:
            continue
        bv1 = Bt[v1][f'P{512 if bud == "512" else J[v1]["W"]}|events']
        pv1 = J[v1]['budgets']['512' if bud == '512' else str(J[v1]['W'])]['readouts']['events']['PC_non']
        for arm, desc in ARMS:
            ks = sorted(x for x in J if arm_of(x) == arm)
            if not ks:
                continue
            bb = lambda k: J[k]['budgets']['512' if bud == '512' else str(J[k]['W'])]  # noqa: E731
            ev = np.array([bb(k)['readouts']['events']['PC_non'] for k in ks])
            mn = np.array([bb(k)['readouts']['mean']['PC_non'] for k in ks])
            tm = np.array([bb(k)['readouts']['time']['PC_non'] for k in ks])
            va = np.array([bb(k)['va']['nose_nose']['nullsub'] for k in ks])
            draws = np.median(np.stack([Bt[k][f"P{512 if bud == '512' else J[k]['W']}|events"] for k in ks]), 0) - bv1
            kb = ks[int(np.argmax(ev))]
            db = Bt[kb][f"P{512 if bud == '512' else J[kb]['W']}|events"] - bv1
            ci, cib = np.percentile(draws, [2.5, 97.5]), np.percentile(db, [2.5, 97.5])
            summ['arms'][f'{arm}|{bud}'] = {'n': len(ks), 'events_median': float(np.median(ev)), 'mean_median': float(np.median(mn)),
                                           'time_median': float(np.median(tm)), 'va_null_nn_median': float(np.median(va)),
                                           'diff_v1': float(np.median(ev) - pv1), 'diff_v1_ci': ci.tolist(),
                                           'best': kb, 'best_diff_v1_ci': cib.tolist()}
            L.append(f'| {arm} | {desc} | {len(ks)} | {g(np.median(ev))} [{g(ev.min())}, {g(ev.max())}] | {g(np.median(mn))} | '
                     f'{g(np.median(tm))} | {g(np.median(va))} | {g(np.median(ev) - pv1)} [{g(ci[0])}, {g(ci[1])}] | '
                     f'{kb}: {g(ev.max() - pv1)} [{g(cib[0])}, {g(cib[1])}] |')
        L.append('')
    # pseudo-neurons
    L.append('## pseudo-neuron baselines (dictionary-independent n_fg; code L2 norm per dictionary, median over the arm)\n')
    L.append('| baseline | PC events [95% CI] | PC mean | PC time | signs non (events) |')
    L.append('|---|---|---|---|---|')
    if v1 in J:
        p = J[v1]['pseudo']['n_fg']
        L.append(f"| n_fg (mask tokens / frame) | {g(p['events']['PC_non'])} [{g(p['events']['PC_non_ci'][0])}, {g(p['events']['PC_non_ci'][1])}] | "
                 f"{g(p['mean']['PC_non'])} | {g(p['time']['PC_non'])} | {p['events']['signs6_non']} |")
    for arm, _ in ARMS:
        ks = [x for x in J if arm_of(x) == arm]
        if ks:
            v = [J[k]['pseudo']['code_L2'] for k in ks]
            L.append(f"| code L2 norm, {arm} | {g(np.median([x['events']['PC_non'] for x in v]))} | "
                     f"{g(np.median([x['mean']['PC_non'] for x in v]))} | {g(np.median([x['time']['PC_non'] for x in v]))} | "
                     f"{np.median([x['events']['signs6_non'] for x in v]):.0f} |")
    L.append('')
    (D / 'tables.md').write_text('\n'.join(L) + '\n')
    (D / 'summary.json').write_text(json.dumps(summ, indent=1, default=float))
    print('\n'.join(L))


if __name__ == '__main__':
    main()
