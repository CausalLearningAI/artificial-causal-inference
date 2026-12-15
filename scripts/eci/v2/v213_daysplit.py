"""
v2.13 day split, step 2 (approved by the user 2026-12-15, 1 fps version): within-pool phase effects of the v2.13 picks
(V_s1001 #222 nose-nose, #453 nose-tail) and of v1's picks under the same rule (#164, #414) on annotated-day pools (the 24
annotated pools) vs other-day pools (48; no shared recording date), as v212d_readouts.py, at 1 fps.

Frames: f % 5 == 0 inside the decided window (habituation = last 4,500 frames; odour / post = all).
Readout: rate-matched events/min. Threshold = v212a rule (code >= the value giving the human SG prevalence of the neuron's
behaviour) fitted on SG's eval-table frames at 1 fps inside the decided window. Events = maximal runs of positive 1-fps
samples; events/min = runs / window minutes. Humans: the same 1 fps samples of the labels (read_truth; nose-nose = nn | np).
Cells: social / fear x H->O / O->P. Per cell and day set: mean within-pool change [95% t CI], p (one-sample t), and the sign
vs the human sign (human effect at 1 fps on the 24 annotated pools; the 5 fps lab-check value alongside). FLIP = opposite
signs on the two day sets with p < 0.05 in both.
Inputs: V codes from v213_daycodes.py (BeeGFS eci_codes/v2_13/daycodes/V_s1001/<obs>.npz); v1 codes from the v1 NES codes
(dataset/mice/v1/eci/codes/.../codes_max.npy, staged to /localhome by the wrapper: arg --v1codes).
-> results/vision/eci_v213/daysplit.md, daysplit.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference')
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts/eci/v2'))
DC = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_13/daycodes/V_s1001')
OUT = REPO / 'results/vision/eci_v213'
NM = 4500
CELLS = (('S', 'H', 'O', 'social H->O'), ('S', 'O', 'P', 'social O->P'), ('F', 'H', 'O', 'fear H->O'), ('F', 'O', 'P', 'fear O->P'))
HUMAN5 = {('nose_nose', 'S', 'H', 'O'): 1.09, ('nose_nose', 'S', 'O', 'P'): -0.71, ('nose_nose', 'F', 'H', 'O'): 1.58,
          ('nose_nose', 'F', 'O', 'P'): -0.66, ('nt', 'S', 'H', 'O'): -0.07, ('nt', 'S', 'O', 'P'): 0.27,
          ('nt', 'F', 'H', 'O'): 0.49, ('nt', 'F', 'O', 'P'): -0.11}  # v2.12a tables.md, decided window, 5 fps, 24 pools
NEUR = [('V_s1001', 222, 'nose_nose', 0), ('V_s1001', 453, 'nt', 1), ('v1_s0', 164, 'nose_nose', 164), ('v1_s0', 414, 'nt', 414)]
BN = {'nose_nose': 'nose-nose', 'nt': 'nose-tail'}


def ci(x):
    x = np.asarray(x, float)
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    h = stats.t.ppf(0.975, len(x) - 1) * se
    return {'n': len(x), 'mean': float(m), 'lo': float(m - h), 'hi': float(m + h), 'p': float(stats.ttest_1samp(x, 0).pvalue)}


def evmin(b):
    on = np.r_[False, b]
    return float((on[1:] & ~on[:-1]).sum() / (len(b) / 60.0))  # 1 sample per second


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--v1codes', required=True)
    a = ap.parse_args()
    from eci.domain import get_domain
    from src.mice_behavior.truth import read_truth
    import v28_audit_neurons as A
    des = get_domain('mice').load_design()
    assert len(des) == 432
    e = pd.read_csv(REPO / 'data/mice/v1/experiment.csv')
    ann_pools = set(e[e.annotation_file.notna()].pool)
    ex = e.set_index('observation_id')
    pools = sorted(set(e.pool))
    assert len(pools) == 72 and len(ann_pools) == 24
    VID = {(r.pool, r.odor, r.phase): o for o, r in ex.iterrows()}
    # sampled frames per video
    samp = {}
    for o, n in zip(des.observation_id.values, des.n_frames.values):
        f0 = n - NM if o.endswith('_H') else 0
        samp[o] = np.array([f for f in range(f0, n) if f % 5 == 0])
    # codes: V from daycodes, v1 from its NES codes
    code = {}
    miss = []
    idn = {'frames': 0, 'bad': 0, 'maxabs': 0.0}
    for o in des.observation_id.values:
        p = DC / f'{o}.npz'
        if not p.exists():
            miss.append(o)
            continue
        z = np.load(p)
        assert (z['frames'] == samp[o]).all(), o
        code[('V_s1001', 0, o)] = z['codes'][:, 0].astype(np.float32)
        code[('V_s1001', 1, o)] = z['codes'][:, 1].astype(np.float32)
        idn['frames'] += int(z['id_n'])
        idn['bad'] += int(z['id_bad'])
        idn['maxabs'] = max(idn['maxabs'], float(z['id_maxabs']))
    assert not miss, f'{len(miss)} videos without V codes, e.g. {miss[:3]}'
    Z1 = np.load(a.v1codes, mmap_mode='r')
    assert Z1.shape[0] == int(des.row_end.max())
    for o, r0, n in zip(des.observation_id.values, des.row_start.values, des.n_frames.values):
        blk = np.asarray(Z1[r0 + samp[o]][:, [164, 414]], np.float32)
        code[('v1_s0', 164, o)] = blk[:, 0]
        code[('v1_s0', 414, o)] = blk[:, 1]
    # human labels at the same samples (annotated videos)
    H = read_truth().sort_values(['observation_id', 'frame_idx'])
    hum = {}
    hum_cov = {}
    for o, g in H.groupby('observation_id', sort=False):
        # read_truth: Y_nn is already the nose-nose union (mutual nn | passive np); unlabelled rows are dropped,
        # so place labels by frame_idx (unlabelled sampled frames count as negative; coverage reported)
        fi = g.frame_idx.values.astype(int)
        hum[o] = {}
        for b, col in (('nose_nose', 'Y_nn'), ('nt', 'Y_nt')):
            full = np.zeros(int(des.set_index('observation_id').n_frames[o]), bool)
            full[fi] = g[col].values > 0.5
            hum[o][b] = full[samp[o]]
        hum_cov[o] = float(np.isin(samp[o], fi).mean())
    assert len(hum) == 144
    cov = np.array(list(hum_cov.values()))
    print(f'human label coverage of the 1 fps samples: min {cov.min():.4f}, mean {cov.mean():.4f}', flush=True)
    # thresholds: SG eval-table frames at 1 fps inside the decided window
    F, _ = A.C.mice_table()
    res = {'identity_V': idn, 'neurons': {}, 'human_coverage_min': float(cov.min()), 'human_coverage_mean': float(cov.mean())}
    L = ['# v2.13 day split (1 fps): annotated-day pools (24) vs other-day pools (48)\n',
         'Readout: rate-matched events/min at 1 fps (threshold fitted on SG eval frames at 1 fps, decided window). Within-pool '
         'change per cell, mean [95% CI] p. Human sign = 1 fps human effect on the 24 annotated pools (5 fps lab-check value in '
         'brackets). FLIP = opposite signs with p < 0.05 on both day sets.\n',
         f'Identity of the recomputed V_s1001 codes vs the stored eval codes: {idn["frames"]} frames x 2 columns, '
         f'{idn["bad"]} values differ, max abs diff {idn["maxabs"]:.3g}.\n']
    hum_eff = {}
    for b in ('nose_nose', 'nt'):
        for o_, x, y, lab in CELLS:
            d = [evmin(hum[VID[(p, o_, y)]][b]) - evmin(hum[VID[(p, o_, x)]][b]) for p in sorted(ann_pools)]
            hum_eff[(b, lab)] = ci(d)
    ref1 = np.load('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_12s/first512/v1_s0.npy', mmap_mode='r')
    id1 = {'frames': 0, 'bad': 0, 'maxabs': 0.0}
    for key, j, b, c in NEUR:
        vals, labs = [], []
        for o, g in F[F.sg.values].groupby('obs', sort=False):
            fi = g.fi.values
            n = des.set_index('observation_id').n_frames[o]
            f0 = n - NM if o.endswith('_H') else 0
            keep = (fi % 5 == 0) & (fi >= f0)
            pos = np.searchsorted(samp[o], fi[keep])
            assert (samp[o][pos] == fi[keep]).all()
            vals.append(code[(key, c, o)][pos])
            labs.append(g[f'y_{b}'].values[keep])
            if key == 'v1_s0':
                w_ = np.asarray(ref1[g.index.values[keep]][:, j], np.float32)
                id1['frames'] += len(w_)
                id1['bad'] += int((w_ != vals[-1]).sum())
                id1['maxabs'] = max(id1['maxabs'], float(np.abs(w_ - vals[-1]).max()) if len(w_) else 0.0)
        v, yv = np.concatenate(vals), np.concatenate(labs).astype(bool)
        k = max(1, int(round(yv.mean() * len(v))))
        kth = np.partition(v, len(v) - k)[len(v) - k]
        thr = float(kth) if kth > 0 else float(v[v > 0].min())
        ev = {o: evmin(code[(key, c, o)] >= thr) for o in des.observation_id.values}
        R = {'key': key, 'neuron': j, 'behaviour': b, 'threshold': thr, 'sg_rate': float((v >= thr).mean()),
             'sg_prevalence': float(yv.mean()), 'cells': {}}
        agree = {'annotated': 0, 'other': 0, 'all': 0}
        flips = 0
        for o_, x, y, lab in CELLS:
            d = {p: ev[VID[(p, o_, y)]] - ev[VID[(p, o_, x)]] for p in pools}
            Aa = ci([d[p] for p in pools if p in ann_pools])
            Oo = ci([d[p] for p in pools if p not in ann_pools])
            Al = ci(list(d.values()))
            hs = np.sign(hum_eff[(b, lab)]['mean'])
            f = bool(np.sign(Aa['mean']) != np.sign(Oo['mean']) and Aa['p'] < 0.05 and Oo['p'] < 0.05)
            flips += f
            for nm, s_ in (('annotated', Aa), ('other', Oo), ('all', Al)):
                agree[nm] += int(np.sign(s_['mean']) == hs)
            R['cells'][lab] = {'annotated_days': Aa, 'other_days': Oo, 'all72': Al, 'human_1fps': hum_eff[(b, lab)],
                               'human_5fps': HUMAN5[(b, o_, x, y)], 'flip': f}
        R['sign_agreement'] = agree
        R['n_flips'] = flips
        res['neurons'][f'{key}#{j}'] = R
        L.append(f'## {key} #{j} ({BN[b]}); threshold {thr:.4g}, SG rate {100 * R["sg_rate"]:.2f}% vs human {100 * R["sg_prevalence"]:.2f}%\n')
        L.append('| cell | human 1 fps [CI] (5 fps) | annotated-day pools | other-day pools | all 72 | note |')
        L.append('|---|---|---|---|---|---|')
        for lab, v_ in R['cells'].items():
            h_ = v_['human_1fps']
            fm = lambda s_: f'{s_["mean"]:+.3f} [{s_["lo"]:+.3f}, {s_["hi"]:+.3f}] p={s_["p"]:.2g}'  # noqa: E731
            hs = np.sign(h_['mean'])
            note = ('FLIP' if v_['flip'] else '') + ' signs (annotated / other): ' + \
                   ('ok' if np.sign(v_['annotated_days']['mean']) == hs else 'x') + ' / ' + \
                   ('ok' if np.sign(v_['other_days']['mean']) == hs else 'x')
            L.append(f'| {lab} | {fm(h_)} ({v_["human_5fps"]:+.2f}) | {fm(v_["annotated_days"])} | {fm(v_["other_days"])} | '
                     f'{fm(v_["all72"])} | {note} |')
        L.append(f'\nSign agreement with the human (of 4 cells): annotated-day {agree["annotated"]}/4, other-day {agree["other"]}/4, '
                 f'all 72 pools {agree["all"]}/4; flips {flips}.\n')
    res['identity_v1'] = id1
    L.insert(3, f'Identity of v1 NES codes vs the stored v1 eval codes (SG frames, 1 fps, #164 and #414): {id1["frames"]} values, '
                f'{id1["bad"]} differ, max abs diff {id1["maxabs"]:.3g}.\n')
    (OUT / 'daysplit.md').write_text('\n'.join(L) + '\n')
    (OUT / 'daysplit.json').write_text(json.dumps(res, indent=1))
    print('\n'.join(L))


if __name__ == '__main__':
    main()
