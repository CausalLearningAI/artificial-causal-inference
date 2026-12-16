"""
ECI v2.15 part 1: cross-domain check of the V arm on ants grooming-to-focal (pre-declared in scripts/eci/v2/v215_prereg.md,
section P1). Frames, split and pick rule = v2.9 section 5 (v23_ants.table: v3 + v4, first 10 min, 1 fps, halves A / B
stratified by series x treatment; pick per direction = eligible neuron with the best selection-half AUROC of
grooming-to-focal (any) on the rank readout).

Identity: the picks and held-out AUROC (any) must equal the v2.9 section 5 values (asserted against the v2.3 / v2.7 tags
that v2.9 read; AUROC to 3 decimals against results/vision/eci_v2_9/tables.md).

Per key and direction, held-out half:
  AUROC any / single / double (rank readout = P(on) for v2 keys, raw 1 fps code for v1), AP any,
  precision@top3/video (raw code, v24_top3, the official v2.5 metric),
  event F1 (R0 = raw 1 fps frame code; threshold = selection-half rate match to the selection-half prevalence, codes must be
  > 0; human bouts = runs of labelled frames, neuron events = runs of positive frames; tolerance 1 frame = 1 s; counts pooled
  over held-out videos; F1 = 2 PR / (P + R)).
Paired differences (same held-out videos) vs PREDk_s2703 and vs v1_s0: 2,000 stratified video bootstrap draws
(series x treatment), rng 20261215; "both" = mean of the two directions (each direction resampled independently).
-> results/vision/eci_v215/ants_v.json, ants_v.md
usage: v215_ants.py [--keys ...]
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v22_core as C  # noqa: E402
import v23_ants as AN  # noqa: E402
import v24_top3 as T3  # noqa: E402

REPO = C.REPO
OUT = REPO / 'results/vision/eci_v215'
B7 = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_7/ants/cache')
TAGS = {'V': REPO / 'results/vision/eci_v2_3/ants/tags', 'v1': REPO / 'results/vision/eci_v2_3/ants/tags',
        'PREDk': REPO / 'results/vision/eci_v2_7/ants/tags'}
KEYS = [f'V_s{s}' for s in range(1001, 1007)] + ['PREDk_s2701', 'PREDk_s2702', 'PREDk_s2703', 'v1_s0']
REFS = ('PREDk_s2703', 'v1_s0')
NB, RNG = 2000, 20261215
BEHS = ('groom_any', 'single', 'double')


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


B15 = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_15/ants/cache')


def readout(key, F):
    if key.startswith('VPk16_'):  # v2.15 dictionaries: caches built by v215_codes.py build (aligned to v23_ants.table)
        return np.load(B15 / f'{key}_pon.npy'), np.load(B15 / f'{key}_raw.npy').astype(np.float32)
    if key.startswith('PREDk_'):
        return np.load(B7 / f'{key}_pon.npy'), np.load(B7 / f'{key}_raw.npy').astype(np.float32)
    X, R, _ = AN.readout(key, F)
    return X, R


def w_auc(s, y, W):
    """AUROC of score s for labels y under frame weights W (B, n) (ties = 1/2). -> (B,)"""
    from scipy import sparse
    _, inv = np.unique(s, return_inverse=True)
    G = sparse.csr_matrix((np.ones(len(s)), (np.arange(len(s)), inv)), shape=(len(s), inv.max() + 1))
    out = np.empty(len(W))
    for b0 in range(0, len(W), 250):
        Wb = W[b0:b0 + 250]
        gn = (Wb * (~y)) @ G
        gp = (Wb * y) @ G
        gn, gp = np.asarray(gn), np.asarray(gp)
        below = np.cumsum(gn, 1) - gn
        out[b0:b0 + 250] = (gp * (below + 0.5 * gn)).sum(1) / (gp.sum(1) * gn.sum(1))
    return out


def w_ap(s, y, W):
    o = np.lexsort((np.arange(len(s)), -s))
    y, W = y[o], W[:, o]
    tp = np.cumsum(W * y, 1)
    al = np.cumsum(W, 1)
    prec = np.divide(tp, al, out=np.zeros_like(tp), where=al > 0)
    return (W * y * prec).sum(1) / (W * y).sum(1)


def runs(b):
    """start / end (inclusive) of the runs of True in b."""
    d = np.diff(np.r_[0, b.astype(np.int8), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1


def event_counts(pos, y, tau=1):
    """-> bouts, bouts hit, events, events correct (one video)."""
    bs, be = runs(y)
    es, ee = runs(pos)
    cp, cy = np.r_[0, np.cumsum(pos)], np.r_[0, np.cumsum(y)]
    n = len(y)
    lo = lambda a: np.clip(a - tau, 0, n)  # noqa: E731
    hi = lambda a: np.clip(a + tau + 1, 0, n)  # noqa: E731
    hit = int(((cp[hi(be)] - cp[lo(bs)]) > 0).sum())
    cor = int(((cy[hi(ee)] - cy[lo(es)]) > 0).sum())
    return np.array([len(bs), hit, len(es), cor])


def f1_of(cnt):
    """cnt (B, 4) summed counts -> F1 (B,)"""
    with np.errstate(invalid='ignore', divide='ignore'):
        r, p = cnt[:, 1] / cnt[:, 0], cnt[:, 3] / cnt[:, 2]
        return np.nan_to_num(2 * p * r / (p + r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--keys', default=','.join(KEYS))
    ap.add_argument('--tag', default='ants_v')
    a = ap.parse_args()
    keys = a.keys.split(',')
    t0 = time.time()
    F = AN.table()
    obs = F.obs.values
    vids = F.groupby('obs', sort=True).agg(stratum=('stratum', 'first'), half=('half', 'first'))
    rng = np.random.default_rng(RNG)
    D = {}
    for dn, (s_, e_) in AN.DIRS.items():
        ev = vids.index[vids.half == e_].tolist()
        rows = np.flatnonzero(F.half.values == e_)
        strata = vids.loc[ev, 'stratum'].values
        Wv = np.ones((NB + 1, len(ev)))
        for s in np.unique(strata):
            ix = np.flatnonzero(strata == s)
            Wv[1:, ix] = np.stack([np.bincount(rng.integers(0, len(ix), len(ix)), minlength=len(ix)) for _ in range(NB)])
        vix = {v: i for i, v in enumerate(ev)}
        fv = np.array([vix[o] for o in obs[rows]])
        D[dn] = {'ev': ev, 'rows': rows, 'Wv': Wv, 'Wf': Wv[:, fv], 'vix': vix, 'fv': fv}
    res = {'keys': keys, 'per': {}, 'identity': {}}
    REP = {}
    for key in keys:
        tk = time.time()
        X, R = readout(key, F)
        el = (X > 0).mean(0) >= C.ELIG
        arm = key.split('_s')[0]
        tag = pickle.load(open(TAGS[arm] / f'{key}.pkl', 'rb')) if arm in TAGS else None
        res['per'][key] = {}
        REP[key] = {}
        for dn, (s_, e_) in AN.DIRS.items():
            sel = F.half.values == s_
            y = F.y_groom_any.values
            # selection-half AUROC of every eligible neuron (same _auc_multi as v23_ants.cmd_tag)
            col = np.where(sel, np.where(y, 2, 1), 0).astype(np.int8)[:, None]
            A = C._auc_multi(np.ascontiguousarray(X.T, dtype=np.float32), np.ascontiguousarray(col))[0]
            j = int(np.nanargmax(np.where(el, A, np.nan)))
            if tag is not None:
                jt = tag['sets'][dn][0]['picks']['groom_any']
                res['identity'][f'{key}|{dn}'] = {'pick': j, 'tag_pick': jt, 'match': j == jt}
                assert j == jt, (key, dn, j, jt)
            d = D[dn]
            rows, Wf = d['rows'], d['Wf']
            m = {'neuron': j, 'sel_auc': float(A[j])}
            for b in BEHS:
                yb = F[f'y_{b}'].values[rows].astype(bool)
                m[f'auc_{b}'] = w_auc(X[rows, j].astype(np.float64), yb, Wf)
            yb = F.y_groom_any.values[rows].astype(bool)
            m['ap_any'] = w_ap(X[rows, j].astype(np.float64), yb, Wf)
            c = T3.top3_videos(obs[rows], yb, np.ones(len(rows), bool), R[rows, j], X[rows, j], obs[rows])
            m['top3'] = T3.top3_rep(c, lambda vs, us: d['Wv'][:, [d['vix'][v] for v in vs]])['top3']
            # event F1, R0 raw code, rate-matched threshold on the selection half
            rs, ys = R[sel, j], y[sel].astype(bool)
            prev = ys.mean()
            thr = max(float(np.quantile(rs, 1 - prev)), float(rs[rs > 0].min()) if (rs > 0).any() else np.inf)
            posall = (R[:, j] >= thr) & (R[:, j] > 0)
            cnt = np.zeros((len(d['ev']), 4))
            st = np.r_[0, np.flatnonzero(obs[rows][1:] != obs[rows][:-1]) + 1, len(rows)]
            for a0, a1 in zip(st[:-1], st[1:]):
                cnt[d['vix'][obs[rows][a0]]] = event_counts(posall[rows][a0:a1], yb[a0:a1])
            m['f1'] = f1_of(d['Wv'] @ cnt)
            m['thr'], m['sel_rate'], m['sel_prev'] = thr, float(posall[sel].mean()), float(prev)
            m['ho_rate'] = float(posall[rows].mean())
            REP[key][dn] = m
            res['per'][key][dn] = {k: (float(v[0]) if isinstance(v, np.ndarray) else v) for k, v in m.items()}
            res['per'][key][dn].update({f'{k}_ci': np.percentile(v[1:], [2.5, 97.5]).tolist() for k, v in m.items() if isinstance(v, np.ndarray)})
        log(f'{key}: A2B #{REP[key]["A2B"]["neuron"]} AUROC any {REP[key]["A2B"]["auc_groom_any"][0]:.3f}, '
            f'B2A #{REP[key]["B2A"]["neuron"]} {REP[key]["B2A"]["auc_groom_any"][0]:.3f} ({time.time() - tk:.0f}s)')
        del X, R
    MET = [f'auc_{b}' for b in BEHS] + ['ap_any', 'top3', 'f1']
    res['diff'] = {}
    for ref in REFS:
        if ref not in REP:
            continue
        for key in keys:
            if key == ref:
                continue
            r = {}
            for mt in MET:
                per = [REP[key][dn][mt] - REP[ref][dn][mt] for dn in AN.DIRS]
                both = (per[0] + per[1]) / 2
                r[mt] = {'A2B': [float(per[0][0])] + np.percentile(per[0][1:], [2.5, 97.5]).tolist(),
                         'B2A': [float(per[1][0])] + np.percentile(per[1][1:], [2.5, 97.5]).tolist(),
                         'both': [float(both[0])] + np.percentile(both[1:], [2.5, 97.5]).tolist()}
            res['diff'][f'{key} - {ref}'] = r
    # V arm level (mean over the 6 seeds) vs PREDk_s2703: per draw mean of the seed differences
    vk = [k for k in keys if k.startswith('V_')]
    if vk and 'PREDk_s2703' in REP:
        r = {}
        for mt in MET:
            both = np.mean([(REP[k]['A2B'][mt] - REP['PREDk_s2703']['A2B'][mt] + REP[k]['B2A'][mt] - REP['PREDk_s2703']['B2A'][mt]) / 2
                            for k in vk], 0)
            r[mt] = [float(both[0])] + np.percentile(both[1:], [2.5, 97.5]).tolist()
        res['diff']['V arm mean - PREDk_s2703'] = r
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'{a.tag}.json').write_text(json.dumps(res, indent=1, default=float))
    md = ['# v2.15 P1: V arm on ants grooming-to-focal (held-out half; v2.9 section 5 frames, split and pick rule)', '',
          'Generated by scripts/eci/v2/v215_ants.py. CI = 2,000 stratified video bootstrap draws. AUROC on the rank readout '
          '(P(on) for v2, raw 1 fps code for v1); precision@top3/video on the raw code; event F1 = R0 raw code, selection-half '
          'rate-matched threshold, tolerance 1 s. Picks identical to the v2.9 tags: ' +
          ('yes' if all(v['match'] for v in res['identity'].values()) else 'NO'), '',
          '| key | dir | neuron | sel AUROC any | HO AUROC any [CI] | single | double | AP any | precision@top3/video [CI] | event F1 [CI] | HO rate / prev |',
          '|---|---|---|---|---|---|---|---|---|---|---|']
    for key in keys:
        for dn in AN.DIRS:
            p = res['per'][key][dn]
            md.append(f'| {key} | {dn} | #{p["neuron"]} | {p["sel_auc"]:.3f} | {p["auc_groom_any"]:.3f} [{p["auc_groom_any_ci"][0]:.3f}, {p["auc_groom_any_ci"][1]:.3f}] | '
                      f'{p["auc_single"]:.3f} | {p["auc_double"]:.3f} | {p["ap_any"]:.3f} | {p["top3"]:.3f} [{p["top3_ci"][0]:.3f}, {p["top3_ci"][1]:.3f}] | '
                      f'{p["f1"]:.3f} [{p["f1_ci"][0]:.3f}, {p["f1_ci"][1]:.3f}] | {p["ho_rate"]:.3f} / {p["sel_prev"]:.3f} |')
    md += ['', '## Paired differences, mean of the two directions [95% CI]', '',
           '| contrast | AUROC any | AUROC single | AUROC double | AP any | precision@top3/video | event F1 |', '|---|---|---|---|---|---|---|']
    for nm, r in res['diff'].items():
        g = (lambda v: v['both']) if 'arm' not in nm else (lambda v: v)
        md.append(f'| {nm} | ' + ' | '.join(f'{g(r[mt])[0]:+.3f} [{g(r[mt])[1]:+.3f}, {g(r[mt])[2]:+.3f}]' for mt in MET) + ' |')
    (OUT / f'{a.tag}.md').write_text('\n'.join(md) + '\n')
    log(f'done ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
