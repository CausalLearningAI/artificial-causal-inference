"""
ECI v2.12d ants audit, POST HOC / EXPLORATORY checks (NOT in the pre-declared plan v212d_ants_audit_plan.md).
Suggested after the plan, by the clip gallery: #33's top held-out clips are 8/8 human grooming, 7/8 DOUBLE grooming.
  1. #33 vs DOUBLE grooming in the matched window: #33 thresholded so its firing fraction over all annotated frames equals
     the human DOUBLE fraction; per-video rate-matched summaries (events/min, time %, mean event duration, latency) tested
     like the human double summaries (same contrasts, videos, tests: Welch + Mann-Whitney / OLS + within-arm permutation),
     per-contrast Spearman #33 vs human double; FE + DL meta of #33 events/min and time % (main pool / + v4_infested).
  2. Frame-level AUROC of #33's raw frame code on the annotated frames: any grooming (or), double, single, and double vs
     single among grooming frames.
  3. FE + DL meta of #33 rate-matched (or) time %, the readout that tracks the human labels best per video
     (Spearman 0.87 in the audit), next to the human or time % meta.
Reads only the human-window rows (first 10 min) of codes_max, keeps column 33 (and --cols), and saves them to
results/vision/eci_v212d/ants_audit/window_cols.npz for reuse.
-> results/vision/eci_v212d/ants_audit/posthoc.json
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v212d_ants_audit as A  # noqa: E402  (stats helpers, paths, summaries)

OUT = A.OUT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cols', default='33,77,1583,2239,52,59,113,1399,256,3922')
    ap.add_argument('--n-perm', type=int, default=20000)
    a = ap.parse_args()
    cols = [int(c) for c in a.cols.split(',')]
    assert cols[0] == A.G33
    t0 = time.time()
    E = pd.read_csv(A.REPO / 'dataset/ants/eci30/experiment.csv')
    lay = pd.read_parquet(A.BEE / 'layout.parquet')
    ids = list(lay.obs)
    E = E.set_index('observation_id').loc[ids].reset_index()
    ex, T = E.experiment.values, E['T'].values
    wc = OUT / 'window_cols.npz'
    if wc.exists():
        z = np.load(wc)
        assert list(z['cols']) == cols and list(z['ids']) == ids
        W, off = z['W'], z['off']
        A.log(f'window columns read from {wc}')
    else:
        X = np.load(A.CODES, mmap_mode='r')
        wl = np.minimum(lay['T'].values, 3000)
        off = np.r_[0, np.cumsum(wl)]
        W = np.zeros((off[-1], len(cols)), np.float16)

        def rd(i):
            W[off[i]:off[i + 1]] = np.asarray(X[lay.ann_lo.values[i]:lay.ann_lo.values[i] + wl[i]])[:, cols]

        with ThreadPoolExecutor(16) as p:
            list(p.map(rd, range(len(ids))))
        np.savez(wc, W=W, off=off, cols=np.array(cols), ids=np.array(ids))
        A.log(f'read {off[-1]} rows (first 10 min of each video) in {time.time() - t0:.0f}s -> {wc}')
    Ann = pd.read_csv(A.REPO / 'dataset/ants/eci30/annotations.csv', usecols=['observation_id', 'Y_Y2F', 'Y_B2F'])
    H, x33 = {}, {}
    for i, (o, g) in enumerate(Ann.groupby('observation_id', sort=False)):
        assert o == ids[i]
        x33[o] = W[off[i]:off[i + 1], 0].astype(np.float32)
        m = g.Y_Y2F.notna().values & g.Y_B2F.notna().values
        if m.any():
            assert m[:3000].all() and not m[3000:].any(), o  # audit measured: every annotated video = frames 0-2999
            y, b = g.Y_Y2F.values[:3000] > 0, g.Y_B2F.values[:3000] > 0
            H[o] = {'or': y | b, 'double': y & b, 'single': y ^ b}
    xa = np.concatenate([x33[o] for o in H])
    hor = np.concatenate([H[o]['or'] for o in H])
    hdo = np.concatenate([H[o]['double'] for o in H])
    hsi = np.concatenate([H[o]['single'] for o in H])
    thr = {k: float(np.quantile(xa, 1 - f.mean())) for k, f in (('or', hor), ('double', hdo))}
    ref = json.loads((OUT / 'part2.json').read_text())['thr33']['threshold']
    assert abs(thr['or'] - ref) < 1e-6, (thr['or'], ref)  # identity with the audit's rate-matched threshold
    res = {'label': 'POST HOC / EXPLORATORY (not pre-declared; suggested by the clip gallery after the plan)',
           'thresholds': {k: {'threshold': v, 'human_fraction': float((hor if k == 'or' else hdo).mean()),
                              'achieved': float((xa > v).mean())} for k, v in thr.items()}}
    gm = hor
    res['auroc_frames'] = {'or': float(roc_auc_score(hor, xa)), 'double': float(roc_auc_score(hdo, xa)),
                           'single': float(roc_auc_score(hsi, xa)),
                           'double_vs_single_among_grooming': float(roc_auc_score(hdo[gm], xa[gm])), 'n_frames': int(len(xa))}
    A.log('frame AUROC #33:', json.dumps(res['auroc_frames']))
    S = {k: {o: A.summaries(x33[o] > v, len(x33[o])) for o in ids} for k, v in thr.items()}
    HS = {bh: {o: A.summaries(H[o][bh], 3000) for o in H} for bh in ('or', 'double')}

    def rows_of(cid):
        if cid in A.TWO:
            e_, c_, t_ = A.TWO[cid]
            s = (ex == e_) & np.isin(T, [c_, t_])
            return s, (T[s] == t_).astype(int), None, 'two'
        ts = (2,) if cid == 'C1_colony_t2' else (6,) if cid == 'C2_colony_t6' else (2, 6)
        s = np.isin(ex, ['v4', 'v4_infested']) & np.isin(T, ts)
        if cid == 'C5_colony_dayF_armcov':
            s &= E.recording_date.values == 'F'
        kind = 'two' if cid in ('C1_colony_t2', 'C2_colony_t6') else 'did' if cid == 'C4_colony_did' else 'arm'
        return s, (ex[s] == 'v4_infested').astype(int), (T[s] == 6).astype(float), kind

    def test(y, g, arm, kind):
        y = np.asarray(y, float)
        ok = np.isfinite(y)
        y, g = y[ok], g[ok]
        arm = None if arm is None else arm[ok]
        if kind == 'two':
            w, m = A.welch(y[g == 0], y[g == 1]), A.mann_whitney(y[g == 0], y[g == 1])
            return {'n': [int((g == 0).sum()), int((g == 1).sum())], 'param': w, 'rank': {'diff': m['hl'], 'ci': m['ci'], 'p': m['p']}}
        Xd = np.column_stack([np.ones(len(y)), g, arm] + ([g * arm] if kind == 'did' else []))
        j = 3 if kind == 'did' else 1
        o_ = A.ols(y, Xd, j)
        return {'n': [int((g == 0).sum()), int((g == 1).sum())], 'param': o_,
                'rank': {'diff': o_['diff'], 'ci': o_['ci'], 'p': A.perm_within(y, Xd, j, g.astype(float), arm, n=a.n_perm)}}

    res['double'] = {}
    for cid in list(A.TWO) + list(A.COLONY):
        s, g, arm, kind = rows_of(cid)
        obs = np.array(ids)[s]
        an = np.array([o in H for o in obs])
        out = {}
        for sm in A.SUMS:
            yh = np.array([HS['double'][o][sm] for o in obs[an]])
            y3 = np.array([S['double'][o][sm] for o in obs[an]])
            ok = np.isfinite(yh) & np.isfinite(y3)
            rho = stats.spearmanr(y3[ok], yh[ok]) if ok.sum() > 3 else None
            out[sm] = {'human_double': test(yh, g[an], None if arm is None else arm[an], kind),
                       'g33_double_matched': test(y3, g[an], None if arm is None else arm[an], kind),
                       'spearman': None if rho is None else {'rho': float(rho.statistic), 'p': float(rho.pvalue), 'n': int(ok.sum())}}
        res['double'][cid] = out
        A.log(f'{cid}: human double bouts/min {out["bouts_per_min"]["human_double"]["param"]["diff"]:+.3g} '
              f'(p {out["bouts_per_min"]["human_double"]["param"]["p"]:.2g}); #33 double-matched events/min '
              f'{out["bouts_per_min"]["g33_double_matched"]["param"]["diff"]:+.3g} (p {out["bouts_per_min"]["g33_double_matched"]["param"]["p"]:.2g})')
    res['spearman_all_double'] = {}
    for sm in A.SUMS:
        oo = list(H)
        yh = np.array([HS['double'][o][sm] for o in oo])
        y3 = np.array([S['double'][o][sm] for o in oo])
        ok = np.isfinite(yh) & np.isfinite(y3)
        r = stats.spearmanr(y3[ok], yh[ok])
        res['spearman_all_double'][sm] = {'rho': float(r.statistic), 'p': float(r.pvalue), 'n': int(ok.sum())}
    MAIN = ['v2_1_vs_2', 'v3_2_vs_6', 'v4_2_vs_6']
    res['meta'] = {}
    for pn, st in (('main', MAIN), ('with_v4_infested', MAIN + ['v4_infested_2_vs_6'])):
        for lab, fn in (('human double bouts/min', lambda o: HS['double'][o]['bouts_per_min'] if o in H else np.nan),
                        ('human double time %', lambda o: HS['double'][o]['time_pct'] if o in H else np.nan),
                        ('#33 double-matched events/min', lambda o: S['double'][o]['bouts_per_min']),
                        ('#33 double-matched time %', lambda o: S['double'][o]['time_pct']),
                        ('#33 or-matched time %', lambda o: S['or'][o]['time_pct'])):
            d, se = [], []
            for cid in st:
                s, g, _, _ = rows_of(cid)
                y = np.array([fn(o) for o in np.array(ids)[s]])
                ok = np.isfinite(y)
                w = A.welch(y[ok & (g == 0)], y[ok & (g == 1)])
                d.append(w['diff'])
                se.append(w['se'])
            res['meta'][f'{pn}|{lab}'] = A.meta(d, se)
            m = res['meta'][f'{pn}|{lab}']
            A.log(f'meta {pn} {lab}: FE {m["fe"]:+.3g} p {m["fe_p"]:.2g}, I2 {m["I2"]:.2f}')
    (OUT / 'posthoc.json').write_text(A.jdump(res, indent=1))
    A.log(f'done in {time.time() - t0:.0f}s -> {OUT}/posthoc.json')


if __name__ == '__main__':
    main()
