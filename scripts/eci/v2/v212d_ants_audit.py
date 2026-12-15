"""
ECI v2.12d ants audit: infested vs normal colony (neurons), exhaustive human grooming audit, pre-declared meta-analysis.
Plan (written and committed before computing): scripts/eci/v2/v212d_ants_audit_plan.md. Representation: ants v2.7 PREDk_s2703.

Inputs:
  NES runner caches (per-video summaries of every neuron, full window, v1 settings):
    results/vision/eci_v2_nes/ants/{nes,nes_elig}/v2tmp_PREDk_s2703/_cache/{video_summaries_max,bout_summaries_max,latency}.npz
  codes_max.npy of the NES layout (BeeGFS): only the human-window rows (the first annotated-length block of every video)
    are copied to a local file first (16 threads, one contiguous block per video), then read locally.
  dataset/ants/eci30/{experiment,annotations}.csv; NESS results results/vision/eci_v212d/ness/ants_eci30/.
Identity checks (fail loud): v4_2_vs_6 #33 round-1 tau of mean / bouts / latency; the runner's NES selections and round
taus of infested_vs_healthy_t2 / _t6 (mean, full dictionary) reproduced here.
Outputs: results/vision/eci_v212d/ants_audit/{part1.json, part2.json, meta.json, tables.md, hits.txt}
  python v212d_ants_audit.py [--local-dir /localhome/...]
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference')
sys.path.insert(0, str(REPO / 'src'))
from eci.nes import active_neurons, neural_effect_search  # noqa: E402

KEY = 'v2tmp_PREDk_s2703'
CACHE = {'nes': REPO / f'results/vision/eci_v2_nes/ants/nes/{KEY}/_cache',
         'nes_f': REPO / f'results/vision/eci_v2_nes/ants/nes_elig/{KEY}/_cache'}
RUNNER = REPO / f'results/vision/eci_v2_nes/ants/nes/{KEY}'
BEE = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_nes/ants')
CODES = BEE / f'nes_codes/{KEY}/codes_max.npy'
NESS = REPO / f'results/vision/eci_v212d/ness/ants_eci30/{KEY}/dines'
OUT = REPO / 'results/vision/eci_v212d/ants_audit'
FPS = 5.0
G33 = 33
OUTCOMES = ('mean', 'bouts', 'latency')
BEH = ('Y2F', 'B2F', 'single', 'double', 'or')
SUMS = ('bouts_per_min', 'time_pct', 'bout_dur_s', 'latency_s')
N33 = {'bouts_per_min': 'events_per_min', 'time_pct': 'time_pct', 'bout_dur_s': 'bout_dur_s', 'latency_s': 'latency_s'}
TWO = {'v2_1_vs_2': ('v2', 1, 2), 'v3_2_vs_6': ('v3', 2, 6), 'v3_2_vs_8': ('v3', 2, 8), 'v4_2_vs_6': ('v4', 2, 6),
       'v4_infested_2_vs_6': ('v4_infested', 2, 6)}
COLONY = ('C1_colony_t2', 'C2_colony_t6', 'C3_colony_pooled_armcov', 'C4_colony_did', 'C5_colony_dayF_armcov')
LOG = []


def log(*a):
    s = ' '.join(str(x) for x in a)
    LOG.append(s)
    print(time.strftime('%H:%M:%S'), s, flush=True)


# ---------------------------------------------------------------- statistics
def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    d = b.mean() - a.mean()
    if se == 0:
        return {'diff': float(d), 'se': 0.0, 'ci': [float(d), float(d)], 'p': 1.0 if d == 0 else 0.0, 'df': np.nan}
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    h = stats.t.ppf(0.975, df) * se
    return {'diff': float(d), 'se': float(se), 'ci': [float(d - h), float(d + h)],
            'p': float(2 * stats.t.sf(abs(d / se), df)), 'df': float(df)}


def mann_whitney(a, b):
    """Two-sided MW p; Hodges-Lehmann shift (b - a) with the normal-approximation CI of the U critical value."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    p = float(stats.mannwhitneyu(b, a, alternative='two-sided').pvalue) if (np.ptp(np.r_[a, b]) > 0) else 1.0
    d = np.sort((b[:, None] - a[None, :]).ravel())
    na, nb = len(a), len(b)
    c = int(np.floor(na * nb / 2 - 1.959964 * np.sqrt(na * nb * (na + nb + 1) / 12)))
    c = max(c, 0)
    return {'hl': float(np.median(d)), 'ci': [float(d[c]), float(d[len(d) - c - 1])], 'p': p}


def ols(y, X, j):
    """Classical OLS: coefficient j, 95% CI, p."""
    y = np.asarray(y, float)
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    df = len(y) - np.linalg.matrix_rank(X)
    s2 = r @ r / df
    V = s2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(V[j, j])
    h = stats.t.ppf(0.975, df) * se
    p = float(2 * stats.t.sf(abs(b[j] / se), df)) if se > 0 else (1.0 if b[j] == 0 else 0.0)
    return {'diff': float(b[j]), 'se': float(se), 'ci': [float(b[j] - h), float(b[j] + h)], 'p': p, 'df': int(df)}


def perm_within(y, X, j, col, arm, n=20000, seed=0):
    """Two-sided permutation p of OLS coefficient j: column `col` (0/1 colony) permuted within the arm strata; X is rebuilt
    by build(colony) through the closure in the caller -> here X columns: [1, colony, arm, (colony*arm)]."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    b0 = np.linalg.lstsq(X, y, rcond=None)[0][j]
    cnt = 0
    idx = [np.flatnonzero(arm == v) for v in np.unique(arm)]
    for _ in range(n):
        c = col.copy()
        for ix in idx:
            c[ix] = rng.permutation(c[ix])
        Xp = X.copy()
        Xp[:, 1] = c
        if X.shape[1] == 4:
            Xp[:, 3] = c * arm
        cnt += abs(np.linalg.lstsq(Xp, y, rcond=None)[0][j]) >= abs(b0) * (1 - 1e-12)
    return float((1 + cnt) / (1 + n))


def sk(o):
    """Recursively make every dict key a str (pandas crosstab / describe dicts have tuple keys) and numpy scalars plain."""
    if isinstance(o, dict):
        return {(' / '.join(map(str, k)) if isinstance(k, tuple) else str(k)): sk(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [sk(v) for v in o]
    if hasattr(o, 'item') and getattr(o, 'ndim', 0) == 0:
        return o.item()
    return o


def jdump(o, **kw):
    return json.dumps(sk(o), default=str, **kw)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * p[i]))
        adj[i] = run
    return adj


def meta(d, se):
    """Fixed effect (inverse variance) + DerSimonian-Laird random effects; Q, its p, I^2."""
    d, se = np.asarray(d, float), np.asarray(se, float)
    w = 1 / se ** 2
    fe = np.sum(w * d) / np.sum(w)
    sfe = np.sqrt(1 / np.sum(w))
    k = len(d)
    Q = float(np.sum(w * (d - fe) ** 2))
    t2 = max(0.0, (Q - (k - 1)) / (np.sum(w) - np.sum(w ** 2) / np.sum(w)))
    wr = 1 / (se ** 2 + t2)
    re = np.sum(wr * d) / np.sum(wr)
    sre = np.sqrt(1 / np.sum(wr))
    z = stats.norm.ppf(0.975)
    return {'k': k, 'fe': float(fe), 'fe_ci': [float(fe - z * sfe), float(fe + z * sfe)], 'fe_p': float(2 * stats.norm.sf(abs(fe / sfe))),
            're': float(re), 're_ci': [float(re - z * sre), float(re + z * sre)], 're_p': float(2 * stats.norm.sf(abs(re / sre))),
            'tau2': float(t2), 'Q': Q, 'Q_p': float(stats.chi2.sf(Q, k - 1)) if k > 1 else np.nan,
            'I2': float(max(0.0, (Q - (k - 1)) / Q)) if Q > 0 else 0.0, 'studies': d.tolist(), 'se': se.tolist()}


def welch_cols(A, B):
    """Vectorised Welch difference (B - A) and SE per column."""
    va, vb = A.var(0, ddof=1) / len(A), B.var(0, ddof=1) / len(B)
    return B.mean(0) - A.mean(0), np.sqrt(va + vb)


# ---------------------------------------------------------------- DiD NES (interaction, OLS, shared slopes)
def did_search(Z, colony, arm, alpha=0.05, min_active=0.01, max_rounds=None):
    Z = np.asarray(Z, float)
    keep = active_neurons(Z, min_active)
    tested = np.flatnonzero(keep)
    base = np.column_stack([np.ones(len(Z)), colony, arm, colony * arm])
    S, rounds, first = [], [], None
    while max_rounds is None or len(S) < max_rounds:
        cols = np.array([j for j in tested if j not in set(S)])
        X = np.column_stack([base] + ([Z[:, S]] if S else []))
        XtXi = np.linalg.pinv(X.T @ X)
        B = XtXi @ X.T @ Z[:, cols]
        R = Z[:, cols] - X @ B
        df = len(Z) - np.linalg.matrix_rank(X)
        s2 = (R ** 2).sum(0) / df
        se = np.sqrt(s2 * XtXi[3, 3])
        tau = B[3]
        with np.errstate(divide='ignore', invalid='ignore'):
            t = np.where(se > 0, tau / se, 0.0)
        p = 2 * stats.t.sf(np.abs(t), df)
        tab = pd.DataFrame({'neuron': cols, 'tau': tau, 'se': se, 't': t, 'df': float(df), 'p': p})
        thr = alpha / len(cols)
        rej = tab.p.values < thr
        if first is None:
            first = tab
        if not rej.any():
            break
        sig = tab[rej]
        j = int(sig.neuron.values[np.argmax(np.abs(sig.tau.values))])
        r = tab[tab.neuron == j].iloc[0]
        rounds.append({'round': len(S) + 1, 'neuron': j, 'tau': r.tau, 'se': r.se, 't': r.t, 'df': r.df, 'p': r.p,
                       'threshold': thr, 'n_tested': len(cols), 'n_significant': int(rej.sum())})
        S.append(j)
    return {'selected': S, 'rounds': pd.DataFrame(rounds), 'first_round': first, 'n_tested': int(keep.sum())}


# ---------------------------------------------------------------- loading
def load_cache(which, ids_ref=None):
    c = CACHE[which]
    v = np.load(c / 'video_summaries_max.npz')
    b = np.load(c / 'bout_summaries_max.npz')
    ids = list(v['observation_id'])
    assert ids == list(b['observation_id'])
    nf = np.load(CACHE['nes'] / 'latency.npz')['nf__full']
    out = {'ids': ids, 'mean': v['full__mean'].astype(np.float64),
           'bouts': b['full__0.95__0__count'].astype(np.float64) / (nf[:, None] / FPS / 60.0), 'nf': nf}
    if which == 'nes':
        lat = np.load(c / 'latency.npz')
        assert list(lat['observation_id']) == ids
        out['lat_raw'] = lat['full__0.95'].astype(np.float64)
    if ids_ref is not None:
        assert ids == ids_ref
    return out


def latency(C, rows):
    L = int(C['nf'][rows].min())
    return np.minimum(C['lat_raw'][rows], L) / FPS


def run_bouts(x):
    """Maximal runs of True: (n_bouts, total frames, mean run length, first onset index or -1)."""
    x = np.asarray(x, bool)
    if not x.any():
        return 0, 0, np.nan, -1
    d = np.diff(np.r_[0, x.astype(np.int8), 0])
    on, off = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return len(on), int(x.sum()), float((off - on).mean()), int(on[0])


def summaries(x, nfr):
    n, tot, ml, first = run_bouts(x)
    mins = nfr / FPS / 60.0
    return {'bouts_per_min': n / mins, 'time_pct': 100.0 * tot / nfr, 'bout_dur_s': ml / FPS if n else np.nan,
            'latency_s': (first / FPS) if n else nfr / FPS, 'censored': int(n == 0)}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--local-dir', default=os.environ.get('LOCAL_DIR', ''))
    ap.add_argument('--n-perm', type=int, default=20000)
    ap.add_argument('--dry', action='store_true', help='identity + design + serialisation only (login-node check)')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    E = pd.read_csv(REPO / 'dataset/ants/eci30/experiment.csv')
    C = load_cache('nes')
    CF = load_cache('nes_f', C['ids'])
    ids = C['ids']
    E = E.set_index('observation_id').loc[ids].reset_index()
    ex, T = E.experiment.values, E['T'].values
    log(f'cache loaded: {len(ids)} videos x {C["mean"].shape[1]} neurons ({time.time() - t0:.0f}s)')

    # ---- identity checks
    s = ex == 'v4'
    Tb = (T[s] == 6).astype(int)
    from eci.nes import neural_effect_test
    ref = {'mean': (-0.25954631, 0.37536209), 'bouts': (-1.39666667, 0.25122136), 'latency': (-5.52, 0.66259164)}
    for o in OUTCOMES:
        Z = latency(C, s) if o == 'latency' else C[o][s]
        t, _ = neural_effect_test(Z, Tb, cols=[G33])
        assert abs(t.tau.iloc[0] - ref[o][0]) < 1e-6 and abs(t.p.iloc[0] - ref[o][1]) < 1e-6, (o, t)
    for aid, ts in (('infested_vs_healthy_t2', (2,)), ('infested_vs_healthy_t6', (6,))):
        r = json.loads((RUNNER / aid / 'result.json').read_text())['p4096_max_mean_t_bonferroni_full']
        s = np.isin(ex, ['v4', 'v4_infested']) & np.isin(T, ts)
        res = neural_effect_search(C['mean'][s], (ex[s] == 'v4_infested').astype(int))
        assert res['selected'] == r['selected'], (aid, res['selected'], r['selected'])
        assert np.allclose(res['rounds'].tau.values, r['rounds']['tau'], atol=1e-9), aid
    log('identity checks passed (v4_2_vs_6 #33 x 3 outcomes; runner NES of infested_vs_healthy_t2 / _t6)')

    # ---- design / confound statement
    sv = E[np.isin(ex, ['v4', 'v4_infested'])]
    design = {'days': pd.crosstab([sv.experiment, sv['T']], sv.recording_date).to_dict(),
              'nestbox': pd.crosstab(sv.experiment, sv.nestbox).to_dict(),
              'batches_v4': sorted(sv[sv.experiment == 'v4'].batch.astype(str).unique().tolist()),
              'batches_v4_infested': sorted(sv[sv.experiment == 'v4_infested'].batch.astype(str).unique().tolist())}
    design['shared_batches'] = sorted(set(design['batches_v4']) & set(design['batches_v4_infested']))
    if 'recording_hour' in E.columns:
        design['recording_hour'] = sv.groupby(['experiment', 'T']).recording_hour.describe().to_dict()
    log('design:', jdump({k: v for k, v in design.items() if k != 'recording_hour'}))

    # ---- colony analyses
    def colony_rows(ts, day=None):
        s = np.isin(ex, ['v4', 'v4_infested']) & np.isin(T, ts)
        if day is not None:
            s &= E.recording_date.values == day
        return s

    AN = {'C1_colony_t2': (colony_rows((2,)), None), 'C2_colony_t6': (colony_rows((6,)), None),
          'C3_colony_pooled_armcov': (colony_rows((2, 6)), 'arm'), 'C4_colony_did': (colony_rows((2, 6)), 'did'),
          'C5_colony_dayF_armcov': (colony_rows((2, 6), 'F'), 'arm')}
    design = sk(design)
    part1 = {'design': design, 'analyses': {}}
    if a.dry:
        probe = {'design': design, ('a', 1): np.float32(1.5), 'n': np.int64(3), 'nan': np.nan, 'none': None,
                 'list': [np.bool_(True), (np.int64(1), 2.0)], 'frame_dict': pd.crosstab(sv.experiment, sv['T']).to_dict()}
        txt = jdump(probe, indent=1)
        json.loads(txt)
        (OUT / 'dry_check.json').write_text(txt)
        log(f'dry check passed: {len(txt)} chars serialised and re-parsed -> {OUT}/dry_check.json')
        return
    for aid, (s, kind) in AN.items():
        col = (ex[s] == 'v4_infested').astype(int)
        arm = (T[s] == 6).astype(float)
        n = {f'{"infested" if c else "normal"} t={t_}': int(((col == c) & (T[s] == t_)).sum()) for c in (0, 1) for t_ in (2, 6)}
        part1['analyses'][aid] = {'n': n, 'kind': kind or 'two-sample', 'searches': {}}
        for src, CC in (('NES', C), ('NES-f', CF)):
            for o in OUTCOMES:
                if o == 'latency' and src == 'NES-f':
                    continue
                Z = latency(C, s) if o == 'latency' else CC[o][s]
                if kind == 'did':
                    res = did_search(Z, col, arm)
                else:
                    res = neural_effect_search(Z, col, nuisance=arm if kind == 'arm' else None)
                fr = res['first_round'].set_index('neuron')
                prank = fr.p.rank(method='min')
                rnds = []
                for _, r in res['rounds'].iterrows():
                    h = stats.t.ppf(0.975, r.df) * r.se
                    rnds.append({'round': int(r['round']), 'neuron': int(r.neuron), 'tau': float(r.tau),
                                 'ci': [float(r.tau - h), float(r.tau + h)], 'p': float(r.p),
                                 'rank_p_round1': int(prank.get(int(r.neuron), -1)), 'n_tested': int(r.n_tested),
                                 'n_significant': int(r.n_significant)})
                g = fr.loc[G33] if G33 in fr.index else None
                g33 = None if g is None else {'tau': float(g.tau), 'ci': [float(g.tau - stats.t.ppf(0.975, g.df) * g.se),
                                                                        float(g.tau + stats.t.ppf(0.975, g.df) * g.se)],
                                              'p': float(g.p), 'rank_p': int(prank[G33]), 'selected': G33 in res['selected']}
                nsig1 = int((fr.p.values < 0.05 / len(fr)).sum())
                part1['analyses'][aid]['searches'][f'{src}|{o}'] = {'selected': res['selected'], 'rounds': rnds,
                                                                     'n_tested': int(res['n_tested']),
                                                                     'n_significant_round1': nsig1, 'g33': g33}
                log(f'{aid} {src} {o}: n_tested {res["n_tested"]}, round-1 Bonferroni {nsig1}, selected {res["selected"]}, '
                    f'#33 tau {g33["tau"] if g33 else None}')
    # NESS (existing DINES runs; no covariate / interaction designs)
    ness = {}
    for sub, o in (('', 'mean'), ('maxpool_bouts', 'bouts'), ('maxpool_latency', 'latency')):
        f = NESS / sub / 'summary.csv' if sub else NESS / 'summary.csv'
        if f.exists():
            d = pd.read_csv(f)
            d = d[d.analysis_id.astype(str).str.startswith('infested_vs_healthy') & (d.prefix == 4096)]
            for aid, g in d.groupby('analysis_id'):
                k = g[g.status.astype(str) == 'kept']
                ness[f'{aid}|{o}'] = [{'neuron': int(r.neuron), 'tau': float(r.tau), 'p': float(r.p)} for _, r in k.iterrows()]
                ness[f'{aid}|{o}|undetermined'] = int((g.status.astype(str).isin(['undetermined', 'set_aside'])).sum())
    part1['ness'] = ness
    part1['ness_note'] = ('NESS = existing DINES runs of infested_vs_healthy_t2 / _t6 / _t2_6 (t2_6 pooled WITHOUT the arm covariate); '
                          'DINES has no covariate / interaction design, so C3 / C4 / C5 have no NESS column.')

    # ---- human labels and the human window
    A = pd.read_csv(REPO / 'dataset/ants/eci30/annotations.csv', usecols=['observation_id', 'frame_idx', 'experiment', 'Y_Y2F', 'Y_B2F'])
    lay = pd.read_parquet(BEE / 'layout.parquet')
    assert list(lay.obs) == list(A.observation_id.drop_duplicates()), 'layout order != annotations order'
    lo = dict(zip(lay.obs, lay.ann_lo))
    nrow = dict(zip(lay.obs, lay['T']))
    ann, win = {}, {}
    for obs, g in A.groupby('observation_id', sort=False):
        assert (g.frame_idx.values == np.arange(len(g))).all(), obs
        m = g.Y_Y2F.notna().values & g.Y_B2F.notna().values
        if m.any():
            f = np.flatnonzero(m)
            if not (f[0] == 0 and (np.diff(f) == 1).all()):
                log(f'WARNING {obs}: annotated frames are not one block from frame 0 (first {f[0]}, last {f[-1]}, n {len(f)}); '
                    'human and #33 summaries use the annotated frames only')
            ann[obs] = (g.Y_Y2F.values[m] > 0, g.Y_B2F.values[m] > 0, m[:f[-1] + 1])
            win[obs] = int(f[-1] + 1)
    wexp = pd.DataFrame([{'experiment': E.set_index('observation_id').experiment[o], 'frames': n} for o, n in win.items()])
    window = {e: {'videos_annotated': int(len(g)), 'frames_min': int(g.frames.min()), 'frames_max': int(g.frames.max()),
                  'minutes_max': float(g.frames.max() / FPS / 60)} for e, g in wexp.groupby('experiment')}
    log('annotated window per experiment:', jdump(window))
    hw = int(max(win.values()))  # human window length in frames for unannotated videos (= first 10 min)

    # ---- stage the human-window rows of codes_max to local disk, then compute #33 and first-window neuron means
    X = np.load(CODES, mmap_mode='r')
    assert X.shape == (int(lay['T'].sum()), 4096), X.shape
    wlen = {o: win.get(o, min(hw, nrow[o])) for o in ids}
    loc_dir = Path(a.local_dir) if a.local_dir else OUT
    loc = np.lib.format.open_memmap(loc_dir / 'codes_window.npy', mode='w+', dtype=X.dtype, shape=(sum(wlen.values()), 4096))
    off = np.cumsum([0] + [wlen[o] for o in ids])

    def copy(i):
        o = ids[i]
        loc[off[i]:off[i + 1]] = np.asarray(X[lo[o]:lo[o] + wlen[o]])
        return wlen[o]

    t1 = time.time()
    with ThreadPoolExecutor(16) as pool:
        nb = sum(pool.map(copy, range(len(ids))))
    loc.flush()
    log(f'staged {nb} rows x 4096 ({nb * 4096 * X.dtype.itemsize / 1e9:.2f} GB) to {loc_dir} in {time.time() - t1:.0f}s')
    del loc
    L = np.load(loc_dir / 'codes_window.npy', mmap_mode='r')
    # identity: a few rows equal the BeeGFS rows
    for i in (0, len(ids) // 2, len(ids) - 1):
        assert np.array_equal(np.asarray(L[off[i]:off[i] + 50]), np.asarray(X[lo[ids[i]]:lo[ids[i]] + 50])), ids[i]
    mean_w = np.zeros((len(ids), 4096))
    g33 = {}
    for i, o in enumerate(ids):
        blk = np.asarray(L[off[i]:off[i + 1]], dtype=np.float32)
        mean_w[i] = blk.mean(0)
        g33[o] = blk[:, G33].copy()
    # rate-matched threshold of #33: firing fraction over all annotated frames = human 'or' fraction
    for o in ann:  # keep only the annotated frames of annotated videos (one block from 0 in the expected layout)
        g33[o] = g33[o][ann[o][2]]
    xa = np.concatenate([g33[o] for o in ann])
    ha = np.concatenate([y | b for y, b, _ in ann.values()])
    f_h = float(ha.mean())
    thr = float(np.quantile(xa, 1 - f_h))
    f_n = float((xa > thr).mean())
    log(f'#33 rate-matched threshold {thr:.4g}: human or-fraction {f_h:.4f}, #33 achieved {f_n:.4f} on {len(xa)} annotated frames')

    H, N33v = {}, {}
    for o in ids:
        x = g33[o] > thr
        N33v[o] = {**{N33.get(k, k): v for k, v in summaries(x, len(x)).items()}, 'mean': float(g33[o].mean())}
        if o in ann:
            y, b, _ = ann[o]
            beh = {'Y2F': y, 'B2F': b, 'single': y ^ b, 'double': y & b, 'or': y | b}
            H[o] = {bh: summaries(v, len(v)) for bh, v in beh.items()}
    Ei = E.set_index('observation_id')

    # ---- part 2: contrasts
    def groups(cid):
        """-> list of (obs) with columns colony / arm / treat for the contrast, restricted later to annotated videos."""
        if cid in TWO:
            e_, c_, t_ = TWO[cid]
            s = (ex == e_) & np.isin(T, [c_, t_])
            return s, (T[s] == t_).astype(int), None, 'two'
        s = {'C1_colony_t2': colony_rows((2,)), 'C2_colony_t6': colony_rows((6,)), 'C3_colony_pooled_armcov': colony_rows((2, 6)),
             'C4_colony_did': colony_rows((2, 6)), 'C5_colony_dayF_armcov': colony_rows((2, 6), 'F')}[cid]
        kind = {'C1_colony_t2': 'two', 'C2_colony_t6': 'two', 'C3_colony_pooled_armcov': 'arm', 'C4_colony_did': 'did',
                'C5_colony_dayF_armcov': 'arm'}[cid]
        return s, (ex[s] == 'v4_infested').astype(int), (T[s] == 6).astype(float), kind

    def test(y, g, arm, kind):
        y, g = np.asarray(y, float), np.asarray(g, int)
        ok = np.isfinite(y)
        y, g = y[ok], g[ok]
        arm_ = arm[ok] if arm is not None else None
        if kind == 'two':
            a_, b_ = y[g == 0], y[g == 1]
            if min(len(a_), len(b_)) < 2:
                return None
            w, m = welch(a_, b_), mann_whitney(a_, b_)
            return {'n': [int(len(a_)), int(len(b_))], 'mean': [float(a_.mean()), float(b_.mean())], 'param': w,
                    'rank': {'diff': m['hl'], 'ci': m['ci'], 'p': m['p'], 'kind': 'Mann-Whitney, Hodges-Lehmann shift'}}
        Xd = np.column_stack([np.ones(len(y)), g, arm_] + ([g * arm_] if kind == 'did' else []))
        j = 3 if kind == 'did' else 1
        if np.linalg.matrix_rank(Xd) < Xd.shape[1]:
            return None
        o_ = ols(y, Xd, j)
        pp = perm_within(y, Xd, j, g.astype(float), arm_, n=a.n_perm)
        return {'n': [int((g == 0).sum()), int((g == 1).sum())], 'mean': [float(y[g == 0].mean()), float(y[g == 1].mean())],
                'param': o_, 'rank': {'diff': o_['diff'], 'ci': o_['ci'], 'p': pp, 'kind': 'within-arm permutation of colony (OLS coefficient)'}}

    part2 = {'window': window, 'grooming_columns': ['Y_Y2F', 'Y_B2F'],
             'non_grooming_columns': {'Y_FOL': 'focal on lid', 'Y_YOL': 'orange / yellow ant on lid', 'Y_BOL': 'blue ant on lid'},
             'thr33': {'threshold': thr, 'human_or_fraction': f_h, 'achieved_fraction': f_n, 'n_frames': int(len(xa))},
             'contrasts': {}, 'spearman_all': {}}
    for cid in list(TWO) + list(COLONY):
        s, g, arm, kind = groups(cid)
        obs = np.array(ids)[s]
        an = np.array([o in H for o in obs])
        rows = []
        for bh in BEH:
            for sm in SUMS:
                y = np.array([H[o][bh][sm] if o in H else np.nan for o in obs])
                r = test(y[an], g[an], None if arm is None else arm[an], kind)
                if r is None:
                    continue
                if sm == 'latency_s':
                    r['censored'] = [int(sum(H[o][bh]['censored'] for o in obs[an][g[an] == k])) for k in (0, 1)]
                rows.append({'behaviour': bh, 'summary': sm, **r})
        if rows:
            hp, hr = holm([r['param']['p'] for r in rows]), holm([r['rank']['p'] for r in rows])
            for r, x, z in zip(rows, hp, hr):
                r['holm_param'], r['holm_rank'] = float(x), float(z)
                if min(r['param']['p'], r['rank']['p']) < 0.1:  # matching #33 comparison (same window, videos, summary, test)
                    y33 = np.array([N33v[o][N33[r['summary']]] for o in obs])
                    r33 = test(y33[an], g[an], None if arm is None else arm[an], kind)
                    yh = np.array([H[o][r['behaviour']][r['summary']] for o in obs[an]])
                    ok = np.isfinite(yh) & np.isfinite(y33[an])
                    rho = stats.spearmanr(y33[an][ok], yh[ok]) if ok.sum() > 3 else None
                    r['g33'] = r33
                    r['spearman_33_human'] = None if rho is None else {'rho': float(rho.statistic), 'p': float(rho.pvalue), 'n': int(ok.sum())}
        part2['contrasts'][cid] = {'kind': kind, 'n_videos': [int((g == 0).sum()), int((g == 1).sum())],
                                   'n_annotated': [int((an & (g == 0)).sum()), int((an & (g == 1)).sum())], 'tests': rows}
        log(f'{cid}: annotated {part2["contrasts"][cid]["n_annotated"]}, '
            f'p<0.1: {sum(min(r["param"]["p"], r["rank"]["p"]) < 0.1 for r in rows)}, Holm<0.05: '
            f'{sum(min(r["holm_param"], r["holm_rank"]) < 0.05 for r in rows)}')
    for sm in SUMS:
        oo = [o for o in ids if o in H]
        yh = np.array([H[o]['or'][sm] for o in oo])
        y3 = np.array([N33v[o][N33[sm]] for o in oo])
        ok = np.isfinite(yh) & np.isfinite(y3)
        rho = stats.spearmanr(y3[ok], yh[ok])
        part2['spearman_all'][sm] = {'rho': float(rho.statistic), 'p': float(rho.pvalue), 'n': int(ok.sum())}
    yh = np.array([H[o]['or']['bouts_per_min'] for o in ids if o in H])
    part2['spearman_all']['mean_activation_vs_or_bouts'] = dict(zip(('rho', 'p'), map(float, stats.spearmanr(
        [N33v[o]['mean'] for o in ids if o in H], yh))))
    log('Spearman #33 vs human (or), all annotated videos:', jdump(part2['spearman_all']))

    # #33 in all readouts for the colony analyses: human-window rate-matched readouts (all videos of the arms)
    for aid, (s, kind) in AN.items():
        _, g, arm, k2 = groups(aid)
        obs = np.array(ids)[s]
        part1['analyses'][aid]['g33_window'] = {
            rd: test(np.array([N33v[o][rd] for o in obs]), g, arm, k2)
            for rd in ('mean', 'time_pct', 'events_per_min', 'bout_dur_s', 'latency_s')}

    # ---- meta-analysis
    MAIN = ['v2_1_vs_2', 'v3_2_vs_6', 'v4_2_vs_6']
    POOLS = {'main': MAIN, 'with_v4_infested': MAIN + ['v4_infested_2_vs_6']}
    M = {'human': {}, 'neurons': {}, 'named': {}, 'g33_window_events': {}}
    for pn, studies in POOLS.items():
        for bh, sm in [('or', 'bouts_per_min'), ('single', 'bouts_per_min'), ('double', 'bouts_per_min'),
                       ('Y2F', 'bouts_per_min'), ('B2F', 'bouts_per_min'), ('or', 'time_pct')]:
            d, se = [], []
            for cid in studies:
                r = next(r for r in part2['contrasts'][cid]['tests'] if r['behaviour'] == bh and r['summary'] == sm)
                d.append(r['param']['diff'])
                se.append(r['param']['se'])
            M['human'][f'{pn}|{bh}|{sm}'] = meta(d, se)
        d, se = [], []
        for cid in studies:
            s, g, _, _ = groups(cid)
            obs = np.array(ids)[s]
            y = np.array([N33v[o]['events_per_min'] for o in obs])
            w = welch(y[g == 0], y[g == 1])
            d.append(w['diff'])
            se.append(w['se'])
        M['g33_window_events'][pn] = meta(d, se)
        for wn, Zall in (('full_window_mean', C['mean']), ('human_window_mean', mean_w)):
            D, SE = [], []
            for cid in studies:
                s, g, _, _ = groups(cid)
                dd, ss = welch_cols(Zall[s][g == 0], Zall[s][g == 1])
                D.append(dd)
                SE.append(ss)
            D, SE = np.array(D), np.array(SE)
            ok = (SE > 0).all(0)
            w = np.where(ok, 1 / np.where(SE > 0, SE, 1) ** 2, 0)
            fe = (w * D).sum(0) / np.where(ok, w.sum(0), 1)
            z = fe * np.sqrt(w.sum(0))
            p = np.where(ok, 2 * stats.norm.sf(np.abs(z)), np.nan)
            nt = int(ok.sum())
            order = np.argsort(np.where(ok, p, np.inf))
            passed = [int(j) for j in order if ok[j] and p[j] < 0.05 / nt]
            top = []
            for j in order[:10]:
                mm = meta(D[:, j], SE[:, j])
                top.append({'neuron': int(j), 'rank': len(top) + 1, **mm})
            rank = np.empty(4096, int)
            rank[order] = np.arange(1, 4097)
            M['neurons'][f'{pn}|{wn}'] = {'n_tested': nt, 'bonferroni_threshold': 0.05 / nt, 'n_pass': len(passed),
                                          'passed': passed, 'top10': top}
            hits = {G33} | {256, 3922}
            for aid in COLONY:
                hits |= set(part1['analyses'][aid]['searches']['NES|mean']['selected'])
            for j in sorted(hits):
                M['named'][f'{pn}|{wn}|{j}'] = {**meta(D[:, j], SE[:, j]), 'rank_fe_p': int(rank[j]), 'fe_p_bonferroni_pass': j in passed}
            log(f'meta {pn} {wn}: tested {nt}, Bonferroni pass {len(passed)} {passed[:10]}; #33 FE '
                f'{M["named"][f"{pn}|{wn}|{G33}"]["fe"]:+.3g} p {M["named"][f"{pn}|{wn}|{G33}"]["fe_p"]:.2g}')

    # ---- write
    hits = []  # ordered: colony NES / NES-f selections (mean, bouts), then the first 5 meta-analysis passes per pool / window
    for aid in COLONY:
        for k in ('NES|mean', 'NES|bouts', 'NES-f|mean', 'NES-f|bouts'):
            hits += part1['analyses'][aid]['searches'][k]['selected']
    for v in M['neurons'].values():
        hits += v['passed'][:5]
    hits = list(dict.fromkeys(int(j) for j in hits))
    (OUT / 'hits.txt').write_text(','.join(map(str, hits)) + '\n')
    for nm, obj in (('part1', part1), ('part2', part2), ('meta', M)):
        (OUT / f'{nm}.json').write_text(jdump(obj, indent=1))
    (OUT / 'log.txt').write_text('\n'.join(LOG) + '\n')
    if not a.local_dir:
        (OUT / 'codes_window.npy').unlink()
    log(f'done in {time.time() - t0:.0f}s -> {OUT}; hits for sheets: {hits}')


if __name__ == '__main__':
    main()
