"""
ECI v2.21: are the NES / NESS p-values and discovery counts on the do-pilot page trustworthy? (adversarial review)

For one result SPEC (the v2.20 page runs: v1 / frozen v2, mice / ants / frogs / tadpoles), on the SAME per-video
caches the page runs used (results/vision/eci_v220/nes/<spec>/<sae>/_cache) and the same search settings (NES: p rule,
Bonferroni 0.05, no nuisance; NESS: dines() with the page settings, W = per-video mean n_fg):

  reproduce   the page selections recomputed (NES and NESS, every analysis x readout x budget); match count vs the page.
  null_b      two-sample analyses (mice genotype within stage; ants / frogs treatment): NES and NESS on permuted labels.
                free     T permuted across the analysis' units (exchangeable null)
                strat    T permuted WITHIN the recording strata (mice camera period = odor_corner; ants recording_date;
                         frogs / tadpoles date): keeps the arm-by-stratum counts, so it keeps any stratum (camera / day)
                         confound: discoveries here = what the confound alone produces
                samearm  mice only: the het videos of one stage split at random 18 / 18 (no genotype at all)
  null_a      mice paired transitions: NES on random per-pool sign flips (stage order swapped in a random half of pools)
  placebo     mice: habituation first 15 min vs last 15 min (stages 1 and 4, het and wt), paired NES: what a pure
              time-in-video drift with no stimulus change gives
  rows        every page discovery: activity (share of units with readout > 0, median per-video share of active
              frames), marginal permutation p (100k sign flips / label permutations), Westfall-Young maxT FWER-adjusted
              p over every tested neuron of the setting (10k), two-sample: camera-period / day stratified maxT and an
              OLS t with stratum indicators, size (n_fg) adjusted p, split-half replication rate (200 random halves)

Usage (in a job; NES_CODE_ROOT = a code tree): python v221_null.py --spec v2f_mice --out <dir> --workers 32
"""
import argparse
import glob
import json
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get('NES_CODE_ROOT') or Path(__file__).resolve().parents[3])
REPO = Path('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference')
RV = REPO / 'results/vision'
BEE = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_nes')
PAGE = REPO / 'atlas/draft_v220_explorer/assets/data'
Q, GAP = 0.95, 0
DINES_KW = dict(alpha=0.05, delta=0.0, gate='bonferroni', learner='ridge', seed=0, keep_first=False, min_active=0.01)
PREFIXES = (128, 256)
READOUTS = ('mean', 'bouts', 'latency')
RKEY = {'meanactivationma': 'mean', 'boutratemaxpool': 'bouts', 'xlatencymax': 'latency'}
TAD_QC = RV / 'eci_rollout_r4/frogs_tadpole/qc.json'

SPECS = {
    'v2f_mice': dict(dom='mice', sae='v2tmp_PREDk16_s2901', codes=BEE / 'mice/nes_codes', page=['v2fmice_r_*', 'v2fmice_x']),
    'v1_mice': dict(dom='mice', sae='matryoshka_btk_1024_k16_fg448al_s0', codes=None,
                    page=['fg448alv220_r_*', 'fg448aldines_r_*']),
    'v2f_ants': dict(dom='ants', sae='v2tmp_PREDk16_s2903', codes=BEE / 'ants/nes_codes', page=['v2fants_r_*', 'v2fants_x']),
    'v1_ants30': dict(dom='ants', sae='matryoshka_btk_1024_k16_antsfg_s0', codes=None, page=['antsfgv220_r_*']),
    'v2f_frogs': dict(dom='frogs', sae='v2tmp_PREDk16_s3001', codes=BEE / 'frogs/nes_codes',
                      page=['v2ffrogsnes_r_*', 'v2ffrogsdines_r_*']),
    'v1_frogs': dict(dom='frogs', sae='matryoshka_btk_1024_k16_frogsfg_s0', codes=None, page=['frogsfgv220_r_*']),
    'v2f_tad': dict(dom='tadpoles', sae='v2tmp_PREDk16_s3001', codes=BEE / 'tadpoles/nes_codes',
                    page=['v2ftadnes_r_*', 'v2ftaddines_r_*']),
}
ANTS_PAGE = ('v2_1_vs_2', 'v3_2_vs_6', 'v3_2_vs_8', 'v4_2_vs_6', 'v4_infested_2_vs_6', 'v3_2_vs_6_8',
             'infested_vs_healthy_t2', 'infested_vs_healthy_t6', 'infested_vs_healthy_t2_6')
G = {}


# ------------------------------------------------------------------------------------------------------------------
# data
# ------------------------------------------------------------------------------------------------------------------

def setup(spec):
    s = SPECS[spec]
    dom = s['dom']
    if dom == 'ants':
        os.environ['ANTS_ECI'] = 'eci30'
    if dom == 'tadpoles':
        os.environ['TADPOLE_TAG'] = '_r4'
    sys.path.insert(0, str(ROOT / 'src'))
    import eci.domain as Dm
    from eci import contrasts as C
    if dom == 'tadpoles':  # exactly scripts/eci/v2/v212d_ness.py
        Dm.TadpolesDomain.CONTRASTS = (('WT', 'FoxP1'), ('WT', 'En1'))
        excl = set(json.loads(TAD_QC.read_text())['excluded'])
        _load = Dm.TadpolesDomain.load_design

        def _load_qc(self):
            d = _load(self)
            d = d[~d['observation_id'].isin(excl)].reset_index(drop=True)
            d['obs_row'] = np.arange(len(d))
            return d
        Dm.TadpolesDomain.load_design = _load_qc
    D = Dm.get_domain(dom, 'pairs' if dom == 'ants' else 'core')
    design = D.load_design()
    res = RV / 'eci_v220/nes' / spec / s['sae']
    cache = res / '_cache'
    oid = design['observation_id'].values.astype(str)
    f = np.load(cache / 'video_summaries_max.npz')
    assert np.array_equal(f['observation_id'], oid), 'video summaries order'
    mean = {(w, 'v'): f[f'{w}__mean'] for w in C.WINDOWS}
    rate = {(w, 'v'): f[f'{w}__rate'] for w in C.WINDOWS}
    f = np.load(cache / 'bout_summaries_max.npz')
    assert np.array_equal(f['observation_id'], oid), 'bout summaries order'
    bcount = {w: f[f'{w}__{Q:g}__{GAP}__count'] for w in C.WINDOWS}
    bnf = {w: f[f'{w}__n_frames'] for w in C.WINDOWS}
    bouts = {(w, 'v'): bcount[w] / (bnf[w][:, None] / D.fps / 60.0) for w in C.WINDOWS}
    f = np.load(cache / 'latency.npz')
    assert np.array_equal(f['observation_id'], oid), 'latency order'
    lat = {w: f[f'{w}__{Q:.2f}'] for w in C.WINDOWS}
    nf = {w: f[f'nf__{w}'] for w in C.WINDOWS}
    codes_dir = (Path(s['codes']) if s['codes'] else Path(D.codes_root)) / s['sae']
    nfg = None
    if (codes_dir / 'n_fg.npy').exists():
        v = C.video_nfg(codes_dir / 'n_fg.npy', design, D.n_match)
        nfg = {(w, 'v'): v[w][:, None] for w in C.WINDOWS}
    strat = None
    if dom == 'mice':
        oc = pd.read_csv(REPO / 'dataset/mice/v1/eci/odor_corner.csv').set_index('observation_id')['odor_corner']
        strat = oc.reindex(design['observation_id']).astype(str).values
    elif dom == 'ants':
        strat = design['recording_date'].astype(str).values
    elif 'date' in design.columns:
        strat = design['date'].astype(str).values
    G.update(spec=spec, dom=dom, D=D, C=C, design=design, mean=mean, rate=rate, bouts=bouts, bcount=bcount, bnf=bnf,
             lat=lat, nf=nf, nfg=nfg, strat=strat, fps=D.fps)
    aids = [a.id for a in D.analyses if dom != 'ants' or a.id in ANTS_PAGE]
    return aids


def summ_of(readout, an):
    """(summaries dict, window a, window b) of one analysis and readout (the page runs' rules)."""
    D, C, design = G['D'], G['C'], G['design']
    wa, wb = D.window_map(an)['full']
    if readout != 'latency':
        return G[readout], wa, wb
    if an.family == 'A':
        d = an.select(design)
        ra = d.loc[d['stage'] == an.stages[0], 'obs_row'].values
        rb = d.loc[d['stage'] == an.stages[1], 'obs_row'].values
    else:
        ra = rb = an.select(design)['obs_row'].values
    L = int(min(G['nf'][wa][ra].min(), G['nf'][wb][rb].min()))
    return {(w, 'v'): np.minimum(G['lat'][w], L) / G['fps'] for w in G['lat']}, wa, wb


def data_a(aid, readout, prefix):
    an = G['D'].analysis(aid)
    sm, wa, wb = summ_of(readout, an)
    pools, Za, Zb = G['C'].paired(sm, G['design'], an.genotype, *an.stages, 'v', wa, wb, prefix)
    return pools, Za, Zb


def data_b(aid, readout, prefix):
    """-> units, Z, T, W (n_fg), strata (per unit), rows."""
    an = G['D'].analysis(aid)
    sm, wa, _ = summ_of(readout, an)
    rows = an.select(G['design'])
    units, Z, T = G['C'].two_sample(sm, rows, 'v', wa, prefix, an.unit)
    W = None if G['nfg'] is None else G['C'].two_sample(G['nfg'], rows, 'v', wa, unit=an.unit)[1]
    d = rows.sort_values(an.unit)
    st = None if G['strat'] is None else G['strat'][d['obs_row'].values]
    return units, Z, T, W, st, d


def placebo_a(geno, stage, readout, prefix):
    """Habituation first 15 min (Za) vs last 15 min (Zb) of one stage (1 or 4), pools of one genotype."""
    design = G['design']
    d = design[(design['genotype'] == geno) & (design['stage'] == stage)].sort_values('pool')
    r = d['obs_row'].values
    n = d['n_frames'].values.astype(float)
    if not (n == 9000).all():
        raise SystemExit('placebo: habituation videos are not 9000 frames')
    if readout == 'mean':
        full, last = G['mean'][('full', 'v')][r], G['mean'][('last', 'v')][r]
        Za = 2 * full - last
        Zb = last
    elif readout == 'bouts':  # bouts crossing minute 15 are counted in both halves (approximation)
        cf, cl = G['bcount']['full'][r], G['bcount']['last'][r]
        Za, Zb = (cf - cl) / 15.0, cl / 15.0
    else:
        raise ValueError(readout)
    return d['pool'].values, Za[:, :prefix], Zb[:, :prefix]


# ------------------------------------------------------------------------------------------------------------------
# searches
# ------------------------------------------------------------------------------------------------------------------

def nes_a(Za, Zb):
    from eci.nes import paired_effect_search
    r = paired_effect_search(Za, Zb, select='p')
    return [int(x) for x in r['selected']], int(r['first_round']['significant'].sum()) if r['first_round'] is not None else 0


def nes_b(Z, T):
    from eci.nes import neural_effect_search
    r = neural_effect_search(Z, T, select='p')
    return [int(x) for x in r['selected']], int(r['first_round']['significant'].sum()) if r['first_round'] is not None else 0


def ness_b(Z, T, W):
    from eci.dines import dines
    r = dines(Z, T, W=W, **DINES_KW)
    return [int(x) for x in r['selected']], [int(x) for x in r['kept']]


def perm_within(T, st, rng):
    T2 = T.copy()
    if st is None:
        return rng.permutation(T)
    for g in np.unique(st):
        i = np.flatnonzero(st == g)
        T2[i] = T[rng.permutation(i)]
    return T2


def task(job):
    kind = job[0]
    t0 = time.time()
    if kind == 'repro':
        _, aid, readout, prefix = job
        an = G['D'].analysis(aid)
        if an.family == 'A':
            _, Za, Zb = data_a(aid, readout, prefix)
            sel, nsig = nes_a(Za, Zb)
            return dict(job=list(job), nes=sel, nes_naive=nsig, ness=None)
        _, Z, T, W, _, _ = data_b(aid, readout, prefix)
        sel, nsig = nes_b(Z, T)
        ness = ness_b(Z, T, W)[0] if W is not None else None
        return dict(job=list(job), nes=sel, nes_naive=nsig, ness=ness, s=time.time() - t0)
    if kind == 'null_b':
        _, aid, readout, prefix, scheme, method, r0, r1 = job
        _, Z, T, W, st, d = data_b(aid, readout, prefix)
        if scheme == 'samearm':
            keep = T == 1
            Z, W = Z[keep], None if W is None else W[keep]
            st = None
        out = []
        for rep in range(r0, r1):
            rng = np.random.default_rng([zlib.crc32(aid.encode()), prefix, READOUTS.index(readout), rep,
                                         ('free', 'strat', 'samearm').index(scheme)])
            if scheme == 'samearm':
                Tp = np.zeros(len(Z), int)
                Tp[rng.permutation(len(Z))[:len(Z) // 2]] = 1
            else:
                Tp = perm_within(T, st if scheme == 'strat' else None, rng)
            if method == 'nes':
                sel, nsig = nes_b(Z, Tp)
                out.append(dict(rep=rep, n=len(sel), naive=nsig, sel=sel))
            else:
                sel, kept = ness_b(Z, Tp, W)
                out.append(dict(rep=rep, n=len(sel), n_kept=len(kept), sel=sel))
        return dict(job=list(job), reps=out, s=time.time() - t0)
    if kind == 'null_a':
        _, aid, readout, prefix, r0, r1 = job
        _, Za, Zb = data_a(aid, readout, prefix)
        out = []
        for rep in range(r0, r1):
            rng = np.random.default_rng([zlib.crc32(aid.encode()), prefix, READOUTS.index(readout), rep, 7])
            f = rng.random(len(Za)) < 0.5
            A, B = np.where(f[:, None], Zb, Za), np.where(f[:, None], Za, Zb)
            sel, nsig = nes_a(A, B)
            out.append(dict(rep=rep, n=len(sel), naive=nsig, sel=sel))
        return dict(job=list(job), reps=out, s=time.time() - t0)
    if kind == 'placebo':
        _, geno, stage, readout, prefix = job
        _, Za, Zb = placebo_a(geno, stage, readout, prefix)
        from eci.nes import paired_effect_search
        r = paired_effect_search(Za, Zb, select='p')
        fr = r['first_round'].sort_values('p')
        rounds = r['rounds'].to_dict('records') if len(r['rounds']) else []
        return dict(job=list(job), sel=[int(x) for x in r['selected']], naive=int(fr['significant'].sum()),
                    rounds=[{k: float(v) for k, v in x.items() if k in ('neuron', 'tau', 't', 'p')} for x in rounds],
                    top10=[{'neuron': int(a), 't': float(b), 'p': float(c)} for a, b, c in
                           fr[['neuron', 't', 'p']].values[:10]],
                    first_round=[{'neuron': int(a), 't': float(b)} for a, b in fr[['neuron', 't']].values])
    if kind == 'row':
        return row_check(*job[1:])
    raise ValueError(kind)


# ------------------------------------------------------------------------------------------------------------------
# per-discovery checks
# ------------------------------------------------------------------------------------------------------------------

def one_sample_t(D):
    n = len(D)
    m = D.mean(0)
    sd = D.std(0, ddof=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(sd > 0, m / (sd / np.sqrt(n)), 0.0)


def welch_t(Z, T):
    z1, z0 = Z[T == 1], Z[T == 0]
    se = np.sqrt(z1.var(0, ddof=1) / len(z1) + z0.var(0, ddof=1) / len(z0))
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(se > 0, (z1.mean(0) - z0.mean(0)) / se, 0.0)


def flip_t(D, E):
    """|t| of the one-sample t for sign matrices E (B, n) on D (n, m): (B, m)."""
    n = D.shape[0]
    s = E @ D / n
    ss = (D ** 2).sum(0) / n
    var = np.maximum(ss[None] - s ** 2, 0) * n / (n - 1)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(var > 0, np.abs(s) / np.sqrt(var / n), 0.0)


def perm_welch_t(Z, P):
    """|Welch t| for 0/1 label matrices P (B, n) on Z (n, m): (B, m)."""
    n1 = P.sum(1, keepdims=True)
    n0 = P.shape[1] - n1
    s1, q1 = P @ Z, P @ Z ** 2
    s0, q0 = Z.sum(0)[None] - s1, (Z ** 2).sum(0)[None] - q1
    m1, m0 = s1 / n1, s0 / n0
    v1 = np.maximum(q1 - n1 * m1 ** 2, 0) / (n1 - 1)
    v0 = np.maximum(q0 - n0 * m0 ** 2, 0) / (n0 - 1)
    se = np.sqrt(v1 / n1 + v0 / n0)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(se > 0, np.abs(m1 - m0) / se, 0.0)


def label_mats(T, st, B, rng):
    return np.stack([perm_within(T, st, rng) for _ in range(B)]).astype(np.float64)


def row_check(method, aid, readout, prefix, rnd, neuron, page_tau, page_p, threshold, n_tested):
    from eci.nes import active_neurons
    from eci import contrasts as C
    an = G['D'].analysis(aid)
    j = int(neuron)
    rng = np.random.default_rng([j, prefix, READOUTS.index(readout), 221])
    out = dict(method=method, analysis=aid, readout=readout, prefix=prefix, round=rnd, neuron=j, page_tau=page_tau,
               page_p=page_p, threshold=threshold, n_tested=n_tested)
    if an.family == 'A':
        _, Za, Zb = data_a(aid, readout, prefix)
        rows = an.select(G['design'])
        D = Zb - Za
        keep = active_neurons(np.vstack([Za, Zb])) & (D.std(0) > 1e-8)
        cols = np.flatnonzero(keep)
        Dk = D[:, cols]
        jj = int(np.flatnonzero(cols == j)[0])
        t_obs = one_sample_t(Dk)
        out['t_round1'] = float(t_obs[jj])
        from scipy import stats
        out['p_round1_t'] = float(2 * stats.t.sf(abs(t_obs[jj]), len(D) - 1))
        # marginal sign-flip p (100k) and maxT (10k)
        n = len(D)
        exc, Btot = 0, 0
        for _ in range(10):
            E = rng.choice([-1.0, 1.0], size=(10000, n))
            exc += int((flip_t(D[:, [j]], E)[:, 0] >= abs(t_obs[jj]) * (1 - 1e-10)).sum())
            Btot += 10000
        out['p_perm'] = (1 + exc) / (1 + Btot)
        E = rng.choice([-1.0, 1.0], size=(10000, n))
        mx = flip_t(Dk, E).max(1)
        out['p_maxT'] = float((1 + (mx >= abs(t_obs[jj]) * (1 - 1e-10)).sum()) / (1 + len(mx)))
        # activity: share of the 2n videos with readout > 0 (latency: < censoring cap), median frame-active share
        both = np.r_[Za[:, j], Zb[:, j]]
        out['frac_units_nonzero'] = float((both < both.max() - 1e-9).mean() if readout == 'latency' else (both > 1e-8).mean())
        out['median_frame_active'] = float(np.median(G['rate'][('full', 'v')][rows['obs_row'].values, j]))
        # size adjusted (paired: D_j on 1 + change of n_fg)
        if G['nfg'] is not None:
            wa, wb = G['D'].window_map(an)['full']
            _, Na, Nb = C.paired(G['nfg'], G['design'], an.genotype, *an.stages, 'v', wa, wb)
            X = np.column_stack([np.ones(n), (Nb - Na)[:, 0]])
            b, *_ = np.linalg.lstsq(X, D[:, j], rcond=None)
            r = D[:, j] - X @ b
            s2 = (r ** 2).sum() / (n - 2)
            se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[0, 0])
            out['p_size_adj'] = float(2 * stats.t.sf(abs(b[0] / se), n - 2)) if se > 0 else 1.0
        # split-half replication: held-out half one-sample p < 0.05 with the full-data sign
        rep = []
        sgn = np.sign(D[:, j].mean())
        for _ in range(200):
            h = rng.permutation(n)[n // 2:]
            d = D[h, j]
            sd = d.std(ddof=1)
            t = d.mean() / (sd / np.sqrt(len(d))) if sd > 0 else 0.0
            rep.append(np.sign(t) == sgn and 2 * stats.t.sf(abs(t), len(d) - 1) < 0.05)
        out['rep_half'] = float(np.mean(rep))
        return out
    from scipy import stats
    _, Z, T, W, st, d = data_b(aid, readout, prefix)
    keep = active_neurons(Z)
    cols = np.flatnonzero(keep)
    Zk = Z[:, cols]
    jj = int(np.flatnonzero(cols == j)[0]) if j in set(cols) else None
    if jj is None:
        out['note'] = 'neuron not active in the analysis units'
        return out
    t_obs = welch_t(Zk, T)
    out['t_round1'] = float(t_obs[jj])
    z1, z0 = Z[T == 1, j], Z[T == 0, j]
    out['p_round1_t'] = float(stats.ttest_ind(z1, z0, equal_var=False).pvalue)
    exc, Btot = 0, 0
    for _ in range(10):
        P = label_mats(T, None, 10000, rng)
        exc += int((perm_welch_t(Z[:, [j]], P)[:, 0] >= abs(t_obs[jj]) * (1 - 1e-10)).sum())
        Btot += 10000
    out['p_perm'] = (1 + exc) / (1 + Btot)
    P = label_mats(T, None, 10000, rng)
    mx = perm_welch_t(Zk, P).max(1)
    out['p_maxT'] = float((1 + (mx >= abs(t_obs[jj]) * (1 - 1e-10)).sum()) / (1 + len(mx)))
    if st is not None:
        P = label_mats(T, st, 10000, rng)
        mx = perm_welch_t(Zk, P).max(1)
        out['p_maxT_strat'] = float((1 + (mx >= abs(t_obs[jj]) * (1 - 1e-10)).sum()) / (1 + len(mx)))
        # OLS t with stratum indicators (strata holding one arm only dropped)
        ok = np.ones(len(T), bool)
        for g in np.unique(st):
            if len(np.unique(T[st == g])) < 2:
                ok &= st != g
        lev = [g for g in np.unique(st[ok])][1:]
        if ok.sum() < 6 or len(np.unique(T[ok])) < 2:
            out['p_strat_ols'] = None
            out['note'] = 'no stratum holds both arms: the contrast is fully confounded with the stratum'
            ok = None
    if st is not None and ok is not None:
        X = np.column_stack([np.ones(ok.sum()), T[ok]] + [(st[ok] == g).astype(float) for g in lev])
        y = Z[ok, j]
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        r = y - X @ b
        dof = ok.sum() - np.linalg.matrix_rank(X)
        se = np.sqrt((r ** 2).sum() / dof * np.linalg.pinv(X.T @ X)[1, 1])
        out['p_strat_ols'] = float(2 * stats.t.sf(abs(b[1] / se), dof)) if se > 0 else 1.0
        out['strata_counts'] = {str(g): [int((T[st == g] == 1).sum()), int((T[st == g] == 0).sum())] for g in np.unique(st)}
    out['frac_units_nonzero'] = float((Z[:, j] < Z[:, j].max() - 1e-9).mean() if readout == 'latency'
                                      else (Z[:, j] > 1e-8).mean())
    out['frac_nonzero_treat'] = float((Z[T == 1, j] > 1e-8).mean())
    out['frac_nonzero_ctrl'] = float((Z[T == 0, j] > 1e-8).mean())
    out['median_frame_active'] = float(np.median(G['rate'][('full', 'v')][d['obs_row'].values, j]))
    if W is not None:
        X = np.column_stack([np.ones(len(T)), T, W[:, 0]])
        b, *_ = np.linalg.lstsq(X, Z[:, j], rcond=None)
        r = Z[:, j] - X @ b
        se = np.sqrt((r ** 2).sum() / (len(T) - 3) * np.linalg.inv(X.T @ X)[1, 1])
        out['p_size_adj'] = float(2 * stats.t.sf(abs(b[1] / se), len(T) - 3)) if se > 0 else 1.0
    rep = []
    sgn = np.sign(z1.mean() - z0.mean())
    i1, i0 = np.flatnonzero(T == 1), np.flatnonzero(T == 0)
    for _ in range(200):
        h1, h0 = rng.permutation(i1)[len(i1) // 2:], rng.permutation(i0)[len(i0) // 2:]
        a, b_ = Z[h1, j], Z[h0, j]
        if a.std() + b_.std() == 0:
            rep.append(False)
            continue
        r_ = stats.ttest_ind(a, b_, equal_var=False)
        rep.append(np.sign(a.mean() - b_.mean()) == sgn and r_.pvalue < 0.05)
    out['rep_half'] = float(np.mean(rep))
    return out


def page_rows(spec):
    rows = []
    for pat in SPECS[spec]['page']:
        for f in sorted(glob.glob(str(PAGE / (pat + '.json')))):
            name = Path(f).stem
            dines_file = 'dines' in name
            for k, v in json.load(open(f))['results'].items():
                rk, aid, prefix, _ = k.split('|')
                aid = aid[4:] if aid.startswith('tad_') else aid
                method = 'ness' if dines_file or (rk.startswith('d') and rk[1:] in RKEY) else 'nes'
                rk2 = rk[1:] if (rk.startswith('d') and rk[1:] in RKEY) else rk
                if rk2 not in RKEY or int(prefix) not in PREFIXES:
                    continue
                for r in v['rows']:
                    rows.append(dict(method=method, analysis=aid, readout=RKEY[rk2], prefix=int(prefix),
                                     round=int(r['round']), neuron=int(r['neuron']), tau=float(r['tau']),
                                     p=float(r['p']), threshold=float(r['threshold']), n_tested=int(r['n_tested'])))
    return rows


def page_sets(rows):
    s = {}
    for r in rows:
        s.setdefault((r['method'], r['analysis'], r['readout'], r['prefix']), []).append(r['neuron'])
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--spec', required=True, choices=tuple(SPECS))
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 1)))
    ap.add_argument('--r-nes', type=int, default=200)
    ap.add_argument('--r-ness', type=int, default=50)
    ap.add_argument('--parts', default='repro,null_b,null_a,placebo,rows')
    ap.add_argument('--quick', action='store_true', help='tiny test: 2 reps, first analysis only')
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    aids = setup(args.spec)
    D = G['D']
    if args.quick:
        args.r_nes, args.r_ness = 2, 1
    has_ness = G['nfg'] is not None
    parts = args.parts.split(',')
    prow = page_rows(args.spec)
    jobs = []
    a_ids = [a for a in aids if D.analysis(a).family == 'A']
    b_ids = [a for a in aids if D.analysis(a).family == 'B']
    if args.quick:
        a_ids, b_ids = a_ids[:1], b_ids[:1]
    if 'repro' in parts:
        jobs += [('repro', a, r, p) for a in a_ids + b_ids for r in READOUTS for p in PREFIXES]
    if 'null_b' in parts:
        schemes = ['free'] + (['strat'] if G['strat'] is not None else []) + (['samearm'] if G['dom'] == 'mice' else [])
        for a in b_ids:
            for r in READOUTS:
                for p in PREFIXES:
                    for sc in schemes:
                        for r0 in range(0, args.r_nes, 50):
                            jobs.append(('null_b', a, r, p, sc, 'nes', r0, min(r0 + 50, args.r_nes)))
                        if has_ness and sc != 'samearm':
                            for r0 in range(0, args.r_ness, 5):
                                jobs.append(('null_b', a, r, p, sc, 'ness', r0, min(r0 + 5, args.r_ness)))
    if 'null_a' in parts:
        for a in a_ids:
            for r in READOUTS:
                for p in PREFIXES:
                    for r0 in range(0, args.r_nes, 50):
                        jobs.append(('null_a', a, r, p, r0, min(r0 + 50, args.r_nes)))
    if 'placebo' in parts and G['dom'] == 'mice':
        jobs += [('placebo', g, s, r, p) for g in ('het', 'wt') for s in (1, 4) for r in ('mean', 'bouts') for p in PREFIXES]
    if 'rows' in parts:
        known = set(a_ids + b_ids)
        jobs += [('row', r['method'], r['analysis'], r['readout'], r['prefix'], r['round'], r['neuron'], r['tau'],
                  r['p'], r['threshold'], r['n_tested']) for r in prow
                 if r['analysis'] in known]
    print(f'{args.spec}: {len(jobs)} jobs, {args.workers} workers, ness {has_ness}', flush=True)
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(args.workers) as ex:
        for i, r in enumerate(ex.map(task, jobs, chunksize=1)):
            results.append(r)
            if i % 200 == 0:
                print(f'  {i}/{len(jobs)} {time.time() - t0:.0f}s', flush=True)
    by = {}
    for r in results:
        k = r.get('job', ['row'])[0] if 'job' in r else 'row'
        by.setdefault(k, []).append(r)
    # reproduction vs page
    ps = page_sets(prow)
    rep = []
    for r in by.get('repro', []):
        _, a, rd, p = r['job']
        for m in ('nes', 'ness'):
            if r[m] is None:
                continue
            pg = ps.get((m, a, rd, p))
            rep.append(dict(method=m, analysis=a, readout=rd, prefix=p, ours=r[m], page=pg,
                            match=None if pg is None and not r[m] else (pg or []) == r[m], nes_naive=r['nes_naive']))
    summary = {'spec': args.spec, 'sae': SPECS[args.spec]['sae'], 'n_jobs': len(jobs), 'elapsed_s': time.time() - t0,
               'r_nes': args.r_nes, 'r_ness': args.r_ness, 'dines_kw': DINES_KW, 'code_root': str(ROOT),
               'commit': os.environ.get('CODE_COMMIT', '')}
    strata = {}
    for a in b_ids:
        _, _, T, _, st, _ = data_b(a, 'mean', 128)
        if st is not None:
            strata[a] = {str(g): [int((T[st == g] == 1).sum()), int((T[st == g] == 0).sum())] for g in np.unique(st)}
    summary['strata_treat_ctrl'] = strata
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    (out / 'repro.json').write_text(json.dumps(rep, indent=0))
    for k in ('null_b', 'null_a', 'placebo'):
        (out / f'{k}.json').write_text(json.dumps(by.get(k, []), indent=0))
    (out / 'rows.json').write_text(json.dumps(by.get('row', []), indent=0, default=float))
    print(f'done {time.time() - t0:.0f}s -> {out}', flush=True)


if __name__ == '__main__':
    main()
