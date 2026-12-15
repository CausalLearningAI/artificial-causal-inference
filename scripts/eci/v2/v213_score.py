"""
v2.13 mice: per-neuron statistics of the first 512 latents of one dictionary under 14 temporal READOUTS (pre-declared in
scripts/eci/v2/v213_prereg.md, committed before this ran). CPU job, one dictionary per call.

Frames / labels / pools / eligibility / R0 thresholds = v2.12a / v2.12s (edge-excluded eval table, 863,424 frames, 144
annotated videos; nose-nose = mutual | passive, nose-tail = nt; SG = annotator SG's 11 pools; held-out = 12 non-SG pools).
Readouts (functions reused from v212t.py: VB.pool 'mean5', ema, hysteresis), computed per video on the eval rows (frames
are consecutive within a video; the readout is truncated / restarted at the eval segment ends):
  R0 raw code | R1 centred mean over 5 frames | R2 causal EMA a in {0.5, 0.7, 0.85} | R3 hysteresis on the raw code,
  th_hi = the R0 rate-matched threshold of behaviour b, th_lo = r th_hi, r in {0.25, 0.5, 0.75}, min run m in {1, 2, 3}.
Continuous readouts (R0-R2): positive = score >= thr_b, thr_b rate-matched on SG frames to the human SG prevalence of b
(v212a rule). R3: the hysteresis output (its rate may differ); its frame score = on + c / (1 + max c) (v212t), used for disc.
Per readout, neuron, behaviour:
  event counts per video at +-1 s (5 frames) tolerance (v212s definition: bouts, bouts hit, events, events correct)
  sg / ho: AP, AUROC, activity-stratified AUROC (R0-R2 only), nose-nose vs nose-tail disc (all readouts)
  VA2 per set (v212_bench Amendment-2 convention: Spearman across videos of total time, events/min, latency [videos with
    an event on either side], duration [videos with an event on both sides]; mean of the defined ones; >= MIN_VID videos)
  within-pool phase differences (8 cells x 24 pools), events/min, decided window (as v212a_labcheck)
Pseudo-neurons n_fg, -n_fg, motion, -motion (rank-transformed) under every readout, same statistics.
-> BeeGFS eci_codes/v2_13/score/<key>.npz (summary arrays) and BeeGFS eci_codes/v2_13/pv/<key>.npz (per-video counts)
usage: v213_score.py --key K --raw FIRST512.npy
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit, prange
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v28_audit_neurons as A  # noqa: E402
from v212a_align import ap_auc, video_sums  # noqa: E402
from v212a_labcheck import ALL8, NM  # noqa: E402
from v212s_score import rate_thr  # noqa: E402
import v212t as RT  # noqa: E402  (readout functions: ema, hysteresis; VB.pool)

C = A.C
REPO = C.REPO
AL = REPO / 'results/vision/eci_v212a/align'
OUT = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_13/score')  # NFS is near full
PV = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_13/pv')
BEH = ('nose_nose', 'nt')
P = 512
NQ = 5
TAU = 5
READOUTS = [('R0',), ('R1',), ('R2', 0.5), ('R2', 0.7), ('R2', 0.85)] + \
           [('R3', r, m) for r in (0.25, 0.5, 0.75) for m in (1, 2, 3)]
RNAME = ['R0', 'R1', 'R2a0.5', 'R2a0.7', 'R2a0.85'] + [f'R3r{r}m{m}' for r in (0.25, 0.5, 0.75) for m in (1, 2, 3)]
MIN_VID = RT.VB.MIN_VID


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


@njit(parallel=True, cache=True)
def event_counts_pv(B, Hb, st, tau):
    """B (W, n) bool, Hb (n,) bool, st video starts -> (W, nv, 4) int32: human bouts, bouts hit, neuron events, correct."""
    W, n = B.shape
    nv = len(st) - 1
    Hc = np.zeros(n + 1, np.int64)
    for i in range(n):
        Hc[i + 1] = Hc[i] + (1 if Hb[i] else 0)
    out = np.zeros((W, nv, 4), np.int32)
    for j in prange(W):
        b = B[j]
        Nc = np.zeros(n + 1, np.int64)
        for i in range(n):
            Nc[i + 1] = Nc[i] + (1 if b[i] else 0)
        for v in range(nv):
            a0, a1 = st[v], st[v + 1]
            k = a0
            while k < a1:
                if b[k]:
                    e = k
                    while e + 1 < a1 and b[e + 1]:
                        e += 1
                    out[j, v, 2] += 1
                    if Hc[min(a1 - 1, e + tau) + 1] - Hc[max(a0, k - tau)] > 0:
                        out[j, v, 3] += 1
                    k = e + 1
                else:
                    k += 1
            k = a0
            while k < a1:
                if Hb[k]:
                    e = k
                    while e + 1 < a1 and Hb[e + 1]:
                        e += 1
                    out[j, v, 0] += 1
                    if Nc[min(a1 - 1, e + tau) + 1] - Nc[max(a0, k - tau)] > 0:
                        out[j, v, 1] += 1
                    k = e + 1
                else:
                    k += 1
    return out


def spear_masked(N, h, M):
    """Spearman of each column of N (nv, w) with h (nv,) on rows M (nv, w) bool (per column) -> (w,), nan if < MIN_VID or flat."""
    out = np.full(N.shape[1], np.nan)
    for j in range(N.shape[1]):
        m = M[:, j]
        if m.sum() < MIN_VID:
            continue
        a, b = N[m, j], h[m]
        if np.ptp(a) > 0 and np.ptp(b) > 0:
            out[j] = np.corrcoef(stats.rankdata(a), stats.rankdata(b))[0, 1]
    return out


def va2(B, Hb, st, vmask):
    """VA2 (v212_bench Amendment-2 convention) of every column of B (n, w) bool vs labels Hb on videos vmask -> (w,)."""
    o = video_sums(B, st)
    h = video_sums(Hb[:, None], st)
    vi = np.flatnonzero(vmask)
    Nn = {k: o[k][vi] for k in o}
    Hh = {k: h[k][vi, 0] for k in h}
    evn, evh = Nn['events'] > 0, Hh['events'] > 0
    w = B.shape[1]
    allm = np.ones((len(vi), w), bool)
    vals = [spear_masked(Nn['time'], Hh['time'], allm), spear_masked(Nn['events'], Hh['events'], allm),
            spear_masked(Nn['latency'], Hh['latency'], evn | evh[:, None]),
            spear_masked(Nn['duration'], Hh['duration'], evn & evh[:, None])]
    V = np.stack(vals)
    with np.errstate(invalid='ignore'):
        r = np.nanmean(V, 0)
    return np.where(np.isfinite(V).any(0) & (len(vi) >= MIN_VID), r, np.nan)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--key', required=True)
    p.add_argument('--raw', required=True)
    a = p.parse_args()
    t0 = time.time()
    F, _ = C.mice_table()
    n = len(F)
    assert n == 863_424
    Xm = np.load(a.raw, mmap_mode='r')
    assert Xm.shape[0] == n and Xm.shape[1] >= P
    X = np.empty((n, P), np.float32)
    for c0 in range(0, n, 50000):
        X[c0:c0 + 50000] = Xm[c0:c0 + 50000, :P]
    del Xm
    Z = np.load(AL / f'{a.key}_neurons.npz')
    el = Z['eligible'][:P]
    obs = F.obs.values
    st = np.r_[np.flatnonzero(np.r_[True, obs[1:] != obs[:-1]]), n].astype(np.int64)
    nv = len(st) - 1
    vobs = obs[st[:-1]]
    assert (vobs == Z['video_obs']).all()
    sg, non = F.sg.values, F.nonsg.values
    vsg, vnon = sg[st[:-1]], non[st[:-1]]
    Y = {b: F[f'y_{b}'].values.astype(bool) & F[f'v_{b}'].values.astype(bool) for b in BEH}
    prev_sg = {b: float(Y[b][sg].mean()) for b in BEH}
    rsg = np.flatnonzero(sg)
    thr0 = {b: Z[f'thr_{b}'][:P].astype(np.float32) for b in BEH}
    log(f'{a.key}: loaded ({time.time() - t0:.0f}s)')
    # activity strata (v212s)
    act = np.load(REPO / 'results/vision/eci_v212s/activity_eval.npz')
    nfg, mot = act['n_fg'].astype(np.float64), act['motion'].astype(np.float64)
    qb = [np.searchsorted(np.quantile(v[sg], np.linspace(0, 1, NQ + 1)[1:-1]), v, side='right') for v in (nfg, mot)]
    strat = qb[0] * NQ + qb[1]
    NS = NQ * NQ
    cols, names = [], []
    for nm, m in (('sg', sg), ('ho', non)):
        for b in BEH:
            cols.append(np.where(m, np.where(Y[b], 2, 1), 0))
            names.append((nm, b, 'plain'))
            for s in range(NS):
                cols.append(np.where(m & (strat == s), np.where(Y[b], 2, 1), 0))
                names.append((nm, b, s))
        a_, b_ = Y['nose_nose'], Y['nt']
        cols.append(np.where(m & a_ & ~b_, 2, np.where(m & b_ & ~a_, 1, 0)))
        names.append((nm, 'disc', 'plain'))
    cat = np.ascontiguousarray(np.stack(cols, 1).astype(np.int8))
    del cols
    Ptot = (cat == 2).sum(0).astype(np.float64)
    Ntot = (cat == 1).sum(0).astype(np.float64)
    qi = {k: i for i, k in enumerate(names)}
    dsel = [qi[('sg', 'disc', 'plain')], qi[('ho', 'disc', 'plain')]]
    catd = np.ascontiguousarray(cat[:, dsel])
    Pd, Nd = Ptot[dsel], Ntot[dsel]

    def frame_stats(S, full=True):
        """S (w, n) float32 >= 0. full: AP / AUROC / sAUROC / disc; else disc only."""
        o = {}
        if not full:
            _, AU = ap_auc(np.ascontiguousarray(S), catd, Pd, Nd)
            for i, nm in enumerate(('sg', 'ho')):
                o[f'{nm}_disc_nose_nose'], o[f'{nm}_disc_nt'] = AU[i], 1 - AU[i]
            return o
        AP, AU = ap_auc(np.ascontiguousarray(S), cat, Ptot, Ntot)
        for nm in ('sg', 'ho'):
            for b in BEH:
                o[f'{nm}_ap_{b}'] = AP[qi[(nm, b, 'plain')]]
                o[f'{nm}_auc_{b}'] = AU[qi[(nm, b, 'plain')]]
                idx = [qi[(nm, b, s)] for s in range(NS)]
                w = (Ptot[idx] * Ntot[idx])[:, None] * np.isfinite(AU[idx])
                o[f'{nm}_sauc_{b}'] = (np.nan_to_num(AU[idx]) * w).sum(0) / w.sum(0)
            d = AU[qi[(nm, 'disc', 'plain')]]
            o[f'{nm}_disc_nose_nose'], o[f'{nm}_disc_nt'] = d, 1 - d
        return o

    # decided-window rows and phase-difference indexing (v212a_labcheck)
    pool = np.array([o.rsplit('_', 2)[0] for o in vobs])
    odour = np.array([o.split('_')[-2] for o in vobs])
    phase = np.array([o[-1] for o in vobs])
    rows = np.concatenate([np.arange(st[i + 1] - NM, st[i + 1]) if phase[i] == 'H' else np.arange(st[i], st[i + 1])
                           for i in range(nv)])
    lens = np.array([NM if phase[i] == 'H' else st[i + 1] - st[i] for i in range(nv)])
    sw = np.r_[0, np.cumsum(lens)]
    pools = sorted(set(pool))
    vi = {(q, o, ph): i for i, (q, o, ph) in enumerate(zip(pool, odour, phase))}
    IA = np.array([[vi[(q, c[1], c[2])] for q in pools] for c in ALL8])
    IB = np.array([[vi[(q, c[1], c[3])] for q in pools] for c in ALL8])
    cb = [c[0] for c in ALL8]
    Hw = {b: video_sums(Y[b][rows][:, None], sw)['events'][:, 0] for b in BEH}
    H_events = np.stack([(Hw[b][IB[k]] - Hw[b][IA[k]]) for k, b in enumerate(cb)])
    psg = np.array([vsg[pool == q][0] for q in pools])
    pnon = np.array([vnon[pool == q][0] for q in pools])
    vpool = np.array([pools.index(q) for q in pool])

    def unit_stats(Xc, thr_r0, tag):
        """Xc (n, w) float32 raw-like scores; thr_r0 {b: (w,)} R0 thresholds -> summary dict, per-video counts dict."""
        w = Xc.shape[1]
        res, pv = {}, {}
        for ri, (spec, rn) in enumerate(zip(READOUTS, RNAME)):
            k = spec[0]
            if k in ('R0', 'R1', 'R2'):
                if k == 'R0':
                    S = Xc
                elif k == 'R1':
                    S = RT.VB.pool(Xc, st, 'mean5')
                else:
                    S = np.empty_like(Xc)
                    for j in range(w):
                        S[:, j] = RT.ema(Xc[:, j].astype(np.float64), st, spec[1]).astype(np.float32)
                thr = thr_r0 if k == 'R0' else {b: rate_thr(S[rsg], prev_sg[b]) for b in BEH}
                for c0 in range(0, w, 128):
                    o = frame_stats(S[:, c0:c0 + 128].T)
                    for kk, v in o.items():
                        res.setdefault(f'{rn}|{kk}', []).append(v)
                ON = {b: S >= thr[b][None] for b in BEH}
                for b in BEH:
                    res[f'{rn}|thr_{b}'] = [thr[b]]
            else:
                r, m = spec[1], spec[2]
                ON = {}
                for b in BEH:
                    ON[b] = np.empty((n, w), bool)
                    for j in range(w):
                        x = Xc[:, j].astype(np.float64)
                        ON[b][:, j] = RT.hysteresis(x, st, float(thr_r0[b][j]), float(r * thr_r0[b][j]), m)
                    Sc = ON[b].astype(np.float32) + Xc / (np.float32(1) + Xc.max(0, keepdims=True))
                    for c0 in range(0, w, 128):
                        o = frame_stats(Sc[:, c0:c0 + 128].T, full=False)
                        res.setdefault(f'{rn}|sg_disc_{b}', []).append(o[f'sg_disc_{b}'])
                        res.setdefault(f'{rn}|ho_disc_{b}', []).append(o[f'ho_disc_{b}'])
                    del Sc
            D = np.zeros((8, 24, w), np.float32)
            for b in BEH:
                ec = event_counts_pv(np.ascontiguousarray(ON[b].T), Y[b], st, TAU)
                pv[f'{rn}|{b}'] = ec
                for nm, vm in (('sg', vsg), ('ho', vnon)):
                    res[f'{rn}|{nm}_ev_{b}'] = [ec[:, vm].sum(1)]
                    res[f'{rn}|{nm}_va2_{b}'] = [va2(ON[b], Y[b], st, vm)]
                    res[f'{rn}|{nm}_rate_{b}'] = [ON[b][sg if nm == 'sg' else non].mean(0)]
                ev = video_sums(ON[b][rows], sw)['events']
                for kc in range(8):
                    if cb[kc] == b:
                        D[kc] = ev[IB[kc]] - ev[IA[kc]]
            res[f'{rn}|D_events'] = [D]
            del ON
            log(f'  {tag} {rn} ({time.time() - t0:.0f}s)')
        out = {}
        for kk, v in res.items():
            out[kk] = v[0] if len(v) == 1 else np.concatenate(v)
        return out, pv

    res, pv = unit_stats(X, thr0, 'neurons')
    # reproduction vs v2.12s (R0): AP / AUROC / sAUROC / disc / event counts / phase differences
    rp = REPO / f'results/vision/eci_v212s/score/{a.key}.npz'
    chk = {}
    ref = np.load(rp) if rp.exists() else None
    if ref is None:
        log('no v2.12s score for this key: reproduction check skipped')
    for nm in (('sg', 'ho') if ref is not None else ()):
        for b in BEH:
            for m_ in ('ap', 'auc', 'sauc', 'disc'):
                x, y = res[f'R0|{nm}_{m_}_{b}'], ref[f'{nm}_{m_}_{b}']
                ok = np.isfinite(y)
                chk[f'{nm}_{m_}_{b}'] = bool(np.array_equal(ok, np.isfinite(x)) and np.allclose(x[ok], y[ok], atol=1e-12, rtol=0))
            si = 0 if nm == 'sg' else 1
            chk[f'{nm}_ev_{b}'] = bool(np.array_equal(res[f'R0|{nm}_ev_{b}'], ref[f'ev_{b}'][:, si, 1]))
    if ref is not None:
        chk['D_events'] = bool(np.allclose(res['R0|D_events'], ref['D_events'], atol=1e-5))
        chk['H_events'] = bool(np.allclose(H_events, ref['H_events'], atol=1e-9))
    log('reproduction vs v2.12s R0:', chk)
    assert all(chk.values()), chk
    # pseudo-neurons
    pn = ['n_fg', '-n_fg', 'motion', '-motion']
    pvals = {'n_fg': nfg, '-n_fg': -nfg, 'motion': mot, '-motion': -mot}
    S = np.stack([stats.rankdata(pvals[k]) / n for k in pn], 1).astype(np.float32)
    pthr = {b: rate_thr(S[rsg], prev_sg[b]) for b in BEH}
    pres, ppv = unit_stats(S, pthr, 'pseudo')
    OUT.mkdir(parents=True, exist_ok=True)
    PV.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f'{a.key}.npz', eligible=el, fire=Z['fire'][:P], pools=np.array(pools), psg=psg, pnon=pnon,
             vpool=vpool, vsg=vsg, vnon=vnon, H_events=H_events, readouts=np.array(RNAME), pseudo=np.array(pn),
             cells=np.array(['|'.join(c) for c in ALL8]), **res, **{f'ps:{k}': v for k, v in pres.items()})
    np.savez(PV / f'{a.key}.npz', **{k: v.astype(np.int16) for k, v in pv.items()},
             **{f'ps:{k}': v.astype(np.int16) for k, v in ppv.items()})
    log(f'{a.key}: done ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
