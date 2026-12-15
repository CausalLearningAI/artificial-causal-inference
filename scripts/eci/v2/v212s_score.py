"""
v2.12s: per-neuron SELECTION and MEASUREMENT statistics for the first 512 latents of one dictionary (mice v1), plus
activity pseudo-neurons. Pre-declared in scripts/eci/v2/v212s_prereg.md (committed before this ran). CPU job.

Frames / labels / pools exactly as v2.12a (v212a_align.py, v212a_labcheck.py): edge-excluded eval table (863,424 frames,
144 annotated videos), nose-nose = mutual nn | passive np, nose-tail = nt; SG = annotator SG's 11 pools (selection),
held-out (ho) = the 12 non-SG annotated pools. Score = raw per-frame max code. Eligible / rate-matched thresholds = the
v2.12a part-A values (re-computed here and ASSERTED equal).

Per neuron j < 512, per frame set (sg, ho):
  ap, auc          plain frame AP / AUROC per behaviour (re-computed; asserted equal to part A)
  sauc             activity-stratified AUROC: 5 x 5 strata = quintiles (edges on SG frames) of n_fg (mask tokens) x motion
                   (mask frame difference, v212s_activity.py); AUROC within each stratum, pooled with weights P_s * N_s
                   (= probability that a behaviour frame outranks a non-behaviour frame of the SAME activity stratum)
  disc             nose-nose vs nose-tail discrimination AUROC on frames with exactly one of the two behaviours
                   (positive = nose-nose only; the nose-tail direction is 1 - disc)
  event counts     rate-matched threshold of behaviour b (code >= thr_b); neuron events = maximal runs of positive frames,
                   human bouts = maximal runs of labelled frames; tolerance tau in {2, 5} frames (0.4 s, 1 s): a human bout
                   is HIT if a neuron-positive frame lies within [start - tau, end + tau] of the same video; a neuron event
                   is CORRECT if a labelled frame lies within [start - tau, end + tau] -> (bouts, hit, events, correct)
  phase diffs      per pool (24) and cell (8 = behaviour x odour x {H->O, O->P}), decided window (habituation = last
                   4,500 rows), the within-pool phase difference of the neuron readout (events/min with thr_b, total time,
                   mean activation) and of the humans (events/min, total time) -> PC / signs are computed in v212s_report.py
Pseudo-neurons (same statistics): n_fg, -n_fg, motion, -motion (rank-transformed so that scores are > 0).
-> results/vision/eci_v212s/score/<key>.npz
usage: v212s_score.py --key K --raw RAW.npy (>= 512 columns; only the first 512 are read)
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

C = A.C
REPO = C.REPO
AL = REPO / 'results/vision/eci_v212a/align'
OUT = REPO / 'results/vision/eci_v212s/score'
BEH = ('nose_nose', 'nt')
P = 512
NQ = 5
TAUS = np.array([2, 5], np.int64)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


@njit(parallel=True, cache=True)
def event_counts(B, Hb, st, vset, taus):
    """B (W, n) bool neuron-positive, Hb (n,) bool human-positive, st (nv + 1) video starts, vset (nv,) 0 none / 1 sg / 2 ho
    -> (W, 2, ntau, 4) int64: human bouts, bouts hit, neuron events, events correct."""
    W, n = B.shape
    nt = len(taus)
    nv = len(st) - 1
    Hc = np.zeros(n + 1, np.int64)
    for i in range(n):
        Hc[i + 1] = Hc[i] + (1 if Hb[i] else 0)
    out = np.zeros((W, 2, nt, 4), np.int64)
    for j in prange(W):
        b = B[j]
        Nc = np.zeros(n + 1, np.int64)
        for i in range(n):
            Nc[i + 1] = Nc[i] + (1 if b[i] else 0)
        for v in range(nv):
            s = vset[v]
            if s == 0:
                continue
            a0, a1 = st[v], st[v + 1]
            for ti in range(nt):
                tau = taus[ti]
                k = a0
                while k < a1:  # neuron events
                    if b[k]:
                        e = k
                        while e + 1 < a1 and b[e + 1]:
                            e += 1
                        lo = max(a0, k - tau)
                        hi = min(a1 - 1, e + tau)
                        out[j, s - 1, ti, 2] += 1
                        if Hc[hi + 1] - Hc[lo] > 0:
                            out[j, s - 1, ti, 3] += 1
                        k = e + 1
                    else:
                        k += 1
                k = a0
                while k < a1:  # human bouts
                    if Hb[k]:
                        e = k
                        while e + 1 < a1 and Hb[e + 1]:
                            e += 1
                        lo = max(a0, k - tau)
                        hi = min(a1 - 1, e + tau)
                        out[j, s - 1, ti, 0] += 1
                        if Nc[hi + 1] - Nc[lo] > 0:
                            out[j, s - 1, ti, 1] += 1
                        k = e + 1
                    else:
                        k += 1
    return out


def rate_thr(Xs, prev):
    """v212a_align rate-matched threshold on SG rows Xs (nsg, w)."""
    m = len(Xs)
    k = max(1, int(round(prev * m)))
    kth = np.partition(Xs, m - k, axis=0)[m - k]
    pos_min = np.where(Xs > 0, Xs, np.inf).min(0)
    return np.where(kth > 0, kth, np.minimum(pos_min, np.float32(1e30))).astype(np.float32)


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
    assert Xm.shape[0] == n and Xm.shape[1] >= P, Xm.shape
    X = np.empty((n, P), np.float32)
    for c0 in range(0, n, 50000):
        X[c0:c0 + 50000] = Xm[c0:c0 + 50000, :P]
    del Xm
    log(f'{a.key}: first {P} columns loaded ({time.time() - t0:.0f}s)')
    Z = np.load(AL / f'{a.key}_neurons.npz')
    el = Z['eligible'][:P]
    obs = F.obs.values
    st = np.r_[np.flatnonzero(np.r_[True, obs[1:] != obs[:-1]]), n].astype(np.int64)
    nv = len(st) - 1
    vobs = obs[st[:-1]]
    assert (vobs == Z['video_obs']).all()
    sg, non = F.sg.values, F.nonsg.values
    vsg, vnon = sg[st[:-1]], non[st[:-1]]
    vset = np.where(vsg, 1, np.where(vnon, 2, 0)).astype(np.int8)
    Y = {b: F[f'y_{b}'].values.astype(bool) & F[f'v_{b}'].values.astype(bool) for b in BEH}
    prev_sg = {b: float(Y[b][sg].mean()) for b in BEH}
    # ---- thresholds: re-compute, assert = part A
    rsg = np.flatnonzero(sg)
    thr = {}
    for b in BEH:
        thr[b] = rate_thr(X[rsg], prev_sg[b])
        assert np.array_equal(thr[b], Z[f'thr_{b}'][:P]), f'threshold mismatch {b}'
    log('thresholds identical to part A')
    # ---- activity strata
    act = np.load(REPO / 'results/vision/eci_v212s/activity_eval.npz')
    nfg, mot = act['n_fg'].astype(np.float64), act['motion'].astype(np.float64)
    qb = []
    for v in (nfg, mot):
        e = np.quantile(v[sg], np.linspace(0, 1, NQ + 1)[1:-1])
        qb.append(np.searchsorted(e, v, side='right'))
    strat = qb[0] * NQ + qb[1]
    NS = NQ * NQ
    # ---- category columns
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

    def frame_stats(S):
        """S (w, n) float32 scores >= 0 -> dict of (w,) arrays."""
        AP, AU = ap_auc(np.ascontiguousarray(S), cat, Ptot, Ntot)
        o = {}
        for nm in ('sg', 'ho'):
            for b in BEH:
                o[f'{nm}_ap_{b}'] = AP[qi[(nm, b, 'plain')]]
                o[f'{nm}_auc_{b}'] = AU[qi[(nm, b, 'plain')]]
                idx = [qi[(nm, b, s)] for s in range(NS)]
                w = (Ptot[idx] * Ntot[idx])[:, None] * np.isfinite(AU[idx])
                o[f'{nm}_sauc_{b}'] = (np.nan_to_num(AU[idx]) * w).sum(0) / w.sum(0)
            d = AU[qi[(nm, 'disc', 'plain')]]
            o[f'{nm}_disc_nose_nose'] = d
            o[f'{nm}_disc_nt'] = 1 - d
        return o

    res = {}
    for c0 in range(0, P, 128):
        o = frame_stats(X[:, c0:c0 + 128].T)
        for k, v in o.items():
            res.setdefault(k, []).append(v)
        log(f'  frame stats {c0 + 128}/{P} ({time.time() - t0:.0f}s)')
    res = {k: np.concatenate(v) for k, v in res.items()}
    for nm in ('sg', 'ho'):
        for b in BEH:
            for m_ in ('ap', 'auc'):
                ref = Z[f'{nm}_{m_}_{b}'][:P]
                ok = np.isfinite(ref)
                assert np.array_equal(ok, np.isfinite(res[f'{nm}_{m_}_{b}']))
                assert np.allclose(res[f'{nm}_{m_}_{b}'][ok], ref[ok], rtol=0, atol=1e-12), f'{nm} {m_} {b} != part A'
    log('plain AP / AUROC identical to part A')

    # ---- event counts
    for b in BEH:
        ec = np.zeros((P, 2, len(TAUS), 4), np.int64)
        for c0 in range(0, P, 128):
            B = np.ascontiguousarray(X[:, c0:c0 + 128].T >= thr[b][c0:c0 + 128, None])
            ec[c0:c0 + 128] = event_counts(B, Y[b], st, vset, TAUS)
            del B
        res[f'ev_{b}'] = ec
    log(f'event counts ({time.time() - t0:.0f}s)')

    # ---- phase differences (decided window), as v212a_labcheck
    pool = np.array([o.rsplit('_', 2)[0] for o in vobs])
    odour = np.array([o.split('_')[-2] for o in vobs])
    phase = np.array([o[-1] for o in vobs])
    rows = np.concatenate([np.arange(st[i + 1] - NM, st[i + 1]) if phase[i] == 'H' else np.arange(st[i], st[i + 1])
                           for i in range(nv)])
    lens = np.array([NM if phase[i] == 'H' else st[i + 1] - st[i] for i in range(nv)])
    sw = np.r_[0, np.cumsum(lens)]
    Yw = {b: Y[b][rows] for b in BEH}
    H = {b: video_sums(Yw[b][:, None], sw) for b in BEH}
    pools = sorted(set(pool))
    assert len(pools) == 24
    vi = {(q, o, ph): i for i, (q, o, ph) in enumerate(zip(pool, odour, phase))}
    IA = np.array([[vi[(q, c[1], c[2])] for q in pools] for c in ALL8])
    IB = np.array([[vi[(q, c[1], c[3])] for q in pools] for c in ALL8])
    cb = [c[0] for c in ALL8]

    def diffs(V):  # V (nv, w) -> (8, 24, w)
        return V[IB] - V[IA]

    res['H_events'] = np.stack([diffs(H[b]['events'])[k, :, 0] for k, b in enumerate(cb)])
    res['H_time'] = np.stack([diffs(H[b]['time'])[k, :, 0] for k, b in enumerate(cb)])
    Xw = X[rows]
    vmean = np.add.reduceat(Xw, sw[:-1], axis=0) / lens[:, None]
    res['D_mean'] = diffs(vmean).astype(np.float32)
    for s_ in ('events', 'time'):
        res[f'D_{s_}'] = np.zeros((8, 24, P), np.float32)
    for b in BEH:
        o = video_sums(Xw >= thr[b][None], sw)
        for s_ in ('events', 'time'):
            d = diffs(o[s_])
            for k in range(8):
                if cb[k] == b:
                    res[f'D_{s_}'][k] = d[k]
    del Xw
    log(f'phase differences ({time.time() - t0:.0f}s)')

    # ---- pseudo-neurons
    pv = {'n_fg': nfg, '-n_fg': -nfg, 'motion': mot, '-motion': -mot}
    pn = list(pv)
    S = np.stack([stats.rankdata(pv[k]) / n for k in pn]).astype(np.float32)
    o = frame_stats(S)
    for k, v in o.items():
        res[f'ps_{k}'] = v
    pthr = {b: rate_thr(S[:, rsg].T, prev_sg[b]) for b in BEH}
    for b in BEH:
        B = np.ascontiguousarray(S >= pthr[b][:, None])
        res[f'ps_ev_{b}'] = event_counts(B, Y[b], st, vset, TAUS)
    Sw = S[:, rows].T
    res['ps_D_mean'] = diffs(np.add.reduceat(Sw, sw[:-1], axis=0) / lens[:, None]).astype(np.float32)
    for s_ in ('events', 'time'):
        res[f'ps_D_{s_}'] = np.zeros((8, 24, len(pn)), np.float32)
    for b in BEH:
        o = video_sums(Sw >= pthr[b][None], sw)
        for s_ in ('events', 'time'):
            d = diffs(o[s_])
            for k in range(8):
                if cb[k] == b:
                    res[f'ps_D_{s_}'][k] = d[k]
    log(f'pseudo-neurons ({time.time() - t0:.0f}s)')

    for b in BEH:
        res[f'thr_{b}'] = thr[b]
        for nm in ('sg', 'ho'):
            res[f'{nm}_va_{b}'] = Z[f'{nm}_va_{b}'][:P]
    psg = np.array([vsg[pool == q][0] for q in pools])
    pnon = np.array([vnon[pool == q][0] for q in pools])
    assert psg.sum() == 11 and pnon.sum() == 12
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f'{a.key}.npz', eligible=el, fire=Z['fire'][:P], pools=np.array(pools), psg=psg, pnon=pnon,
             pseudo=np.array(pn), taus=TAUS, strata_counts=np.bincount(strat[sg], minlength=NS),
             cells=np.array(['|'.join(c) for c in ALL8]), **res)
    log(f'{a.key}: done ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
