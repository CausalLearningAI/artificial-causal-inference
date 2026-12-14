"""
v2.12a audit, PART A: alignment by neuron budget (Matryoshka prefix), with chance references. CPU job.

Question (PI, 2026-12-14): is v2's higher held-out alignment real and useful for discovery, or partly an artefact of
searching thousands of neurons and picking rare, precise detectors?

Frames: the v2.7-v2.9 edge-excluded mice eval table (v22_core.mice_table via v28_audit_neurons; 863,424 frames of the
144 annotated videos = the 24 annotated pools); selection set = annotator SG's pools (66 videos), held-out = the 12
non-SG pools (72 videos); pool rd41_3 (annotator unknown) is in neither. Score = the RAW per-frame max code (what NES
consumes; NOT the HMM P(on) readout of the official v2.9 numbers). Eligible = raw code > 0 on >= 0.2% of all frames.
Labels: nose-nose = y_nose_nose (union of mutual nn + passive np), nose-tail = y_nt.

Per neuron (all W):
  frame metrics on SG and held-out: AP (step-wise, tie-aware = sklearn average_precision) and AUROC (tie-aware);
  rate-matched threshold: thr_b = the value at which the neuron's positive fraction on SG frames = the human SG
    prevalence of behaviour b (positive = code >= thr; if that value is 0, positive = code > 0);
  per video, for neuron (thresholded) and humans: TOTAL TIME (% of the video's frames), NUMBER OF EVENTS (events/min; event = maximal run of
    consecutive positive frames, min 1 frame, no merging = the human bout rule), LATENCY to the first event (s from
    the video start; censored at the video length when there is none), mean event DURATION (s; videos with no human
    event dropped; a neuron with no event gets 0);
  VA = mean of the 4 Spearman correlations across videos (SG videos -> sg_va, held-out videos -> ho_va);
  per-video mean activation vs human behaviour fraction: Pearson / Spearman.
Selection rules (within each prefix 128 / 256 / 512 / 1024 / 2048 / 4096, eligible neurons, SG statistics only):
  ap = max SG AP, auc = max SG AUROC, va = max SG VA.
Held-out report per pick: AP (chance = prevalence), AUROC, precision@top3/video (chance = mean per-video prevalence),
  VA + its 4 Spearmans, mean-activation Pearson / Spearman, per-video bias / MAE of the behaviour fraction after a
  linear calibration (fraction ~ a + b * mean activation) fitted on SG videos.
Chance references:
  shift null (rules ap / auc): labels circularly shifted in time within every video (offset uniform in [0.1 T, 0.9 T],
    same offset for both behaviours; keeps prevalence and autocorrelation), N_SHIFT draws; per draw the rule picks on
    the shifted SG labels -> its SG metric (the max-over-N inflation), its held-out metric on shifted held-out labels
    (pure chance), and its held-out AP / AUROC / VA on the REAL labels (what an uninformed pick from the same pool of
    neurons scores);
  permutation null (rule va; a circular shift leaves total time / events / duration per video unchanged, so it is
    degenerate for VA): the human per-video summary vectors permuted across SG videos, N_PERM draws -> SG max VA and
    the pick's held-out VA on real labels.
-> results/vision/eci_v212a/align/<key>.json (+ <key>_neurons.npz: all-neuron arrays and thresholds)
usage: v212a_align.py --key K --raw PATH_TO_RAW_CACHE.npy
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v28_audit_neurons as A  # noqa: E402  (edge-excluded mice eval table; topk_video)

C = A.C
REPO = C.REPO
OUT = REPO / 'results/vision/eci_v212a/align'
BEH = ('nose_nose', 'nt')
PREF = (128, 256, 512, 1024, 2048, 4096)
FPS = 5.0
N_SHIFT, N_PERM = 50, 200
SUMS = ('time', 'events', 'latency', 'duration')


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


@njit(parallel=True, cache=True)
def ap_auc(St, cat, Ptot, Ntot):
    """St (W, n) float32 scores >= 0, cat (n, Q) int8 (0 out, 1 neg, 2 pos) -> AP, AUROC (Q, W), ties handled as
    one threshold step (sklearn); the zero block (all ties) is handled analytically."""
    W, n = St.shape
    Q = cat.shape[1]
    AP = np.full((Q, W), np.nan)
    AU = np.full((Q, W), np.nan)
    for j in prange(W):
        s = St[j]
        idx = np.flatnonzero(s > 0)
        o = idx[np.argsort(-s[idx])]
        tp = np.zeros(Q)
        fp = np.zeros(Q)
        ap = np.zeros(Q)
        au = np.zeros(Q)
        gp = np.zeros(Q)
        gn = np.zeros(Q)
        i = 0
        m = len(o)
        while i < m:
            v = s[o[i]]
            gp[:] = 0
            gn[:] = 0
            k = i
            while k < m and s[o[k]] == v:
                r = o[k]
                for q in range(Q):
                    c = cat[r, q]
                    if c == 2:
                        gp[q] += 1
                    elif c == 1:
                        gn[q] += 1
                k += 1
            for q in range(Q):
                if gp[q] > 0 or gn[q] > 0:
                    au[q] += gp[q] * (Ntot[q] - fp[q] - gn[q]) + 0.5 * gp[q] * gn[q]
                    tp[q] += gp[q]
                    fp[q] += gn[q]
                    if gp[q] > 0:
                        ap[q] += gp[q] / Ptot[q] * tp[q] / (tp[q] + fp[q])
            i = k
        for q in range(Q):  # the zero block
            zp = Ptot[q] - tp[q]
            zn = Ntot[q] - fp[q]
            au[q] += 0.5 * zp * zn
            if zp > 0:
                ap[q] += zp / Ptot[q] * Ptot[q] / (Ptot[q] + Ntot[q])
            if Ptot[q] > 0 and Ntot[q] > 0:
                AP[q, j] = ap[q]
                AU[q, j] = au[q] / (Ptot[q] * Ntot[q])
    return AP, AU


def video_sums(B, st):
    """B (n, w) bool, video row starts st -> dict of (nv, w): time (% of the video's frames; a share, so 30-min and
    15-min videos are comparable), events (/min), latency (s, censored at the video length), duration (s, 0 at no
    event)."""
    nv = len(st) - 1
    w = B.shape[1]
    out = {s: np.zeros((nv, w), np.float64) for s in SUMS}
    for i in range(nv):
        b = B[st[i]:st[i + 1]]
        T = len(b)
        fr = b.sum(0)
        on = b.copy()
        on[1:] &= ~b[:-1]
        cnt = on.sum(0)
        first = np.where(b.any(0), b.argmax(0), T)
        out['time'][i] = fr / T * 100
        out['events'][i] = cnt / (T / FPS / 60)
        out['latency'][i] = first / FPS
        out['duration'][i] = np.where(cnt > 0, fr / np.maximum(cnt, 1) / FPS, 0.0)
    return out


def rank_cols(M):
    return stats.rankdata(M, axis=0)


def spearman_cols(M, h, mask=None):
    """Spearman of every column of M (nv, w) with the vector h (nv,), on rows `mask`."""
    if mask is not None:
        M, h = M[mask], h[mask]
    R = rank_cols(M)
    r = stats.rankdata(h)
    R = R - R.mean(0)
    r = r - r.mean()
    den = np.sqrt((R ** 2).sum(0) * (r ** 2).sum())
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, (R * r[:, None]).sum(0) / den, np.nan)


def pearson_cols(M, h):
    R = M - M.mean(0)
    r = h - h.mean()
    den = np.sqrt((R ** 2).sum(0) * (r ** 2).sum())
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, (R * r[:, None]).sum(0) / den, np.nan)


def va_cols(NS, HS, rows):
    """VA of every neuron on video rows: mean over the 4 summaries of Spearman(neuron summary, human summary);
    duration on the videos with >= 1 human event. -> (va (w,), {summary: (w,)})."""
    comp = {}
    for s in SUMS:
        m = rows.copy()
        if s == 'duration':
            m &= HS['events'] > 0
        comp[s] = spearman_cols(NS[s], HS[s], m)
    return np.nanmean(np.stack([comp[s] for s in SUMS]), 0), comp


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--key', required=True)
    p.add_argument('--raw', required=True)
    p.add_argument('--max-cols', type=int, default=0)  # smoke tests only
    a = p.parse_args()
    t0 = time.time()
    F, _ = C.mice_table()
    n = len(F)
    assert n == 863_424, n
    X = np.load(a.raw, mmap_mode='r' if a.max_cols else None)
    if a.max_cols:
        X = np.ascontiguousarray(X[:, :a.max_cols])
    assert X.shape[0] == n, X.shape
    W = X.shape[1]
    log(f'{a.key}: raw {X.shape} {X.dtype} loaded ({time.time() - t0:.0f}s)')
    obs = F.obs.values
    st = np.r_[np.flatnonzero(np.r_[True, obs[1:] != obs[:-1]]), n]
    nv = len(st) - 1
    assert nv == F.obs.nunique() == 144
    vobs = obs[st[:-1]]
    fi = F.fi.values
    assert all((np.diff(fi[st[i]:st[i + 1]]) == 1).all() for i in range(nv)), 'frames not consecutive within a video'
    vlen = np.diff(st)
    vid = np.repeat(np.arange(nv), vlen)
    sg, non = F.sg.values, F.nonsg.values
    vsg, vnon = sg[st[:-1]], non[st[:-1]]
    assert all((sg[st[i]:st[i + 1]] == vsg[i]).all() for i in range(nv))
    Y = {b: F[f'y_{b}'].values.astype(bool) for b in BEH}
    V = {b: F[f'v_{b}'].values.astype(bool) for b in BEH}
    invalid = {b: int((~V[b] & (sg | non)).sum()) for b in BEH}
    log('invalid (unlabelled) frames in SG / held-out:', invalid)

    # ---------------- shifted labels
    rng = np.random.default_rng(20261214)
    off = np.stack([rng.integers((0.1 * vlen).astype(int), (0.9 * vlen).astype(int)) for _ in range(N_SHIFT)])
    YS = {b: [Y[b]] for b in BEH}
    VS = {b: [V[b]] for b in BEH}
    for s in range(N_SHIFT):
        for b in BEH:
            ys, vs = np.empty_like(Y[b]), np.empty_like(V[b])
            for i in range(nv):
                ys[st[i]:st[i + 1]] = np.roll(Y[b][st[i]:st[i + 1]], off[s, i])
                vs[st[i]:st[i + 1]] = np.roll(V[b][st[i]:st[i + 1]], off[s, i])
            YS[b].append(ys)
            VS[b].append(vs)
    cols, names = [], []
    for nm, m in (('sg', sg), ('ho', non)):
        for b in BEH:
            for s in range(N_SHIFT + 1):
                cols.append(np.where(m & VS[b][s], np.where(YS[b][s], 2, 1), 0))
                names.append((nm, b, s))
    cat = np.ascontiguousarray(np.stack(cols, 1).astype(np.int8))
    Ptot = (cat == 2).sum(0).astype(np.float64)
    Ntot = (cat == 1).sum(0).astype(np.float64)
    del cols
    log(f'cats {cat.shape} ({time.time() - t0:.0f}s)')

    # ---------------- all-neuron frame metrics (real + shifted)
    Q = cat.shape[1]
    AP = np.full((Q, W), np.nan)
    AU = np.full((Q, W), np.nan)
    fire = np.zeros(W)
    for c0 in range(0, W, 256):
        c1 = min(W, c0 + 256)
        St = np.ascontiguousarray(X[:, c0:c1].T, dtype=np.float32)
        fire[c0:c1] = (St > 0).mean(1)
        AP[:, c0:c1], AU[:, c0:c1] = ap_auc(St, cat, Ptot, Ntot)
        del St
        log(f'  metrics {c1}/{W} ({time.time() - t0:.0f}s)')
    el = fire >= C.ELIG
    qi = {k: i for i, k in enumerate(names)}

    def M(metric, nm, b, s=0):
        return (AP if metric == 'ap' else AU)[qi[(nm, b, s)]]

    # ---------------- rate-matched thresholds (on SG frames) and per-video summaries
    prev_sg = {b: float(Y[b][sg & V[b]].mean()) for b in BEH}
    prev_ho = {b: float(Y[b][non & V[b]].mean()) for b in BEH}
    rsg = np.flatnonzero(sg)
    thr = {b: np.zeros(W, np.float32) for b in BEH}
    for c0 in range(0, W, 256):
        c1 = min(W, c0 + 256)
        Xs = np.asarray(X[rsg, c0:c1], np.float32)
        for b in BEH:
            k = max(1, int(round(prev_sg[b] * len(rsg))))
            kth = np.partition(Xs, len(rsg) - k, axis=0)[len(rsg) - k]
            pos_min = np.where(Xs > 0, Xs, np.inf).min(0)
            thr[b][c0:c1] = np.where(kth > 0, kth, np.minimum(pos_min, np.float32(1e30)))
    NS = {b: {s: np.zeros((nv, W)) for s in SUMS} for b in BEH}
    vmean = np.zeros((nv, W))
    for c0 in range(0, W, 512):
        c1 = min(W, c0 + 512)
        Xb = np.asarray(X[:, c0:c1], np.float32)
        vmean[:, c0:c1] = np.add.reduceat(Xb, st[:-1], axis=0) / vlen[:, None]
        for b in BEH:
            o = video_sums(Xb >= thr[b][None, c0:c1], st)
            for s in SUMS:
                NS[b][s][:, c0:c1] = o[s]
        del Xb
        log(f'  video summaries {c1}/{W} ({time.time() - t0:.0f}s)')
    pos_frac = {b: {nm: float(np.median((NS[b]['time'][m][:, el] * vlen[m][:, None]).sum(0) / 100 / vlen[m].sum()))
                    for nm, m in (('sg', vsg), ('ho', vnon))} for b in BEH}
    HS = {b: {k: v[:, 0] for k, v in video_sums(Y[b][:, None] & V[b][:, None], st).items()} for b in BEH}
    hfrac = {b: np.bincount(vid, weights=(Y[b] & V[b]).astype(float)) / np.bincount(vid, weights=V[b].astype(float))
             for b in BEH}
    VA, VAc, RP, RS = {}, {}, {}, {}
    for b in BEH:
        for nm, m in (('sg', vsg), ('ho', vnon)):
            VA[(nm, b)], VAc[(nm, b)] = va_cols(NS[b], HS[b], m)
            RP[(nm, b)] = pearson_cols(vmean[m], hfrac[b][m])
            RS[(nm, b)] = spearman_cols(vmean, hfrac[b], m)
    log(f'VA / video correlations ({time.time() - t0:.0f}s); median neuron positive fraction (eligible) {pos_frac}, '
        f'human prevalence SG {prev_sg} held-out {prev_ho}')

    # ---------------- picks and their held-out report
    rr = np.flatnonzero(non)

    def report(j, b):
        raw = np.asarray(X[rr, j], np.float32)
        _, h, pp = A.topk_video(obs[rr], Y[b][rr], V[b][rr], raw, 3)
        pv = pd.DataFrame({'c': vid[rr], 'y': Y[b][rr], 'v': V[b][rr]})
        pv = pv[pv.v].groupby('c').y.agg(['sum', 'count'])
        pv = pv[pv['sum'] > 0]
        ms, mh = vmean[vsg, j], vmean[vnon, j]
        bb, aa = np.polyfit(ms, hfrac[b][vsg], 1)
        e = (aa + bb * mh - hfrac[b][vnon]) * 100
        return {'neuron': int(j), 'level': int(np.searchsorted(PREF, j, side='right')) + 1, 'fire_all': float(fire[j]),
                'sg_ap': float(M('ap', 'sg', b)[j]), 'sg_auc': float(M('auc', 'sg', b)[j]), 'sg_va': float(VA[('sg', b)][j]),
                'ho_ap': float(M('ap', 'ho', b)[j]), 'ho_auc': float(M('auc', 'ho', b)[j]),
                'ho_prevalence': prev_ho[b], 'ho_top3': A.topk_point(h, pp, 3),
                'ho_top3_chance': float((pv['sum'] / pv['count']).mean()),
                'ho_va': float(VA[('ho', b)][j]), **{f'ho_rho_{s}': float(VAc[('ho', b)][s][j]) for s in SUMS},
                'ho_mean_pearson': float(RP[('ho', b)][j]), 'ho_mean_spearman': float(RS[('ho', b)][j]),
                'ho_calib_bias_pct': float(e.mean()), 'ho_calib_mae_pct': float(np.abs(e).mean()),
                'ho_true_frac_pct': float(hfrac[b][vnon].mean() * 100), 'thr': float(thr[b][j])}

    def qstat(v):
        v = np.asarray(v, float)
        return {'mean': float(np.nanmean(v)), 'p95': float(np.nanpercentile(v, 95)), 'p50': float(np.nanpercentile(v, 50))}

    res = {'key': a.key, 'W': int(W), 'frames': int(n), 'sg_frames': int(sg.sum()), 'ho_frames': int(non.sum()),
           'sg_videos': int(vsg.sum()), 'ho_videos': int(vnon.sum()), 'n_eligible': int(el.sum()),
           'invalid_frames': invalid, 'prev_sg': prev_sg, 'prev_ho': prev_ho, 'n_shift': N_SHIFT, 'n_perm': N_PERM,
           'median_pos_frac_rate_matched': pos_frac, 'picks': {}}
    prefs = [P for P in PREF if P <= W] + ([W] if W not in PREF else [])  # any dictionary size: its full budget too
    # permutation null for va: permuted SG human summaries
    prng = np.random.default_rng(20261215)
    perm_sg = {b: {P: [] for P in prefs} for b in BEH}
    sgi = np.flatnonzero(vsg)
    for _ in range(N_PERM):
        pi = sgi[prng.permutation(len(sgi))]
        for b in BEH:
            HP = {s: HS[b][s].copy() for s in SUMS}
            for s in SUMS:
                HP[s][sgi] = HS[b][s][pi]
            v, _ = va_cols(NS[b], HP, vsg)
            v = np.where(el, v, -np.inf)
            for P in prefs:
                j = int(np.nanargmax(v[:P]))
                perm_sg[b][P].append((float(v[j]), float(VA[('ho', b)][j]), float(M('ap', 'ho', b)[j])))
    log(f'permutation null ({time.time() - t0:.0f}s)')
    for b in BEH:
        for P in prefs:
            for rule in ('ap', 'auc', 'va'):
                sel = M(rule, 'sg', b) if rule != 'va' else VA[('sg', b)]
                v = np.where(el[:P], np.nan_to_num(sel[:P], nan=-np.inf), -np.inf)
                j = int(np.argmax(v))
                d = report(j, b)
                if rule in ('ap', 'auc'):
                    nl = {'sg_max': [], 'ho_shifted': [], 'ho_real_ap': [], 'ho_real_auc': [], 'ho_real_va': []}
                    for s in range(1, N_SHIFT + 1):
                        vv = np.where(el[:P], np.nan_to_num(M(rule, 'sg', b, s)[:P], nan=-np.inf), -np.inf)
                        k = int(np.argmax(vv))
                        nl['sg_max'].append(vv[k])
                        nl['ho_shifted'].append(M(rule, 'ho', b, s)[k])
                        nl['ho_real_ap'].append(M('ap', 'ho', b)[k])
                        nl['ho_real_auc'].append(M('auc', 'ho', b)[k])
                        nl['ho_real_va'].append(VA[('ho', b)][k])
                    d['null_shift'] = {k: qstat(v_) for k, v_ in nl.items()}
                    d['null_shift']['ho_real_metric_frac_ge_pick'] = float(np.mean(np.array(
                        nl['ho_real_ap' if rule == 'ap' else 'ho_real_auc']) >= d[f'ho_{rule}']))
                else:
                    z = np.array(perm_sg[b][P])
                    d['null_perm'] = {'sg_max': qstat(z[:, 0]), 'ho_real_va': qstat(z[:, 1]), 'ho_real_ap': qstat(z[:, 2]),
                                      'ho_real_va_frac_ge_pick': float(np.mean(z[:, 1] >= d['ho_va']))}
                # reference: an eligible neuron drawn at random from the prefix
                d['random_eligible'] = {'ho_ap': float(np.nanmean(M('ap', 'ho', b)[:P][el[:P]])),
                                        'ho_auc': float(np.nanmean(M('auc', 'ho', b)[:P][el[:P]])),
                                        'ho_va': float(np.nanmean(VA[('ho', b)][:P][el[:P]]))}
                res['picks'][f'{rule}|{b}|{P}'] = d
                log(f'{rule} {b} p{P}: #{j} sg {sel[j]:.3f} ho_ap {d["ho_ap"]:.3f} ho_auc {d["ho_auc"]:.3f} '
                    f'ho_va {d["ho_va"]:.3f}')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'{a.key}.json').write_text(json.dumps(res, indent=1, default=float))
    arr = {'fire': fire, 'eligible': el, 'video_obs': vobs.astype(str), 'video_sg': vsg, 'video_ho': vnon}
    for b in BEH:
        arr[f'thr_{b}'] = thr[b]
        for nm in ('sg', 'ho'):
            arr[f'{nm}_ap_{b}'] = M('ap', nm, b)
            arr[f'{nm}_auc_{b}'] = M('auc', nm, b)
            arr[f'{nm}_va_{b}'] = VA[(nm, b)]
            arr[f'{nm}_meanpearson_{b}'] = RP[(nm, b)]
            for s in SUMS:
                arr[f'{nm}_rho_{s}_{b}'] = VAc[(nm, b)][s]
    np.savez(OUT / f'{a.key}_neurons.npz', **arr)
    log(f'{a.key}: done ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
