"""
ECI v2.12t: local temporal context at readout vs independent frames (pre-registration scripts/eci/v2/v212t_prereg.md).
Same PREDk16 budget-512 codes and the SAME frozen v2.12 picks; only the readout of the picked neuron's frame code changes:
  R0 raw code | R1 centred mean5 | R2 causal EMA (a chosen on the selection half) | R3 hysteresis (r, m chosen on the
  selection half) | R4 centred median5 (reported) | H v2.12 HMM P(on) (reported). R* = best of R1-R3 by selection-half event F1.
Steps:
  run    --dom D   (CPU) 3 seeds of one benchmark + paired video bootstrap -> OUT/<D>.json (+ <D>_handcheck.json); fails loudly
                   if R0 / H do not reproduce the stored v2.12 numbers exactly
  report           (CPU) OUT/tables.md, OUT/summary.json (benchmark-equal deltas vs R0, 95% CIs, the pre-registered verdict)
"""
import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v210_bench as BB  # noqa: E402
import v212_bench as VB  # noqa: E402

OUT = VB.REPO / 'results/vision/eci_v2_12t'
log = BB.log
FPS, TOL_FR = VB.FPS, 0.5 * VB.FPS          # event tolerance +-0.5 s = 2.5 frames
EMA_A = (0.5, 0.7, 0.85)
HYS_R, HYS_M = (0.25, 0.5, 0.75), (1, 2, 3)
RDS = ('R0', 'R1', 'R2', 'R3', 'R4', 'H', 'Rstar')
CMP = ('R1', 'R2', 'R3', 'R4', 'H', 'Rstar')
B_BOOT, BOOT_SEED = 1000, 2120


# ---------------------------------------------------------------------------------------------- readouts
@njit(cache=True)
def ema(x, starts, a):
    """causal s_t = a s_{t-1} + (1 - a) x_t, restarted at each video start with s_0 = x_0."""
    out = np.empty_like(x)
    for i in range(len(starts) - 1):
        a0 = starts[i]
        out[a0] = x[a0]
        for t in range(a0 + 1, starts[i + 1]):
            out[t] = a * out[t - 1] + (1 - a) * x[t]
    return out


@njit(cache=True)
def median5(x, starts):
    """centred median over 5 frames, truncated at the video ends."""
    out = np.empty_like(x)
    for i in range(len(starts) - 1):
        a0, a1 = starts[i], starts[i + 1]
        for t in range(a0, a1):
            out[t] = np.median(x[max(a0, t - 2):min(a1, t + 3)])
    return out


@njit(cache=True)
def hysteresis(x, starts, hi, lo, m):
    """on when x > hi, stays on while x > lo (off at the first x <= lo); then on-runs shorter than m frames removed."""
    on = np.zeros(len(x), np.bool_)
    for i in range(len(starts) - 1):
        a0, a1 = starts[i], starts[i + 1]
        st = False
        for t in range(a0, a1):
            st = x[t] > lo if st else x[t] > hi
            on[t] = st
        t = a0
        while t < a1:
            if on[t]:
                e = t
                while e < a1 and on[e]:
                    e += 1
                if e - t < m:
                    on[t:e] = False
                t = e
            else:
                t += 1
    return on


def rate_th(s, sel, p):
    """Amendment 2 threshold: max(selection-half (1 - p) quantile, 0)."""
    cs = s[sel]
    q = float(np.quantile(cs, 1 - p)) if p > 0 else float(np.max(cs))
    return max(q, 0.0)


def readout(xf, spec, st_all, valid, sel, p):
    """xf (rows,) float64 code of one neuron over all code rows (for H: its P(on)); spec ('R0',) / ('R1',) / ('R2', a) /
    ('R3', r, m) / ('R4',) / ('H',) -> (score on scored rows, on (bool) on scored rows, threshold)."""
    k = spec[0]
    if k == 'R3':
        c = xf[valid]
        th = rate_th(c, sel, p)
        on = hysteresis(xf, st_all, th, spec[1] * th, spec[2])[valid]
        return on + c / (1.0 + c.max()), on, th
    if k in ('R0', 'H'):
        s = xf
    elif k == 'R1':
        s = VB.pool(xf.astype(np.float32)[:, None], st_all, 'mean5')[:, 0].astype(np.float64)
    elif k == 'R2':
        s = ema(xf, st_all, spec[1])
    elif k == 'R4':
        s = median5(xf, st_all)
    else:
        raise ValueError(spec)
    s = s[valid]
    th = rate_th(s, sel, p)
    return s, s > th, th


# ---------------------------------------------------------------------------------------------- events
def runs(on):
    d = np.diff(np.r_[0, on.astype(np.int8), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def match(ps, pe, hs, he, tol=TOL_FR):
    """one-to-one greedy: human bouts in time order each take the earliest unmatched compatible predicted event;
    compatible = ps < he + tol and pe > hs - tol (frames, end exclusive) -> (TP, FP, FN)."""
    lo = np.searchsorted(pe, hs - tol, side='right')
    hi = np.searchsorted(ps, he + tol, side='left')
    tp, nxt = 0, 0
    for i in range(len(hs)):
        c = max(nxt, lo[i])
        if c < hi[i]:
            tp += 1
            nxt = c + 1
    return tp, len(ps) - tp, len(hs) - tp


def event_counts(on, y, groups):
    """per video (TP, FP, FN) -> (videos, 3) int."""
    out = np.zeros((len(groups), 3), np.int64)
    for i, r in enumerate(groups):
        out[i] = match(*runs(on[r]), *runs(y[r]))
    return out


def f1(C, w=None):
    s = C.sum(0) if w is None else (C * w[:, None]).sum(0)
    d = 2 * s[0] + s[1] + s[2]
    return float(2 * s[0] / d) if d > 0 else float('nan')


# ---------------------------------------------------------------------------------------------- VA2 from per-video summaries
def _spear(a, b):
    from scipy.stats import rankdata
    ra, rb = rankdata(a), rankdata(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def va2_from(N, Hm, w=None, fast=False):
    """= v212_bench.va2_direction's VA2 given the per-video neuron / human summaries; w: bootstrap video counts (each video
    repeated w times). fast: rank + Pearson instead of scipy.spearmanr (same value up to rounding; bootstrap only)."""
    from scipy.stats import spearmanr
    nv = len(N) if w is None else int(w.sum())
    ev = (N[:, 1] > 0) | (Hm[:, 1] > 0)
    vals = []
    for j, k in enumerate(VB.SUMM):
        ok = np.isfinite(N[:, j]) & np.isfinite(Hm[:, j])
        if k == 'latency_s':
            ok &= ev
        idx = np.flatnonzero(ok)
        if w is not None:
            idx = np.repeat(idx, w[idx])
        a, b = N[idx, j], Hm[idx, j]
        if len(idx) >= VB.MIN_VID and np.ptp(a) > 0 and np.ptp(b) > 0:
            vals.append(_spear(a, b) if fast else float(spearmanr(a, b)[0]))
    return float(np.mean(vals)) if vals and nv >= VB.MIN_VID else float('nan')


def summaries(on, groups):
    return np.array([VB.video_summary(on[r]) for r in groups])


def bias_mae(N, Hm):
    ev = (N[:, 1] > 0) | (Hm[:, 1] > 0)
    out = {}
    for j, k in enumerate(VB.SUMM):
        ok = np.isfinite(N[:, j]) & np.isfinite(Hm[:, j])
        if k == 'latency_s':
            ok &= ev
        d = N[ok, j] - Hm[ok, j]
        out[f'bias_{k}'] = float(d.mean()) if ok.any() else float('nan')
        out[f'mae_{k}'] = float(np.abs(d).mean()) if ok.any() else float('nan')
    return out


# ---------------------------------------------------------------------------------------------- one direction
def same(a, b):
    return a == b or (isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b))


def direction(ctx, b, bi, di, pick, y, sc_b, va_b):
    import analysis as AN
    sn, h, qa, qn = pick
    raw0, pon0, st_all, valid, vcode, nvid, H, nfg, elig, starts = (ctx[k] for k in ('raw0', 'pon0', 'st_all', 'valid', 'vcode', 'nvid', 'H', 'nfg', 'elig', 'starts'))
    sel, held = np.flatnonzero(H[sn] == h), np.flatnonzero(H[sn] == 1 - h)
    Hd = VB.Held(y, vcode, sel, held, nfg)
    Hs = VB.Held(y, vcode, held, sel, None)            # its groups = the selection-half videos
    p = Hd.p
    col = lambda j, rd: (pon0 if rd == 'H' else raw0)[:, j].astype(np.float64)  # noqa: E731
    # --- parameter / readout choice on the SELECTION half (AP pick qn), event F1
    xq = col(qn, 'R0')
    sel_f1 = {}
    for spec in [('R1',)] + [('R2', a) for a in EMA_A] + [('R3', r, m) for r in HYS_R for m in HYS_M]:
        sel_f1[spec] = f1(event_counts(readout(xq, spec, st_all, valid, sel, p)[1], y, Hs.groups))
    best = lambda specs: max(specs, key=lambda s: (np.nan_to_num(sel_f1[s], nan=-1.0), -specs.index(s)))  # noqa: E731
    r2 = best([s for s in sel_f1 if s[0] == 'R2'])
    r3 = best([s for s in sel_f1 if s[0] == 'R3'])
    rs = best([('R1',), r2, r3])
    specs = {'R0': ('R0',), 'R1': ('R1',), 'R2': r2, 'R3': r3, 'R4': ('R4',), 'H': ('H',), 'Rstar': rs}
    # --- held-out metrics per readout
    rows_h = held.astype(np.int64)
    _, st_h = AN.sub_starts(H[sn] == 1 - h, starts)
    pi = float(y[held].mean())
    pool_ = elig[elig != qn]
    nul = np.random.default_rng([212, bi, di]).choice(pool_, min(VB.N_NULL, len(pool_)), replace=False)
    vids = np.array([vcode[r[0]] for r in Hd.groups])
    res = {'pick': [sn, int(h), int(qa), int(qn)], 'specs': {k: list(v) for k, v in specs.items()}, 'sel_f1': {'|'.join(map(str, k)): v for k, v in sel_f1.items()},
           'vids': vids.tolist(), 'Hm': Hd.Hm.tolist(), 'pi_held': pi, 'rd': {}}
    cache = {}
    for rd, spec in specs.items():
        key = tuple(spec)
        if key in cache:
            res['rd'][rd] = cache[key]
            continue
        base = 'H' if rd == 'H' else 'R0'
        sq, on, th = readout(col(qn, base), spec, st_all, valid, sel, p)
        sa = readout(col(qa, base), spec, st_all, valid, sel, p)[0]
        M = AN.metrics_cols(np.asfortranarray(np.column_stack([sa, sq]).astype(np.float32)), rows_h, y[held], st_h, vcode[held], nvid)[0]
        C = event_counts(on, y, Hd.groups)
        N = summaries(on, Hd.groups)
        nv = [va2_from(summaries(readout(col(j, base), spec, st_all, valid, sel, p)[1], Hd.groups), Hd.Hm) for j in nul]
        null = float(np.nanmean(nv)) if np.isfinite(nv).any() else float('nan')
        va2 = va2_from(N, Hd.Hm)
        r = {'AUROC': float(M[0, 2]), 'AP': float(M[1, 1]) * (1 - pi) + pi, 'top3vid': BB.top3_video(sq, y, vcode, held)[0],
             'F1': f1(C), 'VA2': va2, 'null_VA2_mean': null, 'VA2_excess': va2 - null, 'threshold': th,
             'target_rate': p, 'achieved_rate': float(on[sel].mean()), 'C': C.tolist(), 'N': N.tolist(), **bias_mae(N, Hd.Hm)}
        cache[key] = res['rd'][rd] = r
    # --- reproduction of the stored v2.12 numbers (exact)
    r0, rh, va = res['rd']['R0'], res['rd']['H'], va_b['per_dir'][di]
    chk = {'top3vid': (r0['top3vid'], sc_b['per_dir']['top3vid'][di]), 'VA2': (r0['VA2'], va['VA2']),
           'null_VA2_mean': (r0['null_VA2_mean'], va['null_VA2_mean']), 'threshold': (r0['threshold'], va['threshold']),
           'H_AUROC': (rh['AUROC'], sc_b['per_dir']['AUROC'][di]), 'H_AP': (rh['AP'], sc_b['per_dir']['AP'][di]),
           'pick': (int(qn), int(va['pick']))}
    res['repro_bad'] = {k: v for k, v in chk.items() if not same(*v)}
    return res, Hd


def handcheck(ctx, res, Hd, y):
    """first held-out video of this direction: frame-level R0 code, labels, events, matches, top-3 frames."""
    qn, r = res['pick'][3], Hd.groups[0]
    c = ctx['raw0'][:, qn].astype(np.float64)[ctx['valid']][r]
    th = res['rd']['R0']['threshold']
    on = c > th
    top = np.lexsort((r, -c))[:3]
    out = {'pick': res['pick'], 'video_rows': [int(r[0]), int(r[-1])], 'threshold': th, 'code': c.tolist(), 'labels': y[r].astype(int).tolist(),
           'pred_events': [list(map(int, z)) for z in zip(*runs(on))], 'human_bouts': [list(map(int, z)) for z in zip(*runs(y[r]))],
           'TP_FP_FN': list(match(*runs(on), *runs(y[r]))), 'top3_frames': top.tolist(), 'top3_labels': y[r][top].astype(int).tolist(),
           'stored_C_video0': res['rd']['R0']['C'][0]}
    out['Rstar'] = res['specs']['Rstar']
    return out


# ---------------------------------------------------------------------------------------------- aggregation + bootstrap
def agg(vals):
    """vals {(seed, b): array (directions, ...)} -> mean over directions, then over (seed, b) (nan-skipping, as v2.12)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean([np.nanmean(np.asarray(v, float), axis=0) for v in vals.values()], axis=0)


def boot_values(r, Hm, Wd):
    """B replicate values of event F1 / VA2 / VA2_excess of one readout on one direction; Wd (B, held videos) counts."""
    S = Wd @ np.array(r['C'], np.float64)
    den = 2 * S[:, 0] + S[:, 1] + S[:, 2]
    with np.errstate(invalid='ignore', divide='ignore'):
        F = np.where(den > 0, 2 * S[:, 0] / den, np.nan)
    N = np.array(r['N'], np.float64)
    V = np.array([va2_from(N, Hm, w, fast=True) for w in Wd])
    return {'F1': F, 'VA2': V, 'VA2_excess': V - r['null_VA2_mean']}


def boot(D, nvid):
    """D {(seed, b): [direction results]} -> {readout|metric: point delta vs R0, B replicate deltas, per seed}. The same video
    counts (resampling every video of the benchmark with replacement) are used for every seed / behaviour / direction / readout."""
    W = np.random.default_rng(BOOT_SEED).multinomial(nvid, np.full(nvid, 1.0 / nvid), size=B_BOOT)
    pt, rep = {}, {}
    for k, dl in D.items():
        for d in dl:
            Hm, Wd, memo = np.array(d['Hm'], np.float64), W[:, d['vids']], {}
            for rd in ('R0',) + CMP:
                r = d['rd'][rd]
                if id(r) not in memo:
                    memo[id(r)] = boot_values(r, Hm, Wd)
            r0 = d['rd']['R0']
            for rd in CMP:
                r = d['rd'][rd]
                for m in ('F1', 'VA2', 'VA2_excess'):
                    pt.setdefault((rd, m), {}).setdefault(k, []).append(r[m] - r0[m])
                    rep.setdefault((rd, m), {}).setdefault(k, []).append(memo[id(r)][m] - memo[id(r0)][m])
    seeds = sorted({k[0] for k in D})
    out = {}
    for (rd, m), P in pt.items():
        Rp = rep[(rd, m)]
        out[f'{rd}|{m}'] = {'point': float(agg(P)), 'reps': agg(Rp).tolist(),
                            'seed': {str(s): {'point': float(agg({k: v for k, v in P.items() if k[0] == s})),
                                              'reps': agg({k: v for k, v in Rp.items() if k[0] == s}).tolist()} for s in seeds}}
    return out


# ---------------------------------------------------------------------------------------------- run one benchmark
def hmm_all(raw0, st_all):
    from multiprocessing import get_context
    from src.eci.v2 import hmm as HM
    import v20 as V20
    Xt = np.ascontiguousarray(raw0.T)
    V20._G.update(Xc=Xt, sc=st_all)
    with get_context('fork').Pool(int(os.environ.get('SLURM_CPUS_PER_TASK', 8))) as pl:
        prm = [None] * raw0.shape[1]
        for j, p in pl.imap_unordered(V20._fit_one, range(raw0.shape[1]), chunksize=16):
            prm[j] = p
    pon = np.zeros_like(raw0)
    for j in range(raw0.shape[1]):
        pon[:, j] = HM.apply(Xt[j], st_all, prm[j])[0]
    return pon


def cmd_run(a):
    import analysis as AN
    dom = a.dom
    R = pd.read_parquet(BB.BEE / dom / 'codes' / 'rows.parquet')
    E, valid, labs, H = BB.frame_table(dom, R)
    vcode = pd.factorize(E.obs.values)[0].astype(np.int64)
    ctx = {'st_all': BB.starts_of(R.obs.values), 'valid': valid, 'vcode': vcode, 'nvid': int(vcode.max()) + 1, 'H': H,
           'nfg': VB.nfg_rows(dom)[valid], 'starts': BB.starts_of(E.obs.values)}
    OUT.mkdir(parents=True, exist_ok=True)
    D, bad, hc = {}, {}, {}
    for s in VB.SEEDS:
        k = f'PREDk16_s{s}'
        t0 = time.time()
        ctx['raw0'] = VB.read_codes(VB.code512_path(dom, k), VB.CAP512)
        assert len(ctx['raw0']) == len(R)
        ctx['pon0'] = hmm_all(ctx['raw0'], ctx['st_all'])
        ctx['elig'] = np.flatnonzero((ctx['raw0'][valid] > 0).mean(0) >= AN.ELIG)
        log(f'{dom} {k}: codes + HMM ({time.time() - t0:.0f}s)')
        sc, va = VB.score512_of(dom, k, 'none'), json.loads((VB.OUT / 'bench' / f'{dom}_va2_512_{k}__none.json').read_text())
        for bi, b in enumerate(labs):
            y = E[b].values.astype(bool)
            D[(s, b)] = []
            for di, pk in enumerate(sc['pon'][b]['picks']):
                r, Hd = direction(ctx, b, bi, di, tuple(pk), y, sc['pon'][b], va['beh'][b])
                D[(s, b)].append(r)
                if r['repro_bad']:
                    bad[f'{k}|{b}|{di}'] = r['repro_bad']
                if not hc:
                    hc = handcheck(ctx, r, Hd, y)
            log(f'{dom} {k} {b}: ' + ', '.join(f'{rd} F1 {np.nanmean([d["rd"][rd]["F1"] for d in D[(s, b)]]):.3f} VA2x {np.nanmean([d["rd"][rd]["VA2_excess"] for d in D[(s, b)]]):.3f}'
                                               for rd in RDS) + f' ({time.time() - t0:.0f}s)')
        del ctx['raw0'], ctx['pon0']
    (OUT / f'{dom}_handcheck.json').write_text(json.dumps(hc, default=float))
    res = {'dom': dom, 'labels': labs, 'n_videos': ctx['nvid'], 'repro_bad': bad, 'dirs': {f'{s}|{b}': v for (s, b), v in D.items()}}
    finalize(dom, res, D)


H_TOL = 1e-6  # Amendment 1 of v212t_prereg.md: H (HMM) reproduction tolerance; R0 stays exact


def real_bad(bad):
    """mismatches that still fail under Amendment 1: any non-H entry, or an H entry with |difference| > H_TOL."""
    out = {}
    for k, v in bad.items():
        f = {m: ab for m, ab in v.items() if not (m.startswith('H_') and abs(ab[0] - ab[1]) <= H_TOL)}
        if f:
            out[k] = f
    return out


def finalize(dom, res, D):
    """reproduction verdict (Amendment 1 tolerance for H) -> bootstrap + point aggregates -> OUT/<dom>.json; fails loudly."""
    bad = real_bad(res['repro_bad'])
    hd = [abs(a - b) for v in res['repro_bad'].values() for m, (a, b) in v.items() if m.startswith('H_')]
    res['repro_h_within_tol'] = {'n_entries': len(hd), 'max_abs_diff': max(hd, default=0.0), 'tol': H_TOL}
    log(f'R0 / H REPRODUCTION {dom}: {"PASS" if not bad else "FAIL"} ({len(bad)} failing directions; {len(hd)} H entries within tolerance '
        f'{H_TOL}, max diff {max(hd, default=0.0):.2e}) {list(bad.items())[:5]}')
    if bad:
        (OUT / f'{dom}.FAILED.json').write_text(json.dumps(res, default=float))
        raise SystemExit('R0 / H REPRODUCTION FAILED')
    t0 = time.time()
    res['boot'] = boot(D, res['n_videos'])
    res['point'] = {rd: {m: float(agg({kk: [d['rd'][rd][m] for d in v] for kk, v in D.items()})) for m in ('AUROC', 'AP', 'top3vid', 'F1', 'VA2', 'VA2_excess', 'achieved_rate', 'target_rate')
                         + tuple(f'{x}_{q}' for x in ('bias', 'mae') for q in VB.SUMM)} for rd in RDS}
    log(f'{dom}: bootstrap ({time.time() - t0:.0f}s)')
    (OUT / f'{dom}.json').write_text(json.dumps(res, default=float))


def cmd_finish(a):
    """salvage: per-direction results saved in OUT/<dom>.FAILED.json by `run` -> finalize (no rescoring)."""
    res = json.loads((OUT / f'{a.dom}.FAILED.json').read_text())
    D = {(int(k.split('|')[0]), k.split('|', 1)[1]): v for k, v in res['dirs'].items()}
    finalize(a.dom, res, D)


# ---------------------------------------------------------------------------------------------- report
def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if len(x) else [float('nan')] * 2


# ---------------------------------------------------------------------------------------------- SECONDARY robustness (added after the
# CalMS21 bootstrap CIs came out off-centre; requested by the coordinator 2026-12-15, before the MABe22 / CRIM13 results; not
# part of the pre-registered verdict)
N_PERM, PERM_SEED = 10000, 2121


def per_video_f1_delta(dirs, rd='Rstar'):
    """event F1 per held-out video (TP / FP / FN of that video) -> {video: mean over (seed, behaviour, direction) of
    F1(rd) - F1(R0)}, over the directions where both are defined for that video."""
    acc = {}
    for dl in dirs.values():
        for d in dl:
            a, b = np.array(d['rd'][rd]['C'], float), np.array(d['rd']['R0']['C'], float)
            with np.errstate(invalid='ignore', divide='ignore'):
                fa = 2 * a[:, 0] / (2 * a[:, 0] + a[:, 1] + a[:, 2])
                fb = 2 * b[:, 0] / (2 * b[:, 0] + b[:, 1] + b[:, 2])
            for v, x in zip(d['vids'], fa - fb):
                if np.isfinite(x):
                    acc.setdefault(v, []).append(x)
    return {v: float(np.mean(x)) for v, x in acc.items()}


def sign_flip(deltas):
    """deltas: list over benchmarks of per-video arrays. Statistic = benchmark-equal mean of the per-video mean; each video's
    sign flipped independently -> (statistic, two-sided p)."""
    rng = np.random.default_rng(PERM_SEED)
    t = float(np.mean([x.mean() for x in deltas]))
    perm = np.mean([(rng.choice((-1.0, 1.0), size=(N_PERM, len(x))) * x).mean(1) for x in deltas], axis=0)
    return t, float((1 + np.sum(np.abs(perm) >= abs(t))) / (1 + N_PERM))


def jackknife_va2x(dirs, rd='Rstar'):
    """leave-one-video-out jackknife of the benchmark mean delta VA2_excess (rd - R0; null means held fixed, fast Spearman)
    -> (full-sample value, jackknife SE, number of videos)."""
    full, loo = {}, {}
    for k, dl in dirs.items():
        for i, d in enumerate(dl):
            Hm, nv = np.array(d['Hm'], float), len(d['vids'])
            r, r0 = d['rd'][rd], d['rd']['R0']
            N, N0 = np.array(r['N'], float), np.array(r0['N'], float)
            val = lambda w: (va2_from(N, Hm, w, True) - r['null_VA2_mean']) - (va2_from(N0, Hm, w, True) - r0['null_VA2_mean'])  # noqa: E731
            full[(k, i)] = val(np.ones(nv, np.int64))
            for j, v in enumerate(d['vids']):
                w = np.ones(nv, np.int64)
                w[j] = 0
                loo.setdefault(v, {})[(k, i)] = val(w)
    keys = {k: len(dl) for k, dl in dirs.items()}
    theta = lambda rep: float(agg({k: [rep.get((k, i), full[(k, i)]) for i in range(n)] for k, n in keys.items()}))  # noqa: E731
    th = np.array([theta(rep) for rep in loo.values()])
    n = len(th)
    return theta({}), float(np.sqrt((n - 1) / n * np.sum((th - th.mean()) ** 2))), n


def secondary(J):
    """-> markdown lines + dict: sign-flip permutation test and fraction of videos R* > R0 for per-video event F1;
    leave-one-video-out jackknife 95% CI for VA2_excess (not defined per video)."""
    L = ['', '## SECONDARY robustness check (added after the CalMS21 bootstrap CIs came out off-centre; NOT the pre-registered verdict)', '',
         '- Event F1, per video: F1 of each held-out video from its own TP / FP / FN, delta R* - R0 averaged over seeds, behaviours and '
         f'directions per video; paired sign-flip permutation test over videos ({N_PERM} flips, benchmark-equal mean of video means).',
         '- VA2_excess is a Spearman correlation across videos, so it has no per-video value: leave-one-video-out jackknife, 95% CI = '
         'value +- 1.96 SE (benchmark-equal SE = sqrt(sum of SE^2) / number of benchmarks).', '',
         '| benchmark | videos (F1) | mean per-video d event F1 | fraction of videos R* > R0 (ties) | sign-flip p | d VA2_excess (jackknife) [95% CI] |',
         '|---|---|---|---|---|---|']
    S, dl_all, jk = {}, [], []
    for d in J:
        pv = per_video_f1_delta(J[d]['dirs'])
        x = np.array(list(pv.values()))
        t, p = sign_flip([x])
        v, se, n = jackknife_va2x(J[d]['dirs'])
        S[d] = {'n_videos_f1': len(x), 'mean_dF1': t, 'frac_better': float((x > 0).mean()), 'frac_tie': float((x == 0).mean()), 'p_signflip': p,
                'dVA2x_jk': v, 'dVA2x_se': se, 'n_videos_jk': n}
        dl_all.append(x)
        jk.append((v, se))
        L.append(f'| {BB.NAME[d]} | {len(x)} | {t:+.3f} | {S[d]["frac_better"]:.3f} ({S[d]["frac_tie"]:.3f}) | {p:.4f} | {v:+.3f} [{v - 1.96 * se:+.3f}, {v + 1.96 * se:+.3f}] |')
    if len(J) > 1:
        t, p = sign_flip(dl_all)
        v = float(np.mean([a for a, _ in jk]))
        se = float(np.sqrt(np.sum([b ** 2 for _, b in jk])) / len(jk))
        fb = float(np.mean([(x > 0).mean() for x in dl_all]))
        S['benchmark_equal'] = {'mean_dF1': t, 'p_signflip': p, 'frac_better': fb, 'dVA2x_jk': v, 'dVA2x_se': se}
        L.append(f'| benchmark-equal | - | {t:+.3f} | {fb:.3f} | {p:.4f} | {v:+.3f} [{v - 1.96 * se:+.3f}, {v + 1.96 * se:+.3f}] |')
    return L, S


def cmd_report(a):
    J = {d: json.loads((OUT / f'{d}.json').read_text()) for d in BB.BENCH if (OUT / f'{d}.json').exists()}
    miss = [d for d in BB.BENCH if d not in J]
    L = ['# ECI v2.12t: temporal readout vs independent frames (pre-registration scripts/eci/v2/v212t_prereg.md)', '']
    if miss:
        L += [f'INCOMPLETE - missing benchmarks: {miss}', '']
    pdel = lambda rd, m, d: J[d]['point'][rd][m] - J[d]['point']['R0'][m]  # noqa: E731
    S = {'missing': miss, 'rows': {}}
    L += ['## Main table: benchmark-equal mean delta vs R0 (held-out halves; 95% paired video-bootstrap CI for F1, VA2, VA2_excess)', '',
          '| readout | dAUROC | dAP | dtop3/video | d event F1 [CI] | dVA2 [CI] | dVA2_excess [CI] |', '|---|---|---|---|---|---|---|']
    for rd in CMP:
        row = {m: float(np.mean([pdel(rd, m, d) for d in J])) for m in ('AUROC', 'AP', 'top3vid')}
        cell = []
        for m in ('F1', 'VA2', 'VA2_excess'):
            reps = np.mean([J[d]['boot'][f'{rd}|{m}']['reps'] for d in J], axis=0)
            row[m] = float(np.mean([J[d]['boot'][f'{rd}|{m}']['point'] for d in J]))
            row[f'{m}_ci'] = ci(reps)
            cell.append(f'{row[m]:+.3f} [{row[f"{m}_ci"][0]:+.3f}, {row[f"{m}_ci"][1]:+.3f}]')
        S['rows'][rd] = row
        L.append(f'| {rd} | {row["AUROC"]:+.4f} | {row["AP"]:+.4f} | {row["top3vid"]:+.4f} | ' + ' | '.join(cell) + ' |')
    r = S['rows']['Rstar']
    win = (r['F1_ci'][0] > 0 or r['VA2_excess_ci'][0] > 0) and r['AP'] >= -0.01 and not miss
    S['verdict'] = 'WIN' if win else ('INCOMPLETE' if miss else 'NO WIN')
    L += ['', f'**Verdict (pre-registered rule, R* vs R0): {S["verdict"]}** - event F1 CI lower {r["F1_ci"][0]:+.4f}, VA2_excess CI lower '
          f'{r["VA2_excess_ci"][0]:+.4f}, dAP {r["AP"]:+.4f} (needs >= -0.01).', '']
    L += ['## Absolute values per benchmark (mean over seeds, behaviours, directions)', '',
          '| benchmark | readout | AUROC | AP | top3/video | event F1 | VA2 | VA2_excess | achieved/target rate |', '|---|---|---|---|---|---|---|---|---|']
    for d in J:
        for rd in RDS:
            q = J[d]['point'][rd]
            L.append(f'| {BB.NAME[d]} | {rd} | {q["AUROC"]:.4f} | {q["AP"]:.4f} | {q["top3vid"]:.4f} | {q["F1"]:.4f} | {q["VA2"]:.4f} | {q["VA2_excess"]:.4f} | '
                     f'{q["achieved_rate"]:.4f}/{q["target_rate"]:.4f} |')
    L += ['', '## Delta vs R0 per benchmark and per seed (event F1, VA2_excess; 95% CI)', '', '| benchmark | readout | seed | d event F1 [CI] | dVA2_excess [CI] | dAP |', '|---|---|---|---|---|---|']
    for d in J:
        for rd in CMP:
            for sd in ['all'] + sorted(J[d]['boot'][f'{rd}|F1']['seed']):
                cells = []
                for m in ('F1', 'VA2_excess'):
                    z = J[d]['boot'][f'{rd}|{m}']
                    z = z if sd == 'all' else z['seed'][sd]
                    c = ci(z['reps'])
                    cells.append(f'{z["point"]:+.3f} [{c[0]:+.3f}, {c[1]:+.3f}]')
                dap = pdel(rd, 'AP', d) if sd == 'all' else float('nan')
                L.append(f'| {BB.NAME[d]} | {rd} | {sd} | {cells[0]} | {cells[1]} | {dap:+.4f} |')
    L += ['', '## Per-video bias / MAE of the 4 summaries (neuron - human; held-out videos)', '',
          '| benchmark | readout | ' + ' | '.join(f'bias/MAE {q}' for q in VB.SUMM) + ' |', '|---|---|' + '---|' * len(VB.SUMM)]
    for d in J:
        for rd in RDS:
            q = J[d]['point'][rd]
            L.append(f'| {BB.NAME[d]} | {rd} | ' + ' | '.join(f'{q["bias_" + s]:+.3f}/{q["mae_" + s]:.3f}' for s in VB.SUMM) + ' |')
    L += ['', '## Readout chosen as R* on the selection half (count of directions)', '']
    for d in J:
        cnt = {}
        for dl in J[d]['dirs'].values():
            for x in dl:
                kk = '|'.join(map(str, x['specs']['Rstar']))
                cnt[kk] = cnt.get(kk, 0) + 1
        L.append(f'- {BB.NAME[d]}: ' + ', '.join(f'{k} {v}' for k, v in sorted(cnt.items(), key=lambda t: -t[1])))
    L2, S['secondary'] = secondary(J)
    L += L2
    (OUT / 'tables.md').write_text('\n'.join(L) + '\n')
    (OUT / 'summary.json').write_text(json.dumps(S, indent=1, default=float))
    print('\n'.join(L[:16]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('step', choices=('run', 'finish', 'report'))
    p.add_argument('--dom', default='cal', choices=BB.BENCH)
    a = p.parse_args()
    {'run': cmd_run, 'finish': cmd_finish, 'report': cmd_report}[a.step](a)


if __name__ == '__main__':
    main()
