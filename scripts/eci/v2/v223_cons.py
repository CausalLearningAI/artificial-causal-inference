"""
ECI v2.23 consistency (scripts/eci/v2/v223_cons_prereg.md), compute stage for one SPEC. CPU only.

Per search (contrast x readout x budget) of the do-pilot page, on the v2.20 per-video caches (v221_null helpers):
  round-1 NES statistics of every neuron (t, p, Bonferroni level), the NES page picks (validated against the v2.22 rules
  rows), selection frequencies over 100 half-subsamples and 100 bootstrap resamples (picks with R1 + R2 applied).
Per neuron: per-video Pearson r(mean activation, bout rate) over all videos (window full).
Frame-code correlation of the first 256 latents (200,000-frame sample).
Null: 20 exchangeable null pages (one permutation / sign flip per contrast, shared across readouts mean+bouts and both
budgets): NES picks (R1 + R2), round-1 t / p / level, half-subsample and bootstrap frequencies (50 each).

  python v223_cons.py --spec v2f_mice --out results/vision/eci_v223_consistency/raw --workers 16
"""
import argparse
import json
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v221_null as N  # noqa: E402

RV = N.RV
BEE = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes')
PREFIXES = (128, 256)
READOUTS = ('mean', 'bouts', 'latency')
NULL_READOUTS = ('mean', 'bouts')
B_SUB, B_BOOT, B_SUB_NULL, N_NULL = 100, 100, 50, 20
ACT_MIN = 0.01
ELIG = None


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def round1(an_family, X):
    """X = (Za, Zb) for A, (Z, T) for B -> cols, t, p, level (NES round 1: tested = active & non-constant)."""
    from eci.nes import active_neurons
    if an_family == 'A':
        Za, Zb = X
        D = Zb - Za
        keep = active_neurons(np.vstack([Za, Zb])) & (D.std(0) > 1e-8)
        cols = np.flatnonzero(keep)
        t = N.one_sample_t(D[:, cols])
        p = 2 * stats.t.sf(np.abs(t), len(D) - 1)
    else:
        Z, T = X
        keep = active_neurons(Z)
        cols = np.flatnonzero(keep)
        z1, z0 = Z[T == 1][:, cols], Z[T == 0][:, cols]
        n1, n0 = len(z1), len(z0)
        v1, v0 = z1.var(0, ddof=1) / n1, z0.var(0, ddof=1) / n0
        se = np.sqrt(v1 + v0)
        with np.errstate(divide='ignore', invalid='ignore'):
            t = np.where(se > 0, (z1.mean(0) - z0.mean(0)) / se, 0.0)
            df = np.where(se > 0, (v1 + v0) ** 2 / (v1 ** 2 / (n1 - 1) + v0 ** 2 / (n0 - 1)), 1.0)
        p = 2 * stats.t.sf(np.abs(t), df)
    lev = 0.05 / max(len(cols), 1)
    return cols, t, p, lev


def full_vec(m, cols, v, fill=np.nan):
    o = np.full(m, fill)
    o[cols] = v
    return o


def nes(an_family, X):
    """NES page picks (select p) -> (all picks, picks passing R1 + R2)."""
    from eci.nes import paired_effect_search, neural_effect_search
    if an_family == 'A':
        r = paired_effect_search(X[0], X[1], select='p')
    else:
        r = neural_effect_search(X[0], X[1], select='p')
    sel = [int(j) for j in r['selected']]
    if not sel:
        return sel, []
    cols, t, p, lev = round1(an_family, X)
    pj = dict(zip(cols.tolist(), p.tolist()))
    ok = [j for j in sel if ELIG[j] and pj.get(j, 1.0) <= lev]
    return sel, ok


def resample(an_family, X, rng, half):
    if an_family == 'A':
        n = len(X[0])
        i = rng.choice(n, n // 2, replace=False) if half else rng.choice(n, n, replace=True)
        return X[0][i], X[1][i]
    Z, T = X
    ii = []
    for a in (0, 1):
        w = np.flatnonzero(T == a)
        ii.append(rng.choice(w, len(w) // 2, replace=False) if half else rng.choice(w, len(w), replace=True))
    i = np.concatenate(ii)
    return Z[i], T[i]


def get_data(aid, readout, prefix):
    an = N.G['D'].analysis(aid)
    if an.family == 'A':
        _, Za, Zb = N.data_a(aid, readout, prefix)
        return 'A', (Za, Zb)
    _, Z, T, _, _, _ = N.data_b(aid, readout, prefix)
    return 'B', (Z, T.astype(int))


def freq(fam, X, B, half, seed, m):
    rng = np.random.default_rng(seed)
    cnt = np.zeros(m)
    first = np.zeros(m)
    picks = []
    for _ in range(B):
        ok = nes(fam, resample(fam, X, rng, half))[1]
        picks.append(ok)
        cnt[ok] += 1
        if ok:
            first[ok[0]] += 1
    return cnt / B, first / B, picks


def task_real(job):
    aid, readout, prefix = job
    t0 = time.time()
    fam, X = get_data(aid, readout, prefix)
    m = prefix
    cols, t, p, lev = round1(fam, X)
    sel, ok = nes(fam, X)
    s = zlib.crc32(f'{aid}|{readout}|{prefix}'.encode())
    fs, ffs, ps = freq(fam, X, B_SUB, True, [s, 1], m)
    fb, ffb, pb = freq(fam, X, B_BOOT, False, [s, 2], m)
    return dict(aid=aid, readout=readout, prefix=prefix, family=fam, n=int(len(X[0])),
                t=full_vec(m, cols, t).tolist(), p=full_vec(m, cols, p).tolist(), level=lev, n_tested=int(len(cols)),
                picks_all=sel, picks=ok, f_sub=fs.tolist(), f_sub_first=ffs.tolist(), f_boot=fb.tolist(),
                f_boot_first=ffb.tolist(), sub_picks=ps, boot_picks=pb, s=round(time.time() - t0, 2))


def task_null(job):
    aid, rep = job
    t0 = time.time()
    an = N.G['D'].analysis(aid)
    rng = np.random.default_rng([zlib.crc32(aid.encode()), rep, 223])
    out = []
    flip = perm = None
    for readout in NULL_READOUTS:
        for prefix in PREFIXES:
            fam, X = get_data(aid, readout, prefix)
            if fam == 'A':
                if flip is None:
                    flip = rng.random(len(X[0])) < 0.5
                Xn = (np.where(flip[:, None], X[1], X[0]), np.where(flip[:, None], X[0], X[1]))
            else:
                if perm is None:
                    perm = rng.permutation(len(X[1]))
                Xn = (X[0], X[1][perm])
            cols, t, p, lev = round1(fam, Xn)
            sel, ok = nes(fam, Xn)
            sd = [zlib.crc32(aid.encode()), rep, prefix, len(readout)]
            fs, _, ps = freq(fam, Xn, B_SUB_NULL, True, sd + [5], prefix)
            fb, _, _ = freq(fam, Xn, B_SUB_NULL, False, sd + [6], prefix)
            out.append(dict(readout=readout, prefix=prefix, t=full_vec(prefix, cols, t).astype(np.float32).tolist(),
                            p=full_vec(prefix, cols, p).astype(np.float32).tolist(), level=lev, picks_all=sel,
                            picks=ok, f_sub=fs.astype(np.float32).tolist(), f_boot=fb.astype(np.float32).tolist(),
                            sub_picks=ps))
    return dict(aid=aid, rep=rep, cells=out, s=round(time.time() - t0, 2))


def get_data_units(aid, readout, prefix):
    an = N.G['D'].analysis(aid)
    if an.family == 'A':
        pools, Za, Zb = N.data_a(aid, readout, prefix)
        return 'A', (Za, Zb), np.asarray(pools)
    units, Z, T, _, _, _ = N.data_b(aid, readout, prefix)
    return 'B', (Z, T.astype(int)), np.asarray(units)


def task_null_shared(job):
    """prereg A1 (mice): one pool-level genotype permutation shared by all het-vs-wt stages, one sign flip per pool and
    genotype shared by all 4 transitions of that genotype; shared across readouts and budgets."""
    aids, rep = job
    t0 = time.time()
    rng = np.random.default_rng([rep, 2231])
    G = N.G
    d = G['design']
    pool_geno = d.drop_duplicates('pool').set_index('pool')['genotype']
    pools = np.array(sorted(pool_geno.index))
    gperm = dict(zip(pools, pool_geno.reindex(pools).values[rng.permutation(len(pools))]))
    flip = {(pl, g): bool(rng.random() < 0.5) for g in ('wt', 'het') for pl in pools}
    out = []
    for aid in aids:
        an = G['D'].analysis(aid)
        cells = []
        for readout in NULL_READOUTS:
            for prefix in PREFIXES:
                fam, X, units = get_data_units(aid, readout, prefix)
                if fam == 'A':
                    f = np.array([flip[(pl, an.genotype)] for pl in units])
                    Xn = (np.where(f[:, None], X[1], X[0]), np.where(f[:, None], X[0], X[1]))
                else:
                    Tn = np.array([1 if gperm[u] == 'het' else 0 for u in units])
                    if Tn.sum() != X[1].sum():
                        raise SystemExit(f'shared null: arm sizes differ in {aid}')
                    Xn = (X[0], Tn)
                cols, t, p, lev = round1(fam, Xn)
                sel, ok = nes(fam, Xn)
                sd = [zlib.crc32(aid.encode()), rep, prefix, len(readout), 9]
                fs, _, ps = freq(fam, Xn, B_SUB_NULL, True, sd, prefix)
                cells.append(dict(readout=readout, prefix=prefix, t=full_vec(prefix, cols, t).astype(np.float32).tolist(),
                                  p=full_vec(prefix, cols, p).astype(np.float32).tolist(), level=lev, picks_all=sel,
                                  picks=ok, f_sub=fs.astype(np.float32).tolist(), sub_picks=ps))
        out.append(dict(aid=aid, rep=rep, cells=cells))
    return dict(rep=rep, contrasts=out, s=round(time.time() - t0, 2))


def frame_corr(spec, k=256, n=200_000):
    s = N.SPECS[spec]
    if s['dom'] == 'mice':
        z = np.load(BEE / 'v221' / f"frames_{'v2' if spec.startswith('v2') else 'v1'}.npz")
        return z['R'][:k, :k].astype(np.float32), 'v221 frames sample (200,000 frames)'
    D = N.G['D']
    cd = (Path(s['codes']) if s['codes'] else Path(D.codes_root)) / s['sae']
    A = np.load(cd / 'codes_max.npy', mmap_mode='r')
    rng = np.random.default_rng(223)
    idx = np.sort(rng.choice(A.shape[0], min(n, A.shape[0]), replace=False))
    X = np.empty((len(idx), k), np.float32)
    for c0 in range(0, len(idx), 20000):
        X[c0:c0 + 20000] = A[idx[c0:c0 + 20000], :k]
    X -= X.mean(0)
    sd = np.sqrt((X ** 2).mean(0))
    X /= np.where(sd > 0, sd, 1.0)
    R = X.T @ X / len(X)
    R[:, sd == 0] = 0
    R[sd == 0, :] = 0
    np.fill_diagonal(R, 1.0)
    return R, f'{len(idx)} random frames of {cd}/codes_max.npy'


def main():
    global ELIG
    ap = argparse.ArgumentParser()
    ap.add_argument('--spec', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--shared-null', action='store_true', help='prereg A1: only the pool-shared null (mice)')
    a = ap.parse_args()
    t0 = time.time()
    spec = a.spec
    aids = N.setup(spec)
    G = N.G
    sae = N.SPECS[spec]['sae']
    rate = G['rate'][('full', 'v')]
    act_med = np.median(rate, axis=0)
    bt = np.load(RV / 'eci_v220/nes' / spec / sae / '_cache' / 'bout_thresholds_n2000000.npz')
    thr = bt['thr'][int(np.flatnonzero(np.isclose(bt['qs'], 0.95))[0])]
    ELIG = (act_med >= ACT_MIN) & (thr > 0)
    rules = json.loads((RV / 'eci_v222/rules' / f'{spec}.json').read_text())
    if sorted(rules['ineligible_neurons_lt256']) != [j for j in range(256) if not ELIG[j]]:
        raise SystemExit('R1 eligibility differs from the v2.22 rules file')
    # every page contrast (also those with no selection, needed as siblings and in the null); the pooled ants
    # contrast v3_2_vs_6_8 is off the page (R7)
    page_aids = sorted(x for x in aids if x != 'v3_2_vs_6_8')
    log(spec, 'contrasts', page_aids)
    if a.shared_null:
        with ProcessPoolExecutor(a.workers) as ex:
            sh = list(ex.map(task_null_shared, [(page_aids, k) for k in range(N_NULL)]))
        o = Path(a.out)
        (o / f'{spec}_shared.json').write_text(json.dumps(dict(spec=spec, n_null=N_NULL, B_sub_null=B_SUB_NULL, null=sh,
                                                                elapsed_s=round(time.time() - t0, 1)), default=float))
        log('wrote shared null', f'{time.time() - t0:.0f}s')
        return
    R, rsrc = frame_corr(spec)
    log('frame corr', R.shape, rsrc)
    # readout correlation per neuron (all videos, window full)
    Mv, Bv = G['mean'][('full', 'v')][:, :256], G['bouts'][('full', 'v')][:, :256]
    rr = np.array([stats.pearsonr(Mv[:, j], Bv[:, j])[0] if Mv[:, j].std() > 0 and Bv[:, j].std() > 0 else np.nan
                   for j in range(256)])
    jobs = [(x, r, p) for x in page_aids for r in READOUTS for p in PREFIXES]
    with ProcessPoolExecutor(a.workers) as ex:
        real = list(ex.map(task_real, jobs))
        log('real done', len(real))
        nulls = list(ex.map(task_null, [(x, k) for x in page_aids for k in range(N_NULL)]))
        log('null done', len(nulls))
    # validation: recomputed NES picks == the rules file's raw NES rows of that search
    bad = []
    for r in real:
        rows = [x for x in rules['rows'] if x['meth'] == 'nes' and x['analysis'] == r['aid'] and x['readout'] == r['readout']
                and x['prefix'] == r['prefix'] and x.get('subset') is None]
        want = [x['neuron'] for x in sorted(rows, key=lambda x: x['round'])]
        if want != r['picks_all']:
            bad.append((r['aid'], r['readout'], r['prefix'], want, r['picks_all']))
    log('validation mismatches', len(bad), bad[:10])
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    rep = dict(spec=spec, sae=sae, contrasts=page_aids, elig=ELIG[:256].tolist(), act_med=act_med[:256].tolist(),
               r_mean_bouts=rr.tolist(), R_src=rsrc, validation_mismatch=bad, B_sub=B_SUB, B_boot=B_BOOT,
               B_sub_null=B_SUB_NULL, n_null=N_NULL, real=real, null=nulls, elapsed_s=round(time.time() - t0, 1),
               commit=os.environ.get('CODE_COMMIT', ''))
    (o / f'{spec}.json').write_text(json.dumps(rep, default=float))
    np.save(o / f'{spec}_R256.npy', R.astype(np.float16))
    log('wrote', o / f'{spec}.json', f'{time.time() - t0:.0f}s')
    if bad:
        raise SystemExit('validation failed')


if __name__ == '__main__':
    main()
