"""
ECI v2.12: benchmark codes / scores / decision for the temporal variants (pre-registration scripts/eci/v2/v212_prereg.md).
Everything is the v2.10 path (v210_bench: roles, frame-max codes, labels, halves, HMM P(on), score_model); new here:
  - codes for the v2.12 dictionaries (identical code to v210_bench.cmd_codes, x_t input, no recipe V);
  - an optional readout pooling of the raw frame code BEFORE the HMM and the raw-code metrics: centred window of w 5 fps
    frames, truncated at the video ends, statistic mean or max (pool tags 'none', 'mean3', 'max21', ...);
  - report: arms vs the v2.10 PREDk16 dictionaries with the pre-registered decision rule.
Steps:
  codes  --dom D --arm A [--idcheck]   (GPU) frame-max codes of the 3 seeds of arm A; --idcheck: PREDk16_s3001 (v2.10
                                       checkpoint) on the first 3 scored videos must equal the stored v2.10 codes exactly
  score  --dom D --key K --pool P      (CPU) -> OUT/bench/<D>_score_<K>__<P>.json; K = PREDk16_s300x reads the v2.10 codes;
                                       cal PREDk16_s3001 with pool none must equal the stored v2.10 score (identity)
  report                               (CPU) tables.md, summary.json
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'scripts/eci/v2'))
import v210_bench as BB  # noqa: E402

BEE = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_12')
OUT = REPO / 'results/vision/eci_v2_12'
BENCH = BB.BENCH
SEEDS = (3001, 3002, 3003)
TRAINED = ('PB', 'TSr03', 'TSr10', 'TSr30')
POOLS = tuple(f'{st}{w}' for st in ('mean', 'max') for w in (3, 5, 11, 21))
PRIM = BB.PRIM
log = BB.log


def keys(arm):
    return [f'{arm}_s{s}' for s in SEEDS]


def is_base(k):
    return k.startswith('PREDk16_')


def sae_path(dom, k):
    return (BB.BEE if is_base(k) else BEE) / dom / 'sae' / k / 'sae_theta.pt'


def code_path(dom, k):
    return (BB.BEE if is_base(k) else BEE) / dom / 'codes' / f'{k}.npy'


# ---------------------------------------------------------------------------------------------- codes (= v210_bench.cmd_codes, x_t only)
def cmd_codes(a):
    import torch
    from src.eci.v2 import sae as SA
    from src.eci.sae_calibrate import sparsity_stats
    import v212_train as T12
    T12.set_store(a.store_root)
    dom = a.dom
    dev = torch.device('cuda')
    ks = ['PREDk16_s3001'] if a.idcheck else keys(a.arm)
    saes = {k: SA.load(sae_path(dom, k), dev) for k in ks}
    wid = {k: s[0].n_latents for k, s in saes.items()}
    R0 = pd.read_parquet(BB.BEE / dom / 'codes' / 'rows.parquet')
    vids = [(dom, o) for o in BB.roles(dom)['scored']]
    Vs = [(s, o, BB.T.Video(dom, s, o)) for s, o in vids]
    rows = []
    for s, o, V_ in Vs:
        rows += [(s, o, int(k)) for k in V_.k]
    R = pd.DataFrame(rows, columns=['series', 'obs', 'k'])
    assert R.obs.tolist() == R0.obs.tolist() and R.k.tolist() == R0.k.tolist(), 'rows != v2.10 rows'
    if a.idcheck:
        Vs = Vs[:3]
    else:  # health on V's held-out eval tokens (= v210_bench.cmd_codes)
        xe = torch.from_numpy(np.load(BB.vdir(dom) / 'data' / 'eval_x.npy'))
        for k in ks:
            sae, norm = saes[k]
            th = float(sae.threshold)
            st = sparsity_stats(sae, xe, th, norm=norm)
            fired = torch.zeros(sae.n_latents, dtype=torch.long, device=dev)
            with torch.no_grad():
                for b0 in range(0, len(xe), 65536):
                    fired += (sae.encode(norm(xe[b0:b0 + 65536].to(dev).float()), mode='threshold') > 0).sum(0)
            h = {'key': k, 'tokens': int(len(xe)), 'theta_star': th, 'fve': float(st['fve']), 'l0': float(st['l0']),
                 'never_fire_frac': float((fired == 0).float().mean())}
            (OUT / 'bench').mkdir(parents=True, exist_ok=True)
            (OUT / 'bench' / f'{dom}_health_{k}.json').write_text(json.dumps(h, indent=1))
            log(f'health {dom} {k}: {h}')
        del xe
    nrow = sum(len(V_.k) for _, _, V_ in Vs)
    od = BEE / dom / 'codes'
    od.mkdir(parents=True, exist_ok=True)
    mm = {k: (np.zeros((nrow, wid[k]), np.float16) if a.idcheck else
              np.lib.format.open_memmap(od / f'{k}.npy.part', 'w+', np.float16, (nrow, wid[k]))) for k in saes}
    base, t0, ntok = 0, time.time(), 0
    for vi, (s, o, V_) in enumerate(Vs):
        n = len(V_.k)
        for b0 in range(0, n, 600):
            b1 = min(n, b0 + 600)
            f = BB.x_only(V_, b0, b1, dev)
            if f is None:
                continue
            x, fi = f
            ntok += len(x)
            fl = torch.from_numpy(fi - b0).to(dev)
            for k, (sae, norm) in saes.items():
                m = torch.zeros((b1 - b0, wid[k]), device=dev)
                with torch.no_grad():
                    for c0 in range(0, len(x), 65536):
                        cc = sae.encode(norm(x[c0:c0 + 65536]), mode='threshold').float()
                        m.index_reduce_(0, fl[c0:c0 + 65536], cc, 'amax', include_self=True)
                mm[k][base + b0: base + b1] = m.half().cpu().numpy()
        base += n
        if vi % 50 == 0 or vi == len(Vs) - 1:
            log(f'codes {dom} {vi + 1}/{len(Vs)} videos, {base:,} frames, {ntok:,} tokens ({time.time() - t0:.0f}s)')
    if a.idcheck:
        ref = np.load(code_path(dom, 'PREDk16_s3001'), mmap_mode='r')[:nrow]
        got = mm['PREDk16_s3001']
        res = {'dom': dom, 'videos': len(Vs), 'frames': nrow, 'equal': bool(np.array_equal(got.view(np.uint16), np.asarray(ref).view(np.uint16))),
               'n_diff': int((got.view(np.uint16) != np.asarray(ref).view(np.uint16)).sum())}
        (OUT / 'bench').mkdir(parents=True, exist_ok=True)
        (OUT / 'bench' / f'{dom}_codes_idcheck.json').write_text(json.dumps(res, indent=1))
        log(f'CODES IDENTITY vs v2.10: {res}')
        if not res['equal']:
            raise SystemExit('CODES IDENTITY FAILED')
        return
    for k, m in mm.items():
        m.flush()
        del m
        os.replace(od / f'{k}.npy.part', od / f'{k}.npy')
    (OUT / 'bench' / f'{dom}_codes_{a.arm}.json').write_text(json.dumps({'dom': dom, 'videos': len(Vs), 'frames': nrow, 'tokens': ntok,
                                                                         'keys': ks, 'time_s': time.time() - t0}, indent=1))
    log(f'codes {dom} done: {nrow:,} frames, keys {ks}')


# ---------------------------------------------------------------------------------------------- readout pooling
def pool(X, starts, tag):
    """centred window of w rows inside each video [starts[i], starts[i+1]), truncated at the video ends; mean or max."""
    if tag == 'none':
        return X
    from scipy.ndimage import maximum_filter1d
    st, w = ('mean', int(tag[4:])) if tag.startswith('mean') else ('max', int(tag[3:]))
    h = w // 2
    Y = np.empty_like(X)
    for a0, a1 in zip(starts[:-1], starts[1:]):
        seg = X[a0:a1]
        if st == 'max':
            Y[a0:a1] = maximum_filter1d(seg, size=w, axis=0, mode='nearest')
        else:
            c = np.zeros((len(seg) + 1, seg.shape[1]), np.float64)
            np.cumsum(seg, axis=0, dtype=np.float64, out=c[1:])
            i = np.arange(len(seg))
            lo, hi = np.maximum(0, i - h), np.minimum(len(seg), i + h + 1)
            Y[a0:a1] = ((c[hi] - c[lo]) / (hi - lo)[:, None]).astype(X.dtype)
    return Y


# ---------------------------------------------------------------------------------------------- score (= v210_bench.cmd_score + pooling)
def cmd_score(a):
    from multiprocessing import get_context
    from src.eci.v2 import hmm as HM
    import v20 as V20
    dom, k, pl = a.dom, a.key, a.pool
    R = pd.read_parquet(BB.BEE / dom / 'codes' / 'rows.parquet')
    E, valid, labs, H = BB.frame_table(dom, R)
    st_all = BB.starts_of(R.obs.values)
    raw_all = pool(np.load(code_path(dom, k)).astype(np.float32), st_all, pl)
    assert len(raw_all) == len(R)
    W = raw_all.shape[1]
    Xt = np.ascontiguousarray(raw_all.T)
    V20._G.update(Xc=Xt, sc=st_all)
    t0 = time.time()
    with get_context('fork').Pool(int(os.environ.get('SLURM_CPUS_PER_TASK', 8))) as pool_:
        prm = [None] * W
        for j, p in pool_.imap_unordered(V20._fit_one, range(W), chunksize=16):
            prm[j] = p
    pon = np.zeros_like(raw_all)
    for j in range(W):
        pon[:, j] = HM.apply(Xt[j], st_all, prm[j])[0]
    del Xt
    log(f'{dom} {k} {pl}: HMM done ({time.time() - t0:.0f}s), {W} latents, {len(R):,} frames, {int(valid.sum()):,} scored')
    raw, pon = raw_all[valid], pon[valid]
    del raw_all
    st = BB.starts_of(E.obs.values)
    res = {'dom': dom, 'key': k, 'pool': pl, 'frames_rows': len(R), 'frames_scored': int(valid.sum()), 'videos_scored': int(E.obs.nunique()),
           'labels': labs, 'halves': list(H)}
    for rd, X in (('pon', pon), ('raw', raw)):
        sc = BB.score_model(X, raw, E, H, st, labs)
        res[rd] = sc
        log(f'{dom} {k} {pl} {rd}: ' + ', '.join(f'{b} AUROC {sc[b]["AUROC"]:.3f} AP {sc[b]["AP"]:.3f} top3/vid {sc[b]["top3vid"]:.3f}' for b in labs))
    (OUT / 'bench').mkdir(parents=True, exist_ok=True)
    if is_base(k) and pl == 'none':  # scorer identity vs the stored v2.10 score
        old = json.loads((BB.OUT / 'bench' / f'{dom}_score_{k}.json').read_text())
        bad = [(rd, b, m) for rd in ('pon', 'raw') for b in labs for m in old[rd][b] if json.dumps(res[rd][b][m], default=float) != json.dumps(old[rd][b][m])]
        res['identity_vs_v210'] = {'mismatches': bad}
        log(f'SCORER IDENTITY vs v2.10 {dom} {k}: {len(bad)} mismatches {bad[:10]}')
        if bad:
            (OUT / 'bench' / f'{dom}_score_{k}__{pl}.FAILED.json').write_text(json.dumps(res, default=float))
            raise SystemExit('SCORER IDENTITY FAILED')
    (OUT / 'bench' / f'{dom}_score_{k}__{pl}.json').write_text(json.dumps(res, indent=1, default=float))


# ---------------------------------------------------------------------------------------------- decision (v212_prereg.md, literal)
def score_of(dom, k, pl):
    f = (BB.OUT / 'bench' / f'{dom}_score_{k}.json') if (is_base(k) and pl == 'none') else (OUT / 'bench' / f'{dom}_score_{k}__{pl}.json')
    return json.loads(f.read_text()) if f.exists() else None


def decide(arm_scores, base_scores):
    """arm_scores / base_scores: {dom: [3 score dicts]} -> decision dict (rule C1-C5 of the pre-registration)."""
    D = {m: [] for m, _ in PRIM}
    cells, pos, ni_fail, per_dom = 0, 0, 0, {}
    beh = {}
    for dom in BENCH:
        A, B = arm_scores[dom], base_scores[dom]
        labs = B[0]['labels']
        pd_ = {}
        for m, _ in PRIM:
            d = []
            for b in labs:
                av = [s['pon'][b][m] for s in A]
                bv = [s['pon'][b][m] for s in B]
                dd = float(np.mean(av) - np.mean(bv))
                d.append(dd)
                spr = max(np.max(av) - np.min(av), np.max(bv) - np.min(bv))
                ni = float(np.max(av)) >= float(np.max(bv)) - spr
                ni_fail += (not ni)
                beh.setdefault(f'{dom}:{b}', {})[m] = {'arm_seeds': av, 'base_seeds': bv, 'delta_mean': dd, 'noninferior': bool(ni)}
                if m != 'AUROC':
                    cells += 1
                    pos += dd > 0
            pd_[m] = float(np.mean(d))
            D[m].append(pd_[m])
        per_dom[dom] = pd_
    Dm = {m: float(np.mean(v)) for m, v in D.items()}
    c = {'C1 benchmark-equal mean delta AP > 0 and precision@top3/video > 0': Dm['AP'] > 0 and Dm['top3vid'] > 0,
         'C2 benchmark-equal mean delta AUROC >= -0.005': Dm['AUROC'] >= -0.005,
         'C3 per-benchmark mean delta > 0 on >= 2 of 3 benchmarks, for AP and for precision@top3/video':
             all(sum(per_dom[d][m] > 0 for d in BENCH) >= 2 for m in ('AP', 'top3vid')),
         'C4 >= 24 of 38 (behaviour x {AP, precision@top3/video}) seed-mean deltas > 0': pos >= 24,
         'C5 v2.10 non-inferiority fails in <= 2 of 57 (behaviour x metric) cells': ni_fail <= 2}
    return {'delta_benchmark_equal_mean': Dm, 'delta_per_benchmark': per_dom, 'positive_cells_AP_top3': f'{pos}/{cells}',
            'noninferiority_fails': f'{ni_fail}/{3 * cells // 2}', 'criteria': c, 'stronger': all(c.values()), 'behaviours': beh}


def identities():
    """the three pre-registered identity checks -> {name: pass}; the report refuses to run unless all pass."""
    def js(f):
        return json.loads(f.read_text()) if f.exists() else {}
    return {'training (cal PREDk16_s3001, 5,001 steps)': js(OUT / 'train' / 'cal_idcheck.json').get('identity', {}).get('pass') is True,
            'codes (cal PREDk16_s3001, 3 videos)': js(OUT / 'bench' / 'cal_codes_idcheck.json').get('equal') is True,
            'scorer (cal PREDk16_s3001)': js(OUT / 'bench' / 'cal_score_PREDk16_s3001__none.json').get('identity_vs_v210', {}).get('mismatches') == []}


def cmd_report(a):
    idc = identities()
    if not all(idc.values()):
        raise SystemExit(f'IDENTITY CHECKS NOT ALL PASSED: {idc}')
    base = {d: [score_of(d, k, 'none') for k in keys('PREDk16')] for d in BENCH}
    cands = [(arm, keys(arm), 'none') for arm in TRAINED] + [(f'R-{p}', keys('PREDk16'), p) for p in POOLS]
    J, L = {'rule': 'v212_prereg.md', 'arms': {}}, ['# ECI v2.12 - temporal variants vs PREDk16 (v2.10 dictionaries) on CalMS21 / MABe22 / CRIM13', '',
            'Pre-registration: scripts/eci/v2/v212_prereg.md. delta = seed-mean(arm) - seed-mean(PREDk16), P(on) readout for AUROC / AP, '
            'raw (pooled for R arms) code for precision@top3/video; benchmark-equal mean = mean over the 3 benchmarks of the mean over behaviours.', '',
            '| arm | dAUROC | dAP | dprecision@top3/video | per benchmark dAP (cal / mab / crim) | per benchmark dtop3 | positive AP+top3 cells | non-inferiority fails | C1-C5 | STRONGER |',
            '|---|---|---|---|---|---|---|---|---|---|']
    for arm, ks, pl in cands:
        sc = {d: [score_of(d, k, pl) for k in ks] for d in BENCH}
        miss = [(d, k) for d in BENCH for k, s in zip(ks, sc[d]) if s is None]
        if miss:
            L.append(f'| {arm} | MISSING {miss} |' + ' |' * 8)
            J['arms'][arm] = {'missing': miss}
            continue
        r = decide(sc, base)
        J['arms'][arm] = r
        Dm, pdm = r['delta_benchmark_equal_mean'], r['delta_per_benchmark']
        L.append(f'| {arm} | {Dm["AUROC"]:+.4f} | {Dm["AP"]:+.4f} | {Dm["top3vid"]:+.4f} | ' + ' / '.join(f'{pdm[d]["AP"]:+.4f}' for d in BENCH) +
                 ' | ' + ' / '.join(f'{pdm[d]["top3vid"]:+.4f}' for d in BENCH) + f' | {r["positive_cells_AP_top3"]} | {r["noninferiority_fails"]} | ' +
                 ''.join('Y' if v else 'n' for v in r['criteria'].values()) + f' | {"YES" if r["stronger"] else "no"} |')
    ok = {k: v for k, v in J['arms'].items() if v.get('stronger')}
    tr = [k for k in ok if not k.startswith('R-')]
    ro = [k for k in ok if k.startswith('R-')]
    best = lambda ks: max(ks, key=lambda k: ok[k]['delta_benchmark_equal_mean']['top3vid']) if ks else None  # noqa: E731
    J['winner_trained'], J['winner_readout'] = best(tr), best(ro)
    J['winner_overall'] = best(tr + ro)
    L += ['', f'Winner (largest benchmark-equal delta precision@top3/video among STRONGER arms): overall **{J["winner_overall"]}**; '
              f'trained **{J["winner_trained"]}**; readout **{J["winner_readout"]}**. None = keep PREDk16.']
    (OUT / 'tables.md').write_text('\n'.join(L) + '\n')
    (OUT / 'summary.json').write_text(json.dumps(J, indent=1, default=float))
    print('\n'.join(L))


def cmd_lists(a):
    """stdout: 'T <series>/<obs>' for the pool train-role videos, 'R <series>/<obs>' for every other video (staging wrapper)."""
    tr = set(BB.roles(a.dom)['train'])
    for s, o, _ in BB.manifest(a.dom):
        print('T' if o in tr else 'R', f'{s}/{o}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('step', choices=('codes', 'score', 'report', 'lists'))
    p.add_argument('--dom', default='cal', choices=BENCH)
    p.add_argument('--arm', default='PB')
    p.add_argument('--key', default='')
    p.add_argument('--pool', default='none', choices=('none',) + POOLS)
    p.add_argument('--idcheck', action='store_true')
    p.add_argument('--store_root', default='', help='staged copy of eci_tokens/v2_full (codes only; default: the BeeGFS store)')
    a = p.parse_args()
    {'codes': cmd_codes, 'score': cmd_score, 'report': cmd_report, 'lists': cmd_lists}[a.step](a)


if __name__ == '__main__':
    main()
