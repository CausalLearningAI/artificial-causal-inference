"""
ECI v2.25 benchmark encoding, budget-256/512 scoring, R0/R1 + paired video bootstrap, and report (CalMS21 / MABe22 / CRIM13).
Pre-registration: scripts/eci/v2/v225_prereg.md.

Steps:
  codes  --dom D --arms CBAL,CTX --store_root R
         (GPU) T2 identity check on PREDk16_s3001 (first 2 videos), then encodes latents 0..511 (both frame-max -> codes512
         and frame-mean over animal tokens -> codes512_mean) for every seed of each arm, copied once to BeeGFS.
  score  --dom D --arm A --budget 256 [--pool max|mean]
         (CPU) Fits HMM on latents 0..budget-1 and picks best neuron per behaviour/direction (P(on) AP pick) + VA2, for all
         3 seeds of arm A (including PREDk16 from stored v2.10 codes!). -> OUT/bench/<D>_sc<budget>_<pool>_<key>.json
  r1     --dom D [--budget 256] [--pool max]
         (CPU) Evaluates R0 and R1 (centred 5-frame mean) for PREDk16, CBAL, CTX + paired video bootstrap (exact v212t draws)
         for CBAL - PREDk16, CTX - PREDk16, CTX - CBAL. Runs T3 identity check at budget 512 vs stored v2.12t PREDk16.
  report (CPU) OUT/tables.md and OUT/summary.json with the pre-registered decision rule at budget 256.
"""
import argparse
import json
import os
import shutil
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v210_bench as BB  # noqa: E402
import v212_bench as VB  # noqa: E402
import v212t as T  # noqa: E402
import v225_train as T25  # noqa: E402

BEE = T25.BEE
OUT = T25.OUT
T12T = VB.REPO / 'results/vision/eci_v2_12t'
SEEDS = (3001, 3002, 3003)
BASE = 'PREDk16'
ARMS = ('CBAL', 'CTX')
DOMS = ('cal', 'mab', 'crim')
NAMES = {'cal': 'CalMS21', 'mab': 'MABe22 mouse triplets', 'crim': 'CRIM13'}
MS = ('F1', 'VA2_excess', 'VA2', 'AP', 'AUROC', 'top3vid')
CAP = 512
log = BB.log


def keys(arm):
    return [f'{arm}_s{s}' for s in SEEDS]


def code_file(dom, k, pool='max'):
    if k.startswith('PREDk16_'):
        assert pool == 'max', 'stored v2.10 PREDk16 has frame-max codes only'
        return BB.BEE / dom / 'codes' / f'{k}.npy'
    sub = 'codes512' if pool == 'max' else 'codes512_mean'
    return BEE / dom / sub / f'{k}.npy'


def nfg_of(dom):
    return np.load(Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_12') / dom / 'nfg.npy')


# ---------------------------------------------------------------------------------------------- codes (GPU)
def x_with_ctx(V_, b0, b1, G):
    """M_t tokens of frames [b0, b1) -> (feat [N, 2048 fp16], fi [N, int64]) or None if empty."""
    r0, r1 = int(V_.ptr[b0]), int(V_.ptr[b1])
    if r1 <= r0:
        return None
    fl = V_.flag[r0:r1]
    m = (fl & 1) > 0
    if not m.any():
        return None
    tok = np.asarray(V_.tok[r0:r1][m], np.float16)
    pos = V_.idx[r0:r1][m].astype(np.int64)
    # frame index for each row in [r0, r1)
    lens = np.diff(V_.ptr[b0:b1 + 1]).astype(np.int64)
    fi_all = np.repeat(np.arange(b0, b1, dtype=np.int64), lens)
    fi = fi_all[m]
    ctx = np.empty_like(tok)
    chg = np.flatnonzero(np.r_[True, fi[1:] != fi[:-1], True])
    for s0, s1 in zip(chg[:-1], chg[1:]):
        ctx[s0:s1] = T25.ctx_frame(tok[s0:s1], pos[s0:s1], G)
    return np.concatenate([tok, ctx], axis=1), fi


def encode_arm(dom, Vs, saes, use_ctx, dev, out_max, out_mean=None, cap=CAP):
    import torch
    base, ntok, t0 = 0, 0, time.time()
    for vi, (s, o, V_) in enumerate(Vs):
        n = len(V_.k)
        G = T25.T7.grid_of(dom, s, o) if use_ctx else 0
        for b0 in range(0, n, 600):
            b1 = min(n, b0 + 600)
            if use_ctx:
                f = x_with_ctx(V_, b0, b1, G)
                if f is None:
                    continue
                x_np, fi = f
                x = torch.from_numpy(x_np).to(dev)
            else:
                f = BB.x_only(V_, b0, b1, dev)
                if f is None:
                    continue
                x, fi = f
            ntok += len(x)
            fl = torch.from_numpy(fi - b0).to(dev)
            if out_mean is not None:
                cnt = torch.bincount(fl, minlength=b1 - b0).clamp_min(1).float()[:, None]
            for k, (sae, norm) in saes.items():
                mx = torch.zeros((b1 - b0, sae.n_latents), device=dev)
                sm = torch.zeros((b1 - b0, cap), device=dev) if out_mean is not None else None
                with torch.no_grad():
                    for c0 in range(0, len(x), 65536):
                        cc = sae.encode(norm(x[c0:c0 + 65536]), mode='threshold').float()
                        flc = fl[c0:c0 + 65536]
                        mx.index_reduce_(0, flc, cc, 'amax', include_self=True)
                        if sm is not None:
                            sm.index_add_(0, flc, cc[:, :cap])
                out_max[k][base + b0: base + b1] = mx[:, :cap].half().cpu().numpy()
                if out_mean is not None:
                    out_mean[k][base + b0: base + b1] = (sm / cnt).half().cpu().numpy()
        base += n
        if vi % 200 == 0 or vi == len(Vs) - 1:
            log(f'codes {dom} ctx={use_ctx} {vi + 1}/{len(Vs)} videos, {base:,} frames, {ntok:,} tokens ({time.time() - t0:.0f}s)')
    return base, ntok


def cmd_codes(a):
    import torch
    from src.eci.v2 import sae as SA
    T25.T12.set_store(a.store_root)
    dom, dev = a.dom, torch.device('cuda')
    R0 = pd.read_parquet(BB.BEE / dom / 'codes' / 'rows.parquet')
    Vs = [(dom, o, BB.T.Video(dom, dom, o)) for o in BB.roles(dom)['scored']]
    assert [o for _, o, V_ in Vs for _ in V_.k] == R0.obs.tolist() and [int(k) for _, _, V_ in Vs for k in V_.k] == R0.k.tolist()
    nrow = len(R0)
    (OUT / 'bench').mkdir(parents=True, exist_ok=True)
    # T2: plain-mode codes of stored PREDk16_s3001 on first 2 videos == stored v2.10 codes[:, :512]
    n2 = len(Vs[0][2].k) + len(Vs[1][2].k)
    got = {'PREDk16_s3001': np.zeros((n2, CAP), np.float16)}
    encode_arm(dom, Vs[:2], {'PREDk16_s3001': SA.load(VB.sae_path(dom, 'PREDk16_s3001'), dev)}, False, dev, got)
    ref = np.asarray(np.load(code_file(dom, 'PREDk16_s3001'), mmap_mode='r')[:n2, :CAP])
    t2 = {'dom': dom, 'rows': n2, 'equal': bool(np.array_equal(ref.view(np.uint16), got['PREDk16_s3001'].view(np.uint16))),
          'nonzero_rows_ref': int((ref != 0).any(1).sum())}
    (OUT / 'bench' / f'{dom}_T2_codes.json').write_text(json.dumps(t2, indent=1))
    log(f'T2 codes identity {dom}: {t2}')
    if not (t2['equal'] and t2['nonzero_rows_ref'] > 0):
        raise SystemExit('T2 CODES IDENTITY FAILED')

    loc = Path(os.environ['LOCAL_DIR'])
    for arm in a.arms.split(','):
        use_ctx = arm == 'CTX'
        ks = keys(arm)
        saes = {k: SA.load(BEE / dom / 'sae' / k / 'sae_theta.pt', dev) for k in ks}
        mm_max = {k: np.lib.format.open_memmap(loc / f'{k}_max.npy', 'w+', np.float16, (nrow, CAP)) for k in ks}
        mm_mean = {k: np.lib.format.open_memmap(loc / f'{k}_mean.npy', 'w+', np.float16, (nrow, CAP)) for k in ks}
        t0 = time.time()
        nf, ntok = encode_arm(dom, Vs, saes, use_ctx, dev, mm_max, mm_mean)
        assert nf == nrow
        for sub, mm in (('codes512', mm_max), ('codes512_mean', mm_mean)):
            od = BEE / dom / sub
            od.mkdir(parents=True, exist_ok=True)
            for k in ks:
                mm[k].flush()
                src_p = loc / f'{k}_{"max" if sub == "codes512" else "mean"}.npy'
                del mm[k]
                shutil.copyfile(src_p, od / f'{k}.npy.part')
                os.replace(od / f'{k}.npy.part', od / f'{k}.npy')
                src_p.unlink()
        rec = {'dom': dom, 'arm': arm, 'videos': len(Vs), 'frames': nrow, 'tokens': ntok, 'keys': ks, 'time_s': time.time() - t0}
        (OUT / 'bench' / f'{dom}_codes_{arm}.json').write_text(json.dumps(rec, indent=1))
        log(f'codes {dom} {arm} done: {rec}')


# ---------------------------------------------------------------------------------------------- score (CPU, arbitrary budget)
def score_budget(X, Xraw, E, H, st, labs, bud):
    res = BB.score_model(np.ascontiguousarray(X[:, :bud]), np.ascontiguousarray(Xraw[:, :bud]), E, H, st, labs)
    return res


def cmd_score(a):
    from src.eci.v2 import hmm as HM
    import v20 as V20
    dom, arm, bud, pl = a.dom, a.arm, int(a.budget), a.pool
    R = pd.read_parquet(BB.BEE / dom / 'codes' / 'rows.parquet')
    E, valid, labs, H = BB.frame_table(dom, R)
    st_all = BB.starts_of(R.obs.values)
    st = BB.starts_of(E.obs.values)
    nfg = nfg_of(dom)[valid]
    (OUT / 'bench').mkdir(parents=True, exist_ok=True)
    for k in keys(arm):
        t0 = time.time()
        raw0 = VB.read_codes(code_file(dom, k, pl), bud)
        assert len(raw0) == len(R)
        Xt = np.ascontiguousarray(raw0.T)
        V20._G.update(Xc=Xt, sc=st_all)
        with get_context('fork').Pool(int(os.environ.get('SLURM_CPUS_PER_TASK', 8))) as pool_:
            prm = [None] * bud
            for j, p in pool_.imap_unordered(V20._fit_one, range(bud), chunksize=16):
                prm[j] = p
        pon = np.zeros_like(raw0)
        for j in range(bud):
            pon[:, j] = HM.apply(Xt[j], st_all, prm[j])[0]
        del Xt
        sc = score_budget(pon[valid], raw0[valid], E, H, st, labs, bud)
        del pon
        picks = {b: [tuple(x) for x in sc[b]['picks']] for b in labs}
        va2 = VB.va2_block(raw0[valid], E, H, labs, picks, nfg, bud)
        out = {'dom': dom, 'key': k, 'arm': arm, 'budget': bud, 'pool': pl, 'frames_scored': int(valid.sum()),
               'videos_scored': int(E.obs.nunique()), 'labels': labs, 'halves': list(H), 'pon': sc, 'va2': va2}
        (OUT / 'bench' / f'{dom}_sc{bud}_{pl}_{k}.json').write_text(json.dumps(out, indent=1, default=float))
        log(f'score {dom} {k} b={bud} {pl} done ({time.time() - t0:.0f}s): ' +
            ', '.join(f'{b} AP={sc[b]["AP"]:.3f} VA2x={va2[b]["VA2_excess"]:.3f}' for b in labs[:4]))


# ---------------------------------------------------------------------------------------------- R0 / R1 + paired bootstrap
def eval_arm_r1(dom, arm, bud, pl, ctx, E, labs):
    import analysis as AN
    D, bad = {}, {}
    for s in SEEDS:
        k = f'{arm}_s{s}'
        t0 = time.time()
        sc = json.loads((OUT / 'bench' / f'{dom}_sc{bud}_{pl}_{k}.json').read_text())
        ctx['raw0'] = VB.read_codes(code_file(dom, k, pl), bud)
        assert len(ctx['raw0']) == len(ctx['valid'])
        ctx['elig'] = np.flatnonzero((ctx['raw0'][ctx['valid']] > 0).mean(0) >= AN.ELIG)
        for bi, b in enumerate(labs):
            y = E[b].values.astype(bool)
            D[(s, b)] = []
            for di, pk in enumerate(sc['pon'][b]['picks']):
                r = direction_r0r1(ctx, bi, di, tuple(pk), y, sc['pon'][b], sc['va2'][b])
                D[(s, b)].append(r)
                if r['repro_bad']:
                    bad[f'{k}|{b}|{di}'] = r['repro_bad']
        del ctx['raw0']
        log(f'r1 {dom} {k} b={bud} {pl} ({time.time() - t0:.0f}s): ' +
            ', '.join(f'{b} F1={np.nanmean([d["rd"]["R1"]["F1"] for d in D[(s, b)]]):.3f}' for b in labs[:4]))
    return D, bad


def direction_r0r1(ctx, bi, di, pick, y, sc_b, va_b):
    import analysis as AN
    sn, h, qa, qn = pick
    raw0, st_all, valid, vcode, nvid, H, nfg, elig, starts = (
        ctx[k] for k in ('raw0', 'st_all', 'valid', 'vcode', 'nvid', 'H', 'nfg', 'elig', 'starts'))
    sel, held = np.flatnonzero(H[sn] == h), np.flatnonzero(H[sn] == 1 - h)
    Hd = VB.Held(y, vcode, sel, held, nfg)
    p = Hd.p
    col = lambda j: raw0[:, j].astype(np.float64)  # noqa: E731
    rows_h = held.astype(np.int64)
    _, st_h = AN.sub_starts(H[sn] == 1 - h, starts)
    pi = float(y[held].mean())
    pool_ = elig[elig != qn]
    nul = np.random.default_rng([212, bi, di]).choice(pool_, min(VB.N_NULL, len(pool_)), replace=False)
    vids = np.array([vcode[r[0]] for r in Hd.groups])
    res = {'pick': [sn, int(h), int(qa), int(qn)], 'vids': vids.tolist(), 'Hm': Hd.Hm.tolist(), 'pi_held': pi, 'rd': {}}
    for rd in ('R0', 'R1'):
        spec = (rd,)
        sq, on, th = T.readout(col(qn), spec, st_all, valid, sel, p)
        sa = T.readout(col(qa), spec, st_all, valid, sel, p)[0]
        M = AN.metrics_cols(np.asfortranarray(np.column_stack([sa, sq]).astype(np.float32)), rows_h, y[held], st_h, vcode[held], nvid)[0]
        C = T.event_counts(on, y, Hd.groups)
        N = T.summaries(on, Hd.groups)
        nv = [T.va2_from(T.summaries(T.readout(col(j), spec, st_all, valid, sel, p)[1], Hd.groups), Hd.Hm) for j in nul]
        null = float(np.nanmean(nv)) if np.isfinite(nv).any() else float('nan')
        va2 = T.va2_from(N, Hd.Hm)
        res['rd'][rd] = {'AUROC': float(M[0, 2]), 'AP': float(M[1, 1]) * (1 - pi) + pi, 'top3vid': BB.top3_video(sq, y, vcode, held)[0],
                         'F1': T.f1(C), 'VA2': va2, 'null_VA2_mean': null, 'VA2_excess': va2 - null, 'threshold': th, 'target_rate': p,
                         'achieved_rate': float(on[sel].mean()), 'C': C.tolist(), 'N': N.tolist(), **T.bias_mae(N, Hd.Hm)}
    r0, va = res['rd']['R0'], va_b['per_dir'][di]
    chk = {'top3vid': (r0['top3vid'], sc_b['per_dir']['top3vid'][di]), 'VA2': (r0['VA2'], va['VA2']),
           'null_VA2_mean': (r0['null_VA2_mean'], va['null_VA2_mean']), 'threshold': (r0['threshold'], va['threshold']),
           'pick': (int(qn), int(va['pick']))}
    res['repro_bad'] = {k: v for k, v in chk.items() if not T.same(*v)}
    return res


def arm_boot(D, W, rd='R1'):
    out = {}
    for m in ('F1', 'VA2_excess', 'VA2'):
        P, R = {}, {}
        for k, dl in D.items():
            P[k] = [d['rd'][rd][m] for d in dl]
            R[k] = [T.boot_values(d['rd'][rd], np.array(d['Hm'], np.float64), W[:, d['vids']])[m] for d in dl]
        out[m] = (float(T.agg(P)), T.agg(R))
    return out


def cmd_r1(a):
    dom, bud, pl = a.dom, int(a.budget), a.pool
    arm_list = [x for x in a.arms.split(',') if x]
    R = pd.read_parquet(BB.BEE / dom / 'codes' / 'rows.parquet')
    E, valid, labs, H = BB.frame_table(dom, R)
    vcode = pd.factorize(E.obs.values)[0].astype(np.int64)
    ctx = {'st_all': BB.starts_of(R.obs.values), 'valid': valid, 'vcode': vcode, 'nvid': int(vcode.max()) + 1, 'H': H,
           'nfg': nfg_of(dom)[valid], 'starts': BB.starts_of(E.obs.values)}
    Ds, bads = {}, {}
    for arm in arm_list:
        Ds[arm], bads[arm] = eval_arm_r1(dom, arm, bud, pl, ctx, E, labs)
        if bads[arm]:
            raise SystemExit(f'R0 REPRO FAILED for {dom} {arm}: {list(bads[arm].items())[:5]}')
    W = np.random.default_rng(T.BOOT_SEED).multinomial(ctx['nvid'], np.full(ctx['nvid'], 1.0 / ctx['nvid']), size=T.B_BOOT)
    boots = {arm: arm_boot(Ds[arm], W, 'R1') for arm in arm_list}
    # per-behaviour point means (over seeds and directions)
    beh_pt = {}
    for arm in arm_list:
        beh_pt[arm] = {}
        for rd in ('R0', 'R1'):
            beh_pt[arm][rd] = {}
            for b in labs:
                beh_pt[arm][rd][b] = {m: float(np.nanmean([d['rd'][rd][m] for s in SEEDS for d in Ds[arm][(s, b)]])) for m in MS}
    point = {arm: {rd: {m: float(T.agg({kk: [d['rd'][rd][m] for d in v] for kk, v in Ds[arm].items()}))
                        for m in MS + ('achieved_rate', 'target_rate')} for rd in ('R0', 'R1')} for arm in arm_list}
    deltas = {}
    if BASE in boots:
        for arm in arm_list:
            if arm == BASE:
                continue
            deltas[f'{arm}-{BASE}'] = {m: {'arm_point': boots[arm][m][0], 'base_point': boots[BASE][m][0],
                                           'delta_point': boots[arm][m][0] - boots[BASE][m][0],
                                           'delta_reps': (boots[arm][m][1] - boots[BASE][m][1]).tolist()}
                                       for m in ('F1', 'VA2_excess', 'VA2')}
            for m in ('AP', 'AUROC', 'top3vid'):
                deltas[f'{arm}-{BASE}'][m] = {'arm_point': point[arm]['R1'][m], 'base_point': point[BASE]['R1'][m],
                                              'delta_point': point[arm]['R1'][m] - point[BASE]['R1'][m]}
    if 'CTX' in boots and 'CBAL' in boots:
        deltas['CTX-CBAL'] = {m: {'arm_point': boots['CTX'][m][0], 'base_point': boots['CBAL'][m][0],
                                  'delta_point': boots['CTX'][m][0] - boots['CBAL'][m][0],
                                  'delta_reps': (boots['CTX'][m][1] - boots['CBAL'][m][1]).tolist()}
                              for m in ('F1', 'VA2_excess', 'VA2')}
    # T3 identity check at budget 512 vs stored v2.12t
    t3 = None
    if bud == 512 and pl == 'max' and BASE in Ds and (T12T / f'{dom}.json').exists():
        P12 = json.loads((T12T / f'{dom}.json').read_text())
        t3 = {m: (point[BASE]['R1'][m], P12['point']['R1'][m], abs(point[BASE]['R1'][m] - P12['point']['R1'][m]))
              for m in ('F1', 'VA2_excess', 'VA2')}
        log(f'T3 vs v2.12t {dom}: {t3}')
        if any(v[2] > 1e-6 for v in t3.values()):
            raise SystemExit(f'T3 IDENTITY FAILED for {dom}: {t3}')
    res = {'dom': dom, 'budget': bud, 'pool': pl, 'arms': arm_list, 'labels': labs, 'n_videos': ctx['nvid'],
           'point': point, 'beh_point': beh_pt, 'deltas': deltas, 'T3_vs_v212t': t3}
    (OUT / f'{dom}_r1_b{bud}_{pl}.json').write_text(json.dumps(res, indent=1, default=float))
    for k, dv in deltas.items():
        log(f'{dom} b={bud} {pl} {k}: dF1={dv["F1"]["delta_point"]:+.4f} {T.ci(dv["F1"]["delta_reps"])} '
            f'dVA2x={dv["VA2_excess"]["delta_point"]:+.4f} {T.ci(dv["VA2_excess"]["delta_reps"])} '
            f'dAP={dv.get("AP", {}).get("delta_point", float("nan")):+.4f}')


# ---------------------------------------------------------------------------------------------- report
def cmd_report(a):
    bud, pl = int(a.budget), a.pool
    J = {d: json.loads((OUT / f'{d}_r1_b{bud}_{pl}.json').read_text()) for d in DOMS if (OUT / f'{d}_r1_b{bud}_{pl}.json').exists()}
    L = [f'# ECI v2.25: CBAL and CTX vs PREDk16 on public benchmarks (budget {bud}, pool {pl})', '',
         'Pre-registration: `scripts/eci/v2/v225_prereg.md`. Readout primary = `R1` (centred 5-frame mean), 3 seeds (`3001-3003`), '
         'paired video bootstrap (1,000 draws = `v2.12t` draws).', '']
    summ = {'budget': bud, 'pool': pl, 'benchmarks': list(J), 'verdicts': {}}
    if len(J) < 3:
        L += [f'**INCOMPLETE**: results for {list(J)} only.', '']

    for arm in ARMS:
        ck = f'{arm}-{BASE}'
        if not all(ck in r['deltas'] for r in J.values()):
            continue
        L += [f'## {arm} minus {BASE} (budget {bud}, R1)', '',
              '| benchmark | d event F1 [95% CI] | d VA2_excess [95% CI] | d AP | arm F1 / base | arm VA2_excess / base | arm AP / base |',
              '|---|---|---|---|---|---|---|']
        for d, r in J.items():
            dv = r['deltas'][ck]
            cf = T.ci(dv['F1']['delta_reps'])
            cv = T.ci(dv['VA2_excess']['delta_reps'])
            L.append(f'| {NAMES[d]} | {dv["F1"]["delta_point"]:+.4f} [{cf[0]:+.4f}, {cf[1]:+.4f}] | '
                     f'{dv["VA2_excess"]["delta_point"]:+.4f} [{cv[0]:+.4f}, {cv[1]:+.4f}] | {dv["AP"]["delta_point"]:+.4f} | '
                     f'{dv["F1"]["arm_point"]:.4f} / {dv["F1"]["base_point"]:.4f} | '
                     f'{dv["VA2_excess"]["arm_point"]:.4f} / {dv["VA2_excess"]["base_point"]:.4f} | '
                     f'{dv["AP"]["arm_point"]:.4f} / {dv["AP"]["base_point"]:.4f} |')
        if len(J) == 3:
            be = {}
            for m in ('F1', 'VA2_excess', 'VA2'):
                pt = float(np.mean([J[d]['deltas'][ck][m]['delta_point'] for d in DOMS]))
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    reps = np.mean([np.array(J[d]['deltas'][ck][m]['delta_reps'], float) for d in DOMS], axis=0)
                be[m] = {'point': pt, 'ci': T.ci(reps)}
            dap = float(np.mean([J[d]['deltas'][ck]['AP']['delta_point'] for d in DOMS]))
            be['AP'] = {'point': dap}
            L.append(f'| **benchmark-equal mean** | **{be["F1"]["point"]:+.4f} [{be["F1"]["ci"][0]:+.4f}, {be["F1"]["ci"][1]:+.4f}]** | '
                     f'**{be["VA2_excess"]["point"]:+.4f} [{be["VA2_excess"]["ci"][0]:+.4f}, {be["VA2_excess"]["ci"][1]:+.4f}]** | '
                     f'**{dap:+.4f}** | | | |')
            lo_f, lo_v = be['F1']['ci'][0], be['VA2_excess']['ci'][0]
            no_reg = all(T.ci(J[d]['deltas'][ck]['F1']['delta_reps'])[1] > -0.02 and
                         T.ci(J[d]['deltas'][ck]['VA2_excess']['delta_reps'])[1] > -0.02 for d in DOMS)
            win = (((lo_f > 0 and lo_v > -0.01) or (lo_v > 0 and lo_f > -0.01)) and dap > 0 and no_reg)
            score_comb = 0.5 * (be['F1']['point'] + be['VA2_excess']['point'])
            summ['verdicts'][arm] = {'win': bool(win), 'no_severe_regression': bool(no_reg), 'be': be, 'combined_score': score_comb}
            L += ['', f'**Verdict ({arm} vs {BASE}): {"WIN" if win else "NO WIN"}** (no_reg={no_reg}, combined={score_comb:+.4f})', '']

    if len(J) == 3 and summ['verdicts']:
        winners = [a_ for a_, v in summ['verdicts'].items() if v['win']]
        if not winners:
            pick = BASE
        elif len(winners) == 1:
            pick = winners[0]
        else:
            sc_cbal, sc_ctx = summ['verdicts']['CBAL']['combined_score'], summ['verdicts']['CTX']['combined_score']
            pick = 'CTX' if sc_ctx > sc_cbal + 0.01 else 'CBAL'
        summ['winner'] = pick
        L += [f'### Pre-registered winner (budget {bud}): **{pick}**', '']

    L += ['## Per-behaviour breakdown (R1, budget ' + str(bud) + ')', '',
          '| benchmark | behaviour | PREDk16 F1 / AP / VA2x | CBAL F1 / AP / VA2x | CTX F1 / AP / VA2x |',
          '|---|---|---|---|---|']
    for d, r in J.items():
        for b in r['labels']:
            cells = []
            for arm in (BASE,) + ARMS:
                if arm in r['beh_point']:
                    q = r['beh_point'][arm]['R1'][b]
                    cells.append(f'{q["F1"]:.3f} / {q["AP"]:.3f} / {q["VA2_excess"]:.3f}')
                else:
                    cells.append('-')
            L.append(f'| {NAMES[d]} | {b} | ' + ' | '.join(cells) + ' |')

    L += ['', '## Training health', '']
    for d in J:
        for arm in ARMS:
            for s in SEEDS:
                f = OUT / 'train' / f'{d}_{arm}_s{s}.json'
                if f.exists():
                    tr = json.loads(f.read_text())
                    L.append(f'- {d} {arm}_s{s}: eval FVE {tr["eval_fve"]:.4f}, L0 {tr["eval_l0"]:.2f}, '
                             f'dead {tr["dead_at_end_train"]}, never-fire {tr["never_fire_on_eval_frac"]:.4f}, '
                             f'p_batch {tr["p_batch"]:.3f}, {tr["steps_per_s"]:.1f} steps/s')

    (OUT / f'tables_b{bud}_{pl}.md').write_text('\n'.join(L) + '\n')
    (OUT / f'summary_b{bud}_{pl}.json').write_text(json.dumps(summ, indent=1, default=float))
    print('\n'.join(L))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('step', choices=('codes', 'score', 'r1', 'report'))
    p.add_argument('--dom', default='cal', choices=DOMS)
    p.add_argument('--arm', default='CBAL')
    p.add_argument('--arms', default='PREDk16,CBAL,CTX')
    p.add_argument('--budget', type=int, default=256)
    p.add_argument('--pool', default='max', choices=('max', 'mean'))
    p.add_argument('--store_root', default='')
    a = p.parse_args()
    {'codes': cmd_codes, 'score': cmd_score, 'r1': cmd_r1, 'report': cmd_report}[a.step](a)


if __name__ == '__main__':
    main()
