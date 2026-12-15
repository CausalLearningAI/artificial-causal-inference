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


def code512_path(dom, k):
    """latents 0-511 of the codes: the full file if it exists, else the rescue copy written by cmd_codes512."""
    f = code_path(dom, k)
    if f.exists():
        return f
    g = BEE / dom / 'codes512' / f'{k}.npy'
    if not g.exists():
        raise SystemExit(f'NO CODES for {dom} {k}: neither {f} nor {g}')
    return g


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


def cmd_codes512(a):
    """RESCUE (BeeGFS writes too slow for the full 4,096-column codes): codes of several arms (--arm A,B,..) from a staged store,
    written to /localhome with ONLY latents 0-511 (what score512 reads), then copied to BEE/<dom>/codes512/<key>.npy in one
    sequential copy per file. Encoding = the cmd_codes loop unchanged (full SAE, then the first 512 columns kept). Check: the
    rows of the first 2 scored videos must equal the first 512 columns of the original job's codes file (.npy or .npy.part)
    bit for bit, else nothing is copied."""
    import shutil
    import torch
    from src.eci.v2 import sae as SA
    import v212_train as T12
    T12.set_store(a.store_root)
    dom = a.dom
    dev = torch.device('cuda')
    ks = [k for arm in a.arm.split(',') for k in keys(arm)]
    saes = {k: SA.load(sae_path(dom, k), dev) for k in ks}
    wid = {k: s[0].n_latents for k, s in saes.items()}
    R0 = pd.read_parquet(BB.BEE / dom / 'codes' / 'rows.parquet')
    Vs = [(dom, o, BB.T.Video(dom, dom, o)) for o in BB.roles(dom)['scored']]
    assert [o for _, o, V_ in Vs for _ in V_.k] == R0.obs.tolist() and [int(k) for _, _, V_ in Vs for k in V_.k] == R0.k.tolist(), 'rows != v2.10 rows'
    nrow = len(R0)
    loc = Path(os.environ['LOCAL_DIR'])
    mm = {k: np.lib.format.open_memmap(loc / f'{k}.npy', 'w+', np.float16, (nrow, CAP512)) for k in ks}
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
                mm[k][base + b0: base + b1] = m.half().cpu().numpy()[:, :CAP512]
        base += n
        if vi % 200 == 0 or vi == len(Vs) - 1:
            log(f'codes512 {dom} {vi + 1}/{len(Vs)} videos, {base:,} frames, {ntok:,} tokens ({time.time() - t0:.0f}s)')
    n2 = len(Vs[0][2].k) + len(Vs[1][2].k)
    chk = {}
    for k in ks:
        mm[k].flush()
        f = code_path(dom, k)
        f = f if f.exists() else f.with_name(f.name + '.part')
        ref = np.lib.format.open_memmap(f, 'r')[:n2, :CAP512]
        got = mm[k][:n2]
        chk[k] = {'reference': str(f), 'rows': n2, 'equal': bool(np.array_equal(np.asarray(ref).view(np.uint16), got.view(np.uint16))),
                  'nonzero_rows_ref': int((np.asarray(ref) != 0).any(1).sum())}
    (OUT / 'bench').mkdir(parents=True, exist_ok=True)
    (OUT / 'bench' / f'{dom}_codes512_check.json').write_text(json.dumps(chk, indent=1))
    log(f'CODES512 vs original codes (first 2 videos): {chk}')
    if not all(c['equal'] and c['nonzero_rows_ref'] > 0 for c in chk.values()):
        raise SystemExit('CODES512 CHECK FAILED')
    od = BEE / dom / 'codes512'
    od.mkdir(parents=True, exist_ok=True)
    for k in ks:
        del mm[k]
        shutil.copyfile(loc / f'{k}.npy', od / f'{k}.npy.part')
        os.replace(od / f'{k}.npy.part', od / f'{k}.npy')
        log(f'copied {k} ({time.time() - t0:.0f}s)')
    log(f'codes512 {dom} done: {nrow:,} frames, keys {ks}')


def read_codes(path, ncols=None, streams=16):
    """codes file -> float32 array (columns 0..ncols-1). The file is first copied to $LOCAL_DIR with `streams` parallel
    sequential dd byte ranges (BeeGFS serves small random reads at ~2-3 MB/s, so it is never memory-mapped there), then
    loaded locally and deleted. Values are identical to np.load(path)[:, :ncols]."""
    import subprocess
    loc = Path(os.environ.get('LOCAL_DIR', '/tmp'))
    loc.mkdir(parents=True, exist_ok=True)
    dst = loc / f'{os.getpid()}_{path.name}'
    n = path.stat().st_size
    with open(dst, 'wb') as fh:
        fh.truncate(n)
    step = -(-n // streams)
    t0 = time.time()
    ps = [subprocess.Popen(['dd', f'if={path}', f'of={dst}', 'bs=16M', 'iflag=skip_bytes,count_bytes', 'oflag=seek_bytes', 'conv=notrunc',
                            f'skip={o}', f'seek={o}', f'count={min(step, n - o)}', 'status=none']) for o in range(0, n, step)]
    if any(p.wait() for p in ps):
        raise SystemExit(f'dd copy of {path} failed')
    assert dst.stat().st_size == n
    log(f'copied {path} ({n / 1e9:.2f} GB) to local disk in {time.time() - t0:.0f}s ({n / 1e6 / max(1e-9, time.time() - t0):.0f} MB/s, {len(ps)} streams)')
    m = np.load(dst, mmap_mode='r')
    out = np.asarray(m if ncols is None else m[:, :ncols]).astype(np.float32)
    del m
    dst.unlink()
    return out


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
    raw_all = pool(read_codes(code_path(dom, k)), st_all, pl)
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


# ---------------------------------------------------------------------------------------------- Amendment 1: 512 cap + VA
CAP512, FPS, MIN_VID = 512, 5.0, 8
SUMM = ('total_time', 'events_per_min', 'latency_s', 'duration_s')


def video_summary(on):
    """on: (n,) bool frames of one video -> (total time, events / min, latency s (censored at length), mean duration s or nan)."""
    n = len(on)
    d = np.diff(np.r_[0, on.astype(np.int8), 0])
    st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    ne = len(st)
    return (float(on.mean()), ne / (n / FPS / 60.0), (st[0] if ne else n) / FPS, float((en - st).mean() / FPS) if ne else float('nan'))


def va_direction(c, y, vcode, sel, held):
    """c raw (pooled) code of the picked neuron, y labels, vcode video id per row, sel / held row indices (video-level halves).
    -> {summary: spearman or nan, 'VA': mean of defined, 'n_videos', 'n_duration', 'threshold'}"""
    from scipy.stats import spearmanr
    p = float(y[sel].mean())
    th = float(np.quantile(c[sel], 1 - p)) if p > 0 else float(np.max(c[sel]))
    on = c > th
    vs = np.unique(vcode[held])
    N, Hm = [], []
    for v in vs:
        r = held[vcode[held] == v]
        N.append(video_summary(on[r]))
        Hm.append(video_summary(y[r]))
    N, Hm = np.array(N), np.array(Hm)
    out = {'n_videos': int(len(vs)), 'threshold': th, 'p_sel': p}
    if len(vs) < MIN_VID:
        out.update({k: float('nan') for k in SUMM}, VA=float('nan'), n_duration=0)
        return out
    for j, k in enumerate(SUMM):
        ok = np.isfinite(N[:, j]) & np.isfinite(Hm[:, j])
        if k == 'duration_s':
            out['n_duration'] = int(ok.sum())
        a, b = N[ok, j], Hm[ok, j]
        out[k] = float(spearmanr(a, b)[0]) if ok.sum() >= MIN_VID and np.ptp(a) > 0 and np.ptp(b) > 0 else float('nan')
    v = [out[k] for k in SUMM if np.isfinite(out[k])]
    out['VA'] = float(np.mean(v)) if v else float('nan')
    return out


def score_capped(X, Xraw, E, H, st, labs):
    """BB.score_model on latents 0..CAP512-1 + VA of each direction's AP pick (raw / pooled code)."""
    res = BB.score_model(np.ascontiguousarray(X[:, :CAP512]), np.ascontiguousarray(Xraw[:, :CAP512]), E, H, st, labs)
    vcode = pd.factorize(E.obs.values)[0].astype(np.int64)
    for b in labs:
        y = E[b].values.astype(bool)
        per = []
        for sn, h, _, qn in res[b]['picks']:
            per.append(va_direction(Xraw[:, qn].astype(np.float64), y, vcode, np.flatnonzero(H[sn] == h), np.flatnonzero(H[sn] == 1 - h)))
        for k in SUMM + ('VA',):
            vals = [q[k] for q in per if np.isfinite(q[k])]
            res[b][k] = float(np.mean(vals)) if vals else float('nan')
        res[b]['VA_dirs_defined'] = int(sum(np.isfinite(q['VA']) for q in per))
        res[b]['VA_per_dir'] = per
    return res


def cmd_score512(a):
    """= cmd_score restricted to latents 0..511 (HMM fitted on those only) + VA; P(on) readout. --pools: comma list; the codes
    are read from BeeGFS ONCE per job (columns 0..511 held in RAM) and every pool is scored from memory.
    -> OUT/bench/<D>_score512_<K>__<P>.json per pool"""
    from multiprocessing import get_context
    from src.eci.v2 import hmm as HM
    import v20 as V20
    dom, k = a.dom, a.key
    R = pd.read_parquet(BB.BEE / dom / 'codes' / 'rows.parquet')
    E, valid, labs, H = BB.frame_table(dom, R)
    st_all = BB.starts_of(R.obs.values)
    st = BB.starts_of(E.obs.values)
    t0 = time.time()
    cp = code512_path(dom, k)
    raw0 = read_codes(cp, CAP512)
    log(f'codes from {cp}')
    assert len(raw0) == len(R)
    log(f'{dom} {k}: codes 0..{CAP512 - 1} read ({time.time() - t0:.0f}s)')
    for pl in a.pools.split(','):
        t1 = time.time()
        raw_all = pool(raw0, st_all, pl)
        Xt = np.ascontiguousarray(raw_all.T)
        V20._G.update(Xc=Xt, sc=st_all)
        with get_context('fork').Pool(int(os.environ.get('SLURM_CPUS_PER_TASK', 8))) as pool_:
            prm = [None] * CAP512
            for j, p in pool_.imap_unordered(V20._fit_one, range(CAP512), chunksize=16):
                prm[j] = p
        pon = np.zeros_like(raw_all)
        for j in range(CAP512):
            pon[:, j] = HM.apply(Xt[j], st_all, prm[j])[0]
        del Xt
        sc = score_capped(pon[valid], raw_all[valid], E, H, st, labs)
        del pon
        res = {'dom': dom, 'key': k, 'pool': pl, 'cap': CAP512, 'frames_scored': int(valid.sum()), 'videos_scored': int(E.obs.nunique()),
               'labels': labs, 'halves': list(H), 'pon': sc}
        (OUT / 'bench').mkdir(parents=True, exist_ok=True)
        txt = json.dumps(res, indent=1, default=float)
        if a.verify:  # loader check: must equal the existing output byte for byte
            ref = (OUT / 'bench' / f'{dom}_score512_{k}__{pl}.json').read_text()
            ok = ref == txt
            (OUT / 'bench' / f'{dom}_score512_{k}__{pl}.loadercheck.json').write_text(json.dumps({'equal': ok, 'bytes': len(txt)}))
            log(f'LOADER CHECK {dom} {k} {pl}: {"PASS" if ok else "FAIL"}')
            if not ok:
                raise SystemExit('LOADER CHECK FAILED')
            continue
        (OUT / 'bench' / f'{dom}_score512_{k}__{pl}.json').write_text(txt)
        log(f'{dom} {k} {pl}: score512 written ({time.time() - t1:.0f}s)')
        write_va2(dom, k, pl, CAP512, raw_all[valid], E, H, labs, {b: [tuple(x) for x in sc[b]['picks']] for b in labs}, nfg_rows(dom)[valid])
        del raw_all


# ---------------------------------------------------------------------------------------------- Amendment 2: VA2, VA_excess, partial
N_NULL = 50


def nfg_rows(dom):
    """visible-animal tokens (M_t tokens) per codes row (rows.parquet order); cached at BEE/<dom>/nfg.npy."""
    f = BEE / dom / 'nfg.npy'
    if f.exists():
        return np.load(f)
    R = pd.read_parquet(BB.BEE / dom / 'codes' / 'rows.parquet')
    out = []
    for o in pd.unique(R.obs.values):
        z = np.load(BB.T.STORE / dom / BB.T.VER / 'videos' / dom / o / 'index.npz')
        c = np.r_[0, np.cumsum((z['flag'] & 1) > 0)]
        out.append(np.diff(c[z['ptr']]).astype(np.int32))
    n = np.concatenate(out)
    assert len(n) == len(R), (len(n), len(R))
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f'nfg.{os.getpid()}.npy')
    np.save(tmp, n)
    os.replace(tmp, f)
    return n


def _rank(x):
    from scipy.stats import rankdata
    return rankdata(x)


def partial_spearman(a, b, Z):
    """Spearman partial correlation of a, b given covariates Z (n, q): ranks regressed on ranks of Z, residual correlation."""
    if len(a) < MIN_VID or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float('nan')
    D = np.column_stack([np.ones(len(a))] + [_rank(z) for z in Z.T])
    ra, rb = _rank(a), _rank(b)
    ea = ra - D @ np.linalg.lstsq(D, ra, rcond=None)[0]
    eb = rb - D @ np.linalg.lstsq(D, rb, rcond=None)[0]
    if ea.std() == 0 or eb.std() == 0:
        return float('nan')
    return float(np.corrcoef(ea, eb)[0, 1])


class Held:
    """held-out videos of one direction: row groups, human summaries, covariates (computed once, reused by every neuron)."""

    def __init__(self, y, vcode, sel, held, nfg):
        self.y, self.sel = y, sel
        vs = np.unique(vcode[held])
        self.groups = [held[vcode[held] == v] for v in vs]
        self.Hm = np.array([video_summary(y[r]) for r in self.groups])
        self.Z = np.array([[nfg[r].mean(), len(r)] for r in self.groups], np.float64) if nfg is not None else None
        self.p = float(y[sel].mean())


def va2_direction(c, Hd):
    """Amendment 2 VA of one neuron (raw / pooled code c over all scored rows) on one direction (Held).
    threshold = max(selection-half (1 - p) quantile, 0), on = c > threshold (code-0 frames always off); latency drops videos with
    no event on either side; duration drops videos with no event on one side."""
    from scipy.stats import spearmanr
    cs = c[Hd.sel]
    q = float(np.quantile(cs, 1 - Hd.p)) if Hd.p > 0 else float(np.max(cs))
    th = max(q, 0.0)
    on = c > th
    N = np.array([video_summary(on[r]) for r in Hd.groups])
    ev_n, ev_h = N[:, 1] > 0, Hd.Hm[:, 1] > 0
    out = {'threshold': th, 'target_rate': Hd.p, 'achieved_rate': float(on[Hd.sel].mean()), 'n_videos': len(Hd.groups),
           'n_videos_event_neuron': int(ev_n.sum()), 'n_videos_event_human': int(ev_h.sum())}
    for j, k in enumerate(SUMM):
        ok = np.isfinite(N[:, j]) & np.isfinite(Hd.Hm[:, j])
        if k == 'latency_s':
            ok &= ev_n | ev_h
        out[f'n_{k}'] = int(ok.sum())
        a, b = N[ok, j], Hd.Hm[ok, j]
        good = ok.sum() >= MIN_VID and np.ptp(a) > 0 and np.ptp(b) > 0
        out[k] = float(spearmanr(a, b)[0]) if good else float('nan')
        out[f'partial_{k}'] = partial_spearman(a, b, Hd.Z[ok]) if (good and Hd.Z is not None) else float('nan')
    v = [out[k] for k in SUMM if np.isfinite(out[k])]
    out['VA2'] = float(np.mean(v)) if v and len(Hd.groups) >= MIN_VID else float('nan')
    return out


def va2_block(raw, E, H, labs, picks, nfg, ncand):
    """raw: (scored rows, >= ncand) raw / pooled codes; picks: {b: [(sn, h, qa, qn), ...]} (the AP pick qn is scored);
    null = N_NULL random eligible latents among 0..ncand-1 (raw > 0 on >= AN.ELIG of the scored frames, pick excluded)."""
    import analysis as AN
    vcode = pd.factorize(E.obs.values)[0].astype(np.int64)
    elig = np.flatnonzero((raw[:, :ncand] > 0).mean(0) >= AN.ELIG)
    hd, out = {}, {}
    for bi, b in enumerate(labs):
        y = E[b].values.astype(bool)
        per = []
        for di, (sn, h, _, qn) in enumerate(picks[b]):
            if (sn, h, b) not in hd:
                hd[(sn, h, b)] = Held(y, vcode, np.flatnonzero(H[sn] == h), np.flatnonzero(H[sn] == 1 - h), nfg)
            Hd = hd[(sn, h, b)]
            r = va2_direction(raw[:, qn].astype(np.float64), Hd)
            pool_ = elig[elig != qn]
            nul = np.random.default_rng([212, bi, di]).choice(pool_, min(N_NULL, len(pool_)), replace=False)
            nv = [va2_direction(raw[:, j].astype(np.float64), Hd)['VA2'] for j in nul]
            r['null_VA2_mean'] = float(np.nanmean(nv)) if np.isfinite(nv).any() else float('nan')
            r['null_n'] = int(np.isfinite(nv).sum())
            r['VA2_excess'] = r['VA2'] - r['null_VA2_mean']
            r['pick'] = int(qn)
            per.append(r)
        agg = {}
        for k in per[0] if per else []:
            if k == 'pick':
                continue
            vals = [q[k] for q in per if np.isfinite(q[k])]
            agg[k] = float(np.mean(vals)) if vals else float('nan')
        agg['dirs_defined_VA2'] = int(sum(np.isfinite(q['VA2']) for q in per))
        agg['per_dir'] = per
        out[b] = agg
    return out


def cmd_va2(a):
    """VA2 / VA2_excess / partial for budget 512 (picks of score512) or 4096 (picks of the original 4,096 score), from the raw
    codes (pooled per --pools); no HMM refit. -> OUT/bench/<D>_va2_<budget>_<K>__<P>.json"""
    dom, k, bud = a.dom, a.key, int(a.budget)
    R = pd.read_parquet(BB.BEE / dom / 'codes' / 'rows.parquet')
    E, valid, labs, H = BB.frame_table(dom, R)
    st_all = BB.starts_of(R.obs.values)
    nfg = nfg_rows(dom)[valid]
    t0 = time.time()
    if bud == CAP512:
        raw0 = read_codes(code512_path(dom, k), CAP512)
    else:
        f = code_path(dom, k)
        if not f.exists():
            raise SystemExit(f'budget 4096 needs the full codes {f}')
        raw0 = read_codes(f)
    log(f'{dom} {k}: codes read ({time.time() - t0:.0f}s), shape {raw0.shape}')
    for pl in a.pools.split(','):
        sc = score512_of(dom, k, pl) if bud == CAP512 else score_of(dom, k, pl)
        if sc is None:
            raise SystemExit(f'no {"score512" if bud == CAP512 else "score"} json for {dom} {k} {pl}')
        picks = {b: [tuple(x) for x in sc['pon'][b]['picks']] for b in labs}
        write_va2(dom, k, pl, bud, pool(raw0, st_all, pl)[valid], E, H, labs, picks, nfg)


def write_va2(dom, k, pl, bud, raw, E, H, labs, picks, nfg):
    t1 = time.time()
    res = {'dom': dom, 'key': k, 'pool': pl, 'budget': bud, 'n_null': N_NULL, 'beh': va2_block(raw, E, H, labs, picks, nfg, bud)}
    (OUT / 'bench').mkdir(parents=True, exist_ok=True)
    (OUT / 'bench' / f'{dom}_va2_{bud}_{k}__{pl}.json').write_text(json.dumps(res, indent=1, default=float))
    log(f'{dom} {k} {pl}: va2 budget {bud} written ({time.time() - t1:.0f}s)')


# ---------------------------------------------------------------------------------------------- decision (v212_prereg.md, literal)
def score512_of(dom, k, pl):
    f = OUT / 'bench' / f'{dom}_score512_{k}__{pl}.json'
    return json.loads(f.read_text()) if f.exists() else None


def score_of(dom, k, pl):
    f = (BB.OUT / 'bench' / f'{dom}_score_{k}.json') if (is_base(k) and pl == 'none') else (OUT / 'bench' / f'{dom}_score_{k}__{pl}.json')
    return json.loads(f.read_text()) if f.exists() else None


def decide(arm_scores, base_scores, va=()):
    """arm_scores / base_scores: {dom: [3 score dicts]} -> decision dict (rule C1-C5 of the pre-registration; va: the video-level
    fields of C6 - ('VA',) = Amendment 1, ('VA2', 'VA2_excess') = Amendment 2, every field must pass; behaviours with an
    undefined value for an arm or the base are left out of that field's mean)."""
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
    c6 = []
    for f in va:
        dva = {}
        for dom in BENCH:
            A, B = arm_scores[dom], base_scores[dom]
            d = []
            for b in B[0]['labels']:
                av = [s['pon'][b][f] for s in A]
                bv = [s['pon'][b][f] for s in B]
                beh[f'{dom}:{b}'][f] = {'arm_seeds': av, 'base_seeds': bv}
                if np.all(np.isfinite(av)) and np.all(np.isfinite(bv)):
                    d.append(float(np.mean(av) - np.mean(bv)))
            dva[dom] = float(np.mean(d)) if d else float('nan')
        Dm[f] = float(np.nanmean(list(dva.values())))
        for dom in BENCH:
            per_dom[dom][f] = dva[dom]
        c6.append(bool(Dm[f] > 0 and sum(dva[d] > 0 for d in BENCH) >= 2))
    if va:
        c[f'C6 for each of {", ".join(va)}: benchmark-equal mean delta > 0 and per-benchmark mean delta > 0 on >= 2 of 3 benchmarks'] = all(c6)
    return {'delta_benchmark_equal_mean': Dm, 'delta_per_benchmark': per_dom, 'positive_cells_AP_top3': f'{pos}/{cells}',
            'noninferiority_fails': f'{ni_fail}/{3 * cells // 2}', 'criteria': c, 'stronger': all(c.values()), 'behaviours': beh}


def identities():
    """the three pre-registered identity checks -> {name: pass}; the report refuses to run unless all pass."""
    def js(f):
        return json.loads(f.read_text()) if f.exists() else {}
    return {'training (cal PREDk16_s3001, 5,001 steps)': js(OUT / 'train' / 'cal_idcheck.json').get('identity', {}).get('pass') is True,
            'codes (cal PREDk16_s3001, 3 videos)': js(OUT / 'bench' / 'cal_codes_idcheck.json').get('equal') is True,
            'scorer (cal PREDk16_s3001)': js(OUT / 'bench' / 'cal_score_PREDk16_s3001__none.json').get('identity_vs_v210', {}).get('mismatches') == []}


def table(cands, load, base, va, J, L, win_key):
    hdr = ('| arm | dAUROC | dAP | dprecision@top3/video |' + ''.join(f' d{f} |' for f in va) + ' per benchmark dAP (cal / mab / crim) |'
           ' per benchmark dtop3 |' + ''.join(f' per benchmark d{f} |' for f in va) + ' positive AP+top3 cells | non-inferiority fails | criteria | STRONGER |')
    L += [hdr, '|' + '---|' * (hdr.count('|') - 1)]
    for arm, ks, pl in cands:
        sc = {d: [load(d, k, pl) for k in ks] for d in BENCH}
        miss = [(d, k) for d in BENCH for k, s in zip(ks, sc[d]) if s is None]
        if miss:
            L.append(f'| {arm} | INCOMPLETE - missing {miss} |')
            J['arms'][arm] = {'missing': miss}
            continue
        r = decide(sc, base, va)
        J['arms'][arm] = r
        Dm, pdm = r['delta_benchmark_equal_mean'], r['delta_per_benchmark']
        pb = lambda m: ' / '.join(f'{pdm[d][m]:+.4f}' for d in BENCH)  # noqa: E731
        L.append(f'| {arm} | {Dm["AUROC"]:+.4f} | {Dm["AP"]:+.4f} | {Dm["top3vid"]:+.4f} |' + ''.join(f' {Dm[f]:+.4f} |' for f in va) +
                 f' {pb("AP")} | {pb("top3vid")} |' + ''.join(f' {pb(f)} |' for f in va) + f' {r["positive_cells_AP_top3"]} | {r["noninferiority_fails"]} | ' +
                 ''.join('Y' if v else 'n' for v in r['criteria'].values()) + f' | {"YES" if r["stronger"] else "no"} |')
    ok = {k: v for k, v in J['arms'].items() if v.get('stronger')}
    best = lambda ks: max(ks, key=lambda k: ok[k]['delta_benchmark_equal_mean'][win_key]) if ks else None  # noqa: E731
    J['winner_overall'] = best(list(ok))
    J['winner_trained'] = best([k for k in ok if not k.startswith('R-')])
    J['winner_readout'] = best([k for k in ok if k.startswith('R-')])
    L += ['', f'Winner (largest benchmark-equal delta {win_key} among STRONGER arms): overall **{J["winner_overall"]}**; trained '
              f'**{J["winner_trained"]}**; readout **{J["winner_readout"]}**. None = keep PREDk16.', '']


def with_va2(load, bud):
    """score loader + the Amendment 2 fields of the matching va2 file (None if either is missing)."""
    def f(dom, k, pl):
        s = load(dom, k, pl)
        g = OUT / 'bench' / f'{dom}_va2_{bud}_{k}__{pl}.json'
        if s is None or not g.exists():
            return None
        v = json.loads(g.read_text())['beh']
        for b in s['labels']:
            s['pon'][b].update({x: v[b][x] for x in ('VA2', 'VA2_excess')})
        return s
    return f


def cmd_report(a):
    idc = identities()
    if not all(idc.values()):
        raise SystemExit(f'IDENTITY CHECKS NOT ALL PASSED: {idc}')
    cands = [(arm, keys(arm), 'none') for arm in TRAINED] + [(f'R-{p}', keys('PREDk16'), p) for p in POOLS]
    prim = a.primary or 'NOT YET CHOSEN by the user'
    L = ['# ECI v2.12 - temporal variants vs PREDk16 on CalMS21 / MABe22 / CRIM13', '',
         'Pre-registration: scripts/eci/v2/v212_prereg.md (+ Amendments 1, 2). delta = seed-mean(arm) - seed-mean(PREDk16); P(on) readout '
         'for AUROC / AP, raw (pooled for R arms) code for precision@top3/video and the video-level agreement; benchmark-equal mean = mean '
         'over the 3 benchmarks of the mean over behaviours. CalMS21 VA is low-powered (~9-10 held-out videos per direction). '
         'Identity checks: ' + ', '.join(f'{k} PASS' for k in idc), '', f'**Primary neuron budget: {prim}.**', '']
    out = {'identities': idc, 'primary_budget': prim}
    secs = [('amendment2_budget512', '## Amendment 2, budget (a) latents 0-511: C1-C6 (VA2 and VA2_excess), winner by delta VA2_excess',
             with_va2(score512_of, CAP512), ('VA2', 'VA2_excess'), 'VA2_excess'),
            ('amendment2_budget4096', '## Amendment 2, budget (b) all 4,096 latents: C1-C6 (VA2 and VA2_excess), winner by delta VA2_excess',
             with_va2(score_of, 4096), ('VA2', 'VA2_excess'), 'VA2_excess'),
            ('amendment1_as_written', '## Amendment 1 as written (superseded by Amendment 2): latents 0-511, C1-C6 on VA, winner by delta VA',
             score512_of, ('VA',), 'VA'),
            ('original', '## Original rule (superseded by Amendment 1): all 4,096 latents, C1-C5, winner by delta precision@top3/video',
             score_of, (), 'top3vid')]
    for name, title, load, va, win in secs:
        L += [title, '']
        J = {'arms': {}}
        base = {d: [load(d, k, 'none') for k in keys('PREDk16')] for d in BENCH}
        miss = [(d, k) for d in BENCH for k, s in zip(keys('PREDk16'), base[d]) if s is None]
        if miss:
            L += [f'INCOMPLETE - missing baseline inputs: {miss}', '']
        else:
            table(cands, load, base, va, J, L, win)
        out[name] = J
    (OUT / 'tables.md').write_text('\n'.join(L) + '\n')
    (OUT / 'summary.json').write_text(json.dumps(out, indent=1, default=float))
    print('\n'.join(L))


def cmd_lists(a):
    """stdout: 'T <series>/<obs>' for the pool train-role videos, 'R <series>/<obs>' for every other video (staging wrapper);
    --scored: only the scored videos, all as 'T'."""
    tr = set(BB.roles(a.dom)['scored' if a.scored else 'train'])
    if a.scored:
        print('\n'.join(f'T {a.dom}/{o}' for o in sorted(tr)))
        return
    for s, o, _ in BB.manifest(a.dom):
        print('T' if o in tr else 'R', f'{s}/{o}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('step', choices=('codes', 'codes512', 'score', 'score512', 'va2', 'nfg', 'report', 'lists'))
    p.add_argument('--verify', action='store_true', help='score512: recompute and compare with the existing output, write nothing else')
    p.add_argument('--primary', default='', help='report: primary neuron budget as chosen by the user')
    p.add_argument('--budget', default='512', choices=('512', '4096'), help='va2: neuron budget')
    p.add_argument('--scored', action='store_true', help='lists: scored videos only')
    p.add_argument('--dom', default='cal', choices=BENCH)
    p.add_argument('--arm', default='PB')
    p.add_argument('--key', default='')
    p.add_argument('--pool', default='none', choices=('none',) + POOLS)
    p.add_argument('--pools', default='none', help='score512: comma list of pools')
    p.add_argument('--idcheck', action='store_true')
    p.add_argument('--store_root', default='', help='staged copy of eci_tokens/v2_full (codes only; default: the BeeGFS store)')
    a = p.parse_args()
    {'codes': cmd_codes, 'score': cmd_score, 'report': cmd_report, 'lists': cmd_lists, 'score512': cmd_score512, 'codes512': cmd_codes512,
     'va2': cmd_va2, 'nfg': lambda a: log(f'nfg {a.dom}: {len(nfg_rows(a.dom)):,} rows')}[a.step](a)


if __name__ == '__main__':
    main()
