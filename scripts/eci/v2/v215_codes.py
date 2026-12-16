"""
ECI v2.15 codes for the SCORED frames only (mice: the v2.13 edge-excluded eval table, 144 videos, 863,424 rows, latents
0-511; ants: the v2.5 / v2.9 ants code rows = first 10 min of the 147 v3 + v4 videos at 5 fps, 440,412 rows, all latents).

One array task = one node: stages its videos from BeeGFS to /localhome (P streams; ants: only the byte prefix the first
10 min need, sparse file), encodes each video with the dictionaries that exist (SAE=, e.g. the reference V_s1001 for the
identity check), keeps the staged copy, then waits for the dictionaries still training (LATER=, their train.json) and
encodes them from the local copy. Encode loop = v212e_codes.encode_video (windows of 100 frames from L = 2, token batches of
32,768, threshold encode, max over the frame's M_t tokens), with the V input for keys whose arm uses it (V, VPk16):
x_t + (x_{t+1} - x_{t-1}) / 2 in float32 (= v21_train.arm_inputs 'V' at code time).

Steps
  plan   --dom D --ntask N                         -> results/vision/eci_v215/plan/<D>_n<N>.json
  encode --dom D --plan P --task i --root R --work W --sae K=DIR,... [--later K=DIR,...] [--cap C]
         -> W/shards/<key>_t<i>.npy (rows of this task in plan order) + index_t<i>.json; identity vs the stored codes
            of V_s1001 when it is among --sae (mice: eci_codes/v2_12s/first512/V_s1001.npy; ants: v2_3 cache raw)
  build  --dom D --plan P --shards S --key K        -> mice: eci_codes/v2_15/first512/K.npy (rows.parquet order);
            ants: eci_codes/v2_15/ants/cache/K_{raw,pon}.npy aligned to v23_ants.table (P(on) = v22_full.pon_fast on the
            5 fps spans, as v25_eval.cmd_cache)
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

REPO = Path('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference')
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts/eci/v2'))
import v212e_codes as E2  # noqa: E402

SRC = E2.STORE
VER, L = E2.VER, E2.L
B25 = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_5')
B15 = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_15')
OUT = REPO / 'results/vision/eci_v215'
CAP = {'mice': 512, 'ants': 4096}
REF = {'mice': Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_12s/first512/V_s1001.npy'),
       'ants': Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_3/ants/cache/V_s1001_raw.npy')}
V_ARMS = ('V', 'VPk16')
log = E2.log


def rows(dom):
    R = pd.read_parquet(B25 / dom / 'codes' / 'rows.parquet')
    assert not R.edge.any()
    return R


def cmd_plan(a):
    R = rows(a.dom)
    man = E2.manifest(a.dom)
    g = R.groupby(['series', 'obs'], sort=False).agg(hi=('fi', 'max'), T=('T', 'first'))
    vids = []
    for (s, o), r in g.iterrows():
        assert man[(s, o)]['frames'] == r['T']
        tenc = int(min(r['T'], r['hi'] + 1 + L))
        vids.append([s, o, int(r['T']), tenc, int(man[(s, o)]['bytes'] * tenc / r['T'])])
    tasks = [[] for _ in range(a.ntask)]
    load = np.zeros(a.ntask)
    for v in sorted(vids, key=lambda v: -v[4]):
        i = int(np.argmin(load))
        tasks[i].append(v)
        load[i] += v[4]
    p = {'dom': a.dom, 'ntask': a.ntask, 'videos': len(vids), 'approx_bytes': int(load.sum()), 'tasks': tasks}
    f = OUT / 'plan' / f'{a.dom}_n{a.ntask}.json'
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(p, indent=1))
    log(f'plan {a.dom}: {len(vids)} videos, ~{load.sum() / 1e9:.0f} GB, per task {load.min() / 1e9:.1f}-{load.max() / 1e9:.1f} GB -> {f}')


def stage(dom, root, ser, obs, tenc):
    """index + the tok.f16 byte prefix frames 0..tenc-1 need (sparse file of the full size)."""
    s, d = SRC / dom / VER / 'videos' / ser / obs, root / dom / VER / 'videos' / ser / obs
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    (d / 'index.npz').write_bytes((s / 'index.npz').read_bytes())
    ptr = np.load(d / 'index.npz')['ptr']
    hi = int(ptr[tenc]) * 2048
    fs, fd = os.open(s / 'tok.f16', os.O_RDONLY), os.open(d / 'tok.f16', os.O_WRONLY | os.O_CREAT, 0o644)
    try:
        os.ftruncate(fd, os.fstat(fs).st_size)
        buf = bytearray(16 << 20)
        off = 0
        while off < hi:
            n = os.preadv(fs, [memoryview(buf)[:min(len(buf), hi - off)]], off)
            assert n > 0
            os.pwrite(fd, memoryview(buf)[:n], off)
            off += n
    finally:
        os.close(fs)
        os.close(fd)
    return hi, time.time() - t0


def encode_video(V, saes, tenc, dev, cap, chunk=32768, wf=100):
    """{key: (tenc, cap) fp16} frame-max codes, frames L..tenc-L-1 (others zero); V-input keys get x + (x+1 - x-1) / 2."""
    import torch
    cw = {k: min(cap, sae.n_latents) for k, (sae, _) in saes.items()}  # ants: cap 4096, V has 2,048 latents
    out = {k: np.zeros((tenc, cw[k]), np.float16) for k in saes}
    needv = any(k.split('_s')[0] in V_ARMS for k in saes)
    ntok = 0
    for i0 in range(L, tenc - L, wf):
        i1 = min(tenc - L, i0 + wf)
        W = V.window(i0, i1)
        c = np.flatnonzero(((W['flag'] & 1) > 0) & (W['fi'] >= i0) & (W['fi'] < i1))
        if not len(c):
            continue
        x = torch.from_numpy(W['tok'][c]).to(dev)
        if needv:
            key = W['fi'].astype(np.int64) * 65536 + W['pos']
            nb = {}
            for s in (-1, 1):
                q = key[c] + s * 65536
                j = np.minimum(np.searchsorted(key, q), len(key) - 1)
                if not (key[j] == q).all():
                    raise SystemExit(f'MISSING NEIGHBOUR at lag {s}')
                nb[s] = torch.from_numpy(W['tok'][j]).to(dev).float()
            xv = x.float() + (nb[1] - nb[-1]) / 2
        fl = torch.from_numpy((W['fi'][c] - i0).astype(np.int64)).to(dev)
        ntok += len(c)
        for k, (sae, norm) in saes.items():
            xi = xv if k.split('_s')[0] in V_ARMS else x.float()
            m = torch.zeros((i1 - i0, sae.n_latents), device=dev)
            with torch.no_grad():
                for b0 in range(0, len(xi), chunk):
                    cc = sae.encode(norm(xi[b0:b0 + chunk]), mode='threshold')
                    m.index_reduce_(0, fl[b0:b0 + chunk], cc.float(), 'amax', include_self=True)
            out[k][i0:i1] = m.half().cpu().numpy()[:, :cw[k]]
    return out, ntok


def cmd_encode(a):
    import torch
    from src.eci.v2 import sae as SA
    import v21_train as T
    root, work = Path(a.root), Path(a.work)
    T.STORE = root
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', 8)))
    log(f'device {dev}' + (f' ({torch.cuda.get_device_name(0)})' if dev.type == 'cuda' else ''))
    cap = a.cap or CAP[a.dom]
    vids = json.loads(Path(a.plan).read_text())['tasks'][a.task]
    R = rows(a.dom)
    (root / a.dom / VER).mkdir(parents=True, exist_ok=True)
    (root / a.dom / VER / 'manifest.json').write_bytes((SRC / a.dom / VER / 'manifest.json').read_bytes())
    ex = ThreadPoolExecutor(a.streams)
    t0 = time.time()
    futs = [ex.submit(stage, a.dom, root, s, o, te) for s, o, _, te, _ in vids]
    rix = []
    for s, o, T_, te, _ in vids:
        g = R[(R.series.values == s) & (R.obs.values == o)]
        assert int(g['T'].iloc[0]) == T_ and g.fi.max() < te - L and g.fi.min() >= L
        rix.append((g.index.values, g.fi.values.astype(np.int64)))
    np.save(work / f'rows_t{a.task}.npy', np.concatenate([r for r, _ in rix]))

    def run(spec, wait_train):
        sp = E2.parse_sae(spec)
        if wait_train:
            for k, p in sp.items():
                tw = time.time()
                while not (p.parent / 'train.json').exists():
                    if (p.parent.parent / 'SKIP_LATER').exists():
                        log(f'SKIP_LATER: not encoding {k}')
                        return []
                    time.sleep(60)
                log(f'{k}: train.json present (waited {time.time() - tw:.0f}s)')
        saes = {k: SA.load(p, dev) for k, p in sp.items()}
        acc = {k: [] for k in saes}
        tb, ts, te_s, nb = 0.0, 0.0, 0.0, 0
        for vi, ((s, o, T_, tenc, _), f, (ri, fi)) in enumerate(zip(vids, futs, rix)):
            tw = time.time()
            b, st_s = f.result()
            tb += time.time() - tw
            nb += b
            ts = max(ts, st_s)
            tt = time.time()
            V = T.Video(a.dom, s, o)
            assert len(V.k) == T_
            codes, ntok = encode_video(V, saes, tenc, dev, cap)
            for k in saes:
                acc[k].append(codes[k][fi])
            del V
            if not a.later:  # no second pass: free the staged copy (bounds /localhome use to the videos in flight)
                (root / a.dom / VER / 'videos' / s / o / 'tok.f16').unlink()
            te_s += time.time() - tt
            log(f'{list(saes)[0]}..: {vi + 1}/{len(vids)} {s}/{o}: {tenc} frames, {ntok:,} tokens, {b / 1e9:.2f} GB staged '
                f'({b / 1e6 / max(st_s, 1e-3):.1f} MB/s this video), encode {time.time() - tt:.0f}s; waited for staging {tb:.0f}s total')
        sh = work / 'shards'
        sh.mkdir(exist_ok=True)
        for k in saes:
            np.save(sh / f'{k}_t{a.task}.npy', np.concatenate(acc[k]))
        log(f'encoded {list(saes)}: {len(vids)} videos, {nb / 1e9:.1f} GB staged, wall {time.time() - t0:.0f}s, waiting {tb:.0f}s, encode {te_s:.0f}s')
        return list(saes)
    done = run(a.sae, False) if a.sae else []
    if 'V_s1001' in done:  # identity vs the stored codes of the same dictionary
        mine = np.load(work / 'shards' / f'V_s1001_t{a.task}.npy').astype(np.float32)
        ri = np.load(work / f'rows_t{a.task}.npy')
        if a.dom == 'mice':
            ref = np.asarray(np.load(REF['mice'], mmap_mode='r')[np.sort(ri)], np.float32)[np.argsort(np.argsort(ri))]
            mine = mine[:, :512]
        else:
            ref = None
        if ref is not None:
            d = np.abs(mine - ref)
            rec = {'key': 'V_s1001', 'dom': a.dom, 'task': a.task, 'rows': int(len(ri)), 'max_abs_diff': float(d.max()),
                   'frac_values_equal': float((d == 0).mean()), 'frac_rows_equal': float((d.max(1) == 0).mean()),
                   'active_set_equal_frac_rows': float(((mine > 0) == (ref > 0)).all(1).mean())}
            log(f'IDENTITY {json.dumps(rec)}')
            (work / 'shards' / f'identity_t{a.task}.json').write_text(json.dumps(rec))
    if a.later:
        run(a.later, True)
    ex.shutdown()
    log(f'task {a.task} done ({time.time() - t0:.0f}s)')


def cmd_build(a):
    p = json.loads(Path(a.plan).read_text())
    R = rows(a.dom)
    sh = Path(a.shards)
    out = None
    seen = np.zeros(len(R), bool)
    for t in range(p['ntask']):
        ri = np.load(sh / f'rows_t{t}.npy')
        X = np.load(sh / f'{a.key}_t{t}.npy')
        if out is None:
            out = np.zeros((len(R), X.shape[1]), np.float16)
        assert len(ri) == len(X) and not seen[ri].any()
        out[ri], seen[ri] = X, True
    assert seen.all(), f'{(~seen).sum()} rows missing'
    if a.dom == 'mice':
        od = B15 / 'first512'
        od.mkdir(parents=True, exist_ok=True)
        np.save(od / f'{a.key}.npy.tmp.npy', out[:, :512])
        os.replace(od / f'{a.key}.npy.tmp.npy', od / f'{a.key}.npy')
        log(f'build mice {a.key}: {out.shape}, frames with any code > 0: {(out.max(1) > 0).mean():.4f} -> {od / (a.key + ".npy")}')
        return
    import v22_full as VF
    import v23_ants as AN
    F = AN.table()
    raw = out.astype(np.float32)
    st = np.r_[0, np.flatnonzero((R.obs.values[1:] != R.obs.values[:-1]) | (R.series.values[1:] != R.series.values[:-1])) + 1, len(R)]
    P, it = VF.pon_fast(raw, st)
    rix = pd.Series(np.arange(len(R)), index=pd.MultiIndex.from_arrays([R.series.values, R.obs.values, R.k.values])).reindex(
        pd.MultiIndex.from_arrays([F.series.values, F.obs.astype(str).values, F.k.values])).values
    assert not np.isnan(rix).any()
    rix = rix.astype(np.int64)
    od = B15 / 'ants' / 'cache'
    od.mkdir(parents=True, exist_ok=True)
    if a.key.startswith('V_'):  # 5 fps rows for the clip gallery (v213_clips raw_source, patched in v215_clips.py)
        (B15 / 'ants' / 'codes').mkdir(parents=True, exist_ok=True)
        np.save(B15 / 'ants' / 'codes' / f'{a.key}_max.npy', out)
    np.save(od / f'{a.key}_pon.npy', P[rix])
    np.save(od / f'{a.key}_raw.npy', raw[rix].astype(np.float16))
    log(f'build ants {a.key}: raw {raw.shape}, HMM iterations median {np.median(it):.0f}; cache {P[rix].shape} -> {od}')
    if a.key == 'V_s1001':
        ref = np.load(REF['ants']).astype(np.float32)
        d = np.abs(raw[rix] - ref)
        log(f'IDENTITY ants V_s1001 raw vs v2_3 cache: max abs diff {d.max():.5f}, values equal {(d == 0).mean():.5f}, '
            f'rows equal {(d.max(1) == 0).mean():.4f}, active sets equal {((raw[rix] > 0) == (ref > 0)).all(1).mean():.4f}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('step', choices=('plan', 'encode', 'build'))
    p.add_argument('--dom', required=True, choices=('mice', 'ants'))
    p.add_argument('--ntask', type=int, default=24)
    p.add_argument('--plan', default='')
    p.add_argument('--task', type=int, default=0)
    p.add_argument('--root', default='')
    p.add_argument('--work', default='')
    p.add_argument('--sae', default='')
    p.add_argument('--later', default='')
    p.add_argument('--cap', type=int, default=0)
    p.add_argument('--streams', type=int, default=3)
    p.add_argument('--shards', default='')
    p.add_argument('--key', default='')
    a = p.parse_args()
    {'plan': cmd_plan, 'encode': cmd_encode, 'build': cmd_build}[a.step](a)


if __name__ == '__main__':
    main()
