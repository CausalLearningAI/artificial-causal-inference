"""
ECI v2.12e: lab NES codes for ANY set of v2 dictionaries from ONE read of the token store, split across many nodes.

Why: on 2026-12-14 BeeGFS reads ran at ~3 MB/s per stream (results/vision/eci_v212e/iotest); the lab stores are large
(mice 432 NES videos = 1.45 TB, ants 232 = 0.32 TB, frogs 153 = 0.17 TB). Each array task (v212e_codes.sh) copies ITS
videos to /localhome (parallel streams), encodes them with every dictionary given (all seeds / arms share one read), and
writes only latents 0..cap-1 (default 512) of the per-frame max code: mice 2.65 GB per dictionary instead of 21 GB.

The encode loop is the one of the reference codes, per domain (same windows, same token batches, same ops):
  mice / ants  'v25'  = scripts/eci/v2/v25_train.cmd_codes as run by v2nes_codes.py (the existing NES codes of
                PREDk16_s2901 / PREDk_s2703): frames L..T-L-1 in windows of 100 frames from L, token batches of 32,768,
                x_t input (arm N), threshold encode, max over the frame's M_t tokens; the first / last L = 2 frames of a video
                copy the nearest computed frame (v2nes_codes.cmd_layout).
  frogs        'v210' = scripts/eci/v2/v210_bench.cmd_codes (the v2.10 frogs codes): every frame, windows of 600 frames
                from 0, token batches of 65,536.
The reference mice / ants codes were computed on CPU and the frogs codes on GPU; --device picks either.

Steps
  plan    --dom D --ntask N          -> results/vision/eci_v212e/plan/<D>_n<N>.json (videos split by bytes, LPT)
  encode  --dom D --plan P --task i --sae KEY=DIR,... --store_root R --work W [--only ser/obs,...] [--device cpu|cuda]
          [--wait_sae: first wait until every dictionary's train.json exists (dictionaries still training); a file
           SKIP_LATER in the dictionaries' parent folder ends the wait without encoding]
          per video: waits for <R>/<D>/v2.1_m5/videos/<ser>/<obs>/.staged (written by the stager), encodes, deletes the
          staged tok.f16, keeps W/<key>/<ser>__<obs>.npy (T x cap fp16) and W/n_fg/<ser>__<obs>.npy; then packs one shard
          per key: W/shards/<key>_t<i>.npy + W/shards/index_t<i>.json (copied to BeeGFS by the wrapper)
  check   --dom D --key K --work W --ref REF    bit-for-bit comparison of W/<key>/*.npy with a reference layout codes
          folder (codes_max.npy + the v2nes layout) or the v2.10 frogs codes (<key>.npy + rows.parquet), first cap columns
  layout  --dom D --key K --plan P --shards S --out O   shards -> NES layout O/<nesdom>/nes_codes/v2tmp_<key>/
          {codes_max.npy (fp16, cap columns), n_fg.npy, config.json, DONE}; nesdom = mice | ants | frogs + tadpoles
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference')
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts/eci/v2'))
STORE = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_tokens/v2_full')
VER = 'v2.1_m5'
BEEN = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_nes')  # existing NES codes + layout.parquet (mice / ants)
OUT = REPO / 'results/vision/eci_v212e'
L = 2
STYLE = {'mice': dict(start=L, wf=100, chunk=32768, edge='copy'),
         'ants': dict(start=L, wf=100, chunk=32768, edge='copy'),
         'frogs': dict(start=0, wf=600, chunk=65536, edge='compute')}
FROG_LAYOUT = {'frogs': ('juv', REPO / 'dataset/frogs/eci/annotations.csv'),
               'tadpoles': ('tad', REPO / 'dataset/frogs/eci_tadpole_r4/annotations.csv')}


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def manifest(dom, root=STORE):
    m = json.loads((Path(root) / dom / VER / 'manifest.json').read_text())
    return {(v['series'], v['obs']): v for v in m['videos_list']}


def vname(ser, obs):
    return f'{ser}__{obs}'


# ---------------------------------------------------------------------------------------------- plan
def nes_videos(dom):
    """[(series, obs, T)] of the videos the NES layouts need, in layout order."""
    if dom in ('mice', 'ants'):
        lay = pd.read_parquet(BEEN / dom / 'layout.parquet')
        return [(s, o, int(t)) for s, o, t in zip(lay.series, lay.obs, lay['T'])]
    return [(s, o, int(v['frames'])) for (s, o), v in manifest(dom).items()]  # frogs: all 153 store videos


def cmd_plan(a):
    man = manifest(a.dom)
    vids = nes_videos(a.dom)
    for s, o, t in vids:
        assert man[(s, o)]['frames'] == t, f'{s}/{o}: layout T {t} != store frames {man[(s, o)]["frames"]}'
    sz = {(s, o): int(man[(s, o)]['bytes']) for s, o, _ in vids}
    tasks = [[] for _ in range(a.ntask)]
    load = np.zeros(a.ntask)
    for s, o, t in sorted(vids, key=lambda v: -sz[(v[0], v[1])]):  # LPT: biggest video to the least loaded task
        i = int(np.argmin(load))
        tasks[i].append([s, o, t, sz[(s, o)]])
        load[i] += sz[(s, o)]
    p = {'dom': a.dom, 'ntask': a.ntask, 'videos': len(vids), 'bytes': int(sum(sz.values())),
         'task_bytes_min_max': [int(load.min()), int(load.max())], 'tasks': tasks}
    f = OUT / 'plan' / f'{a.dom}_n{a.ntask}.json'
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(p, indent=1))
    log(f'plan {a.dom}: {len(vids)} videos, {p["bytes"] / 1e12:.3f} TB in {a.ntask} tasks, per task '
        f'{load.min() / 1e9:.1f}-{load.max() / 1e9:.1f} GB -> {f}')


def task_videos(a):
    if a.only:
        man = manifest(a.dom, a.store_root or STORE)
        return [(s, o, int(man[(s, o)]['frames'])) for s, o in (x.split('/') for x in a.only.split(','))]
    p = json.loads(Path(a.plan).read_text())
    return [(s, o, t) for s, o, t, _ in p['tasks'][a.task]]


# ---------------------------------------------------------------------------------------------- encode
def encode_video(V, saes, T, dev, style, cap):
    """{key: (T, cap) fp16} frame-max codes of one video; V = v21_train.Video (index + memmap tok)."""
    import torch
    st = style['start']
    stop = T - L if style['edge'] == 'copy' else T
    out = {k: np.zeros((T, cap), np.float16) for k in saes}
    ntok = 0
    for i0 in range(st, stop, style['wf']):
        i1 = min(stop, i0 + style['wf'])
        W = V.window(i0, i1)  # frames i0..i1-1 with 2-frame margins (one contiguous read)
        c = np.flatnonzero(((W['flag'] & 1) > 0) & (W['fi'] >= i0) & (W['fi'] < i1))
        if not len(c):
            continue
        x = torch.from_numpy(W['tok'][c]).to(dev)  # fp16 M_t tokens = feats_t(x, d, 'N', .) of v25_train
        fl = torch.from_numpy((W['fi'][c] - i0).astype(np.int64)).to(dev)
        ntok += len(c)
        for k, (sae, norm) in saes.items():
            m = torch.zeros((i1 - i0, sae.n_latents), device=dev)
            with torch.no_grad():
                for b0 in range(0, len(x), style['chunk']):
                    cc = sae.encode(norm(x[b0:b0 + style['chunk']].float()), mode='threshold')
                    m.index_reduce_(0, fl[b0:b0 + style['chunk']], cc.float(), 'amax', include_self=True)
            out[k][i0:i1] = m.half().cpu().numpy()[:, :cap]
    if style['edge'] == 'copy':  # = v2nes_codes.cmd_layout
        for k in out:
            for f in range(L):
                out[k][f] = out[k][L]
                out[k][T - 1 - f] = out[k][T - 1 - L]
    return out, ntok


def n_fg(V, T):
    m = ((V.flag & 1) > 0).astype(np.int64)
    c = np.r_[0, np.cumsum(m)]
    assert len(V.k) == T
    return (c[V.ptr[1:]] - c[V.ptr[:-1]]).astype(np.int16)


def parse_sae(spec):
    out = {}
    for item in spec.split(','):
        k, d = item.split('=')
        out[k] = Path(d) / 'sae_theta.pt' if Path(d).is_dir() else Path(d)
    return out


def cmd_encode(a):
    import torch
    from src.eci.v2 import sae as SA
    import v21_train as T
    root = Path(a.store_root) if a.store_root else STORE
    T.STORE = root
    dev = torch.device(a.device)
    if a.device == 'cpu':
        torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', 8)))
    style = STYLE[a.dom]
    if a.wait_sae:  # dictionaries still training: v212_train writes train.json after sae_theta.pt
        for k, p in parse_sae(a.sae).items():
            tw = time.time()
            while not (p.parent / 'train.json').exists():
                if (p.parent.parent / 'SKIP_LATER').exists():  # e.g. the baseline won: nothing more to encode
                    log(f'{p.parent.parent / "SKIP_LATER"} present: not waiting for {k}, no codes for this set')
                    return
                time.sleep(60)
            log(f'{k}: {p.parent / "train.json"} present (waited {time.time() - tw:.0f}s)')
    saes = {k: SA.load(p, dev) for k, p in parse_sae(a.sae).items()}
    work = Path(a.work)
    for k in list(saes) + ['n_fg']:
        (work / k).mkdir(parents=True, exist_ok=True)
    vids = task_videos(a)
    log(f'encode {a.dom} task {a.task}: {len(vids)} videos, keys {list(saes)}, device {a.device}, style {style}, cap {a.cap}, '
        f'tf32 {torch.backends.cuda.matmul.allow_tf32}, store {root}')
    t0, wait_s, enc_s, nbytes, ntok_all = time.time(), 0.0, 0.0, 0, 0
    for vi, (ser, obs, T_) in enumerate(vids):
        d = root / a.dom / VER / 'videos' / ser / obs
        tw = time.time()
        if a.wait:
            while not (d / '.staged').exists():
                if (d / '.failed').exists():
                    raise SystemExit(f'staging failed for {ser}/{obs}')
                time.sleep(2)
        wait_s += time.time() - tw
        te = time.time()
        V = T.Video(a.dom, ser, obs)
        assert len(V.k) == T_, (ser, obs, len(V.k), T_)
        codes, ntok = encode_video(V, saes, T_, dev, style, a.cap)
        for k, c in codes.items():
            np.save(work / k / f'{vname(ser, obs)}.npy', c)
        np.save(work / 'n_fg' / f'{vname(ser, obs)}.npy', n_fg(V, T_))
        nbytes += (d / 'tok.f16').stat().st_size
        del V
        if a.wait and not a.keep:  # staged copy no longer needed
            os.remove(d / 'tok.f16')
        enc_s += time.time() - te
        ntok_all += ntok
        log(f'{vi + 1}/{len(vids)} {ser}/{obs}: {T_} frames, {ntok:,} tokens, encode {time.time() - te:.0f}s; total wait for '
            f'staging {wait_s:.0f}s, encode {enc_s:.0f}s')
    sh = work / 'shards'
    sh.mkdir(exist_ok=True)
    idx, r0 = [], 0
    for ser, obs, T_ in vids:
        idx.append([ser, obs, T_, r0])
        r0 += T_
    for k in list(saes) + ['n_fg']:
        X = np.concatenate([np.load(work / k / f'{vname(s, o)}.npy') for s, o, _ in vids])
        np.save(sh / f'{k}_t{a.task}.npy', X)
    rec = {'dom': a.dom, 'task': a.task, 'videos': idx, 'keys': list(saes), 'cap': a.cap, 'device': a.device, 'style': style,
           'tokens': ntok_all, 'store_bytes': nbytes, 'wall_s': time.time() - t0, 'wait_for_staging_s': wait_s,
           'encode_s': enc_s, 'sae': {k: str(p) for k, p in parse_sae(a.sae).items()}, 'host': os.uname().nodename}
    (sh / f'index_t{a.task}.json').write_text(json.dumps(rec, indent=1))
    log(f'encode task {a.task} done: {len(vids)} videos, {ntok_all:,} tokens, {nbytes / 1e9:.1f} GB in {time.time() - t0:.0f}s '
        f'(waiting for staging {wait_s:.0f}s, encoding {enc_s:.0f}s)')


# ---------------------------------------------------------------------------------------------- check
def cmd_check(a):
    work, ref = Path(a.work), Path(a.ref)
    files = sorted((work / a.key).glob('*.npy'))
    assert files, f'no per-video codes in {work / a.key}'
    res = []
    if (ref / 'codes_max.npy').exists():  # v2nes layout (mice / ants)
        lay = pd.read_parquet(BEEN / a.dom / 'layout.parquet')
        lo = {vname(s, o): (int(l), int(t)) for s, o, l, t in zip(lay.series, lay.obs, lay.ann_lo, lay['T'])}
        R = np.load(ref / 'codes_max.npy', mmap_mode='r')
        get = lambda n: np.asarray(R[lo[n][0]:lo[n][0] + lo[n][1], :a.cap])  # noqa: E731
    else:  # v2.10 frogs codes: <key>.npy + rows.parquet (series, obs, k)
        rows = pd.read_parquet(ref / 'rows.parquet')
        R = np.load(ref / f'{a.key}.npy', mmap_mode='r')
        nm = np.array([vname(s, o) for s, o in zip(rows.series.values, rows.obs.values)])

        def get(n):
            ii = np.flatnonzero(nm == n)
            assert (np.diff(ii) == 1).all()
            return np.asarray(R[ii[0]:ii[-1] + 1, :a.cap])
    for f in files:
        got = np.load(f)
        want = get(f.stem)
        assert got.shape == want.shape, (f.stem, got.shape, want.shape)
        g, w = got.astype(np.float32), want.astype(np.float32)
        res.append({'video': f.stem, 'frames': int(len(got)), 'bit_identical': bool(np.array_equal(got.view(np.uint16), want.view(np.uint16))),
                    'n_values_differ': int((got.view(np.uint16) != want.view(np.uint16)).sum()),
                    'max_abs_diff': float(np.abs(g - w).max()), 'frames_with_any_code_ref': int((w > 0).any(1).sum()),
                    'active_set_differs_values': int(((g > 0) != (w > 0)).sum())})
    out = {'dom': a.dom, 'key': a.key, 'cap': a.cap, 'work': str(work), 'reference': str(ref), 'videos': res,
           'pass': all(r['bit_identical'] and r['frames_with_any_code_ref'] > 0 for r in res)}
    f = OUT / 'check' / f'{a.dom}_{a.key}_{a.tag}.json'
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1))
    log(f'CHECK {a.dom} {a.key} {a.tag}: {"PASS" if out["pass"] else "FAIL"} {json.dumps(res)}')
    if not out['pass'] and a.strict:
        raise SystemExit('CHECK FAILED')


# ---------------------------------------------------------------------------------------------- layout
def cmd_layout(a):
    sh, out = Path(a.shards), Path(a.out)
    p = json.loads(Path(a.plan).read_text())
    blk, X = {}, {}
    for t in range(p['ntask']):
        rec = json.loads((sh / f'index_t{t}.json').read_text())
        for s, o, T_, r0 in rec['videos']:
            blk[(s, o)] = (t, r0, T_)
        X[t] = (np.load(sh / f'{a.key}_t{t}.npy', mmap_mode='r'), np.load(sh / f'n_fg_t{t}.npy', mmap_mode='r'))
    cap = X[0][0].shape[1]
    if a.dom in ('mice', 'ants'):
        lay = pd.read_parquet(BEEN / a.dom / 'layout.parquet')
        targets = {a.dom: [(s, o, int(l), int(T_)) for s, o, l, T_ in zip(lay.series, lay.obs, lay.ann_lo, lay['T'])]}
        src = {a.dom: str(BEEN / a.dom / 'layout.parquet')}
    else:
        targets, src = {}, {}
        for nd, (ser, ann) in FROG_LAYOUT.items():
            A = pd.read_csv(ann, usecols=['observation_id', 'frame_idx'])
            o = A.observation_id.values
            st = np.flatnonzero(np.r_[True, o[1:] != o[:-1]])
            en = np.r_[st[1:], len(A)]
            for lo, hi in zip(st, en):
                assert (A.frame_idx.values[lo:hi] == np.arange(hi - lo)).all(), f'{o[lo]}: frame_idx is not 0..T-1'
            targets[nd] = [(ser, o[lo], int(lo), int(hi - lo)) for lo, hi in zip(st, en)]
            src[nd] = str(ann)
    for nd, tl in targets.items():
        N = tl[-1][2] + tl[-1][3]
        d = out / nd / 'nes_codes' / f'v2tmp_{a.key}'
        if d.exists():
            raise SystemExit(f'{d} exists: not overwriting')
        tmp = Path(a.local) / nd / d.name if a.local else d.with_name(d.name + '.tmp')  # --local: build on /localhome, copy once
        tmp.mkdir(parents=True, exist_ok=True)
        Y = np.lib.format.open_memmap(tmp / 'codes_max.npy', 'w+', np.float16, (N, cap))
        nfg = np.zeros(N, np.int16)
        seen = np.zeros(N, bool)
        for s, o, lo, T_ in tl:
            t, r0, n = blk[(s, o)]
            assert n == T_, f'{s}/{o}: codes frames {n} vs layout {T_}'
            Y[lo:lo + T_] = X[t][0][r0:r0 + n]
            nfg[lo:lo + T_] = X[t][1][r0:r0 + n]
            seen[lo:lo + T_] = True
        assert seen.all(), f'{nd}: {(~seen).sum()} layout rows missing'
        Y.flush()
        fz = float((np.asarray(Y[::97]).max(1) > 0).mean())
        del Y
        np.save(tmp / 'n_fg.npy', nfg)
        cfg = {'sae': f'v2tmp_{a.key}', 'key': a.key, 'domain': nd, 'layout': src[nd], 'frames': int(N), 'latents': int(cap),
               'latents_note': f'columns 0..{cap - 1} of the dictionary (Matryoshka levels up to {cap}); NES PREFIXES must stop at {cap}',
               'videos': len(tl), 'shards': str(sh), 'plan': str(a.plan), 'style': STYLE[a.dom],
               'pooling': {'codes_max': 'max over the M_t tokens of the frame of the threshold-mode SAE codes (scripts/eci/v2/v212e_codes.py)',
                           'n_fg': 'number of M_t (mask) tokens of the frame'},
               'frames_with_any_code_gt0_every97th': fz, 'time': time.strftime('%Y-%m-%dT%H:%M:%S')}
        (tmp / 'config.json').write_text(json.dumps(cfg, indent=1))
        if a.local:
            import shutil
            dt = d.with_name(d.name + '.tmp')
            dt.mkdir(parents=True, exist_ok=True)
            tc = time.time()
            for f in ('codes_max.npy', 'n_fg.npy', 'config.json'):
                shutil.copyfile(tmp / f, dt / f)
            log(f'copied {nd} layout to {dt} in {time.time() - tc:.0f}s')
            tmp = dt
        tmp.rename(d)
        (d / 'DONE').touch()
        log(f'layout {nd} {a.key}: {len(tl)} videos, {N:,} x {cap}; frames with a code > 0 {fz:.4f} -> {d}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('step', choices=('plan', 'encode', 'check', 'layout'))
    p.add_argument('--dom', required=True, choices=tuple(STYLE))
    p.add_argument('--ntask', type=int, default=1)
    p.add_argument('--plan', default='')
    p.add_argument('--task', type=int, default=0)
    p.add_argument('--only', default='', help='encode: comma list ser/obs instead of the plan task (tests)')
    p.add_argument('--sae', default='', help='KEY=DIR[,KEY=DIR...] (DIR holds sae_theta.pt)')
    p.add_argument('--key', default='')
    p.add_argument('--cap', type=int, default=512)
    p.add_argument('--device', default='cuda', choices=('cpu', 'cuda'))
    p.add_argument('--store_root', default='')
    p.add_argument('--wait', action='store_true', help='encode: wait for the stager .staged marker, delete tok.f16 after use')
    p.add_argument('--keep', action='store_true', help='encode: keep the staged tok.f16 (a later pass encodes more dictionaries)')
    p.add_argument('--wait_sae', action='store_true', help='encode: wait for <sae dir>/train.json of every dictionary first')
    p.add_argument('--work', default='')
    p.add_argument('--ref', default='')
    p.add_argument('--tag', default='')
    p.add_argument('--strict', action='store_true')
    p.add_argument('--shards', default='')
    p.add_argument('--local', default='', help='layout: build in this local folder, then copy to --out once')
    p.add_argument('--out', default='/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_12e')
    a = p.parse_args()
    {'plan': cmd_plan, 'encode': cmd_encode, 'check': cmd_check, 'layout': cmd_layout}[a.step](a)


if __name__ == '__main__':
    main()
