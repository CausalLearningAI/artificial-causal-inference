"""
v2.13 day split, step 1: V_s1001 columns (default 222 = nose-nose pick, 453 = nose-tail pick) at 1 fps on all 432 mice v1
videos, from the token store, reading ONLY the needed frames.

Encode path = the V arm's own (v21_train.cmd_codes / v213_clips.v2_clip_maps): centre tokens = mask-v5 tokens (flag bit 0)
of frame f, input = x_f + c_f with c_f = (x_{f+1} - x_f-1) / 2 at the same grid position (one-sided / 0 when a
neighbour is absent; v21_freeze.feats_np), SAE V_s1001 (eci_codes/v2_1/mice/sae), threshold encode, frame code = max over
the frame's centre tokens (>= 0), stored as fp16.
Frames: f % 5 == 0 (1 fps) inside the decided window (habituation = its last 4,500 frames; odour / post = all frames).
Reads per sampled frame the token rows of frames f-1..f+1 only (3 of every 5 frames; whole files are NOT read), with
parallel threads (several BeeGFS streams).
Identity check: for every sampled frame that is a row of the edge-excluded eval table (annotated videos), the recomputed
code must equal the stored eval code (eci_codes/v2_12s/first512/V_s1001.npy) bit for bit (fp16); counts written per video.
usage: v213_daycodes.py --task i --ntask n [--only obs1,obs2] [--cols 222,453] [--threads 8]
-> BeeGFS eci_codes/v2_13/daycodes/V_s1001/<obs>.npz (frames, codes (n, ncols) fp16, id_n, id_bad, id_maxabs)
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
REPO = Path('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference')
sys.path.insert(0, str(REPO))
import v21_train as T  # noqa: E402
from v21_freeze import feats_np  # noqa: E402

KEY = 'V_s1001'
NM = 4500
OUTD = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_13/daycodes') / KEY
LAY = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_nes/mice/layout.parquet')
REF = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_12s/first512') / f'{KEY}.npy'


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def main():
    import torch
    from src.eci.v2 import sae as SA
    p = argparse.ArgumentParser()
    p.add_argument('--task', type=int, default=0)
    p.add_argument('--ntask', type=int, default=1)
    p.add_argument('--only', default='')
    p.add_argument('--cols', default='222,453')
    p.add_argument('--threads', type=int, default=8)
    a = p.parse_args()
    cols = [int(c) for c in a.cols.split(',')]
    torch.set_num_threads(16)
    t0 = time.time()
    lay = pd.read_parquet(LAY)
    assert len(lay) == 432
    vids = list(zip(lay.obs, lay['T']))
    if a.only:
        vids = [v for v in vids if v[0] in a.only.split(',')]
    else:
        vids = vids[a.task::a.ntask]
    sae, norm = SA.load(T.BEE / 'mice' / 'sae' / KEY / 'sae_theta.pt', torch.device('cpu'))
    # eval-table rows for the identity check
    import v28_audit_neurons as A
    F, _ = A.C.mice_table()
    ref = np.load(REF, mmap_mode='r')
    evrow = {}
    for o, g in F.groupby('obs', sort=False):
        evrow[o] = dict(zip(g.fi.values.tolist(), g.index.values.tolist()))
    OUTD.mkdir(parents=True, exist_ok=True)
    pool = ThreadPoolExecutor(a.threads)
    tot_bytes = 0
    for vi, (obs, Tn) in enumerate(vids):
        out = OUTD / f'{obs}.npz'
        if out.exists():
            log(f'{obs}: exists, skipped')
            continue
        t1 = time.time()
        d = T.STORE / 'mice' / T.VER / 'videos' / 'v1' / obs
        z = np.load(d / 'index.npz')
        k, ptr, idx, flag = z['k'], z['ptr'], z['idx'].astype(np.int64), z['flag']
        assert len(k) == Tn and (k == np.arange(Tn)).all()
        tok = np.memmap(d / 'tok.f16', np.float16, 'r', shape=(int(ptr[-1]), 1024))
        f0 = Tn - NM if obs.endswith('_H') else 0
        fr = np.array([f for f in range(f0, Tn) if f % 5 == 0])
        codes = np.zeros((len(fr), len(cols)), np.float16)

        def read(f):
            a0, a1 = max(0, f - 1), min(Tn, f + 2)
            r0, r1 = int(ptr[a0]), int(ptr[a1])
            return f, a0, a1, r0, r1, np.asarray(tok[r0:r1])

        for c0 in range(0, len(fr), 60):
            blocks = list(pool.map(read, fr[c0:c0 + 60]))
            xs, fis = [], []
            for f, a0, a1, r0, r1, tk in blocks:
                fi = np.repeat(np.arange(a0, a1), np.diff(ptr[a0:a1 + 1]))
                sel = ((flag[r0:r1] & 1) > 0) & (fi == f)
                if not sel.any():
                    continue
                x, cd = feats_np(tk, fi, idx[r0:r1], sel)
                xs.append(x + cd)
                fis.append(np.full(int(sel.sum()), f, np.int64))
                tot_bytes += tk.nbytes
            if not xs:
                continue
            X = torch.from_numpy(np.concatenate(xs)).float()
            fl = np.concatenate(fis)
            li = torch.from_numpy(np.searchsorted(fr, fl))
            m = torch.zeros((len(fr), len(cols)))
            with torch.no_grad():
                for b0 in range(0, len(X), 32768):
                    cc = sae.encode(norm(X[b0:b0 + 32768]), mode='threshold')[:, cols].float()
                    m.index_reduce_(0, li[b0:b0 + 32768], cc, 'amax', include_self=True)
            sl = np.unique(li.numpy())
            codes[sl] = m[sl].half().numpy()
        # identity vs the stored eval codes
        er = evrow.get(obs, {})
        hit = [(i, er[f]) for i, f in enumerate(fr) if f in er]
        id_n, id_bad, id_max = len(hit), 0, 0.0
        if hit:
            ii, rr = map(np.array, zip(*hit))
            assert (np.diff(rr) > 0).all()
            want = np.asarray(ref[rr])[:, cols]
            got = codes[ii]
            id_bad = int((got.view(np.uint16) != want.view(np.uint16)).sum())
            id_max = float(np.abs(got.astype(np.float32) - want.astype(np.float32)).max())
        np.savez(out, frames=fr, codes=codes, cols=np.array(cols), id_n=id_n, id_bad=id_bad, id_maxabs=id_max)
        log(f'{vi + 1}/{len(vids)} {obs}: {len(fr)} frames, identity {id_n} frames, {id_bad} values differ, max abs {id_max:.4g} '
            f'({time.time() - t1:.0f}s; read so far {tot_bytes / 1e9:.1f} GB = {tot_bytes / 1e6 / (time.time() - t0):.1f} MB/s)')
    log(f'done ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
