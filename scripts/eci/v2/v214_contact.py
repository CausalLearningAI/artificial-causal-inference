"""
ECI v2.14 pilot (mice v1): CONTACT-LOCAL and spatially-aware readouts of existing SAE dictionaries, no retraining.
Pre-registration: scripts/eci/v2/v214_prereg.md (committed before any held-out statistic of these readouts is computed).

Why: the frame code = max over ALL mask-v5 tokens of the frame mixes 4 mice and every body part; nose-nose / nose-tail
events occupy 1-3 patches at a contact point. Here each neuron is also read out only on CONTACT patches, or as a top-3 mean.

Frames (label-blind, fixed): for every video of the 11 SG pools and the 12 held-out (non-SG) pools (138 videos), two windows of
WLEN = 300 consecutive rows (60 s at 5 fps) of the edge-excluded eval table (v2.12a / v2.12s rows), starting at row n // 3 - 150
and 2n // 3 - 150 of the video's n rows. 276 windows, 82,800 frames. Each window is a separate run for events and R1.
Tokens: the v2.1_m5 store (BeeGFS), the M_t tokens (flag bit0) of each frame; staged once to /localhome (parallel pread).
Dictionaries: the v2.9 arms with token-only input (arm N): PREDk16 s2901-s2906, PREDk8 / PREDk32 s2901-s2903; first 512
latents (the SAE threshold encode is per latent: code_j = relu(pre_j) * (relu(pre_j) > theta*), so 512 columns suffice).

Contact patches (per frame, on the G x G token grid, from the stored mask positions only):
  M = mask patches; core = M eroded e times (3 x 3 structuring element, e in {0, 1}); cores = 8-connected components of core
  with >= 3 patches; a mask patch is a CONTACT patch for (e, r) iff the (2r + 1) x (2r + 1) window around it contains patches of
  >= 2 distinct cores (r in {1, 2, 3}). e = 0: separate blobs only (near-contact); e = 1: also necks between touching animals.
Spatial readouts per latent j and frame: WC = max over all M_t tokens (= the stored frame code; identity-checked);
  TOP3 = mean of the 3 largest token codes (zero-padded); Cer = max over the contact patches of (e, r) (0 without contact).
Temporal: raw or R1 (centred 5-frame mean, truncated at run ends; v212_bench.pool 'mean5'). Setting = (spatial, temporal).
Activity baselines: n_fg (M_t tokens) and n_contact(e, r), oriented by SG AUROC, same thresholds / settings.

usage (Slurm only: scripts/eci/v2/v214_contact.sh <step> ...):
  v214_contact.py viz [--n 8]            contact-detection PNGs (results/vision/eci_v214/contact_check/)
  v214_contact.py run [--test]           stage + encode + readouts + identity + score (test: 4 windows, no score)
  v214_contact.py score                  re-score from the saved readouts
  v214_contact.py gallery --neurons BEH:KEY:J:SETTING,...   clip gallery of picks (held-out window frames)
"""
import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))

STORE = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_tokens/v2_full/mice/v2.1_m5/videos')
SAE29 = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_9/mice/sae')
SAE21 = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_1/mice/sae')  # V_s10xx (v2.1 arm V: x + (x_{t+1} - x_{t-1}) / 2)


def sae_dir(k):
    return (SAE21 if k.startswith('V_') else SAE29) / k
FIRST512 = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_12s/first512')
BEE14 = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_14')
AL = REPO / 'results/vision/eci_v212a/align'
OUT = REPO / 'results/vision/eci_v214'
KEYS = [f'PREDk16_s{s}' for s in range(2901, 2907)] + [f'PREDk8_s{s}' for s in (2901, 2902, 2903)] + \
       [f'PREDk32_s{s}' for s in (2901, 2902, 2903)]
P = 512
WLEN = 300
NW_SG = int(os.environ.get('V214_NW_SG', 2))  # windows per SG video (fixed in the prereg before the run)
NW_HO = 2
ES, RS = (0, 1), (1, 2, 3)
CNAMES = [f'C{e}{r}' for e in ES for r in RS] + ['SOC']
SOC_K = 1.5  # SOC: blobs (e = 0 components) with area >= SOC_K x n_fg / 4 (= at least ~2 of the 4 mice) + C02 + C12
SNAMES = ['WC', 'TOP3'] + CNAMES
TEMP = ('raw', 'R1')
BEH = ('nose_nose', 'nt')
NAME = {'nose_nose': 'nose-nose', 'nt': 'nose-tail'}
TAU = 5            # event tolerance: +-5 frames = +-1 s
RATE_LO, RATE_HI = 0.5, 1.25
GATES = (0.60, 0.55, 0.50)
NBOOT, BOOT_RNG = 2000, 20261216
AMIN = 3
NT_MIN = 0.002


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ---------------------------------------------------------------------------------------------- frames
def eval_table():
    import v28_audit_neurons as A
    F, _ = A.C.mice_table()
    assert len(F) == 863_424
    return F


def frame_set(F):
    """-> T (one row per pilot frame) with F row, window id, set (1 SG / 2 held-out), pool, labels."""
    obs = F.obs.values.astype(str)
    st = np.r_[np.flatnonzero(np.r_[True, obs[1:] != obs[:-1]]), len(F)]
    sg, non = F.sg.values.astype(bool), F.nonsg.values.astype(bool)
    rows, win, wset = [], [], []
    w = 0
    for a, b in zip(st[:-1], st[1:]):
        s = 1 if sg[a] else (2 if non[a] else 0)
        if s == 0:
            continue
        assert sg[a:b].all() == sg[a] and non[a:b].all() == non[a]
        n = b - a
        nw = NW_SG if s == 1 else NW_HO
        for c in [(i + 1) * n // (nw + 1) for i in range(nw)]:
            r0 = a + c - WLEN // 2
            assert a <= r0 and r0 + WLEN <= b
            fi = F.fi.values[r0:r0 + WLEN]
            assert (np.diff(fi) == 1).all()
            rows.append(np.arange(r0, r0 + WLEN))
            win.append(np.full(WLEN, w))
            wset.append(s)
            w += 1
    rows = np.concatenate(rows)
    T = pd.DataFrame({'frow': rows, 'win': np.concatenate(win), 'obs': obs[rows], 'fi': F.fi.values[rows].astype(np.int64),
                      'k': F.k.values[rows].astype(np.int64)})
    T['set'] = np.array(wset)[T.win.values]
    T['pool'] = [o.rsplit('_', 2)[0] for o in T.obs.values]
    for b in BEH:
        T[f'y_{b}'] = F[f'y_{b}'].values[rows].astype(bool) & F[f'v_{b}'].values[rows].astype(bool)
        assert F[f'v_{b}'].values[rows].all(), f'unlabelled pilot frames for {b}'
    T['annotator'] = F.annot.values[rows].astype(str)
    # full-pool nose-tail prevalence (ALL annotated frames of the pool, labels only): low-labelling pools (< NT_MIN) are
    # excluded from nose-tail SELECTION and from the held-out nose-tail SENSITIVITY analysis (coordinator label audit)
    pool_all = np.array([o.rsplit('_', 2)[0] for o in obs])
    yt = F.y_nt.values.astype(bool) & F.v_nt.values.astype(bool)
    pv = pd.Series(yt).groupby(pool_all).mean()
    T['ntprev_pool'] = pv.reindex(T.pool.values).values
    yn = F.y_nose_nose.values.astype(bool) & F.v_nose_nose.values.astype(bool)
    T['nnprev_pool'] = pd.Series(yn).groupby(pool_all).mean().reindex(T.pool.values).values
    return T


def windows(T):
    g = T.groupby('win', sort=True)
    return [(int(w), str(d.obs.iloc[0]), int(d.fi.iloc[0]), int(d.fi.iloc[-1]) + 1) for w, d in g]


# ---------------------------------------------------------------------------------------------- contact geometry
def contact_sets(pos, G):
    """mask positions of one frame -> {name: bool per position} (C<e><r>, SOC), {e: core labels per position}."""
    from scipy import ndimage as ndi
    M = np.zeros(G * G, bool)
    M[pos] = True
    M = M.reshape(G, G)
    s8 = np.ones((3, 3), bool)
    out, labs = {}, {}
    big = np.int32(1 << 30)
    for e in ES:
        core = M if e == 0 else ndi.binary_erosion(M, structure=s8, iterations=e)
        lab, n = ndi.label(core, structure=s8)
        if n:
            sz = np.bincount(lab.ravel())
            small = sz < AMIN
            small[0] = False
            lab[small[lab]] = 0
        lab = lab.astype(np.int32)
        labs[e] = lab.ravel()[pos]
        lo = np.where(lab > 0, lab, big)
        for r in RS:
            mx = ndi.maximum_filter(lab, size=2 * r + 1, mode='constant', cval=0)
            mn = ndi.minimum_filter(lo, size=2 * r + 1, mode='constant', cval=big)
            C = M & (mx > 0) & (mn < big) & (mx != mn)
            out[f'C{e}{r}'] = C.ravel()[pos]
    # SOC: multi-animal blobs (raw components large enough to hold >= 2 mice) + near-contact / neck patches
    lab0, n0 = ndi.label(M, structure=s8)
    big_ = np.zeros(n0 + 1, bool)
    if n0:
        big_[1:] = np.bincount(lab0.ravel(), minlength=n0 + 1)[1:] >= SOC_K * len(pos) / 4
    out['SOC'] = big_[lab0.ravel()[pos]] | out['C02'] | out['C12']
    return out, labs


# ---------------------------------------------------------------------------------------------- staging
def stage_windows(wins, local, nthreads=32, bs=8 << 20):
    """index.npz of each video (loaded from BeeGFS) + one local .f16 file per window with the tok rows of its frames."""
    vids = sorted({o for _, o, _, _ in wins})
    t0 = time.time()

    def ld(o):
        z = np.load(STORE / 'v1' / o / 'index.npz')
        return o, {'ptr': z['ptr'].astype(np.int64), 'idx': z['idx'].astype(np.int64), 'flag': z['flag'], 'G': int(z['G']),
                   'S': int(z['S']), 'k': z['k']}
    with ThreadPoolExecutor(16) as ex:
        IDX = dict(ex.map(ld, vids))
    log(f'index.npz of {len(vids)} videos loaded ({time.time() - t0:.0f}s)')
    tasks, files = [], {}
    fds = {}
    for w, o, f0, f1 in wins:
        ptr = IDX[o]['ptr']
        r0, r1 = int(ptr[f0]), int(ptr[f1])
        sz = (r1 - r0) * 2048
        dst = Path(local) / f'win{w:04d}.f16'
        files[w] = (dst, r0, r1)
        if dst.exists() and dst.stat().st_size == sz:
            continue
        fo = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
        os.ftruncate(fo, sz)
        if o not in fds:
            fds[o] = os.open(STORE / 'v1' / o / 'tok.f16', os.O_RDONLY)
        for off in range(0, sz, bs):
            tasks.append((fds[o], fo, r0 * 2048 + off, off, min(bs, sz - off)))
    tot = sum(t[4] for t in tasks)
    log(f'staging {len(wins)} windows: {tot / 1e9:.2f} GB in {len(tasks)} blocks, {nthreads} threads')
    done = [0, time.time()]

    def one(t):
        fi, fo, src_off, dst_off, n = t
        b = os.pread(fi, n, src_off)
        assert len(b) == n
        os.pwrite(fo, b, dst_off)
        return n
    t1 = time.time()
    with ThreadPoolExecutor(nthreads) as ex:
        for n in ex.map(one, tasks):
            done[0] += n
            if done[0] // (5 << 30) != (done[0] - n) // (5 << 30):
                el = time.time() - t1
                log(f'  staged {done[0] / 1e9:.1f} / {tot / 1e9:.1f} GB, {done[0] / 1e6 / el:.1f} MB/s')
    for f in set(t[1] for t in tasks):
        os.close(f)
    for f in fds.values():
        os.close(f)
    el = time.time() - t1
    log(f'staged {tot / 1e9:.2f} GB in {el:.0f}s = {tot / 1e6 / max(el, 1e-9):.1f} MB/s')
    return IDX, files, {'bytes': tot, 'seconds': el}


# ---------------------------------------------------------------------------------------------- encode
def load_saes(keys):
    import torch
    from src.eci.v2 import sae as SA
    out = {}
    for k in keys:
        sae, norm = SA.load(sae_dir(k) / 'sae_theta.pt', torch.device('cpu'))
        out[k] = (sae, norm, sae.W_enc[:, :P].detach().clone(), sae.b_enc[:P].detach().clone(), sae.b_dec.detach().clone(),
                  float(sae.threshold))
    return out


def codes_first512(S, x):
    import torch
    sae, norm, We, be, bd, th = S
    with torch.no_grad():
        pre = torch.relu((norm(x) - bd) @ We + be)
        return pre * (pre > th)


def frame_token_codes(S, key, o, fi):
    """one store frame -> (token codes (n, P) numpy, mask positions, G, S side). V keys: input x + centred difference
    (v21_freeze.feats_np, neighbours at fi +- 1 from the store); other keys: the token."""
    import torch
    z = np.load(STORE / 'v1' / o / 'index.npz')
    ptr, idx, fl = z['ptr'], z['idx'].astype(np.int64), z['flag']
    G, Ss = int(z['G']), int(z['S'])
    tokm = np.memmap(STORE / 'v1' / o / 'tok.f16', np.float16, 'r', shape=(int(ptr[-1]), 1024))
    if key.startswith('V_'):
        from v21_freeze import feats_np
        a0, a1 = max(0, fi - 1), min(len(ptr) - 1, fi + 2)
        r0, r1 = int(ptr[a0]), int(ptr[a1])
        tok = np.asarray(tokm[r0:r1])
        fiw = np.repeat(np.arange(a0, a1), np.diff(ptr[a0:a1 + 1]))
        posw = idx[r0:r1]
        sel = ((fl[r0:r1] & 1) > 0) & (fiw == fi)
        x, cd = feats_np(tok, fiw, posw, sel)
        inp, pos = (x + cd).astype(np.float32), posw[sel]
    else:
        r0, r1 = int(ptr[fi]), int(ptr[fi + 1])
        m = (fl[r0:r1] & 1) > 0
        inp, pos = np.asarray(tokm[r0:r1])[m].astype(np.float32), idx[r0:r1][m]
    return codes_first512(S, torch.from_numpy(inp)).numpy(), pos, G, Ss


def frame_readouts(c, fl, nfr, cmask):
    """token codes c (n, P) torch, local frame index fl (n,) sorted, contact masks {name: bool (n,)} ->
    {name: (nfr, P) float32 numpy}."""
    import torch
    out = {}
    fl_t = torch.from_numpy(fl)
    z = torch.zeros((nfr, c.shape[1]), dtype=torch.float32)
    out['WC'] = z.clone().index_reduce_(0, fl_t, c, 'amax', include_self=True).numpy()
    for nm, m in cmask.items():
        cm = c * torch.from_numpy(m.astype(np.float32))[:, None]
        out[nm] = z.clone().index_reduce_(0, fl_t, cm, 'amax', include_self=True).numpy()
    t3 = np.zeros((nfr, c.shape[1]), np.float32)
    st = np.r_[0, np.cumsum(np.bincount(fl, minlength=nfr))]
    for f in range(nfr):
        a, b = st[f], st[f + 1]
        if b > a:
            v = torch.topk(c[a:b], min(3, b - a), dim=0).values
            t3[f] = (v.sum(0) / 3.0).numpy()
    out['TOP3'] = t3
    return out


def window_tokens(IDX, files, w, o, f0, f1):
    dst, r0, r1 = files[w]
    tok = np.fromfile(dst, np.float16).reshape(-1, 1024)
    I = IDX[o]
    assert len(tok) == r1 - r0
    fl = np.repeat(np.arange(f1 - f0), np.diff(I['ptr'][f0:f1 + 1]))
    m = (I['flag'][r0:r1] & 1) > 0
    return tok[m], fl[m], I['idx'][r0:r1][m], I['G']


def cmd_run(a):
    import torch
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', 16)))
    local = Path(os.environ['LOCAL_DIR'])
    (local / 'win').mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    F = eval_table()
    T = frame_set(F)
    wins = windows(T)
    if a.test:  # one window per pool; labels circularly shifted by one window (pipeline test without real statistics)
        first = T.groupby('pool').win.min().values
        keep = sorted(int(w) for w in first)
        wins = [w for w in wins if w[0] in keep]
        T = T[T.win.isin(keep)].reset_index(drop=True)
        for b in BEH:
            T[f'y_{b}'] = np.roll(T[f'y_{b}'].values, WLEN)
    log(f'pilot frames {len(T):,} in {len(wins)} windows, {T.obs.nunique()} videos (SG {int((T.set == 1).sum()):,}, '
        f'held-out {int((T.set == 2).sum()):,}) ({time.time() - t0:.0f}s)')
    IDX, files, thr = stage_windows(wins, local / 'win')
    keys = KEYS if not a.keys else a.keys.split(',')
    S = load_saes(keys)
    n = len(T)
    R = {k: {s: np.zeros((n, P), np.float16) for s in SNAMES} for k in keys}
    geo = {'n_fg': np.zeros(n, np.int32), **{f'nc_{c}': np.zeros(n, np.int32) for c in CNAMES},
           **{f'ncore{e}': np.zeros(n, np.int16) for e in ES}}
    wrow = {w: np.flatnonzero(T.win.values == w) for w, _, _, _ in wins}
    t1 = time.time()
    for q, (w, o, f0, f1) in enumerate(wins):
        x, fl, pos, G = window_tokens(IDX, files, w, o, f0, f1)
        nfr = f1 - f0
        rr = wrow[w]
        assert len(rr) == nfr and (T.fi.values[rr] == np.arange(f0, f1)).all()
        cm = {c: np.zeros(len(pos), bool) for c in CNAMES}
        st = np.r_[0, np.cumsum(np.bincount(fl, minlength=nfr))]
        for f in range(nfr):
            sl = slice(st[f], st[f + 1])
            geo['n_fg'][rr[f]] = st[f + 1] - st[f]
            if st[f + 1] == st[f]:
                continue
            cs, labs = contact_sets(pos[sl], G)
            for nm_, v in cs.items():
                cm[nm_][sl] = v
                geo[f'nc_{nm_}'][rr[f]] = int(v.sum())
            for e in ES:
                geo[f'ncore{e}'][rr[f]] = len(set(labs[e][labs[e] > 0].tolist()))
        xt = torch.from_numpy(x).float()
        for k in keys:
            c = codes_first512(S[k], xt)
            ro = frame_readouts(c, fl, nfr, cm)
            for s in SNAMES:
                R[k][s][rr] = ro[s].astype(np.float16)
        if q % 20 == 0 or q == len(wins) - 1:
            log(f'  window {q + 1}/{len(wins)} ({len(x):,} tokens) encoded ({time.time() - t1:.0f}s)')
        os.remove(files[w][0])
    for c, v in geo.items():
        T[c] = v
    # ---- identity: WC (recomputed from per-token codes) vs the stored first-512 frame-max codes
    ident = {}
    rows = T.frow.values
    for k in keys + ['v1_s0']:
        mm = np.load(FIRST512 / f'{k}.npy', mmap_mode='r')
        X = np.empty((n, P), np.float16)
        for w in np.unique(T.win.values):
            rr = wrow[w] if not a.test else np.flatnonzero(T.win.values == w)
            X[rr] = mm[rows[rr[0]]:rows[rr[-1]] + 1, :P]
        if k == 'v1_s0':
            R[k] = {'WC': X}
            continue
        d = np.abs(R[k]['WC'].astype(np.float32) - X.astype(np.float32))
        flip = (R[k]['WC'] > 0) != (X > 0)
        ident[k] = {'max_abs_diff': float(d.max()), 'n_diff_gt_1e-2': int((d > 1e-2).sum()), 'n_entries': int(d.size),
                    'n_zero_nonzero_flips': int(flip.sum()), 'exact_fp16_frac': float((d == 0).mean())}
        log(f'IDENTITY {k}: max abs diff {d.max():.3g}, entries > 1e-2: {(d > 1e-2).sum()} of {d.size:,}, zero/non-zero flips '
            f'{flip.sum()}, exact fp16 {ident[k]["exact_fp16_frac"]:.6f}')
    bad = [k for k, v in ident.items() if v['n_diff_gt_1e-2'] > 1e-5 * v['n_entries']]
    OUT.mkdir(parents=True, exist_ok=True)
    tag = 'test_' if a.test else ''
    (OUT / f'{tag}identity.json').write_text(json.dumps({'identity': ident, 'staging': thr}, indent=1))
    if bad:
        raise SystemExit(f'IDENTITY FAILED for {bad}')
    log('identity PASS (all dictionaries)')
    # ---- save readouts (local, then one copy to BeeGFS)
    od = local / 'readouts'
    od.mkdir(exist_ok=True)
    T.to_parquet(od / 'frames.parquet')
    for k in R:
        for s, X in R[k].items():
            np.save(od / f'{k}_{s}.npy', X)
    import v214_score as VS
    VS.score(T, R, keys, out=OUT / 'test_shuffled' if a.test else OUT)
    if a.test:
        log(f'test done ({time.time() - t0:.0f}s)')
        return
    dst = BEE14 / 'readouts'
    dst.mkdir(parents=True, exist_ok=True)
    t2 = time.time()
    for p in sorted(od.iterdir()):
        shutil.copy(p, dst / p.name)
    T.to_parquet(OUT / 'frames.parquet')
    log(f'readouts copied to {dst} ({time.time() - t2:.0f}s); total {time.time() - t0:.0f}s')


# ---------------------------------------------------------------------------------------------- scoring
def _numba():
    from numba import njit, prange

    @njit(parallel=True, cache=True)
    def run_counts(B, Hb, st, tau):
        """B (W, n) bool, Hb (n,) bool, st run starts (nr + 1) -> (W, nr, 4): bouts, hit, events, correct."""
        W, n = B.shape
        nr = len(st) - 1
        Hc = np.zeros(n + 1, np.int64)
        for i in range(n):
            Hc[i + 1] = Hc[i] + (1 if Hb[i] else 0)
        out = np.zeros((W, nr, 4), np.int64)
        for j in prange(W):
            b = B[j]
            Nc = np.zeros(n + 1, np.int64)
            for i in range(n):
                Nc[i + 1] = Nc[i] + (1 if b[i] else 0)
            for v in range(nr):
                a0, a1 = st[v], st[v + 1]
                k = a0
                while k < a1:
                    if b[k]:
                        e = k
                        while e + 1 < a1 and b[e + 1]:
                            e += 1
                        out[j, v, 2] += 1
                        if Hc[min(a1 - 1, e + tau) + 1] - Hc[max(a0, k - tau)] > 0:
                            out[j, v, 3] += 1
                        k = e + 1
                    else:
                        k += 1
                k = a0
                while k < a1:
                    if Hb[k]:
                        e = k
                        while e + 1 < a1 and Hb[e + 1]:
                            e += 1
                        out[j, v, 0] += 1
                        if Nc[min(a1 - 1, e + tau) + 1] - Nc[max(a0, k - tau)] > 0:
                            out[j, v, 1] += 1
                        k = e + 1
                    else:
                        k += 1
        return out
    return run_counts


def f1_of(c):
    """counts (..., 4) -> F1, recall, precision (0 where undefined)."""
    c = np.asarray(c, np.float64)
    rec = np.divide(c[..., 1], c[..., 0], out=np.zeros(c.shape[:-1]), where=c[..., 0] > 0)
    pre = np.divide(c[..., 3], c[..., 2], out=np.zeros(c.shape[:-1]), where=c[..., 2] > 0)
    f1 = np.divide(2 * rec * pre, rec + pre, out=np.zeros(c.shape[:-1]), where=(rec + pre) > 0)
    return f1, rec, pre


def rate_thr(Xs, prev):
    """v212a_align rate-matched threshold on SG rows Xs (nsg, w)."""
    m = len(Xs)
    k = max(1, int(round(prev * m)))
    kth = np.partition(Xs, m - k, axis=0)[m - k]
    pos_min = np.where(Xs > 0, Xs, np.inf).min(0)
    return np.where(kth > 0, kth, np.minimum(pos_min, np.float32(1e30))).astype(np.float32)


def auroc_cols(X, y):
    """X (n, w), y (n,) bool -> AUROC per column (average ranks for ties)."""
    from scipy.stats import rankdata
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return np.full(X.shape[1], np.nan)
    r = rankdata(X, axis=0)
    return (r[y].sum(0) - npos * (npos + 1) / 2) / (npos * nneg)


def r1(X, st):
    Y = np.empty_like(X, dtype=np.float32)
    for a0, a1 in zip(st[:-1], st[1:]):
        seg = X[a0:a1].astype(np.float64)
        c = np.zeros((len(seg) + 1,) + seg.shape[1:])
        np.cumsum(seg, axis=0, out=c[1:])
        i = np.arange(len(seg))
        lo, hi = np.maximum(0, i - 2), np.minimum(len(seg), i + 3)
        Y[a0:a1] = ((c[hi] - c[lo]) / (hi - lo).reshape((-1,) + (1,) * (seg.ndim - 1)))
    return Y


def cmd_score(a):
    src = Path(a.src) if a.src else BEE14 / 'readouts'
    T = pd.read_parquet(src / 'frames.parquet')
    keys = KEYS
    R = {k: {s: np.load(src / f'{k}_{s}.npy') for s in SNAMES} for k in keys}
    R['v1_s0'] = {'WC': np.load(src / 'v1_s0_WC.npy')}
    import v214_score as VS
    VS.score(T, R, keys)


# ---------------------------------------------------------------------------------------------- visual check
def plans_rot():
    import v213_clips as V13
    V13.init(['PREDk16_s2903'])
    plans = V13.G['XS'].plans_of('mice')
    from src.eci.foreground import ODOR_ROT90
    oc = pd.read_csv(REPO / 'dataset/mice/v1/eci/odor_corner.csv').set_index('observation_id')['odor_corner']
    return V13, plans, oc, ODOR_ROT90


def draw_contacts(ax, img, pos, G, cs, labs, e, r, title):
    from matplotlib.patches import Rectangle
    H = img.shape[0]
    ps = H / G
    ax.imshow(img)
    lab = labs[max(e, 0)]
    cols = np.array([[0.6, 0.6, 0.6], [0.12, 0.47, 0.71], [1.0, 0.5, 0.05], [0.17, 0.63, 0.17], [0.58, 0.4, 0.74],
                     [0.55, 0.34, 0.29], [0.89, 0.47, 0.76], [0.74, 0.74, 0.13], [0.09, 0.75, 0.81]])
    ov = np.zeros((G, G, 4))
    for p_, l_ in zip(pos, lab):
        ov[p_ // G, p_ % G, :3] = cols[(l_ - 1) % (len(cols) - 1) + 1] if l_ > 0 else cols[0]
        ov[p_ // G, p_ % G, 3] = 0.45
    ax.imshow(ov, extent=(0, H, H, 0), interpolation='nearest')
    for p_ in pos[cs[f'C{e}{r}' if e >= 0 else 'SOC']]:
        ax.add_patch(Rectangle(((p_ % G) * ps, (p_ // G) * ps), ps, ps, fill=False, ec='red', lw=1.0))
    ax.set_title(title, fontsize=7)
    ax.axis('off')


def cmd_viz(a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    F = eval_table()
    T = frame_set(F)
    V13, plans, oc, ROT = plans_rot()
    rng = np.random.default_rng(14)
    sgT = T[T.set == 1]
    nn = sgT.index[sgT.y_nose_nose.values]
    nt = sgT.index[sgT.y_nt.values]
    no = sgT.index[~sgT.y_nose_nose.values & ~sgT.y_nt.values]
    pick = list(rng.choice(nn, a.n // 2 - 1, replace=False)) + list(rng.choice(nt, 2, replace=False)) + \
        list(rng.choice(no, a.n - a.n // 2 - 1, replace=False))
    od = OUT / 'contact_check'
    od.mkdir(parents=True, exist_ok=True)
    meta = []
    for i, ti in enumerate(pick):
        o, fi = T.obs[ti], int(T.fi[ti])
        z = np.load(STORE / 'v1' / o / 'index.npz')
        ptr, idx, fl = z['ptr'], z['idx'], z['flag']
        sl = slice(int(ptr[fi]), int(ptr[fi + 1]))
        m = (fl[sl] & 1) > 0
        pos = idx[sl][m].astype(np.int64)
        G, S = int(z['G']), int(z['S'])
        cs, labs = contact_sets(pos, G)
        rot = {o: int(ROT[oc[o]])}
        img = V13.decode_clip('mice', 'v1', o, [int(z['k'][fi])], S, plans, rot)[0]
        fig, axs = plt.subplots(1, 4, figsize=(20, 5.4))
        lbl = f'nose-nose {"YES" if T.y_nose_nose[ti] else "no"}, nose-tail {"YES" if T.y_nt[ti] else "no"}'
        axs[0].imshow(img)
        axs[0].set_title(f'{o} fi {fi} | {lbl}', fontsize=8)
        axs[0].axis('off')
        draw_contacts(axs[1], img, pos, G, cs, labs, 0, 2, f'e=0 (raw components, colours), contact r=2 (red): {cs["C02"].sum()} patches')
        draw_contacts(axs[2], img, pos, G, cs, labs, 1, 2, f'e=1 (eroded cores, colours), contact r=2 (red): {cs["C12"].sum()} patches')
        draw_contacts(axs[3], img, pos, G, cs, labs, -1, 0, f'SOC (red): multi-animal blobs + C02 + C12: {cs["SOC"].sum()} patches')
        fig.tight_layout()
        p = od / f'check_{i:02d}.png'
        fig.savefig(p, dpi=70)
        plt.close(fig)
        meta.append({'png': p.name, 'obs': o, 'fi': fi, 'nose_nose': bool(T.y_nose_nose[ti]), 'nt': bool(T.y_nt[ti]),
                     'n_fg': int(len(pos)), **{f'n_{nm_}': int(v.sum()) for nm_, v in cs.items()},
                     **{f'cores_e{e}': int(len(set(labs[e][labs[e] > 0].tolist()))) for e in ES}})
        log(meta[-1])
    (od / 'meta.json').write_text(json.dumps(meta, indent=1))


# ---------------------------------------------------------------------------------------------- gallery
def cmd_gallery(a):
    """top-K held-out peaks (pilot windows) of a pick's readout; clip frame = whole frame with the neuron's per-patch map and
    the contact patches of the readout outlined. Precision vs base rate as v213_clips (+-1 s overlap with a human bout)."""
    import torch
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    src = BEE14 / 'readouts'
    T = pd.read_parquet(src / 'frames.parquet')
    V13, plans, oc, ROT = plans_rot()
    Sc_st = np.r_[np.flatnonzero(np.r_[True, T.win.values[1:] != T.win.values[:-1]]), len(T)]
    gap = 30 * 5
    res_all = []
    for spec in a.neurons.split(','):
        b, key, j, setting = spec.split(':')
        j = int(j)
        s, tp = setting.split('/')
        X = np.load(src / f'{key}_{s}.npy', mmap_mode='r')[:, j].astype(np.float32)
        sc = r1(X[:, None], Sc_st)[:, 0] if tp == 'R1' else X
        import v214_score as VS
        cand = {'ho': T.set.values == 2, 'A': np.isin(T.pool.values, VS.SG_A), 'B': np.isin(T.pool.values, VS.SG_B),
                'sg': T.set.values == 1}[a.cand]
        pk = {o: np.sort(g.values) for o, g in T.k[T[f'y_{b}'].values].groupby(T.obs[T[f'y_{b}'].values])}
        D = pd.DataFrame({'obs': T.obs.values, 'k': T.k.values})
        crow = np.flatnonzero(cand)
        base = float(V13.overlap(D, crow, pk).mean())
        peaks = V13.pick_peaks(sc, cand, D, a.k, gap)
        ovp = V13.overlap(D, np.array(peaks, np.int64), pk)
        Ssae = load_saes([key])[key]
        od = OUT / 'gallery' / NAME[b] / f'{key}_n{j}_{s}_{tp}_{a.cand}'
        od.mkdir(parents=True, exist_ok=True)
        nc = 4
        nr = (len(peaks) + nc - 1) // nc
        fig, axs = plt.subplots(nr, nc, figsize=(nc * 3.2, nr * 3.5 + 0.6), squeeze=False)
        for ax in axs.ravel():
            ax.axis('off')
        clips = []
        for i, r in enumerate(peaks):
            o, fi = T.obs.values[r], int(T.fi.values[r])
            z = np.load(STORE / 'v1' / o / 'index.npz')
            cc, pos, G, S = frame_token_codes(Ssae, key, o, fi)
            c = cc[:, j]
            cs, labs = contact_sets(pos, G)
            img = V13.decode_clip('mice', 'v1', o, [int(z['k'][fi])], S, plans, {o: int(ROT[oc[o]])})[0]
            mp = np.zeros(G * G, np.float32)
            mp[pos] = c
            mp = mp.reshape(G, G)
            ax = axs[i // nc, i % nc]
            ax.axis('on')
            H = img.shape[0]
            ps = H / G
            q = int(np.argmax(mp))
            cy, cx = (q // G + 0.5) * ps, (q % G + 0.5) * ps
            hw = H / 4
            y0, x0 = np.clip(cy - hw, 0, H - 2 * hw), np.clip(cx - hw, 0, H - 2 * hw)
            ax.imshow(img, extent=(0, H, H, 0))
            ax.imshow(np.ma.masked_less_equal(mp, 0), extent=(0, H, H, 0), cmap='inferno', alpha=0.5, interpolation='nearest',
                      vmin=0, vmax=max(float(mp.max()), 1e-6))
            if s in cs:
                for p_ in pos[cs[s]]:
                    ax.add_patch(Rectangle(((p_ % G) * ps, (p_ // G) * ps), ps, ps, fill=False, ec='cyan', lw=0.6))
            ax.set_xlim(x0, x0 + 2 * hw)
            ax.set_ylim(y0 + 2 * hw, y0)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color('#22b14c' if ovp[i] else '#d62728')
                sp.set_linewidth(4)
            oth = 'nt' if b == 'nose_nose' else 'nose_nose'
            ax.set_title(f'#{i + 1} {o} {int(T.k.values[r]) / 5:.1f}s score {sc[r]:.2f}\n'
                         f'{"bout within 1 s" if ovp[i] else "NO bout within 1 s"} | {NAME[oth]} at peak '
                         f'{"y" if T[f"y_{oth}"].values[r] else "n"}', fontsize=6.5, color='#1a7f1a' if ovp[i] else '#c00000')
            clips.append({'rank': i + 1, 'obs': o, 'fi': fi, 'k': int(T.k.values[r]), 'score': float(sc[r]), 'overlap': bool(ovp[i]),
                          'other_at_peak': bool(T[f'y_{oth}'].values[r])})
        prec = float(ovp.mean()) if len(peaks) else float('nan')
        fig.suptitle(f'{NAME[b]} | {key} #{j} | readout {s}/{tp} | top-{len(peaks)} peaks in pilot windows of test set {a.cand}, 1 per video | '
                     f'gallery precision {int(ovp.sum())}/{len(peaks)} = {prec:.2f} vs base rate {base:.2f}\n'
                     'green = a human bout within +-1 s; heat = per-patch code; cyan = contact patches of the readout',
                     fontsize=8, x=0.01, ha='left')
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(od / 'contact_sheet.png', dpi=80)
        plt.close(fig)
        res = {'behaviour': b, 'key': key, 'neuron': j, 'readout': setting, 'candidates': a.cand, 'K': len(peaks), 'n_overlap': int(ovp.sum()),
               'precision': prec, 'base_rate': base, 'n_candidate_frames': int(len(crow)), 'clips': clips}
        (od / 'gallery.json').write_text(json.dumps(res, indent=1))
        res_all.append({k: v for k, v in res.items() if k != 'clips'})
        log(f'gallery {NAME[b]} {key} #{j} {setting}: {int(ovp.sum())}/{len(peaks)} = {prec:.2f} vs base rate {base:.3f} -> {od}')
    p = OUT / 'gallery' / 'precision.json'
    old = json.loads(p.read_text()) if p.exists() else []
    keyf = lambda d: (d['behaviour'], d['key'], d['neuron'], d['readout'], d.get('candidates'))  # noqa: E731
    new = {keyf(d): d for d in old}
    new.update({keyf(d): d for d in res_all})
    p.write_text(json.dumps(list(new.values()), indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=('viz', 'run', 'score', 'gallery'))
    ap.add_argument('--test', action='store_true')
    ap.add_argument('--keys', default='')
    ap.add_argument('--n', type=int, default=8)
    ap.add_argument('--src', default='')
    ap.add_argument('--neurons', default='')
    ap.add_argument('--k', type=int, default=8)
    ap.add_argument('--cand', default='ho', choices=('ho', 'A', 'B', 'sg'), help='gallery candidate frames (test set)')
    a = ap.parse_args()
    {'viz': cmd_viz, 'run': cmd_run, 'score': cmd_score, 'gallery': cmd_gallery}[a.step](a)


if __name__ == '__main__':
    main()
