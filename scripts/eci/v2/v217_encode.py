"""
ECI v2.17 (mice v1): contact-local readouts and contact-PAIR codes on ALL scored frames (no training, no new embeddings).
Pre-registration: scripts/eci/v2/v217_prereg.md (committed before any v2.17 statistic is computed).

One array task = one video of the edge-excluded eval table (v2.12a / v2.13 rows, 863,424 frames, 144 annotated videos;
the 138 videos of the 11 SG + 12 non-SG pools, held-out videos first). Per video:
  stage the store rows of eval frames fi_min - 1 .. fi_max + 1 (eci_tokens/v2_full/mice/v2.1_m5, parallel pread) to /localhome;
  contact geometry per eval frame (v214_contact.contact_sets on the mask-v5 grid; C12, C13 patches; e = 1 cores);
  contact PAIRS: every mask patch is assigned to its nearest e = 1 core (Euclidean, grid); for cores a < b, zone_a(b) =
    patches assigned to a whose 7 x 7 neighbourhood (r = 3, as C13) holds a patch assigned to b; a pair is kept if both
    zones are non-empty;
  encode the frame's M_t tokens with each dictionary (first 512 latents; V-input keys: x + centred difference, float32,
    v214_vamend.feats_fast) in chunks of CH frames with a 1-frame margin;
  readouts per latent: WC (frame max; identity vs eci_codes/v2_12s/first512 when it exists), C12, C13 (max over the contact
    patches, 0 without contact); per pair: A = max over zone_a(b), B = max over zone_b(a).
-> BeeGFS eci_codes/v2_17/videos/<obs>.npz (fp16); identity summary in the same file. Staging dir removed at exit (sh).
usage (Slurm only): scripts/eci/v2/v217_encode.sh  (array index = line of the video list)
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v214_contact as VC  # noqa: E402
from v214_vamend import feats_fast  # noqa: E402

STORE = VC.STORE / 'v1'
B17 = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_17')
SAE15 = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_15/mice/sae')
KEYS = ['V_s1001', 'VPk16_s1501', 'VPk16_s1502', 'VPk16_s1503', 'PREDk16_s2901', 'PREDk16_s2903', 'PREDk32_s2903']
VIN = ('V_', 'VPk16_')   # arms with the V input x_t + (x_{t+1} - x_{t-1}) / 2
P = VC.P
CH = 400
R_PAIR = 3
log = VC.log


def sae_dir(k):
    return SAE15 / k if k.startswith('VPk16_') else VC.sae_dir(k)


def video_list():
    """the 138 SG / non-SG videos, held-out (non-SG) first, then SG; sorted within each set."""
    F = VC.eval_table()
    obs = F.obs.values.astype(str)
    ho = sorted(set(obs[F.nonsg.values]))
    sg = sorted(set(obs[F.sg.values]))
    return ho + sg, F


def stage(o, f0, f1, local, nthreads=32, bs=8 << 20):
    z = np.load(STORE / o / 'index.npz')
    ptr = z['ptr'].astype(np.int64)
    r0, r1 = int(ptr[f0]), int(ptr[f1])
    sz = (r1 - r0) * 2048
    dst = Path(local) / f'{o}.f16'
    fi_, fo = os.open(STORE / o / 'tok.f16', os.O_RDONLY), os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    os.ftruncate(fo, sz)

    def one(off):
        b = os.pread(fi_, min(bs, sz - off), r0 * 2048 + off)
        assert len(b) == min(bs, sz - off)
        os.pwrite(fo, b, off)
    t0 = time.time()
    with ThreadPoolExecutor(nthreads) as ex:
        list(ex.map(one, range(0, sz, bs)))
    os.close(fi_)
    os.close(fo)
    el = time.time() - t0
    log(f'{o}: staged {sz / 1e9:.2f} GB in {el:.0f}s = {sz / 1e6 / max(el, 1e-9):.1f} MB/s')
    tok = np.memmap(dst, np.float16, 'r', shape=(r1 - r0, 1024))
    return z, ptr, r0, tok, {'bytes': sz, 'seconds': el}


def pair_zones(pos, G, lab1):
    """mask positions of one frame, e = 1 core label per position -> list of (local idx zone_a, local idx zone_b)."""
    from scipy import ndimage as ndi
    cores = np.unique(lab1[lab1 > 0])
    if len(cores) < 2:
        return []
    L = np.zeros((G, G), np.int32)
    L.ravel()[pos] = lab1
    _, ind = ndi.distance_transform_edt(L == 0, return_indices=True)
    near = L[ind[0], ind[1]].ravel()[pos]          # nearest core of every mask patch
    A = np.zeros((G, G), np.int32)
    A.ravel()[pos] = near
    dil = {}
    for c in cores:
        dil[c] = ndi.maximum_filter((A == c).astype(np.uint8), size=2 * R_PAIR + 1, mode='constant', cval=0).ravel()[pos] > 0
    out = []
    for i, a in enumerate(cores):
        for b in cores[i + 1:]:
            za, zb = np.flatnonzero((near == a) & dil[b]), np.flatnonzero((near == b) & dil[a])
            if len(za) and len(zb):
                out.append((za, zb))
    return out


def load_saes(keys):
    import torch
    from src.eci.v2 import sae as SA
    out = {}
    for k in keys:
        sae, norm = SA.load(sae_dir(k) / 'sae_theta.pt', torch.device('cpu'))
        out[k] = (sae, norm, sae.W_enc[:, :P].detach().clone(), sae.b_enc[:P].detach().clone(), sae.b_dec.detach().clone(),
                  float(sae.threshold))
    return out


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', type=int, required=True)
    ap.add_argument('--keys', default=','.join(KEYS))
    ap.add_argument('--frames', type=int, default=0, help='test: only the first N eval frames of the video')
    ap.add_argument('--out', default=str(B17 / 'videos'))
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', 16)))
    local = Path(os.environ['LOCAL_DIR'])
    t0 = time.time()
    vids, F = video_list()
    o = vids[a.task]
    rows = np.flatnonzero(F.obs.values.astype(str) == o)
    assert (np.diff(rows) == 1).all()
    fi = F.fi.values[rows].astype(np.int64)
    if a.frames:
        rows, fi = rows[:a.frames], fi[:a.frames]
    assert (np.diff(fi) > 0).all()
    keys = a.keys.split(',')
    log(f'task {a.task}: {o}, {len(rows)} eval frames (fi {fi[0]}..{fi[-1]}), set {"SG" if F.sg.values[rows[0]] else "non-SG"}')
    z = np.load(STORE / o / 'index.npz')
    nfs = len(z['ptr']) - 1
    f0, f1 = max(0, int(fi[0]) - 1), min(nfs, int(fi[-1]) + 2)
    z, ptr, rbase, tok, thr = stage(o, f0, f1, local)
    idx, flag, G = z['idx'].astype(np.int64), z['flag'], int(z['G'])
    n = len(fi)
    # ---- geometry + pairs (label-free)
    geo = {c: np.zeros(n, np.int32) for c in ('n_fg', 'nc_C12', 'nc_C13', 'ncore1', 'npair')}
    cmask = {}   # global store row -> contact flags, kept per frame as local arrays
    pair_frame, pair_tok_a, pair_tok_b = [], [], []
    t1 = time.time()
    for q, f in enumerate(fi):
        s0, s1 = int(ptr[f]), int(ptr[f + 1])
        m = (flag[s0:s1] & 1) > 0
        pos = idx[s0:s1][m]
        rr = s0 + np.flatnonzero(m)
        geo['n_fg'][q] = len(pos)
        if not len(pos):
            cmask[q] = (rr, np.zeros(0, bool), np.zeros(0, bool))
            continue
        cs, labs = VC.contact_sets(pos, G)
        cmask[q] = (rr, cs['C12'], cs['C13'])
        geo['nc_C12'][q], geo['nc_C13'][q] = int(cs['C12'].sum()), int(cs['C13'].sum())
        geo['ncore1'][q] = len(np.unique(labs[1][labs[1] > 0]))
        pz = pair_zones(pos, G, labs[1])
        geo['npair'][q] = len(pz)
        for za, zb in pz:
            pair_frame.append(q)
            pair_tok_a.append(rr[za])
            pair_tok_b.append(rr[zb])
    npair = len(pair_frame)
    log(f'geometry: {n} frames, {npair} contact pairs, frames with C13 contact {np.mean(geo["nc_C13"] > 0):.3f} '
        f'({time.time() - t1:.0f}s)')
    S = load_saes(keys)
    out = {k: {r: np.zeros((n, P), np.float16) for r in ('WC', 'C12', 'C13')} for k in keys}
    for k in keys:
        out[k]['PA'] = np.zeros((npair, P), np.float16)
        out[k]['PB'] = np.zeros((npair, P), np.float16)
    pf = np.array(pair_frame, np.int64)
    t2 = time.time()
    for c0 in range(0, n, CH):
        c1 = min(n, c0 + CH)
        fa, fb = int(fi[c0]), int(fi[c1 - 1]) + 1           # eval frames of the chunk (store frame range)
        ga, gb = max(f0, fa - 1), min(f1, fb + 1)           # + 1-frame margin for the centred difference
        s0, s1 = int(ptr[ga]), int(ptr[gb])
        T = np.asarray(tok[s0 - rbase:s1 - rbase])
        fiw = np.repeat(np.arange(ga, gb), np.diff(ptr[ga:gb + 1]))
        posw = idx[s0:s1]
        sel = ((flag[s0:s1] & 1) > 0) & np.isin(fiw, fi[c0:c1])
        grow = s0 + np.flatnonzero(sel)                     # global store row of every encoded token
        fl = np.searchsorted(fi, fiw[sel]) - c0             # chunk-local eval frame index
        xin = {}
        if any(k.startswith(VIN) for k in keys):
            x, cd = feats_fast(T, fiw, posw, sel)
            xin['V'] = torch.from_numpy((x + cd).astype(np.float32))
            del x, cd
        if any(not k.startswith(VIN) for k in keys):
            xin['T'] = torch.from_numpy(T[sel].astype(np.float32))
        cm12 = np.zeros(len(grow), bool)
        cm13 = np.zeros(len(grow), bool)
        for q in range(c0, c1):
            rr, a12, a13 = cmask[q]
            if len(rr):
                j = np.searchsorted(grow, rr)
                assert (grow[j] == rr).all()
                cm12[j], cm13[j] = a12, a13
        pm = np.flatnonzero((pf >= c0) & (pf < c1))
        gid_tok, gid = [], []
        for t_, p_ in enumerate(pm):
            for side, toks in ((0, pair_tok_a[p_]), (1, pair_tok_b[p_])):
                j = np.searchsorted(grow, toks)
                assert (grow[j] == toks).all()
                gid_tok.append(j)
                gid.append(np.full(len(j), 2 * t_ + side))
        gid_tok = torch.from_numpy(np.concatenate(gid_tok)) if gid_tok else None
        gid = torch.from_numpy(np.concatenate(gid)) if gid else None
        fl_t = torch.from_numpy(fl)
        for k in keys:
            c = VC.codes_first512(S[k], xin['V' if k.startswith(VIN) else 'T'])
            nf = c1 - c0
            zz = torch.zeros((nf, P), dtype=torch.float32)
            out[k]['WC'][c0:c1] = zz.clone().index_reduce_(0, fl_t, c, 'amax', include_self=True).numpy()
            for nm, msk in (('C12', cm12), ('C13', cm13)):
                cc = c * torch.from_numpy(msk.astype(np.float32))[:, None]
                out[k][nm][c0:c1] = zz.clone().index_reduce_(0, fl_t, cc, 'amax', include_self=True).numpy()
            if gid is not None:
                g = torch.zeros((2 * len(pm), P), dtype=torch.float32).index_reduce_(0, gid, c[gid_tok], 'amax',
                                                                                     include_self=True).numpy()
                out[k]['PA'][pm], out[k]['PB'][pm] = g[0::2], g[1::2]
        if c0 // CH % 5 == 0:
            log(f'  frames {c1}/{n} encoded ({time.time() - t2:.0f}s)')
    # ---- identity: WC vs the stored first-512 frame codes
    ident = {}
    for k in keys:
        p = VC.FIRST512 / f'{k}.npy'
        if not p.exists():
            ident[k] = 'no stored codes'
            continue
        X = np.asarray(np.load(p, mmap_mode='r')[rows[0]:rows[-1] + 1, :P])
        d = np.abs(out[k]['WC'].astype(np.float32) - X.astype(np.float32))
        flip = (out[k]['WC'] > 0) != (X > 0)
        ident[k] = {'max_abs_diff': float(d.max()), 'n_diff_gt_1e-2': int((d > 1e-2).sum()), 'n_entries': int(d.size),
                    'flips': int(flip.sum()), 'exact_frac': float((d == 0).mean())}
        log(f'IDENTITY {k}: {ident[k]}')
    bad = [k for k, v in ident.items() if isinstance(v, dict) and v['n_diff_gt_1e-2'] > 1e-4 * v['n_entries']]
    od = Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    arrs = {'rows': rows, 'fi': fi, 'pair_frame': pf, **geo}
    for k in keys:
        for r, v in out[k].items():
            arrs[f'{k}|{r}'] = v
    tmp = local / f'{o}.npz'
    np.savez(tmp, identity=json.dumps(ident), staging=json.dumps(thr), **arrs)
    dst = od / f'{o}.npz'
    os.system(f'cp {tmp} {dst}.tmp && mv {dst}.tmp {dst}')
    log(f'{o}: wrote {dst} ({tmp.stat().st_size / 1e6:.0f} MB); total {time.time() - t0:.0f}s')
    if bad:
        raise SystemExit(f'IDENTITY FAILED for {bad}')


if __name__ == '__main__':
    main()
