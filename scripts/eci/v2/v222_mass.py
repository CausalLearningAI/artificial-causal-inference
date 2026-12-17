"""
ECI v2.22 rule R13 (scripts/eci/v2/v222_prereg.md): activation MASS of the frozen-v2 clip neurons for EVERY frame of every
video (mice, ants), so the explorer can rank its top clips by mass (sum of a neuron's token codes over the frame's tokens)
instead of the frame max. Also the number of active tokens per frame (token coverage, R10). CPU only.

Input path = scripts/eci/v2/v2f_heat.py Enc (stored DINOv3 tokens eci_tokens/v2_full -> feats_t -> frozen PREDk16 SAE,
threshold mode; never re-extracted). The SAE is evaluated only on the needed latents: threshold-mode codes are per latent
(relu(pre_j) * (relu(pre_j) > theta)), so the restricted codes are identical to the full encode's columns. Identity check per
task: max over tokens of the recomputed codes == stored codes_max (fp16) of the same layout row.
Edge rule (as v2nes_codes / v2f_heat): the first / last L = 2 frames of a video copy the nearest computed frame.

Neurons: every latent < 256 (the page budgets) + every neuron of the v2.20 clip plan (picks.json) + the frozen behaviour
neurons. Rows = layout rows (NES row order).
  run   --dom mice --task t --ntask n            -> <BEE>/<dom>/mass_t<t>.npz (rows, mass f16, nact u16, identity)
  merge --dom mice --ntask n                     -> <BEE>/<dom>/mass.npy (N, J) f16, nact.npy (N, J) u16, js.npy, check.json
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
BEE = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_v222/mass')
KEY = {'mice': 'PREDk16_s2901', 'ants': 'PREDk16_s2903'}
PICKS = {'mice': 'results/vision/eci_atlas_v220/res/v2f_mice_raw/v2tmp_PREDk16_s2901/_cache/explorer/picks.json',
         'ants': 'results/vision/eci_atlas_v220/res/v2f_ants_raw/v2tmp_PREDk16_s2903/_cache/explorer/picks.json'}
BEH = {'mice': (127, 287), 'ants': (49,)}
CHUNK = 400


def neurons(dom):
    p = json.loads((REPO / PICKS[dom]).read_text())
    js = set(range(256)) | {int(j) for j in p['by_key']['max']} | set(BEH[dom])
    return np.array(sorted(js), np.int64)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def cmd_run(a):
    import torch
    import v2f_heat as H
    E = H.Enc(a.dom, KEY[a.dom])
    js = neurons(a.dom)
    jt = torch.as_tensor(js)
    sae = E.sae
    Wj, bj = sae.W_enc[:, jt].detach().clone(), sae.b_enc[jt].detach().clone()
    thr = float(sae.threshold)
    vids = list(range(len(E.lay)))[a.task::a.ntask]
    N = sum(int(E.lay['T'].values[v]) for v in vids)
    R = np.empty(N, np.int64)
    MS = np.empty((N, len(js)), np.float16)
    NA = np.empty((N, len(js)), np.uint16)
    dmax, k0, t0 = 0.0, 0, time.time()
    for n_v, vi in enumerate(vids):
        ser, obs, lo, T = E.lay.iloc[vi][['series', 'obs', 'ann_lo', 'T']]
        lo, T = int(lo), int(T)
        f0, f1 = E.L, T - E.L  # computed frames
        ms = np.zeros((T, len(js)), np.float32)
        na = np.zeros((T, len(js)), np.int32)
        fm = np.zeros((T, len(js)), np.float32)
        for i0 in range(f0, f1, CHUNK):
            i1 = min(i0 + CHUNK, f1)
            x, d, nb, fi_c, (W, I) = E.store.load_xd((ser, obs, i0, i1, T), dev=torch.device('cpu'), keep=True)
            E.nbytes += nb
            fi = torch.as_tensor(np.asarray(fi_c, np.int64))
            if len(fi) == 0:
                continue
            with torch.no_grad():
                z = E.norm(E.TR.feats_t(x, d, E.arm, E.alpha).float())
                pre = torch.relu((z - sae.b_dec) @ Wj + bj)
                c = pre * (pre > thr)
            E.ntok += len(fi)
            s = torch.zeros((i1 - i0, len(js)), dtype=torch.float32)
            s.index_add_(0, fi - i0, c)
            n_ = torch.zeros((i1 - i0, len(js)), dtype=torch.float32)
            n_.index_add_(0, fi - i0, (c > 0).float())
            m_ = torch.zeros((i1 - i0, len(js)), dtype=torch.float32)
            m_.index_reduce_(0, fi - i0, c, 'amax', include_self=True)
            ms[i0:i1], na[i0:i1], fm[i0:i1] = s.numpy(), n_.numpy().astype(np.int32), m_.numpy()
        for f in list(range(0, f0)) + list(range(f1, T)):  # edge frames copy the nearest computed frame
            g = min(max(f, f0), f1 - 1)
            ms[f], na[f], fm[f] = ms[g], na[g], fm[g]
        st = np.asarray(E.codes[lo:lo + T][:, js], np.float32)
        dmax = max(dmax, float(np.abs(fm.astype(np.float16).astype(np.float32) - st).max()))
        R[k0:k0 + T] = np.arange(lo, lo + T)
        MS[k0:k0 + T] = ms.astype(np.float16)
        NA[k0:k0 + T] = np.minimum(na, 65535).astype(np.uint16)
        k0 += T
        if n_v % 4 == 0:
            el = time.time() - t0
            log(f'{ser}/{obs} ({n_v + 1}/{len(vids)}): {k0} frames, {E.ntok / max(el, 1e-9):.0f} tokens/s, '
                f'{E.nbytes / 1e6 / max(el, 1e-9):.1f} MB/s, identity max |diff| {dmax:.4g} ({el:.0f}s)')
    out = BEE / a.dom
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f'mass_t{a.task}.npz', rows=R, js=js, mass=MS, nact=NA, identity_max_abs_diff=dmax)
    log(f'done task {a.task}: {k0} frames, {len(js)} neurons, identity max |diff| {dmax:.4g}, '
        f'{E.nbytes / 1e9:.1f} GB read ({time.time() - t0:.0f}s, CPU only)')


def cmd_merge(a):
    out = BEE / a.dom
    Z = [np.load(out / f'mass_t{t}.npz') for t in range(a.ntask)]
    js = Z[0]['js']
    N = sum(len(z['rows']) for z in Z)
    M = np.lib.format.open_memmap(out / 'mass.npy', 'w+', np.float16, (N, len(js)))
    A = np.lib.format.open_memmap(out / 'nact.npy', 'w+', np.uint16, (N, len(js)))
    seen = np.zeros(N, bool)
    for z in Z:
        r = z['rows']
        M[r], A[r] = z['mass'], z['nact']
        seen[r] = True
    M.flush()
    A.flush()
    np.save(out / 'js.npy', js)
    chk = {'dom': a.dom, 'frames': int(N), 'all_rows_written': bool(seen.all()), 'neurons': int(len(js)),
           'identity_max_abs_diff': max(float(z['identity_max_abs_diff']) for z in Z),
           'time': time.strftime('%Y-%m-%dT%H:%M:%S')}
    (out / 'check.json').write_text(json.dumps(chk, indent=1))
    log('merge:', json.dumps(chk))
    if not seen.all() or chk['identity_max_abs_diff'] > 0.05:
        raise SystemExit('mass merge: check failed')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('step', choices=('run', 'merge'))
    p.add_argument('--dom', required=True, choices=('mice', 'ants'))
    p.add_argument('--task', type=int, default=0)
    p.add_argument('--ntask', type=int, default=1)
    a = p.parse_args()
    {'run': cmd_run, 'merge': cmd_merge}[a.step](a)
