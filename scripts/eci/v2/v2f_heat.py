"""
ECI frozen v2 (PREDk16, tag eci-v2.0) explorer: real per-token heat maps of the atlas clips and the arena maps, from the
stored DINOv3 tokens (eci_tokens/v2_full, v2.1_m5; never re-extracted) through the frozen SAE. CPU only.

The frozen dictionaries store only frame codes (codes_max = max over the frame's mask tokens, scripts/eci/v2/
v2nes_codes.py). The explorer draws a heat map per clip frame, so the per-token codes of those frames are recomputed with
the scoring code's own input path (v25_train Store.load_xd -> feats_t -> sae.encode(mode='threshold'), as cmd_codes).
Identity check: for every heat map, its max over tokens == the stored frame code of that layout row (fp16; the stored
codes were themselves recomputed with max abs diff <= 0.016 vs the scoring codes).

Layout rows (the NES row order: mice dataset/mice/v1/annotations.csv, ants dataset/ants/eci30/annotations.csv) map to
store frames via <BEE>/<dom>/layout.parquet (series, obs, ann_lo, T): row r -> frame r - ann_lo; the first / last L = 2
frames of a video carry the code of the nearest computed frame (v2nes_codes edge rule), so they get that frame's map.
Store geometry: the whole frame resized to S x S, G x G tokens (mice 1024 / 64, turned so the odour corner is at the top
right, as v1; ants v2 768 / 48, v3 832 / 52, v4 816 / 51). Maps are resampled to one grid per domain (GRID: nearest
neighbour, so every token cell is kept and the max is unchanged) because a neuron's clips mix ants series.

Steps:
  heat   --picks <build_explorer picks.json> --task t --ntask n --out D   maps of this shard's videos -> D/heat_t<t>.npz
  arena  --task t --ntask n --out D [--block 20 --every 1500]            per series, per token cell and neuron: the sum of
         the codes over sampled frames (blocks of BLOCK consecutive frames every EVERY frames of every video) -> D/arena_t<t>.npz
  merge  --picks P --ntask n --out D --work W    -> W/patch/x<j>.npz (build_explorer patch format, sig 'v2heat-'),
         W/arena.npz (mean code per cell over the sampled frames, grid GRID), D/check.json
  python scripts/eci/v2/v2f_heat.py heat --dom mice --key PREDk16_s2901 --picks .../picks.json --task 0 --ntask 8 --out D
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / 'scripts/eci'))
sys.path.insert(0, str(REPO))
BEEN = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_nes')
GRID = {'mice': 64, 'ants': 52}
KR = 8  # clips per row rendered by the atlas (build_atlas_v37 new_cfg: mice 8; ants VIEW kr 8)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


class Enc:
    def __init__(self, dom, key):
        import torch
        import v29_eval as E9  # registers the PREDk16 arm and the v2.9 paths exactly as the scoring / NES codes
        from src.eci.v2 import sae as SA
        self.TR, self.torch = E9.TR, torch
        torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', 8)))
        self.dom, self.key, self.arm = dom, key, key.split('_s')[0]
        self.sae, self.norm = SA.load(BEEN / dom / 'sae' / key / 'sae_theta.pt', torch.device('cpu'))
        self.alpha = json.loads((self.TR.OUT25 / f'{dom}_count.json').read_text())['alpha']
        self.store = self.TR.Store(dom)
        self.L = self.TR.L
        self.lay = pd.read_parquet(BEEN / dom / 'layout.parquet')
        self.lo = self.lay.ann_lo.values.astype(np.int64)
        self.codes = np.load(BEEN / dom / 'nes_codes' / f'v2tmp_{key}' / 'codes_max.npy', mmap_mode='r')
        N = int(self.lo[-1] + self.lay['T'].values[-1])
        assert self.codes.shape[0] == N, (self.codes.shape, N)
        self.GS = {}
        self.nbytes = self.ntok = 0

    def video_of(self, r):
        return int(np.searchsorted(self.lo, r, side='right') - 1)

    def grid(self, ser, obs):
        if (ser, obs) not in self.GS:
            z = np.load(self.TR.STORE / self.dom / self.TR.VER / 'videos' / ser / obs / 'index.npz')
            self.GS[(ser, obs)] = (int(z['G']), int(z['S']))
        return self.GS[(ser, obs)]

    def encode(self, ser, obs, i0, i1, T):
        """token codes (n_tok, W) float32, their frame index and grid position, of frames [i0, i1) (L <= f < T - L)."""
        torch = self.torch
        x, d, nb, fi_c, (W, I) = self.store.load_xd((ser, obs, i0, i1, T), dev=torch.device('cpu'), keep=True)
        pos = np.asarray(W['pos'][I['c']], np.int64)
        with torch.no_grad():
            cc = self.sae.encode(self.norm(self.TR.feats_t(x, d, self.arm, self.alpha).float()), mode='threshold').numpy()
        self.nbytes += nb
        self.ntok += len(pos)
        return cc, np.asarray(fi_c, np.int64), pos


def clip_rows(picks, kr):
    import build_explorer as BE
    N = picks['by_key'].get('max', {})
    return {int(j): BE.clip_rows(n, kr, BE.SHOW_LENGTHS) for j, n in N.items()}


def runs(fs, gap=3, maxlen=100):
    """sorted frame indices -> [(i0, i1)] windows covering them (merge gaps <= gap, at most maxlen frames)."""
    out, a, b = [], fs[0], fs[0]
    for f in fs[1:]:
        if f - b <= gap and f - a < maxlen:
            b = f
        else:
            out.append((a, b + 1))
            a = b = f
    out.append((a, b + 1))
    return out


def zoom_to(m, Gc, order=0):
    from scipy.ndimage import zoom
    G = m.shape[0]
    if G == Gc:
        return m
    f = Gc / G
    out = zoom(m, (f, f) + (1,) * (m.ndim - 2), order=order, grid_mode=True, mode='nearest')
    assert out.shape[:2] == (Gc, Gc), (out.shape, Gc)
    return out


def cmd_heat(a):
    E = Enc(a.dom, a.key)
    Gc = GRID[a.dom]
    RR = clip_rows(json.loads(Path(a.picks).read_text()), a.kr)
    need = {}
    for j, rr in RR.items():
        for rows in rr.values():
            for r in rows:
                need.setdefault(int(r), set()).add(j)
    byv = {}
    for r in need:
        byv.setdefault(E.video_of(r), []).append(r)
    vids = sorted(byv)[a.task::a.ntask]
    log(f'heat {a.dom} {a.key}: {len(need)} clip rows of {len(byv)} videos; task {a.task}/{a.ntask}: {len(vids)} videos')
    R_, J_, M_, D_, Z_ = [], [], [], [], []
    t0, nfr = time.time(), 0
    for vi in vids:
        ser, obs, lo, T = E.lay.iloc[vi][['series', 'obs', 'ann_lo', 'T']]
        lo, T = int(lo), int(T)
        G, S = E.grid(ser, obs)
        rows = sorted(byv[vi])
        fc = {r: min(max(r - lo, E.L), T - 1 - E.L) for r in rows}  # edge rows -> nearest computed frame
        fs = sorted(set(fc.values()))
        for i0, i1 in runs(fs):
            cc, fi, pos = E.encode(ser, obs, i0, i1, T)
            for r in rows:
                f = fc[r]
                if not (i0 <= f < i1):
                    continue
                k = fi == f
                stored = np.asarray(E.codes[r], np.float32)
                nfr += 1
                for j in sorted(need[r]):
                    m = np.zeros(G * G, np.float32)
                    m[pos[k]] = cc[k, j]
                    D_.append(abs(float(np.float16(m.max() if k.any() else 0.0)) - float(stored[j])))
                    Z_.append(float(stored[j]) == 0.0)
                    R_.append(r)
                    J_.append(j)
                    M_.append(zoom_to(m.reshape(G, G), Gc).astype(np.float16))
        log(f'  {ser}/{obs}: {len(rows)} rows; {nfr} frames, {len(R_)} maps, {E.ntok / max(time.time() - t0, 1e-9):.0f} '
            f'tokens/s, {E.nbytes / 1e6 / max(time.time() - t0, 1e-9):.1f} MB/s read ({time.time() - t0:.0f}s)')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f'heat_t{a.task}.npz', rows=np.array(R_, np.int64), js=np.array(J_, np.int64),
             maps=np.stack(M_) if M_ else np.zeros((0, Gc, Gc), np.float16), diff=np.array(D_, np.float32),
             zero=np.array(Z_, bool))
    log(f'heat task {a.task} done: {len(R_)} maps of {nfr} frames, identity max |diff| '
        f'{max(D_) if D_ else 0:.4g} ({time.time() - t0:.0f}s; {E.nbytes / 1e9:.2f} GB read, CPU only)')


def cmd_arena(a):
    E = Enc(a.dom, a.key)
    W = E.sae.n_latents
    vids = list(range(len(E.lay)))[a.task::a.ntask]
    acc, nfr = {}, {}
    t0 = time.time()
    for vi in vids:
        ser, obs, lo, T = E.lay.iloc[vi][['series', 'obs', 'ann_lo', 'T']]
        T = int(T)
        G, S = E.grid(ser, obs)
        if ser not in acc:
            acc[ser], nfr[ser] = np.zeros((G * G, W), np.float64), 0
        for b0 in range(E.L, T - E.L - a.block + 1, a.every):
            cc, fi, pos = E.encode(ser, obs, b0, b0 + a.block, T)
            _add_rows(acc[ser], pos, cc)
            nfr[ser] += a.block
        log(f'  {ser}/{obs}: frames so far {sum(nfr.values())}, {E.ntok / max(time.time() - t0, 1e-9):.0f} tokens/s, '
            f'{E.nbytes / 1e6 / max(time.time() - t0, 1e-9):.1f} MB/s ({time.time() - t0:.0f}s)')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f'arena_t{a.task}.npz', series=np.array(sorted(acc)), **{f'sum_{s}': acc[s].astype(np.float32) for s in acc},
             **{f'n_{s}': np.array(nfr[s]) for s in acc}, **{f'G_{s}': np.array(int(np.sqrt(acc[s].shape[0]))) for s in acc})
    log(f'arena task {a.task} done: {sum(nfr.values())} frames of {len(vids)} videos ({time.time() - t0:.0f}s; '
        f'{E.nbytes / 1e9:.2f} GB read, CPU only)')


def _add_rows(A, pos, cc):
    """A[pos[i]] += cc[i] for every token (duplicate positions summed), in float64."""
    u, inv = np.unique(pos, return_inverse=True)
    s = np.zeros((len(u), cc.shape[1]), np.float64)
    np.add.at(s, inv, cc.astype(np.float64))
    A[u] += s


def cmd_merge(a):
    import build_explorer as BE
    Gc = GRID[a.dom]
    out, work = Path(a.out), Path(a.work)
    picks = json.loads(Path(a.picks).read_text())
    RR = clip_rows(picks, a.kr)
    H, diffs, zero = {}, [], []
    for t in range(a.ntask):
        z = np.load(out / f'heat_t{t}.npz')
        for r, j, m in zip(z['rows'], z['js'], z['maps']):
            H[(int(r), int(j))] = m
        diffs.append(z['diff'])
        zero.append(z['zero'])
    diffs, zero = np.concatenate(diffs), np.concatenate(zero)
    (work / 'patch').mkdir(parents=True, exist_ok=True)
    miss = 0
    for j, rr in RR.items():
        arrs = {}
        for k, rows in rr.items():
            ms = []
            for r in rows:
                m = H.get((int(r), j))
                if m is None:
                    miss += 1
                    m = np.zeros((Gc, Gc), np.float16)
                ms.append(m)
            arrs[k] = np.stack(ms) if ms else np.zeros((0, Gc, Gc), np.float16)
        pv = np.concatenate([x[x > 0].astype(np.float32) for x in arrs.values()] + [np.zeros(0, np.float32)])
        np.savez(work / 'patch' / f'{BE.pre("max")}{j:04d}.npz',
                 sig='v2heat-' + json.dumps({k: [int(x) for x in v] for k, v in rr.items()}),
                 vmax=float(np.quantile(pv, 0.99)) if len(pv) else 1.0, **arrs)
    if miss:
        raise SystemExit(f'merge: {miss} clip frames without a heat map')
    # arena: per series mean code per cell, resampled (bilinear) to the domain grid, weighted by sampled frames
    act, n_all, per = None, 0, {}
    for t in range(a.ntask):
        z = np.load(out / f'arena_t{t}.npz')
        for s in z['series']:
            s = str(s)
            G = int(z[f'G_{s}'])
            x = z[f'sum_{s}'].astype(np.float64)
            per.setdefault(s, [np.zeros_like(x), 0, G])
            per[s][0] += x
            per[s][1] += int(z[f'n_{s}'])
    for s, (x, n, G) in per.items():
        m = (x / n).reshape(G, G, -1)
        mz = zoom_to(m.astype(np.float32), Gc, order=1) if G != Gc else m
        act = mz * n if act is None else act + mz * n
        n_all += n
    act = (act / n_all).reshape(Gc * Gc, -1).astype(np.float32)
    note = (f'{n_all:,} sampled frames (blocks of {a.block} consecutive frames every {a.every} frames of every video): per '
            f'token cell, the mean SAE code over the sampled frames (codes 0 off the mask tokens); store grids '
            + ', '.join(f'{s} {G} x {G}' for s, (_, _, G) in sorted(per.items())) +
            (f', resampled to {Gc} x {Gc}' if any(G != Gc for _, _, G in per.values()) else '') +
            ('; mice: frames turned so the odour corner is at the top right (the store geometry, as v1)' if a.dom == 'mice' else ''))
    np.savez(work / 'arena.npz', act=act, grid=Gc, n_frames=n_all, occ=np.zeros(0), note=note,
             **({'turned': np.array(1)} if a.dom == 'mice' else {}))
    rot = {}
    if a.dom == 'mice':  # the store's turn of every video == the v1 frame turn the atlas draws the clips with
        import src.eci.viz as VZ
        from src.eci.foreground import ODOR_ROT90
        r1 = VZ.frame_rot90('matryoshka_btk_1024_k16_fg448al_s0', REPO / 'dataset')
        lay = pd.read_parquet(BEEN / a.dom / 'layout.parquet')
        oc = pd.read_csv(REPO / 'dataset/mice/v1/eci/odor_corner.csv').set_index('observation_id')['odor_corner']
        bad = [o for o, lo in zip(lay.obs, lay.ann_lo) if int(ODOR_ROT90[oc[o]]) != int(r1[int(lo)])]
        rot = {'videos': int(len(lay)), 'store_turn_differs_from_v1_turn': bad}
        if bad:
            raise SystemExit(f'merge: {len(bad)} mice videos where the store turn differs from the v1 turn: {bad[:5]}')
    chk = {'dom': a.dom, 'key': a.key, 'grid': Gc, 'neurons': len(RR), 'maps': int(len(diffs)),
           'identity_max_abs_diff': float(diffs.max()) if len(diffs) else 0.0,
           'identity_frac_le_0.02': float((diffs <= 0.02).mean()) if len(diffs) else 1.0,
           'maps_of_silent_frames': int(zero.sum()), 'arena_frames': int(n_all),
           'arena_series': {s: {'grid': G, 'frames': n} for s, (_, n, G) in per.items()}, 'rotation': rot,
           'time': time.strftime('%Y-%m-%dT%H:%M:%S')}
    (out / 'check.json').write_text(json.dumps(chk, indent=1))
    log('merge:', json.dumps(chk))
    if len(diffs) and (diffs > 0.05).mean() > 0.001:
        raise SystemExit(f'merge: identity check failed ({(diffs > 0.05).mean():.4f} of maps off by > 0.05)')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('step', choices=('heat', 'arena', 'merge'))
    p.add_argument('--dom', required=True, choices=('mice', 'ants'))
    p.add_argument('--key', required=True)
    p.add_argument('--picks', default='')
    p.add_argument('--kr', type=int, default=KR)
    p.add_argument('--task', type=int, default=0)
    p.add_argument('--ntask', type=int, default=1)
    p.add_argument('--out', required=True)
    p.add_argument('--work', default='')
    p.add_argument('--block', type=int, default=20)
    p.add_argument('--every', type=int, default=1500)
    a = p.parse_args()
    {'heat': cmd_heat, 'arena': cmd_arena, 'merge': cmd_merge}[a.step](a)
