"""
ECI v2.28 FOVEA: Native-resolution (2064 px) egocentric pair-crop feasibility test on lab mice (24 annotated pools, 144 videos).
Pre-registration: scripts/eci/v2/v228_fovea_prereg.md.

Steps:
  recall   (CPU, ~10s) Run mask-v5 contact detector on 0.5 fps NES-window frames of all 144 annotated videos; measure
           exact recall on nose-nose / nose-tail + contact counts -> OUT/contacts_05fps.parquet & recall.json.
  extract  (GPU, ~15 min) Decode native 2064 px frames (canonical odor-rotated) ONLY for frames with >= 1 contact, sample
           egocentric 448->384 px pair crops (theta & theta+180), save T0 visual montage (24 crops), encode with frozen
           DINOv3-L/16 block 20, save compact pooled crop vectors [z_center, z_left, z_right, z_all] -> BEE/crops.npz.
  eval     (GPU/CPU, ~3 min) Compute matched v2 baselines (budget 256 & L4/L5 #3461/#1780) on exact same 64,800 frames,
           fit pool-grouped supervised ceiling probes, train 128-neuron unsupervised BatchTopK SAEs (3 seeds 4001-4003),
           and write OUT/report.md + OUT/summary.json with the pre-registered Go/No-Go verdict.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(REPO / 'scripts/eci/v2'))
import v224_annalign as A24  # noqa: E402
from eci.v2 import pair as PR  # noqa: E402

OUT = REPO / 'results/vision/eci_v228_fovea'
BEE = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_v228_fovea')
STORE = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_tokens/v2_full/mice/v2.1_m5/videos/v1')
PLAN = REPO / 'results/vision/eci_rollout_r4/mice/plan.json'
ODOR_CSV = REPO / 'dataset/mice/v1/eci/odor_corner.csv'
FFMPEG = Path.home() / '.conda/envs/ffmpeg611/bin/ffmpeg'

STRIDE_5FPS = 10  # 0.5 fps (1 frame every 2 s) -> 64,800 NES-window frames across all 144 annotated videos
G = 64
NATIVE_S = 2064
BODY_CELLS = 9.4  # 303 native px / (2064/64)
GAP_CELLS = 2.5   # ~0.27 body lengths on 64x64 grid
CROP_NATIVE = 448.0
S_CROP = 384      # 24x24 DINOv3 patches = 16.0 patches per body length
ODOR_ROT90 = {'TR': 0, 'TL': 3, 'BL': 2, 'BR': 1}  # exact src/eci/v2/pipeline.py mapping


def log(*a):
    print(time.strftime('[%H:%M:%S]'), *a, flush=True)


def detect_contacts_mask64(pos_arr, A1):
    """Label-free contact detector on 64x64 mask v5 grid (adapted from src/eci/v2/pair.py).
    Returns list of dicts {y, x, theta, kind} in 64x64 cell coordinates (centres at idx + 0.5)."""
    from scipy import ndimage
    from scipy.spatial import cKDTree

    m = np.zeros((G, G), bool)
    if len(pos_arr) == 0:
        return []
    r, c = np.divmod(pos_arr, G)
    m[r, c] = True
    st = np.ones((3, 3), bool)
    lab, ncomp = ndimage.label(m, structure=st)
    if ncomp == 0:
        return []
    sz = np.bincount(lab.ravel(), minlength=ncomp + 1)
    sz[0] = 0
    min_sz = max(3, int(round(0.25 * A1)))
    keep = [ci for ci in range(1, ncomp + 1) if sz[ci] >= min_sz]
    if not keep:
        return []

    parts = []  # (comp, yx, centroid)
    part_map = -np.ones((G, G), np.int64)
    for ci in keep:
        yy, xx = np.nonzero(lab == ci)
        yx = np.stack([yy, xx], 1)
        n = max(1, min(4, int(np.floor(sz[ci] / max(A1, 1.0) + 0.5))))
        pl = PR.kmeans_cells(yx.astype(np.float64), n)
        for i in range(n):
            sel = yx[pl == i]
            if len(sel):
                part_map[sel[:, 0], sel[:, 1]] = len(parts)
                parts.append((ci, sel, sel.mean(0) + 0.5))

    # (a) merged blob contacts (8-adjacent parts)
    out = {}
    P = np.pad(part_map, 1, constant_values=-1)
    core = P[1:-1, 1:-1]
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            nb = P[1 + dy:1 + dy + G, 1 + dx:1 + dx + G]
            hit = (core >= 0) & (nb >= 0) & (core != nb)
            if not hit.any():
                continue
            ys, xs = np.nonzero(hit)
            a_, b_ = core[ys, xs], nb[ys, xs]
            for y_, x_, ia, ib in zip(ys, xs, a_, b_):
                k = (min(int(ia), int(ib)), max(int(ia), int(ib)))
                out.setdefault(k, []).append((int(y_), int(x_)))

    cont = []
    for (i, j), cells in out.items():
        if len(cells) < 1:
            continue
        cc = np.array(cells, np.float64) + 0.5
        cy, cx = cc.mean(0)
        d = parts[j][2] - parts[i][2]
        cont.append({'y': float(cy), 'x': float(cx), 'theta': float(np.arctan2(d[0], d[1])),
                     'kind': 'merge', 'parts': (i, j)})

    # (b) gap contacts between distinct blobs <= GAP_CELLS
    trees = {}
    for ci in keep:
        yy, xx = np.nonzero(lab == ci)
        pts = np.stack([yy, xx], 1)
        trees[ci] = (cKDTree(pts), pts)
    for idx_a, ca in enumerate(keep):
        ta, pa = trees[ca]
        for cb in keep[idx_a + 1:]:
            tb, pb = trees[cb]
            dd, ii = tb.query(pa, k=1, distance_upper_bound=GAP_CELLS + 1e-6)
            if not np.isfinite(dd).any():
                continue
            mi = int(np.argmin(dd))
            if dd[mi] > GAP_CELLS:
                continue
            ya, xa = pa[mi]
            yb, xb = pb[ii[mi]]
            i_, j_ = int(part_map[ya, xa]), int(part_map[yb, xb])
            if i_ < 0 or j_ < 0 or i_ == j_:
                continue
            i, j = min(i_, j_), max(i_, j_)
            d = parts[j][2] - parts[i][2]
            cont.append({'y': float((ya + yb) / 2 + 0.5), 'x': float((xa + xb) / 2 + 0.5),
                         'theta': float(np.arctan2(d[0], d[1])), 'kind': 'gap', 'parts': (i, j)})

    seen, final = set(), []
    for c_ in sorted(cont, key=lambda q: q['kind'] != 'merge'):
        if c_['parts'] in seen:
            continue
        seen.add(c_['parts'])
        final.append(c_)
    return final


def load_frames_05fps():
    a, cov = A24.load_ann('mice')
    # Uniform 0.5 fps grid inside each video's NES window
    sub = a[(a['frame_idx'] % STRIDE_5FPS) == 0].reset_index(drop=True)
    return sub


def cmd_recall(args):
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    df = load_frames_05fps()
    log(f'loaded {len(df):,} 0.5-fps NES-window frames across {df.observation_id.nunique()} videos')

    def one_video(item):
        obs, g = item
        z = np.load(STORE / obs / 'index.npz')
        ptr, idx, fl = z['ptr'], z['idx'].astype(np.int64), z['flag']
        # A1 over all frames of this video (label-free)
        m_cnt = np.diff(np.r_[0, np.cumsum((fl & 1) > 0)][ptr])
        pos_cnt = m_cnt[m_cnt > 0]
        A1 = float(np.median(pos_cnt) / 4.0) if len(pos_cnt) else 15.0
        rows_out = []
        has_c = np.zeros(len(g), np.int16)
        for li, (f_i, g_idx) in enumerate(zip(g['frame_idx'].values, g.index.values)):
            r0, r1 = int(ptr[f_i]), int(ptr[f_i + 1])
            pos = idx[r0:r1][(fl[r0:r1] & 1) > 0]
            cs = detect_contacts_mask64(pos, A1)
            has_c[li] = len(cs)
            for ci, c_ in enumerate(cs):
                rows_out.append((int(g_idx), obs, int(f_i), ci, c_['x'], c_['y'], c_['theta'], c_['kind']))
        return g.index.values, has_c, rows_out

    n_cont = np.zeros(len(df), np.int16)
    all_c = []
    workers = int(os.environ.get('SLURM_CPUS_PER_TASK', 8))
    with ThreadPoolExecutor(workers) as ex:
        for ix, hc, crows in ex.map(one_video, df.groupby('observation_id', sort=False)):
            n_cont[ix] = hc
            all_c.extend(crows)

    cdf = pd.DataFrame(all_c, columns=['frame_row', 'obs', 'frame_idx', 'contact_idx', 'x64', 'y64', 'theta', 'kind'])
    cdf.to_parquet(OUT / 'contacts_05fps.parquet', index=False)
    df['n_contacts'] = n_cont
    df.to_parquet(OUT / 'frames_05fps.parquet', index=False)

    nn = (df['Y_nn'].values > 0)
    np_ = (df['Y_np'].values > 0)
    nn_e = nn | np_
    nt = (df['Y_nt'].values > 0)
    rec = {
        'n_frames': int(len(df)),
        'n_frames_with_contact': int((n_cont > 0).sum()),
        'frac_frames_with_contact': float((n_cont > 0).mean()),
        'n_total_contacts': int(len(cdf)),
        'mean_contacts_per_contact_frame': float(len(cdf) / max(1, (n_cont > 0).sum())),
        'recall': {
            'nn_mutual': float((n_cont[nn] > 0).mean()) if nn.any() else 0.0,
            'nn_directional': float((n_cont[np_] > 0).mean()) if np_.any() else 0.0,
            'nn_either': float((n_cont[nn_e] > 0).mean()) if nn_e.any() else 0.0,
            'nt': float((n_cont[nt] > 0).mean()) if nt.any() else 0.0,
            'other_frames': float((n_cont[~(nn_e | nt)] > 0).mean()),
        },
        'positives': {'nn_mutual': int(nn.sum()), 'nn_either': int(nn_e.sum()), 'nt': int(nt.sum())},
        'elapsed_s': round(time.time() - t0, 1),
    }
    (OUT / 'recall.json').write_text(json.dumps(rec, indent=1))
    log('RECALL SUMMARY:\n' + json.dumps(rec, indent=2))


def decode_selected_frames(path, frame_indices_5fps, w, h, offset=2, step=6, fps=30.0, threads=4):
    """Decode ONLY the selected 5-fps frame indices from native (w, h) video via one sequential ffmpeg select pass
    -> dict {fi_5fps: (h, w, 3) uint8}. Matches src/eci/v2/pipeline.py Series.job: s0 = offset + step * k0."""
    fi_set = set(int(f) for f in frame_indices_5fps)
    fmin, fmax = min(fi_set), max(fi_set)
    assert all((f - fmin) % STRIDE_5FPS == 0 for f in fi_set)
    n_grid = (fmax - fmin) // STRIDE_5FPS + 1
    s0 = int(offset) + fmin * step
    step_src = step * STRIDE_5FPS  # 60 source frames (2 s)
    vf = f"select='not(mod(n\\,{step_src}))'"
    cmd = [str(FFMPEG), '-nostdin', '-v', 'error', '-threads', str(threads)]
    if s0 > 0:
        cmd += ['-ss', f'{(s0 - 0.5) / fps:.6f}']
    cmd += ['-i', str(path), '-an', '-sn', '-vf', vf, '-fps_mode', 'passthrough',
            '-frames:v', str(n_grid), '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-']
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    fbytes = int(h) * int(w) * 3
    out = {}
    for gi in range(n_grid):
        buf = p.stdout.read(fbytes)
        if len(buf) != fbytes:
            break
        fi = fmin + gi * STRIDE_5FPS
        if fi in fi_set:
            out[fi] = np.frombuffer(buf, np.uint8).reshape(int(h), int(w), 3).copy()
    _, err = p.communicate()
    if p.returncode != 0 or len(out) != len(fi_set):
        raise RuntimeError(f'decode {path} s0={s0} ({w}x{h}): got {len(out)}/{len(fi_set)} frames, rc={p.returncode}, err={err.decode()[-300:]}')
    return out


def verify_t1_decode(enc, img_t, obs, fi, k_rot):
    """T1 decode & canonical-rotation identity check: downsample decoded native 2064px frame (after rot90) to 1024px,
    encode with frozen DINOv3-L/16 block 20, and verify cosine >= 0.98 against stored v2 tok.f16 on mask-v5 patches."""
    import torch
    import torch.nn.functional as F
    z = np.load(STORE / obs / 'index.npz')
    ptr, idx = z['ptr'], z['idx'].astype(np.int64)
    r0, r1 = int(ptr[fi]), int(ptr[fi + 1])
    if r1 <= r0:
        return None
    ref = np.memmap(STORE / obs / 'tok.f16', dtype=np.float16, mode='r').reshape(-1, 1024)[r0:r1]
    ref_t = torch.from_numpy(np.array(ref, dtype=np.float32)).to(img_t.device)
    x1024 = F.interpolate(img_t[None], size=(1024, 1024), mode='bilinear', antialias=True, align_corners=False)
    x1024 = x1024.round().clamp(0, 255).to(torch.uint8)
    tok = enc(x1024)[0].float()[idx[r0:r1]]
    cos = float(F.cosine_similarity(tok, ref_t, dim=1).mean())
    log(f'T1 DECODE CHECK obs={obs} fi={fi} k_rot={k_rot} n_tok={r1 - r0}: mean_cos={cos:.5f}')
    assert cos >= 0.98, f'T1 DECODE MISMATCH! obs={obs} fi={fi} k_rot={k_rot} mean_cos={cos:.5f}'
    return cos


def cmd_extract(args):
    import torch
    from PIL import Image
    from eci.v2.encode import Encoder

    BEE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(OUT / 'frames_05fps.parquet')
    cdf = pd.read_parquet(OUT / 'contacts_05fps.parquet')
    plan = {v['obs']: v for v in json.loads(PLAN.read_text())['videos']}
    oc = pd.read_csv(ODOR_CSV).set_index('observation_id')['odor_corner']
    rot_of = {o: int(ODOR_ROT90[oc[o]]) for o in plan}

    # Check exact ODOR_ROT90 match against src/eci/foreground.py
    from eci.foreground import ODOR_ROT90 as FG_ROT
    assert FG_ROT == ODOR_ROT90, (FG_ROT, ODOR_ROT90)

    dev = torch.device('cuda')
    enc = Encoder(dev)
    t1_checked = set()  # check both k_rot==0 and k_rot>0!

    # Optional sharding: --shard i/N splits the 144 videos into N contiguous shards for parallel GPU extraction
    vids_all = list(cdf.groupby('obs', sort=False))
    if args.shard:
        si, sn = (int(x) for x in args.shard.split('/'))
        vids = vids_all[si::sn]
        out_npz = BEE / f'crops_384_s{si}of{sn}.npz'
        log(f'shard {si}/{sn}: {len(vids)}/{len(vids_all)} videos -> {out_npz}')
    else:
        si, sn = 0, 1
        vids = vids_all
        out_npz = BEE / 'crops_384.npz'

    n_c = sum(len(g) for _, g in vids)
    Z_ctr = np.empty((2 * n_c, 1024), np.float16)
    Z_lft = np.empty((2 * n_c, 1024), np.float16)
    Z_rgt = np.empty((2 * n_c, 1024), np.float16)
    Z_all = np.empty((2 * n_c, 1024), np.float16)
    C_frow = np.empty(2 * n_c, np.int32)

    # Spatial zone masks on 24x24 crop token grid (G_c = 24)
    Gc = S_CROP // 16
    assert Gc == 24
    rr, cc = np.meshgrid(np.arange(Gc), np.arange(Gc), indexing='ij')
    m_ctr = torch.from_numpy(((rr >= 8) & (rr <= 15) & (cc >= 8) & (cc <= 15)).ravel()).to(dev)
    m_lft = torch.from_numpy(((rr >= 4) & (rr <= 19) & (cc >= 2) & (cc <= 11)).ravel()).to(dev)
    m_rgt = torch.from_numpy(((rr >= 4) & (rr <= 19) & (cc >= 12) & (cc <= 21)).ravel()).to(dev)

    # Collect montage samples on shard 0 (T0 visual check: 12 nn, 6 nt, 6 other)
    nn_rows = set(df.index[(df['Y_nn'] > 0) | (df['Y_np'] > 0)])
    nt_rows = set(df.index[df['Y_nt'] > 0])
    mont = {'nn': [], 'nt': [], 'other': []}

    scale = NATIVE_S / float(G)  # 32.25 native px per 64-grid cell
    t0 = time.time()
    cursor = 0

    def prep_vid(item):
        obs, g = item
        v = plan[obs]
        assert not v.get('hflip', 0), f'unexpected hflip in mice video {obs}'
        fis = sorted(g['frame_idx'].unique())
        w, h = int(v['probe']['w']), int(v['probe']['h'])
        imgs = decode_selected_frames(v['path'], fis, w=w, h=h, offset=int(v.get('offset', 2)), threads=5)
        return obs, g, imgs

    par = 3
    with ThreadPoolExecutor(par) as ex:
        futs = [ex.submit(prep_vid, vids[i]) for i in range(min(par, len(vids)))]
        nxt = par
        for vi in range(len(vids)):
            obs, g, imgs = futs[0].result()
            futs.pop(0)
            if nxt < len(vids):
                futs.append(ex.submit(prep_vid, vids[nxt]))
                nxt += 1

            k_rot = rot_of[obs]
            crop_imgs = []
            crop_frows = []
            for fi, gf in g.groupby('frame_idx', sort=False):
                img_t = torch.from_numpy(imgs[int(fi)]).to(dev).permute(2, 0, 1).float()  # (3, 2064, 2064)
                if k_rot:
                    img_t = torch.rot90(img_t, k_rot, dims=(1, 2))
                rot_bucket = 'rot0' if k_rot == 0 else 'rot_nz'
                if rot_bucket not in t1_checked:
                    if verify_t1_decode(enc, img_t, obs, int(fi), k_rot) is not None:
                        t1_checked.add(rot_bucket)
                H_rot, W_rot = img_t.shape[1], img_t.shape[2]
                xs = gf['x64'].values * (W_rot / float(G))
                ys = gf['y64'].values * (H_rot / float(G))
                th = gf['theta'].values
                frows = gf['frame_row'].values
                # Symmetrize 180 deg: (theta, theta + pi)
                centres = np.repeat(np.stack([xs, ys], 1), 2, axis=0)
                thetas = np.concatenate([np.stack([th, th + np.pi], 1).ravel()])
                frows2 = np.repeat(frows, 2)
                cr, _ = PR.sample_crops(img_t, None, centres, thetas, CROP_NATIVE, S_CROP)
                cr_cpu = cr.cpu()
                crop_imgs.append(cr_cpu)
                crop_frows.append(frows2)
                # Save visual check samples (only orientation 0)
                for ci_l in range(0, len(cr_cpu), 2):
                    fr_id = int(frows2[ci_l])
                    tag = 'nn' if fr_id in nn_rows else ('nt' if fr_id in nt_rows else 'other')
                    cap = 12 if tag == 'nn' else 6
                    if len(mont[tag]) < cap and (vi % 4 == 0 or tag != 'other'):
                        mont[tag].append((cr_cpu[ci_l].permute(1, 2, 0).numpy(), f'{tag} {obs[:14]} f{fi}'))
            del imgs

            all_cr = torch.cat(crop_imgs, dim=0)
            all_fr = np.concatenate(crop_frows)
            m_vid = len(all_cr)
            # Encode in batches of 32 (stream from CPU -> GPU to keep VRAM < 2 GB)
            for b0 in range(0, m_vid, 32):
                b1 = min(m_vid, b0 + 32)
                toks = enc(all_cr[b0:b1].to(dev, non_blocking=True)).float()  # (B, 576, 1024)
                Z_ctr[cursor + b0: cursor + b1] = toks[:, m_ctr].mean(1).half().cpu().numpy()
                Z_lft[cursor + b0: cursor + b1] = toks[:, m_lft].mean(1).half().cpu().numpy()
                Z_rgt[cursor + b0: cursor + b1] = toks[:, m_rgt].mean(1).half().cpu().numpy()
                Z_all[cursor + b0: cursor + b1] = toks.mean(1).half().cpu().numpy()
            C_frow[cursor: cursor + m_vid] = all_fr
            cursor += m_vid
            if vi % 3 == 0 or vi == len(vids) - 1:
                el = time.time() - t0
                log(f'extract s{si}/{sn} {vi + 1}/{len(vids)} vids, {cursor:,}/{2 * n_c:,} crops ({cursor / max(el, 1):.0f} crops/s, {el:.0f}s)')

    assert cursor == 2 * n_c
    np.savez(out_npz, Z_ctr=Z_ctr, Z_lft=Z_lft, Z_rgt=Z_rgt, Z_all=Z_all, frame_row=C_frow)
    log(f'saved {out_npz} ({cursor:,} oriented crops)')

    if si == 0:
        # Save T0 visual montage (4 rows x 6 cols)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        tiles = mont['nn'][:12] + mont['nt'][:6] + mont['other'][:6]
        fig, axes = plt.subplots(4, 6, figsize=(15, 10), dpi=130)
        for ax, (im, ttl) in zip(axes.ravel(), tiles):
            ax.imshow(im)
            ax.axhline(S_CROP / 2, color='yellow', lw=0.6, alpha=0.5)
            ax.axvline(S_CROP / 2, color='yellow', lw=0.6, alpha=0.5)
            ax.set_title(ttl, fontsize=7.5)
            ax.axis('off')
        for ax in axes.ravel()[len(tiles):]:
            ax.axis('off')
        fig.suptitle('T0 Visual Check: Native 2064px -> 384px Egocentric Pair Crops (horizontal pair axis, contact at crosshair)', fontsize=11)
        fig.tight_layout()
        fig.savefig(OUT / 'T0_crops_montage.jpg', dpi=130, bbox_inches='tight')
        log(f'saved {OUT / "T0_crops_montage.jpg"} ({len(tiles)} crops)')


def frame_max_from_crops(crop_scores, crop_frows, n_frames):
    """Max-pool contact-level scores (N_crops, M) -> frame-level (n_frames, M), 0 for non-contact frames."""
    out = np.zeros((n_frames, crop_scores.shape[1]), np.float32)
    np.maximum.at(out, crop_frows, crop_scores)
    return out


def eval_crossfit_matrix(X, Y, half, labs):
    """2-fold pool-grouped cross-fitted single-neuron AP / AUROC / R-precision."""
    m = X.shape[1]
    M = np.full((2, m, len(labs), 3), np.nan)
    for h in (0, 1):
        sel = half == h
        Xh, Yh = X[sel], Y[sel]
        for j in range(m):
            M[h, j] = A24.col_metrics(Xh[:, j], Yh)
    res = {}
    for i, b in enumerate(labs):
        dirs = []
        for s_, t_ in ((0, 1), (1, 0)):
            ap = np.where(np.isfinite(M[s_, :, i, 0]), M[s_, :, i, 0], -1)
            j = int(np.argmax(ap))
            dirs.append({'select_half': s_, 'neuron': j, 'test_AP': float(M[t_, j, i, 0]),
                         'test_AUROC': float(M[t_, j, i, 1]), 'test_Rprec': float(M[t_, j, i, 2])})
        res[b] = {
            'cf_AP': float(np.mean([d['test_AP'] for d in dirs])),
            'cf_AUROC': float(np.mean([d['test_AUROC'] for d in dirs])),
            'cf_Rprec': float(np.mean([d['test_Rprec'] for d in dirs])),
            'picks': [d['neuron'] for d in dirs],
        }
    return res


def eval_supervised_probe(X_crops, crop_frows, Y, half, labs):
    """Pool-grouped 2-fold CV L2 logistic probe trained on contact crops, max-pooled per frame -> AP / AUROC / R-prec."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    n_frames = len(Y)
    c_half = half[crop_frows]
    # Build frame-level max-pooled probe predictions on held-out half
    res = {}
    for i, b in enumerate(labs):
        yb_crop = Y[crop_frows, i]
        aps, aucs, rps = [], [], []
        for tr_h, te_h in ((0, 1), (1, 0)):
            tr_m = c_half == tr_h
            te_m = c_half == te_h
            sc = StandardScaler()
            Xtr = sc.fit_transform(X_crops[tr_m])
            Xte = sc.transform(X_crops[te_m])
            # subsample negatives slightly only if >200k; here ~40k crops -> fits in 2s!
            clf = LogisticRegression(C=0.1, max_iter=150, tol=1e-3, solver='lbfgs', class_weight='balanced')
            clf.fit(Xtr, yb_crop[tr_m].astype(int))
            p_crop = clf.predict_proba(Xte)[:, 1].astype(np.float32)
            # map to frames of te_h
            f_scores = np.zeros(n_frames, np.float32)
            np.maximum.at(f_scores, crop_frows[te_m], p_crop)
            te_f = half == te_h
            m_ = A24.col_metrics(f_scores[te_f], Y[te_f, i:i + 1])[0]
            aps.append(float(m_[0]))
            aucs.append(float(m_[1]))
            rps.append(float(m_[2]))
        res[b] = {'cf_AP': float(np.mean(aps)), 'cf_AUROC': float(np.mean(aucs)), 'cf_Rprec': float(np.mean(rps))}
    return res


def train_crop_sae(X_np, blocks, width, k, seed, dev, steps=6000, bs=2048):
    """Compact unsupervised BatchTopK SAE on contact crops (takes ~15s on 1 GPU)."""
    import torch
    from eci.sae import MatryoshkaBatchTopKSAE, TokenNorm, geometric_median
    from eci.sae_calibrate import calibrate_threshold, set_threshold

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X = torch.from_numpy(X_np).to(dev)
    n, d = X.shape
    init_ix = torch.from_numpy(np.sort(rng.choice(n, min(40_000, n), replace=False))).to(dev)
    norm = TokenNorm(d).to(dev).fit_blocks(X[init_ix].float(), blocks, seed=seed)
    sae = MatryoshkaBatchTopKSAE(d_in=d, n_latents=width, prefixes=(width,), k=k,
                                 k_aux=min(64, width), dead_tokens=500_000, seed=seed).to(dev)
    with torch.no_grad():
        sae.b_dec.copy_(geometric_median(norm(X[init_ix[:20_000]].float())))
    opt = torch.optim.Adam(sae.parameters(), lr=5e-4, betas=(0.9, 0.999))
    for st in range(steps):
        lr = 5e-4 * (min(1.0, (st + 1) / 200.0)) * (0.5 * (1.0 + np.cos(np.pi * st / steps)))
        for pg in opt.param_groups:
            pg['lr'] = lr
        ib = torch.randint(0, n, (bs,), device=dev)
        xb = norm(X[ib].float())
        loss, _ = sae.forward_train(xb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        sae.remove_parallel_grad()
        torch.nn.utils.clip_grad_norm_(sae.parameters(), 1.0)
        opt.step()
        sae.normalize_decoder()
    sae.eval()
    cal_ix = torch.from_numpy(np.sort(rng.choice(n, min(40_000, n), replace=False))).to(dev)
    th, _ = calibrate_threshold(sae, X[cal_ix], norm=norm)
    set_threshold(sae, th)
    # Encode all crops
    codes = np.empty((n, width), np.float32)
    with torch.no_grad():
        for b0 in range(0, n, 8192):
            b1 = min(n, b0 + 8192)
            codes[b0:b1] = sae.encode(norm(X[b0:b1].float()), mode='threshold').cpu().numpy()
    dead = int((codes.max(0) == 0).sum())
    l0 = float((codes > 0).sum(1).mean())
    return codes, {'theta': float(th), 'l0': l0, 'dead': dead}


def cmd_eval(args):
    import torch
    t0 = time.time()
    df = pd.read_parquet(OUT / 'frames_05fps.parquet')
    labs = ['nn', 'np', 'nn_or_np', 'nt']
    Y = np.stack([(df[A24.BEH['mice'][b]].to_numpy() > 0).any(1) for b in labs], 1)
    units = df['observation_id'].map(A24.pool_of)
    uu = sorted(units.unique())
    half = units.map({u: i % 2 for i, u in enumerate(uu)}).to_numpy()
    rows = df['row'].to_numpy()
    n_frames = len(df)
    log(f'eval on {n_frames:,} 0.5-fps frames ({len(uu)} pools); base rates: ' +
        ', '.join(f'{b}={Y[:, i].mean():.4f}' for i, b in enumerate(labs)))

    # 1. Matched v2 baseline on EXACT same 64,800 frames (budget 256 and L4/L5 #3461/#1780, R0 and R1 5-frame mean)
    Cmax = np.load(A24.MODELS[('mice', 'v2')]['codes'], mmap_mode='r')
    v2_cols = list(range(256)) + [1780, 3461]
    Xv2 = np.asarray(Cmax[rows][:, v2_cols], np.float32)
    # R1 = centered 5-frame (1s at 5fps) mean around each sampled row (clamped within video via clip on row offset)
    plan = {v['obs']: v for v in json.loads(PLAN.read_text())['videos']}
    Xv2_r1 = np.zeros_like(Xv2)
    for obs, g in df.groupby('observation_id', sort=False):
        lo = int(plan[obs]['src_lo'])
        hi = lo + int(plan[obs]['n']) - 1
        r_g = g['row'].to_numpy()
        acc = np.zeros((len(r_g), len(v2_cols)), np.float32)
        for dt in (-2, -1, 0, 1, 2):
            acc += np.asarray(Cmax[np.clip(r_g + dt, lo, hi)][:, v2_cols], np.float32)
        Xv2_r1[g.index.to_numpy()] = acc / 5.0
    res = {'n_frames': n_frames, 'base_rates': {b: float(Y[:, i].mean()) for i, b in enumerate(labs)}, 'models': {}}
    res['models']['v2_bud256_R0'] = eval_crossfit_matrix(Xv2[:, :256], Y, half, labs)
    res['models']['v2_bud256_R1'] = eval_crossfit_matrix(Xv2_r1[:, :256], Y, half, labs)
    res['models']['v2_L4L5_R0'] = eval_crossfit_matrix(Xv2[:, 256:], Y, half, labs)
    res['models']['v2_L4L5_R1'] = eval_crossfit_matrix(Xv2_r1[:, 256:], Y, half, labs)
    for k_ in ('v2_bud256_R0', 'v2_bud256_R1', 'v2_L4L5_R0', 'v2_L4L5_R1'):
        log(f'  {k_}: ' + ', '.join(f'{b} AP={res["models"][k_][b]["cf_AP"]:.4f}' for b in labs))

    # 2. Load FOVEA crop vectors (either single crops_384.npz or concatenated shards crops_384_s*of*.npz)
    if (BEE / 'crops_384.npz').exists():
        z_files = [BEE / 'crops_384.npz']
    else:
        z_files = sorted(BEE.glob('crops_384_s*of*.npz'))
    assert z_files, f'no crops_384*.npz found in {BEE}'
    log(f'loading {len(z_files)} crop file(s): {[p.name for p in z_files]}')
    zs = [np.load(p) for p in z_files]
    frows = np.concatenate([z['frame_row'].astype(np.int64) for z in zs])
    Z_ctr = np.concatenate([z['Z_ctr'].astype(np.float32) for z in zs], axis=0)
    Z_lft = np.concatenate([z['Z_lft'].astype(np.float32) for z in zs], axis=0)
    Z_rgt = np.concatenate([z['Z_rgt'].astype(np.float32) for z in zs], axis=0)
    Z_all = np.concatenate([z['Z_all'].astype(np.float32) for z in zs], axis=0)
    del zs
    Z_3k = np.concatenate([Z_ctr, Z_lft, Z_rgt], axis=1)
    log(f'loaded {len(frows):,} oriented crops ({Z_3k.shape})')

    # Supervised ceiling probes (pool-grouped 2-fold CV)
    for nm, Xc in [('probe_fovea_all1k', Z_all), ('probe_fovea_ctr1k', Z_ctr), ('probe_fovea_3zone3k', Z_3k)]:
        res['models'][nm] = eval_supervised_probe(Xc, frows, Y, half, labs)
        log(f'  {nm}: ' + ', '.join(f'{b} AP={res["models"][nm][b]["cf_AP"]:.4f} AUC={res["models"][nm][b]["cf_AUROC"]:.3f}' for b in labs))

    # 3. Unsupervised 128-neuron BatchTopK SAE (3 seeds 4001-4003) on 3-zone and center-only crops
    dev = torch.device('cuda')
    for nm, Xc, blks in [('sae128_fovea_3zone', Z_3k, [1024, 1024, 1024]), ('sae128_fovea_ctr1k', Z_ctr, [1024]),
                         ('sae256_fovea_3zone', Z_3k, [1024, 1024, 1024])]:
        w = 256 if '256' in nm else 128
        per_seed = []
        for s_ in (4001, 4002, 4003):
            codes, info = train_crop_sae(Xc, blks, width=w, k=8, seed=s_, dev=dev)
            Xf = frame_max_from_crops(codes, frows, n_frames)
            sc = eval_crossfit_matrix(Xf, Y, half, labs)
            per_seed.append({'seed': s_, 'health': info, 'scores': sc})
            log(f'  {nm} s{s_} (L0={info["l0"]:.1f} dead={info["dead"]}): ' +
                ', '.join(f'{b} AP={sc[b]["cf_AP"]:.4f} AUC={sc[b]["cf_AUROC"]:.3f}' for b in labs))
        res['models'][nm] = {
            b: {
                'cf_AP_mean': float(np.mean([p['scores'][b]['cf_AP'] for p in per_seed])),
                'cf_AP_best': float(np.max([p['scores'][b]['cf_AP'] for p in per_seed])),
                'cf_AUROC_mean': float(np.mean([p['scores'][b]['cf_AUROC'] for p in per_seed])),
                'cf_Rprec_mean': float(np.mean([p['scores'][b]['cf_Rprec'] for p in per_seed])),
            } for b in labs
        }
        res['models'][nm]['per_seed'] = per_seed

    # Pre-registered Go / No-Go verdict
    best_probe_nn = res['models']['probe_fovea_3zone3k']['nn_or_np']['cf_AP']
    best_probe_nt = res['models']['probe_fovea_3zone3k']['nt']['cf_AP']
    sae_nn = res['models']['sae128_fovea_3zone']['nn_or_np']['cf_AP_mean']
    sae_nt = res['models']['sae128_fovea_3zone']['nt']['cf_AP_mean']
    if (best_probe_nn >= 0.45 or best_probe_nt >= 0.45) and (sae_nn >= 0.35 or sae_nt >= 0.30):
        verdict = 'STRONG_GO'
    elif best_probe_nn >= 0.45 or best_probe_nt >= 0.45:
        verdict = 'PROMISING_PROBE_BREAKS_CEILING'
    else:
        verdict = 'NO_GO'
    res['verdict'] = {'decision': verdict, 'probe_3zone_nn': best_probe_nn, 'probe_3zone_nt': best_probe_nt,
                      'sae128_3zone_nn': sae_nn, 'sae128_3zone_nt': sae_nt}

    (OUT / 'summary.json').write_text(json.dumps(res, indent=1, default=float))
    # Write clean report
    L = ['# ECI v2.28 FOVEA Feasibility Report (native 2064 px egocentric pair crops)', '',
         f'Frames: {n_frames:,} (0.5 fps NES-window across all 24 annotated pools). Pre-registered verdict: **{verdict}**.', '',
         '| model | nn_mutual AP (AUC) | nn_either AP (AUC) | nose-tail AP (AUC) |',
         '|---|---|---|---|']
    for mk, mv in res['models'].items():
        if 'per_seed' in mv:
            L.append(f'| {mk} (3-seed mean / best) | {mv["nn"]["cf_AP_mean"]:.4f} / {mv["nn"]["cf_AP_best"]:.4f} ({mv["nn"]["cf_AUROC_mean"]:.3f}) | '
                     f'{mv["nn_or_np"]["cf_AP_mean"]:.4f} / {mv["nn_or_np"]["cf_AP_best"]:.4f} ({mv["nn_or_np"]["cf_AUROC_mean"]:.3f}) | '
                     f'{mv["nt"]["cf_AP_mean"]:.4f} / {mv["nt"]["cf_AP_best"]:.4f} ({mv["nt"]["cf_AUROC_mean"]:.3f}) |')
        else:
            L.append(f'| {mk} | {mv["nn"]["cf_AP"]:.4f} ({mv["nn"]["cf_AUROC"]:.3f}) | '
                     f'{mv["nn_or_np"]["cf_AP"]:.4f} ({mv["nn_or_np"]["cf_AUROC"]:.3f}) | '
                     f'{mv["nt"]["cf_AP"]:.4f} ({mv["nt"]["cf_AUROC"]:.3f}) |')
    (OUT / 'report.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))
    log(f'EVAL DONE in {time.time() - t0:.1f}s')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=('recall', 'extract', 'eval'))
    ap.add_argument('--shard', default=None, help='optional shard i/N for extract (e.g. 0/4)')
    a = ap.parse_args()
    {'recall': cmd_recall, 'extract': cmd_extract, 'eval': cmd_eval}[a.step](a)


if __name__ == '__main__':
    main()
