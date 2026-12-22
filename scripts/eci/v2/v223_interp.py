"""ECI v2.23 interpretation audit of mice v2 neurons #67, #122, #119 (PREDk16_s2901), PI questions of 2026-12-18:
  #67  heat on the BACK of every mouse: body part or rendering artefact?   #122 heat on the TAILS: real?
  #119 'collective movement'?   + a better interpretation method than the top-k activation frames.
CPU only. Token codes from the stored DINOv3 tokens through the frozen SAE (v2f_heat.Enc, the page's own heat-map path; never
re-extracts embeddings); frame codes from the stored codes_max; pixels from the frame jpgs turned so the odour corner is top right
(store geometry: 64 x 64 tokens on the 512 px turned frame, 8 px per token).

Sample: every one of the 432 mice videos, NB random blocks of BL consecutive frames (rng = video index + 2231).
Per frame, pixel measurements (turned frame, inside the arena box of odor_corner.csv, turned):
  body  = grey < 80 (black fur), opened once; mouse = body component >= 300 px; single mouse = 600-3200 px
  tail  = black-hat (grey closing 9 x 9 - grey) > 25 outside the dilated body, component >= 40 px, elongated (PCA axis ratio >= 3),
          touching a single mouse's dilated body (the tail of that mouse)
  head direction of a single mouse: (a) tail: from the tail centroid to the body centroid; (b) motion: centroid displacement from
          f-2 to f+2 (matched nearest component, area ratio 0.6-1.6), used if >= 6 px
  motion energy = mean |grey(f+2) - grey(f-2)| over the dilated body pixels of f-2, f, f+2; moving mouse = displacement >= 6 px
Per active token of the listed neurons, and per mask token (baseline): pixel shares of body / tail in its 8 x 8 block (at f, and
body at f-2 / f+2: a t+2 prediction misalignment would put the heat on the f+2 body), its mouse, and its offset from that mouse's
centroid projected on the head direction (px, > 0 = toward the head) and on the nearest-wall normal (px, > 0 = toward the wall).
  run   --task t --ntask n      -> <BEE>/s_t<t>.npz
  annot                         -> <BEE>/annot.npz (codes_max on every 4th annotated frame, nose-nose / nose-tail labels)
  merge                         -> results/vision/eci_v223_interp/interp.json + figures
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))
import os
BEE = Path(os.environ.get('V223I_BEE', '/mnt/beegfs/locatgrp/shared/rcadei/eci_v223_interp'))
OUT = REPO / 'results/vision/eci_v223_interp'
DS = REPO / 'dataset'
KEY = 'PREDk16_s2901'
FOCUS = (67, 122, 119)
# every mice v2 neuron with page clips (picks.json of the v2.22/v2.23 explorer) = the controls
PAGE = [5, 8, 17, 19, 26, 27, 29, 32, 40, 49, 50, 58, 67, 80, 91, 101, 119, 120, 121, 122, 127, 135, 180, 203, 229, 234, 238, 241,
        243, 247, 287]
G, PX = 64, 8
BODY_T, BH_T = 80, 25
MIN_MOUSE, SINGLE = 300, (600, 3200)
MOVE_PX = 6.0
SH = 2  # shift test range (tokens)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def rot_pt(y, x, k, n=512):
    """point of the raw frame -> the frame turned k x 90 deg counter-clockwise (PIL ROTATE_90)."""
    for _ in range(int(k) % 4):
        y, x = n - 1 - x, y
    return y, x


def arena_box(row, k):
    ys, xs = zip(*[rot_pt(y, x, k) for y in (row.arena_r0, row.arena_r1) for x in (row.arena_c0, row.arena_c1)])
    return min(ys), max(ys), min(xs), max(xs)


def odour_corner_turned(row, k):
    return rot_pt(row.corner_y_px, row.corner_x_px, k)


class Pix:
    """pixel measurements of one turned frame."""

    def __init__(self, g, box):
        from scipy import ndimage as ndi
        self.g = g
        y0, y1, x0, x1 = box
        inside = np.zeros_like(g, bool)
        inside[max(0, y0 - 4):y1 + 5, max(0, x0 - 4):x1 + 5] = True
        body = ndi.binary_opening((g < BODY_T) & inside)
        lab, n = ndi.label(body)
        area = ndi.sum(body, lab, range(1, n + 1)) if n else np.zeros(0)
        keep = np.flatnonzero(area >= MIN_MOUSE) + 1
        rl = np.zeros(n + 1, np.int32)
        rl[keep] = np.arange(1, len(keep) + 1)
        self.lab = rl[lab]
        self.body = self.lab > 0
        self.n = len(keep)
        self.area = area[keep - 1] if len(keep) else np.zeros(0)
        self.cen = np.array(ndi.center_of_mass(self.body, self.lab, range(1, self.n + 1))).reshape(-1, 2)
        self.single = (self.area >= SINGLE[0]) & (self.area <= SINGLE[1])
        # tail: thin dark structures outside the dilated body, attached to a single mouse
        bh = ndi.grey_closing(g, size=(9, 9)) - g
        dil = ndi.binary_dilation(self.body, iterations=2)
        cand = (bh > BH_T) & inside & ~dil
        tl, tn = ndi.label(cand)
        self.tail = np.zeros_like(g, bool)
        self.tail_cen = np.full((self.n, 2), np.nan)
        if tn and self.n:
            labd = ndi.grey_dilation(self.lab, size=(9, 9))  # body labels grown 4 px: tail contact
            ta = ndi.sum(cand, tl, range(1, tn + 1))
            for t in np.flatnonzero(ta >= 40) + 1:
                yy, xx = np.nonzero(tl == t)
                c = np.cov(np.stack([yy, xx]).astype(np.float64))
                ev = np.linalg.eigvalsh(c)
                if ev[0] <= 0 or np.sqrt(ev[1] / max(ev[0], 1e-9)) < 3:
                    continue
                touch = labd[yy, xx]
                touch = touch[touch > 0]
                if not len(touch):
                    continue
                m = np.bincount(touch).argmax()
                if not self.single[m - 1] or not np.isnan(self.tail_cen[m - 1, 0]):
                    continue  # one tail per single mouse (first found)
                self.tail[yy, xx] = True
                self.tail_cen[m - 1] = (yy.mean(), xx.mean())
        self.labd = ndi.grey_dilation(self.lab, size=(13, 13))  # token -> mouse (labels grown 6 px)


def match(ca, aa, cb, ab):
    """per component of a, displacement to the nearest component of b (nan if none within 40 px or area ratio off)."""
    out = np.full((len(ca), 2), np.nan)
    if not len(cb):
        return out
    for i, (c, a) in enumerate(zip(ca, aa)):
        d = np.hypot(*(cb - c).T)
        k = int(d.argmin())
        if d[k] <= 40 and 0.6 <= ab[k] / a <= 1.6:
            out[i] = cb[k] - c
    return out


def blocks_of(m):
    """(G, G) per-token share of the 8 x 8 pixel block that is True."""
    return m.reshape(G, PX, G, PX).mean((1, 3)).astype(np.float32)


def cmd_run(a):
    import v2f_heat as H
    from PIL import Image
    from scipy import ndimage as ndi
    from src.eci.foreground import ODOR_ROT90, rotate_image
    E = H.Enc('mice', KEY)
    ann = pd.read_csv(DS / 'mice/v1/annotations.csv', usecols=['frame_path'])['frame_path'].values
    oc = pd.read_csv(DS / 'mice/v1/eci/odor_corner.csv').set_index('observation_id')
    js = np.array(PAGE)
    jf = np.array([PAGE.index(j) for j in FOCUS])
    F, TK, BT, CP = [], [], [], []
    shift = np.zeros((len(FOCUS), 2 * SH + 1, 2 * SH + 1, 2))  # code-weighted body share, weight
    t0 = time.time()
    nfr = 0
    for vi in list(range(a.task, len(E.lay), a.ntask))[:a.maxvid]:
        ser, obs, lo, T = E.lay.iloc[vi][['series', 'obs', 'ann_lo', 'T']]
        lo, T = int(lo), int(T)
        Gs, S = E.grid(ser, obs)
        assert Gs == G, (Gs, obs)
        row = oc.loc[obs]
        k = ODOR_ROT90[row.odor_corner]
        box = arena_box(row, k)
        cy, cx = odour_corner_turned(row, k)
        rng = np.random.default_rng(vi + 2231)
        # sample non-overlapping blocks of length a.bl so frames are strictly increasing and never double-counted
        starts = np.sort(rng.choice(np.arange(4, T - 4 - a.bl, a.bl), a.nb, replace=False))
        for i0 in starts:
            i0 = int(i0)
            i1 = i0 + a.bl
            cc, fi, pos = E.encode(ser, obs, i0, i1, T)
            P = {}
            for f in range(i0 - 2, i1 + 2):
                im = Image.open(DS / ann[lo + f]).convert('L')
                P[f] = Pix(np.asarray(rotate_image(im, k), np.float32), box)
            for f in range(i0, i1):
                p, pm, pp = P[f], P[f - 2], P[f + 2]
                r = lo + f
                sel = fi == f
                ct, pt = cc[sel], pos[sel]
                # ---- mice: displacement, heading, walls
                dp = match(p.cen, p.area, pp.cen, pp.area)
                dm = match(p.cen, p.area, pm.cen, pm.area)
                disp = dp - dm  # f-2 -> f+2
                dist = np.hypot(*disp.T) if p.n else np.zeros(0)
                hm = np.where((dist >= MOVE_PX)[:, None], disp / np.maximum(dist, 1e-9)[:, None], np.nan)
                ht = p.cen - p.tail_cen
                ht = ht / np.maximum(np.hypot(*ht.T), 1e-9)[:, None] if p.n else ht
                y0, y1, x0, x1 = box
                wd = np.stack([p.cen[:, 0] - y0, y1 - p.cen[:, 0], p.cen[:, 1] - x0, x1 - p.cen[:, 1]], 1) if p.n else np.zeros((0, 4))
                wn = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]], np.float64)  # top, bottom, left, right outward normals (dy, dx)
                near = wd.argmin(1) if p.n else np.zeros(0, int)
                for m in range(p.n):
                    CP.append([nfr, m, p.area[m], p.cen[m, 0], p.cen[m, 1], p.single[m], dist[m] if np.isfinite(dist[m]) else np.nan,
                               *hm[m], *ht[m], *wd[m], near[m], np.hypot(p.cen[m, 0] - cy, p.cen[m, 1] - cx)])
                # ---- frame features
                u = ndi.binary_dilation(pm.body | p.body | pp.body, iterations=3)
                dif = np.abs(pp.g - pm.g)
                mv = np.isfinite(dist) & (dist >= MOVE_PX)
                if p.n >= 2:
                    D = np.hypot(*(p.cen[:, None] - p.cen[None]).transpose(2, 0, 1))
                    np.fill_diagonal(D, np.inf)
                    nn = float(D.min(1).mean())
                else:
                    nn = np.nan
                dc = np.hypot(p.cen[:, 0] - cy, p.cen[:, 1] - cx) if p.n else np.zeros(0)
                F.append([r, vi, f, float(dif[u].mean()) if u.any() else 0.0, float((dif[u] > 40).mean()) if u.any() else 0.0,
                          p.n, int(p.single.sum()), int(mv.sum()), float(mv.sum() / max(np.isfinite(dist).sum(), 1)),
                          float(np.nanmax(dist)) if np.isfinite(dist).any() else np.nan,
                          float(np.nanmean(dist)) if np.isfinite(dist).any() else np.nan, nn,
                          float(wd.min(1).mean()) if p.n else np.nan, int((dc < 120).sum()), int(sel.sum()), float(p.body.sum())])
                # ---- per token geometry (mask tokens), then neuron codes
                ry, rx = pt // G, pt % G
                bf, bfm, bfp = [blocks_of(x.body)[ry, rx] for x in (p, pm, pp)]
                tf = blocks_of(p.tail)[ry, rx]
                tyc, txc = ry * PX + 3.5, rx * PX + 3.5
                mm = p.labd[ry * PX + 4, rx * PX + 4] - 1  # mouse of the token (-1 = none)
                ok = mm >= 0
                off = np.full((len(pt), 2), np.nan)
                off[ok] = np.stack([tyc[ok], txc[ok]], 1) - p.cen[mm[ok]]
                uh_t = np.full(len(pt), np.nan)
                uh_m = np.full(len(pt), np.nan)
                uw = np.full(len(pt), np.nan)
                if ok.any():
                    uh_t[ok] = (off[ok] * ht[mm[ok]]).sum(1)
                    uh_m[ok] = (off[ok] * hm[mm[ok]]).sum(1)
                    uw[ok] = (off[ok] * wn[near[mm[ok]]]).sum(1)
                geo = np.stack([np.full(len(pt), nfr), ry, rx, bf, bfm, bfp, tf, mm, uh_t, uh_m, uw, off[:, 0], off[:, 1]], 1)
                BT.append(geo.astype(np.float32))
                cj = ct[:, js]
                ti, jj = np.nonzero(cj > 0)
                TK.append(np.concatenate([geo[ti], js[jj][:, None], cj[ti, jj][:, None]], 1).astype(np.float32))
                # ---- shift test (focus neurons): code-weighted body share with the active cells moved by (dy, dx)
                bm = blocks_of(p.body)
                for q, ji in enumerate(jf):
                    v = cj[:, ji]
                    a_ = v > 0
                    if not a_.any():
                        continue
                    for dy in range(-SH, SH + 1):
                        for dx in range(-SH, SH + 1):
                            yy = np.clip(ry[a_] + dy, 0, G - 1)
                            xx = np.clip(rx[a_] + dx, 0, G - 1)
                            shift[q, dy + SH, dx + SH] += [(bm[yy, xx] * v[a_]).sum(), v[a_].sum()]
                nfr += 1
        if vi % (8 * a.ntask) == a.task:
            log(f'video {vi}/{len(E.lay)}: {nfr} frames ({time.time() - t0:.0f}s)')
    F = np.array(F, np.float64)
    rows = F[:, 0].astype(np.int64)
    assert (np.diff(rows) > 0).all()
    codes = np.asarray(E.codes[rows], np.float16)
    BEE.mkdir(parents=True, exist_ok=True)
    np.savez(BEE / f's_t{a.task}.npz', F=F, codes=codes, TK=np.concatenate(TK), BT=np.concatenate(BT),
             CP=np.array(CP, np.float64), shift=shift)
    tk = np.concatenate(TK)
    log(f'done task {a.task}: {nfr} frames, {len(tk)} active tokens, {sum(len(b) for b in BT)} mask tokens ({time.time() - t0:.0f}s)')


def cmd_annot(a):
    from sklearn.metrics import roc_auc_score
    y = pd.read_csv(DS / 'mice/v1/annotations.csv', usecols=['Y_nn', 'Y_np', 'Y_nt'])
    lab = y.notna().all(1).values
    rows = np.flatnonzero(lab)[::4]
    C = np.load(Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_nes/mice/nes_codes') / f'v2tmp_{KEY}' / 'codes_max.npy',
                mmap_mode='r')
    X = np.empty((len(rows), C.shape[1]), np.float16)
    for s in range(0, len(rows), 20000):
        X[s:s + 20000] = C[rows[s:s + 20000]]
    nn = ((y.Y_nn.values[rows] > 0) | (y.Y_np.values[rows] > 0)).astype(int)
    nt = (y.Y_nt.values[rows] > 0).astype(int)
    au = {}
    for name, t in (('nose_nose', nn), ('nose_tail', nt)):
        au[name] = np.array([roc_auc_score(t, X[:, j].astype(np.float32)) for j in range(X.shape[1])])
        log(name, 'prevalence', t.mean(), 'done')
    BEE.mkdir(parents=True, exist_ok=True)
    np.savez(BEE / 'annot.npz', rows=rows, nn=nn, nt=nt, auc_nn=au['nose_nose'], auc_nt=au['nose_tail'],
             X_focus=X[:, PAGE])


def cmd_merge(a):
    from scipy.stats import spearmanr
    Z = [np.load(BEE / f's_t{t}.npz') for t in range(a.ntask)]
    off = np.cumsum([0] + [len(z['F']) for z in Z])
    F = np.concatenate([z['F'] for z in Z])
    codes = np.concatenate([z['codes'] for z in Z]).astype(np.float32)

    def cat(k, col=0):
        out = []
        for z, o in zip(Z, off):
            x = z[k].copy()
            x[:, col] += o
            out.append(x)
        return np.concatenate(out)
    TK, BT, CP = cat('TK'), cat('BT'), cat('CP')
    shift = sum(z['shift'] for z in Z)
    fcols = ['row', 'video', 'frame', 'motion_energy', 'changed_px_share', 'n_mice_blobs', 'n_single', 'n_moving', 'share_moving',
             'max_disp_px', 'mean_disp_px', 'nn_dist_px', 'wall_dist_px', 'n_near_odour_corner', 'n_mask_tokens', 'body_px']
    fr = pd.DataFrame(F, columns=fcols)
    gc = ['fr', 'ry', 'rx', 'body', 'body_m2', 'body_p2', 'tail', 'mouse', 'u_head_tail', 'u_head_motion', 'u_wall', 'oy', 'ox']
    tk = pd.DataFrame(TK, columns=gc + ['j', 'v'])
    bt = pd.DataFrame(BT, columns=gc)
    cp = pd.DataFrame(CP, columns=['fr', 'm', 'area', 'cy', 'cx', 'single', 'disp', 'hm_y', 'hm_x', 'ht_y', 'ht_x', 'd_top', 'd_bottom',
                                   'd_left', 'd_right', 'near', 'd_odour'])
    cp[['fr', 'm', 'near']] = cp[['fr', 'm', 'near']].astype(int)
    res = {'sample': {'frames': int(len(fr)), 'videos': int(fr.video.nunique()), 'mask_tokens': int(len(bt)),
                      'active_tokens_page_neurons': int(len(tk)), 'mice_blobs': int(len(cp))}}
    # identity: max over recomputed tokens == stored frame code (focus neurons)
    idm = {}
    for j in FOCUS:
        t = tk[tk.j == j].groupby('fr').v.max().reindex(range(len(fr))).fillna(0).values
        idm[j] = float(np.abs(t - codes[:, j]).max())
    res['identity_max_abs_diff_token_max_vs_stored'] = idm
    # ---------------------------------------------------------------- heading sanity: tail vs motion heading
    c = cp[(cp.single > 0) & np.isfinite(cp.hm_y) & np.isfinite(cp.ht_y)]
    cosv = c.hm_y * c.ht_y + c.hm_x * c.ht_x
    res['heading_check'] = {'single_moving_mice_with_tail': int(len(c)), 'tail_heading_agrees_with_motion (cos > 0)': float((cosv > 0).mean()),
                            'median_cos': float(cosv.median()),
                            'single_mice_with_tail_share': float(np.isfinite(cp[cp.single > 0].ht_y).mean()),
                            'single_mice_moving_share': float(np.isfinite(cp[cp.single > 0].hm_y).mean())}
    # orientation at walls: share of single mice (tail heading) whose head points to the nearest wall, by wall, near (< 40 px)
    wn = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]], float)
    s = cp[(cp.single > 0) & np.isfinite(cp.ht_y)].copy()
    dmin = s[['d_top', 'd_bottom', 'd_left', 'd_right']].min(1)
    s['cos_wall'] = s.ht_y * wn[s.near.astype(int), 0] + s.ht_x * wn[s.near.astype(int), 1]
    ori = {}
    for wi, w in enumerate(('top', 'bottom', 'left', 'right')):
        q = s[(s.near == wi) & (dmin < 40)]
        ori[w] = {'n': int(len(q)), 'head_toward_wall_share (cos > 0.5)': float((q.cos_wall > 0.5).mean()) if len(q) else None,
                  'parallel_share (|cos| <= 0.5)': float((q.cos_wall.abs() <= 0.5).mean()) if len(q) else None}
    q = s[dmin >= 80]
    ori['centre (>= 80 px from any wall), head up share (cos with (-1,0) > 0.5)'] = {'n': int(len(q)), 'share': float((-q.ht_y > 0.5).mean())}
    res['orientation_near_walls_tail_heading'] = ori

    # ---------------------------------------------------------------- token placement per neuron vs mask-token baseline
    def place(d, w):
        w = np.asarray(w, float)
        o = {'weight': float(w.sum())}
        o['share_on_mouse'] = float(w[d.mouse.values >= 0].sum() / w.sum())
        for k in ('body', 'body_m2', 'body_p2', 'tail'):
            o[f'mean_{k}_px_share'] = float((d[k].values * w).sum() / w.sum())
        o['share_tokens_touching_tail'] = float(w[d['tail'].values > 0].sum() / w.sum())
        for k in ('u_head_tail', 'u_head_motion', 'u_wall'):
            m = np.isfinite(d[k].values)
            if m.sum() < 30:
                o[k] = None
                continue
            u, ww = d[k].values[m], w[m]
            o[k] = {'n_tokens': int(m.sum()), 'weighted_mean_px': float((u * ww).sum() / ww.sum()),
                    'share_front (> +8 px)': float(ww[u > 8].sum() / ww.sum()), 'share_rear (< -8 px)': float(ww[u < -8].sum() / ww.sum())}
        m = d.mouse.values >= 0
        o['image_offset_from_mouse_centre_px (dy, dx; dy > 0 = down)'] = [float((d.oy.values[m] * w[m]).sum() / w[m].sum()),
                                                                        float((d.ox.values[m] * w[m]).sum() / w[m].sum())]
        return o
    singles = set(map(tuple, cp[cp.single > 0][['fr', 'm']].astype(int).values))

    def single_only(d):
        k = list(zip(d.fr.astype(int), d.mouse.astype(int)))
        return d[np.array([x in singles for x in k])]
    bts = single_only(bt)
    P = {'baseline_all_mask_tokens': place(bt, np.ones(len(bt))), 'baseline_mask_tokens_on_single_mice': place(bts, np.ones(len(bts)))}
    for j in PAGE:
        d = tk[tk.j == j]
        ds = single_only(d)
        P[str(j)] = {'all': place(d, d.v), 'single_mice': place(ds, ds.v) if len(ds) > 30 else None}
    res['placement'] = P
    sh = shift[..., 0] / np.maximum(shift[..., 1], 1e-9)
    res['shift_test_codeweighted_body_share'] = {str(j): {f'{dy},{dx}': round(float(sh[q, dy + SH, dx + SH]), 3)
                                                         for dy in range(-SH, SH + 1) for dx in range(-SH, SH + 1)}
                                                for q, j in enumerate(FOCUS)}
    # #67 decoupling: single mice near a wall, split by heading relative to that wall; where does the activation sit?
    dec = {}
    m67 = single_only(tk[tk.j == 67])
    key = s.set_index(['fr', 'm'])
    for name, d in (('n67', m67), ('baseline', bts)):
        kk = pd.MultiIndex.from_arrays([d.fr.astype(int), d.mouse.astype(int)])
        ok = kk.isin(key.index)
        d = d[ok]
        kk = kk[ok]
        cw = key.loc[kk, 'cos_wall'].values
        dw = key.loc[kk, ['d_top', 'd_bottom', 'd_left', 'd_right']].min(1).values
        w = d.v.values if name == 'n67' else np.ones(len(d))
        o = {}
        for g_, msk in (('near wall, head to wall (cos > 0.5)', (dw < 40) & (cw > 0.5)), ('near wall, parallel (|cos| <= 0.5)', (dw < 40) & (np.abs(cw) <= 0.5)),
                        ('near wall, head away (cos < -0.5)', (dw < 40) & (cw < -0.5)), ('centre (>= 80 px)', dw >= 80)):
            if msk.sum() < 20:
                o[g_] = {'n_tokens': int(msk.sum())}
                continue
            ww = w[msk]
            o[g_] = {'n_tokens': int(msk.sum()), 'mice': int(len(set(zip(d.fr.values[msk], d.mouse.values[msk])))),
                     'weight_per_mouse': float(ww.sum() / len(set(zip(d.fr.values[msk], d.mouse.values[msk])))),
                     'u_head_px': float((d.u_head_tail.values[msk] * ww).sum() / ww.sum()),
                     'u_wall_px': float((d.u_wall.values[msk] * ww).sum() / ww.sum())}
        dec[name] = o
    res['n67_decoupling_single_mice_with_tail'] = dec

    # ---------------------------------------------------------------- frame-level correlations (all 4096 latents)
    feats = ['motion_energy', 'changed_px_share', 'n_moving', 'share_moving', 'max_disp_px', 'nn_dist_px', 'wall_dist_px',
             'n_near_odour_corner', 'n_mask_tokens', 'n_mice_blobs']
    X = fr[feats].copy()
    vid = fr.video.values

    def demean_rank(x):
        r = pd.Series(x).rank().values
        return r - pd.Series(r).groupby(vid).transform('mean').values

    from scipy.stats import rankdata
    R = np.apply_along_axis(rankdata, 0, codes)
    Rc = R - R.mean(0)
    Rd = np.stack([demean_rank(codes[:, j]) for j in PAGE], 1)
    cor = {}
    for f_ in feats:
        x = X[f_].values
        m = np.isfinite(x)
        xr = rankdata(x[m])
        xr = xr - xr.mean()
        rr = Rc[m] - Rc[m].mean(0)
        rho = (rr * xr[:, None]).sum(0) / np.sqrt((rr ** 2).sum(0) * (xr ** 2).sum() + 1e-12)
        xd = demean_rank(np.where(m, x, np.nanmedian(x)))
        rw = (Rd * xd[:, None]).sum(0) / np.sqrt((Rd ** 2).sum(0) * (xd ** 2).sum() + 1e-12)
        live = codes.max(0) > 0
        cor[f_] = {'all_latents_abs_rho_p99': float(np.quantile(np.abs(rho[live]), 0.99)),
                   'best_latent': int(np.nanargmax(np.where(live, rho, -9))), 'best_rho': float(np.nanmax(np.where(live, rho, -9))),
                   'per_neuron': {str(j): {'spearman_rho': round(float(rho[j]), 3),
                                           'rank_of_4096 (by rho, 1 = most positive)': int((rho[live] > rho[j]).sum() + 1),
                                           'within_video_rho': round(float(rw[i]), 3)} for i, j in enumerate(PAGE)}}
    res['frame_correlations'] = {'n_frames': int(len(fr)), 'live_latents': int((codes.max(0) > 0).sum()), 'features': cor}
    # #119 collective vs single movement: rank regression code ~ max single displacement + n_moving (within video)
    import numpy.linalg as LA
    m = np.isfinite(fr.max_disp_px.values)
    reg = {}
    for j in (119, 67, 122):
        y = demean_rank(codes[:, j])[m]
        A = np.stack([demean_rank(np.where(m, fr.max_disp_px.values, 0))[m], demean_rank(fr.n_moving.values)[m],
                      demean_rank(fr.n_mask_tokens.values)[m]], 1)
        A = (A - A.mean(0)) / A.std(0)
        b = LA.lstsq(np.c_[A, np.ones(len(A))], (y - y.mean()) / y.std(), rcond=None)[0]
        reg[str(j)] = {'std_beta_max_single_disp': round(float(b[0]), 3), 'std_beta_n_moving': round(float(b[1]), 3),
                       'std_beta_n_mask_tokens': round(float(b[2]), 3)}
    res['collective_regression_within_video_ranks'] = reg
    # token level: activation share on moving vs still mice (vs mask-token share)
    mov = set(map(tuple, cp[np.isfinite(cp.disp) & (cp.disp >= MOVE_PX)][['fr', 'm']].astype(int).values))
    still = set(map(tuple, cp[np.isfinite(cp.disp) & (cp.disp < 2)][['fr', 'm']].astype(int).values))

    def mvshare(d, w):
        k = list(zip(d.fr.astype(int), d.mouse.astype(int)))
        a1 = np.array([x in mov for x in k])
        a2 = np.array([x in still for x in k])
        w = np.asarray(w, float)
        return {'share_on_moving_mice': float(w[a1].sum() / w[a1 | a2].sum()), 'n': int((a1 | a2).sum())}
    res['moving_vs_still_mice'] = {'baseline_mask_tokens': mvshare(bt, np.ones(len(bt))),
                                   **{str(j): mvshare(tk[tk.j == j], tk[tk.j == j].v) for j in PAGE}}
    # quantile strips data: per focus neuron, frame features at quantiles of its frame code
    qs = {}
    for j in FOCUS:
        v = codes[:, j]
        o = {}
        for lo_, hi_ in ((0, 0.5), (0.5, 0.9), (0.9, 0.99), (0.99, 1.0)):
            a_, b_ = np.quantile(v, lo_), np.quantile(v, hi_)
            msk = (v >= a_) & (v <= b_) if hi_ == 1.0 else (v >= a_) & (v < b_)
            o[f'q{lo_}-{hi_}'] = {'n': int(msk.sum()), **{f_: round(float(np.nanmean(X[f_].values[msk])), 3) for f_ in feats}}
        qs[str(j)] = o
    res['feature_means_by_code_quantile_bin'] = qs
    # arena: share of the code over the sampled frames by mouse location (odour quadrant)
    # annotations
    an = BEE / 'annot.npz'
    if an.exists():
        A_ = np.load(an)
        al = {'frames': int(len(A_['rows'])), 'prevalence_nose_nose': float(A_['nn'].mean()), 'prevalence_nose_tail': float(A_['nt'].mean())}
        for name in ('nn', 'nt'):
            au = A_[f'auc_{name}']
            fin = np.isfinite(au)
            al[f'auroc_{name}'] = {'best_latent': int(np.nanargmax(au)), 'best_auroc': round(float(np.nanmax(au)), 3),
                                   **{str(j): {'auroc': round(float(au[j]), 3), 'rank_of_4096': int((au[fin] > au[j]).sum() + 1)} for j in PAGE}}
        res['annotation_alignment'] = al
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'interp.json').write_text(json.dumps(res, indent=1))
    fr.to_parquet(BEE / 'frames.parquet')
    log('merge done', json.dumps(res['sample']))
    render(fr, codes, tk)


def render(fr, codes, tk):
    """quantile strips: per focus neuron, 4 frames (distinct videos) at the 50 / 90 / 99 / 99.9th percentile of its frame code over
    the random sample, whole turned frame, every active token outlined (colour = code / neuron max)."""
    from PIL import Image, ImageDraw
    from src.eci.foreground import ODOR_ROT90, rotate_image
    ann = pd.read_csv(DS / 'mice/v1/annotations.csv', usecols=['observation_id', 'frame_path'])
    oc = pd.read_csv(DS / 'mice/v1/eci/odor_corner.csv').set_index('observation_id')['odor_corner']
    QL = (0.5, 0.9, 0.99, 0.999)
    for j in FOCUS:
        v = codes[:, j]
        vmax = float(np.quantile(v, 0.999)) or 1.0
        tiles = []
        for q in QL:
            tgt = np.quantile(v, q)
            o = np.argsort(np.abs(v - tgt))
            seen, pick = set(), []
            for i in o:
                if fr.video.values[i] in seen:
                    continue
                seen.add(fr.video.values[i])
                pick.append(i)
                if len(pick) == 4:
                    break
            for i in pick:
                r = int(fr.row.values[i])
                obs = ann.observation_id.values[r]
                im = rotate_image(Image.open(DS / ann.frame_path.values[r]).convert('RGB'), ODOR_ROT90[oc[obs]])
                d = ImageDraw.Draw(im)
                t = tk[(tk.fr == i) & (tk.j == j)]
                for y, x, c in zip(t.ry.astype(int), t.rx.astype(int), t.v):
                    s = min(c / vmax, 1.0)
                    d.rectangle([x * PX, y * PX, x * PX + PX - 1, y * PX + PX - 1], outline=(255, int(255 * (1 - s)), 0), width=2)
                d.rectangle([0, 0, 511, 44], fill=(0, 0, 0))
                d.text((6, 4), f'#{j} q{q:g} code {v[i]:.2f}  {obs}', fill=(255, 255, 0))
                d.text((6, 22), f'moving mice {int(fr.n_moving.values[i])}  motion {fr.motion_energy.values[i]:.1f}  active tokens {len(t)}',
                       fill=(255, 255, 255))
                tiles.append(im.resize((320, 320)))
        W = Image.new('RGB', (320 * 4, 320 * len(QL)))
        for k, im in enumerate(tiles):
            W.paste(im, ((k % 4) * 320, (k // 4) * 320))
        W.save(OUT / f'quantile_strip_n{j}.jpg', quality=85)
    log('rendered quantile strips')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('step', choices=('run', 'annot', 'merge'))
    p.add_argument('--task', type=int, default=0)
    p.add_argument('--ntask', type=int, default=16)
    p.add_argument('--nb', type=int, default=8)
    p.add_argument('--maxvid', type=int, default=10 ** 6)
    p.add_argument('--bl', type=int, default=5)
    a = p.parse_args()
    {'run': cmd_run, 'annot': cmd_annot, 'merge': cmd_merge}[a.step](a)
