"""
Pipeline figure of ECI v2 (PREDk16, git tag eci-v2.0), one row per domain (ants, mice, frogs), the same steps on real
data of that domain. Same layout, sizes, fonts and colours as scripts/eci/fig_pipeline_v2.py (the October 2026 figure,
left untouched); only the data and the labels that changed with the model are different:

    a  video              unchanged: 9 canonical frames evenly over the video (native side rounded to a multiple of 16,
                          never upsampled; mice rot90 odour corner top right; frogs hflip mutant side right), frame t
                          outlined; line above: source vs used size, 5 fps
    b  frame repr.        (1) the frame split into its G x G tokens + the mask v5 outline (store flag bit 0 = M_t: the
                          DINOv3 patch-probe animal mask of frame t); (2) zoom, tokens outside M_t blanked, the chosen
                          token (the neuron's peak) outlined; (3) its stored DINOv3-L/16 block-20 token z_t (1024-d);
                          (4) the v2 SAE's dense ReLU pre-activations (4096, Matryoshka prefixes 128 / 256 / 512 / 2048
                          marked) with theta* -> sparse code, the shown neuron in pink
    c  neural activation  the neuron on every M_t token -> max over M_t tokens = frame value c_j(t) (the stored
                          codes_max that the search reads) -> 10 s of frame values, frame t marked; below: c_j over the
                          whole video as an intensity strip. No smoothing: the v2 search runs on the raw frame values
                          (scripts/eci/v2/v220_nes.sh -> run_nes*.py --primary-pooling max on codes_max)
    d  video repr.        per neuron, from the frame values of this video: mean of c_j; bout rate = runs of c_j > thr_j
                          per minute; latency = first frame with c_j > thr_j (s); thr_j = the neuron's pooled 95th
                          percentile (the NES runners' cached bout_thresholds); ALL 4096 neurons, the shown one pink.
                          VERIFIED against the v2 NES runners' per-video caches (window 'full').

Tokens are the stored DINOv3 tokens (eci_tokens/v2_full, v2.1_m5; never re-extracted). The DINOv3 encoder is run once on
frame t only to VERIFY that the decoded canonical frame is the frame the store holds (cosine of every M_t token).

Neuron per domain (fixed rule, stated on the page):
    ants   #49  = the v2 grooming-to-focal neuron (v2.9 rule, PREDk16_s2903; page "v1 vs v2")
    mice   #127 = the v2 nose-nose neuron (v2.18 rule, PREDk16_s2901; page "v1 vs v2")
    frogs  #122 = the smallest-p NES pick on PREDk16_s3001 (juveniles, FoxP1 vs WT, mean activation, budgets 128 and 256;
                  results/vision/eci_v220/nes/v2f_frogs/.../selected_neurons.json)
Example frame = the neuron's peak frame: argmax of its stored frame value over every frame of the domain's search layout
(frames with both neighbours computed).

Stages
    compute  (GPU, scripts/eci/v2/fig_pipeline_v2f.sh): peak frame, tokens + SAE codes of t-1..t+1 (identity check vs
             codes_max), DINOv3 check of frame t, thumbnails -> OUT/cache/<d>.npz/.json
    readout  (CPU) mean / bout rate / latency of all 4096 neurons in the example video, verified against the NES caches
    plot     (light) -> OUT/fig_pipeline_v2f.png (600 dpi) + preview + crop_a..crop_d.png
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts/eci/v2'))
OUT = REPO / 'results/vision/eci_v2/fig_v2f'
BEEN = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_nes')
B10 = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_10')
RV = REPO / 'results/vision'
log = lambda s: print(time.strftime('%H:%M:%S'), s, flush=True)  # noqa: E731
FPS = 5.0
N_THUMB = 9
WIN = 50  # frames of the trace panel (10 s at 5 fps)
L = 2  # edge frames of a video carry the nearest computed frame's code (v2nes_codes)

DOM = {
    'ants': dict(key=49, sae='PREDk16_s2903', name='Ants', species=r'$\it{Lasius\ neglectus}$', short='grooming',
                 why='v2 grooming-to-focal neuron (v2.9 rule, PREDk16_s2903)', canon='',
                 cache=RV / 'eci_v212d/ants/nes/v2tmp_PREDk16_s2903/_cache'),
    'mice': dict(key=127, sae='PREDk16_s2901', name='Mice', species=r'$\it{Mus\ musculus}$', short='nose-nose',
                 why='v2 nose-nose neuron (v2.18 rule, PREDk16_s2901)', canon='odour corner top right',
                 cache=RV / 'eci_v2_nes/mice/nes/v2tmp_PREDk16_s2901/_cache'),
    'frogs': dict(key=122, sae='PREDk16_s3001', name='Frogs', species=r'$\it{Xenopus}$ froglets', short='FoxP1 > WT (NES)',
                  why='smallest-p NES pick, juveniles FoxP1 vs WT (v2.20, budgets 128 / 256, mean activation)',
                  canon='mutant side right', cache=RV / 'eci_v212d/frogs/nes/v2tmp_PREDk16_s3001/_cache'),
}


# ------------------------------------------------------------------------------------------------ compute
def codes_src(name):
    """-> (codes memmap (N, 4096) fp16, video table [(series, obs, lo, T)], sae checkpoint)."""
    import pandas as pd
    key = DOM[name]['sae']
    if name == 'frogs':
        R = pd.read_parquet(B10 / 'frogs/codes/rows.parquet')
        Z = np.load(B10 / 'frogs/codes' / f'{key}.npy', mmap_mode='r')
        vids = []
        for (s, o), g in R.groupby(['series', 'obs'], sort=False):
            if s != 'juv':
                continue
            lo, T = int(g.index[0]), len(g)
            assert np.array_equal(g.index.values, np.arange(lo, lo + T)) and np.array_equal(g.k.values, np.arange(T)), (s, o)
            vids.append((s, o, lo, T))
        return Z, vids, B10 / 'frogs/sae' / key / 'sae_theta.pt'
    lay = pd.read_parquet(BEEN / name / 'layout.parquet')
    Z = np.load(BEEN / name / 'nes_codes' / f'v2tmp_{key}' / 'codes_max.npy', mmap_mode='r')
    vids = [(r.series, r.obs, int(r.ann_lo), int(r.T)) for r in lay.itertuples()]
    return Z, vids, BEEN / name / 'sae' / key / 'sae_theta.pt'


def whole_window(name):
    """observation ids whose search window ('full') is the whole video (mice habituation: only its last 15 min)."""
    bz = np.load(DOM[name]['cache'] / 'bout_summaries_max.npz', allow_pickle=True)
    return {str(o): int(f) for o, f in zip(bz['observation_id'], bz['full__n_frames'])}


def peak_row(Z, vids, j, nf, chunk=150_000):
    """argmax of column j over the rows whose frame has both neighbours computed (L + 1 <= f < T - L - 1), in videos the
    search reads whole (nf: obs -> frames of its 'full' window)."""
    ok = np.zeros(Z.shape[0], bool)
    for _, o, lo, T in vids:
        if nf.get(str(o)) == T:
            ok[lo + L + 1:lo + T - L - 1] = True
    best, row = -1.0, -1
    for a in range(0, Z.shape[0], chunk):
        c = np.asarray(Z[a:a + chunk, j], np.float32)
        c[~ok[a:a + chunk]] = -1
        i = int(np.argmax(c))
        if c[i] > best:
            best, row = float(c[i]), a + i
    return row, best


def compute_domain(name, dev):
    import torch
    from PIL import Image
    import v21_train as T21
    from src.eci.v2.pipeline import Series
    from src.eci.v2.sae import load as load_sae
    t0 = time.time()
    cfg = DOM[name]
    j = cfg['key']
    Z, vids, ck = codes_src(name)
    nf = whole_window(name)
    row, pk = peak_row(Z, vids, j, nf)
    vi = max(i for i, v in enumerate(vids) if v[2] <= row)
    ser, obs, lo, n = vids[vi]
    k = row - lo
    log(f'[{name}] neuron {j}: peak {pk:.3f} at {ser}/{obs} frame {k} / {n} (row {row})')
    # ---------------------------------------------------------------- stored tokens of t-1, t, t+1 -> SAE codes
    V = T21.Video(name, ser, obs)
    G = V.G
    assert len(V.k) == n and int(V.k[k]) == k, (len(V.k), n)
    W_ = V.window(k - 1, k + 2)
    sae, norm = load_sae(ck, dev)
    Wd = int(sae.n_latents)
    kept, heat3, cm3 = np.zeros((3, G * G), bool), np.zeros((3, G * G), np.float32), np.zeros((3, Wd), np.float32)
    for i, f in enumerate((k - 1, k, k + 1)):
        c = np.flatnonzero(((W_['flag'] & 1) > 0) & (W_['fi'] == f))
        pos = W_['pos'][c]
        kept[i, pos] = True
        with torch.no_grad():
            C = sae.encode(norm(torch.from_numpy(W_['tok'][c]).to(dev).float()), mode='threshold').float().cpu().numpy()
        heat3[i, pos] = C[:, j]
        cm3[i] = C.max(0)
        if i == 1:
            pos_t, C_t, tok_t = pos, C, W_['tok'][c].astype(np.float32)
    stored3 = np.asarray(Z[row - 1:row + 2], np.float32)
    dcm = float(np.abs(cm3.astype(np.float16).astype(np.float32) - stored3).max())
    verify = dict(n_kept=int(len(pos_t)), frame_code_max_abs_diff_vs_codes_max=dcm,
                  neuron_frame_value_recomputed=float(cm3[1, j]), neuron_frame_value_stored=float(stored3[1, j]))
    log(f'[{name}] verify SAE on stored tokens vs codes_max (t-1..t+1, all {Wd} neurons): {verify}')
    if dcm > 0.02 * max(1.0, float(stored3.max())):
        raise RuntimeError(f'[{name}] recomputed frame codes do not match the stored codes_max: {verify}')
    heat = heat3[1]
    sel = int(pos_t[int(np.argmax(C_t[:, j]))])
    i_sel = int(np.flatnonzero(pos_t == sel)[0])
    with torch.no_grad():
        pre = torch.relu(sae.pre_acts(norm(torch.from_numpy(tok_t[i_sel:i_sel + 1]).to(dev))))[0].float().cpu().numpy()
    theta = float(sae.threshold)
    tok_code = pre * (pre > theta)
    verify['sel_token_code_max_abs_diff'] = float(np.abs(tok_code - C_t[i_sel]).max())
    # ---------------------------------------------------------------- decoded canonical frames (Series), DINOv3 check
    dcfg = json.loads((REPO / f'configs/eci_v2/{name}.json').read_text())
    sc = next(s for s in dcfg['series'] if s['name'] == ser)
    Se = Series(sc, dev)  # its DINOv3-L Encoder is used once, on frame t, as a check
    v = Se.V[obs]
    assert int(v['n']) == n and Se.G == G, (v['n'], n, Se.G, G)
    ks = np.arange(k - 1, k + 2)
    fr = Se.run_job(**Se.job(v, k - 1, 3))
    x, _ = Se.frames(v, fr, ks)
    z = encode(Se.enc, x[1:2])[0][torch.from_numpy(pos_t).to(x.device)].float().cpu().numpy()
    cos = (z * tok_t).sum(1) / (np.linalg.norm(z, axis=1) * np.linalg.norm(tok_t, axis=1) + 1e-9)
    verify['dinov3_vs_store_cos_min'] = float(cos.min())
    verify['dinov3_vs_store_cos_median'] = float(np.median(cos))
    log(f'[{name}] verify decoded frame t through DINOv3 vs stored tokens: cos min {cos.min():.4f}, median {np.median(cos):.4f}')
    if cos.min() < 0.95:
        raise RuntimeError(f'[{name}] decoded frame t is not the stored frame: {verify}')
    # ---------------------------------------------------------------- thumbnails over the video (canonical frames)
    tpos = [int((i + 0.5) * n / N_THUMB) for i in range(N_THUMB)]
    j_ex = int(np.argmin([abs(q - k) for q in tpos]))
    tpos[j_ex] = k
    thumbs = []
    for q in tpos:
        xq, _ = Se.frames(v, Se.run_job(**Se.job(v, q, 1)), np.array([q]))
        im = Image.fromarray(xq[0].permute(1, 2, 0).cpu().numpy())
        thumbs.append(np.asarray(im.resize((384, 384), Image.LANCZOS)))
    raw = np.asarray(Z[lo:lo + n, j], np.float32)
    assert abs(raw[k] - pk) < 1e-6
    lo_w = int(np.clip(k - WIN // 2, 0, n - WIN))
    pr = v['probe']
    meta = dict(domain=name, sae=cfg['sae'], key=j, why=cfg['why'], series=ser, obs=obs, frame=int(k), row=int(row),
                video_frames=n, video_min=n / FPS / 60, path=v['path'], probe=pr, src_wh=[int(pr['w']), int(pr['h'])],
                src_fps=float(sc['fps']), hflip=int(v['hflip']), rot90=int(Se.rot.get(obs, 0)), S=int(Se.S), G=int(G),
                theta_star=theta, W=Wd, k=16, prefixes=[int(p) for p in sae.prefixes] if hasattr(sae, 'prefixes') else None,
                n_kept=int(len(pos_t)), sel_token=[sel // G, sel % G], frame_value=float(raw[k]),
                n_active_frame_code=int((cm3[1] > 0).sum()), n_active_token_code=int((tok_code > 0).sum()),
                n_tokens_neuron_active=int((heat > 0).sum()), win=[lo_w, lo_w + WIN], verify=verify, thumb_pos=tpos,
                thumb_ex=j_ex, name=cfg['name'], species=cfg['species'], short=cfg['short'], canon=cfg['canon'])
    OUT.joinpath('cache').mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / 'cache' / f'{name}.npz', frames=x.permute(0, 2, 3, 1).cpu().numpy(), kept=kept, heat=heat,
                        heat_pm=heat3, tok_z=tok_t[i_sel], pre=pre, tok_code=tok_code, raw=raw, thumbs=np.stack(thumbs))
    (OUT / 'cache' / f'{name}.json').write_text(json.dumps(meta, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
    log(f'[{name}] done in {time.time() - t0:.0f}s')
    return meta


def encode(E, x):
    """src/eci/v2/encode.Encoder.__call__ (the pinned DINOv3-L, bf16 autocast) on the GPU; on a CPU node the same model
    in float32 (no bf16 on these CPUs; the check is a cosine bound, not bit identity)."""
    import torch
    if x.is_cuda:
        return E(x)
    from src.eci.v2.encode import N_PRE
    with torch.no_grad():
        h = E.m(pixel_values=(x.float() / 255 - E.mean) / E.std).last_hidden_state
    return h[:, N_PRE:].float().half()


def readout_domain(name):
    """v2 video representation of the example video (all 4096 neurons, raw frame values), verified against the NES caches."""
    from src.eci.contrasts import bout_stats
    m = json.loads((OUT / 'cache' / f'{name}.json').read_text())
    Z, vids, _ = codes_src(name)
    k, row, n, obs = m['frame'], m['row'], m['video_frames'], m['obs']
    S = np.asarray(Z[row - k:row - k + n], dtype=np.float32)  # (n, 4096) stored frame values of the video
    cache = DOM[name]['cache']
    tz = np.load(cache / 'bout_thresholds_n2000000.npz')
    qi = int(np.flatnonzero(np.isclose(tz['qs'], 0.95))[0])
    thr = tz['thr'][qi].astype(np.float32)
    above = S > thr  # strict, as the runners
    bs = bout_stats(above, gap=0)
    any_ = above.any(0)
    first = np.where(any_, above.argmax(0), n)
    mean = S.mean(0)
    rate = bs['count'] / (n / FPS / 60)
    lat = first / FPS
    vs = np.load(cache / 'video_summaries_max.npz', allow_pickle=True)
    bz = np.load(cache / 'bout_summaries_max.npz', allow_pickle=True)
    lz = np.load(cache / 'latency.npz', allow_pickle=True)
    iv, ib, il = (list(z['observation_id']).index(obs) for z in (vs, bz, lz))
    nf_full = int(bz['full__n_frames'][ib])
    chk = dict(n_frames=n, runner_full_frames=nf_full, runner_latency_window=int(lz['nf__full'][il]),
               mean_max_abs_diff=float(np.abs(mean - vs['full__mean'][iv]).max()),
               count_max_abs_diff=float(np.abs(bs['count'] - bz['full__0.95__0__count'][ib]).max()),
               thr_vs_latency_cache=float(np.abs(thr - lz['thr'][qi]).max()))
    Lz = lz['full__0.95'][il].astype(np.int64)
    unc = (Lz < lz['nf__full'][il]) | any_
    chk['latency_frames_max_abs_diff_uncensored'] = int(np.abs(np.where(unc, Lz - first, 0)).max())
    chk['censored_agree'] = bool(np.array_equal(~any_, Lz >= lz['nf__full'][il]))
    log(f'[{name}] readout verify vs NES runner caches: {chk}')
    if nf_full != n:
        raise RuntimeError(f'[{name}] the search window of {obs} is not the whole video ({nf_full} vs {n} frames)')
    if chk['mean_max_abs_diff'] > 1e-2 or chk['count_max_abs_diff'] > 0 or chk['latency_frames_max_abs_diff_uncensored'] > 0 \
            or not chk['censored_agree']:
        raise RuntimeError(f'[{name}] readout does not match the NES runner caches: {chk}')
    j = m['key']
    out = dict(key=j, thr95=float(thr[j]), mean=float(mean[j]), n_bouts=int(bs['count'][j]), bout_rate_per_min=float(rate[j]),
               latency_s=float(lat[j]), censored=bool(not any_[j]), verify=chk)
    np.savez_compressed(OUT / 'cache' / f'{name}_readout.npz', raw=S[:, j], above=above[:, j],
                        V=np.stack([mean, rate, lat, (~any_).astype(np.float32)]).astype(np.float32), thr=thr)
    (OUT / 'cache' / f'{name}_readout.json').write_text(json.dumps(out, indent=1))
    log(f'[{name}] readout neuron {j}: {out}')
    return out


# ------------------------------------------------------------------------------------------------ plotting
MM = 1 / 25.4
C_KEPT = '#E69F00'   # kept tokens / example frame (Okabe-Ito orange)
C_N = '#CC79A7'      # the shown neuron (Okabe-Ito reddish purple)
C_TOK = '#0072B2'    # the chosen token (Okabe-Ito blue)
C_GREY, C_DARK = '#8c8c8c', '#4d4d4d'
FS, FS_S = 6.0, 5.2


def zoom_box(mk, sel, margin=1, min_side=5):
    """Square token-grid box (x0, y0, side) around the kept-token piece (8-connected) that holds the chosen token sel
    (row, col): with animals far apart (mice) a box around all of them is too wide to show the token and the heat."""
    from scipy import ndimage
    G = mk.shape[0]
    lab, n = ndimage.label(mk, structure=np.ones((3, 3)))
    assert lab[sel[0], sel[1]] > 0, sel
    keep = lab == lab[sel[0], sel[1]]
    ii, jj = np.nonzero(keep)
    cy, cx = (ii.min() + ii.max() + 1) / 2, (jj.min() + jj.max() + 1) / 2
    side = int(min(G, max(min_side, max(ii.max() - ii.min(), jj.max() - jj.min()) + 1 + 2 * margin)))
    x0 = int(np.clip(round(cx - side / 2), 0, G - side))
    y0 = int(np.clip(round(cy - side / 2), 0, G - side))
    return x0, y0, side


def edge(ax, mk, color, lw):
    """Outline of the union of kept tokens (grid units)."""
    from matplotlib.collections import LineCollection
    G = mk.shape[0]
    segs = []
    for i in range(G):
        for j in range(G):
            if not mk[i, j]:
                continue
            if i == 0 or not mk[i - 1, j]:
                segs.append([(j, i), (j + 1, i)])
            if i == G - 1 or not mk[i + 1, j]:
                segs.append([(j, i + 1), (j + 1, i + 1)])
            if j == 0 or not mk[i, j - 1]:
                segs.append([(j, i), (j, i + 1)])
            if j == G - 1 or not mk[i, j + 1]:
                segs.append([(j + 1, i), (j + 1, i + 1)])
    ax.add_collection(LineCollection(segs, colors=color, linewidths=lw, snap=False))
    ax.set_xlim(0, G); ax.set_ylim(G, 0)


def plot(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import to_rgb
    from matplotlib.patches import ConnectionPatch, FancyArrowPatch, Rectangle
    fams = [f for f in ('Arial', 'Helvetica', 'Liberation Sans', 'Nimbus Sans', 'DejaVu Sans')
            if any(f == x.name for x in font_manager.fontManager.ttflist)]
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': fams, 'font.size': FS, 'axes.linewidth': 0.4,
                         'xtick.major.width': 0.4, 'ytick.major.width': 0.4, 'xtick.major.size': 1.2,
                         'ytick.major.size': 1.2, 'xtick.labelsize': FS_S, 'ytick.labelsize': FS_S,
                         'xtick.major.pad': 0.8, 'ytick.major.pad': 0.8, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'mathtext.default': 'regular', 'mathtext.fontset': 'custom', 'mathtext.it': f'{fams[0]}:italic',
                         'mathtext.rm': fams[0], 'axes.labelpad': 0.8})
    doms = args.domains.split(',')
    data = {d: (dict(np.load(OUT / 'cache' / f'{d}.npz')), json.loads((OUT / 'cache' / f'{d}.json').read_text()))
            for d in doms}
    rd = {d: (dict(np.load(OUT / 'cache' / f'{d}_readout.npz')), json.loads((OUT / 'cache' / f'{d}_readout.json').read_text()))
          for d in doms}
    K, WL = 16, 4096  # v2 SAE (PREDk16): k 16, 4096 latents (asserted against the cached codes below)
    # ------------------------------------------------ layout (mm)
    W = 183.0
    left, top_h, row_h, sz = 7.0, 9.5, 25.0, 15.0
    Y_TITLE = 4.1
    ag = 2.8
    fw, dx, dy = 10.0, 1.9, 0.5
    gw, bw = 1.6, 7.0
    VPAD = 6.0
    xa = left
    wa = fw + (N_THUMB - 1) * dx
    xb = xa + wa + 5.0
    xs, x = {}, xb
    for k, w in (('grid', sz), ('zoom', sz), ('vec', gw + 1.4 + VPAD), ('pre', bw + 2.0 + 3.5), ('spatial', sz)):
        xs[k] = x
        x += w + ag
    x += 9.5 - ag
    xs['trace'] = x
    vw, vg = 7.6, 1.3
    xs['vid'] = W - 0.5 - (3 * vw + 2 * vg)
    wt = xs['vid'] - 5.5 - xs['trace']
    H = top_h + row_h * (len(doms) - 1) + 18.2
    fig = plt.figure(figsize=(W * MM, H * MM))

    def ax_mm(x, y, w, h):
        return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])

    def txt(x, y, s, **kw):
        kw.setdefault('fontsize', FS_S)
        kw.setdefault('va', 'top')
        kw.setdefault('linespacing', 1.05)
        return fig.text(x / W, 1 - y / H, s, **kw)

    def img(x, y, w, h=None, ec=C_DARK, lw=0.35):
        a = ax_mm(x, y, w, h or w)
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_linewidth(lw); s.set_color(ec)
        return a

    def arrow(x0, x1, yc, label=None, color='#9e9e9e', label_color=C_DARK):
        fig.patches.append(FancyArrowPatch((x0 / W, 1 - yc / H), (x1 / W, 1 - yc / H), transform=fig.transFigure,
                                           arrowstyle='-|>', mutation_scale=4.5, lw=0.5, color=color,
                                           shrinkA=0, shrinkB=0))
        if label:
            txt((x0 + x1) / 2, yc - 0.6, label, ha='center', va='bottom', fontsize=FS_S - 0.6, color=label_color)

    def grey(frame):
        return np.asarray(frame, np.float32).mean(2) / 255

    def overlay(ax, g, val, mk, color, vmax, G, amax=0.85):
        ax.imshow(g, cmap='gray', vmin=0, vmax=1, extent=(0, G, G, 0), interpolation='antialiased')
        rgba = np.zeros((G, G, 4))
        rgba[..., :3] = to_rgb(color)
        rgba[..., 3] = np.where(mk, amax * np.clip(val / max(vmax, 1e-9), 0, 1), 0)
        ax.imshow(rgba, extent=(0, G, G, 0), interpolation='nearest')

    def gridlines(ax, G, lw, alpha):
        for i in range(1, G):
            ax.axhline(i, color='w', lw=lw, alpha=alpha)
            ax.axvline(i, color='w', lw=lw, alpha=alpha)

    def bars(ax, v, n, hi=None, thr=None, sparse=False):
        """vertical bar glyph of an n-d vector (latent 0 at the top)"""
        idx = np.flatnonzero(v > 0)
        if sparse:
            ax.hlines(idx, 0, v[idx], color='#5a5a5a', lw=0.5)
        else:
            ax.hlines(idx, 0, v[idx], color='#b0b0b0', lw=0.12)
            if thr is not None:
                kk = idx[v[idx] > thr]
                ax.hlines(kk, 0, v[kk], color='#5a5a5a', lw=0.4)
                ax.axvline(thr, color='k', lw=0.35, ls=(0, (1.5, 1.2)))
        if hi is not None:
            ax.hlines([hi], 0, v[hi], color=C_N, lw=0.9)
            v_hi = float(v[hi]) if np.isfinite(v[hi]) else 0.0
            if v_hi > 0:
                ax.plot([v_hi], [hi], 'o', ms=1.3, color=C_N, mec='none')
            else:
                ax.plot([0], [hi], marker='>', ms=2.2, color=C_N, mec='none', clip_on=False)
        ax.set_ylim(n, 0); ax.set_xlim(0, float(np.nanmax(v)) * 1.1 or 1.0)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)

    for xx, lab, title in ((xa, 'a', 'Video'), (xb, 'b', 'Frame representation'),
                           (xs['spatial'], 'c', 'Neural activation'), (xs['vid'], 'd', 'Video representation')):
        txt(xx, 0.6, lab, fontsize=8, weight='bold')
        txt(xx + 2.6, 0.85, title, fontsize=FS)

    for ri, d in enumerate(doms):
        A, m = data[d]
        G, key = m['G'], m['key']
        y0 = top_h + ri * row_h
        yc = y0 + sz / 2
        kept = A['kept'].reshape(3, G, G)
        mk = kept[1]
        sy, sx_ = m['sel_token']
        zx, zy, zs = zoom_box(mk, (sy, sx_))
        g = grey(A['frames'][1])  # the canonical encoder input of frame t (S x S)
        iy = (np.arange(g.shape[0]) * G) // g.shape[0]
        upK = mk[iy][:, iy]
        if ri > 0:
            y_rule = (y0 - row_h + 17.4 + y0 - (top_h - Y_TITLE)) / 2
            fig.lines.append(matplotlib.lines.Line2D([0.5 / W, 1 - 0.5 / W], [1 - y_rule / H] * 2,
                                                     transform=fig.transFigure, lw=0.4, color='#d0d0d0'))
        txt(0.4, yc, m['name'], fontsize=6.5, weight='bold', rotation=90, va='center', ha='left')
        txt(3.4, yc, m['species'], fontsize=FS_S - 0.6, rotation=90, va='center', ha='left')
        # ---- a: temporal volume over the whole video; t outlined, arrow from t into b
        tpos, j_ex = m['thumb_pos'], int(m['thumb_ex'])
        top0 = y0 + 0.4
        for i in range(len(tpos)):
            a = img(xa + i * dx, top0 + i * dy, fw, ec=C_KEPT if i == j_ex else '#ffffff', lw=0.9 if i == j_ex else 0.4)
            a.imshow(grey(A['thumbs'][i]), cmap='gray', vmin=0, vmax=1, interpolation='antialiased')
        ya = top0 + (len(tpos) - 1) * dy + fw + 0.9
        vmin_ = m['video_min']
        ta = ax_mm(xa + fw / 2 - dx / 2, ya, len(tpos) * dx, 0.01)
        ta.set_xlim(0, vmin_); ta.set_yticks([])
        for s in ('top', 'right', 'left'):
            ta.spines[s].set_visible(False)
        ta.set_xticks([0, vmin_]); ta.set_xticklabels(['0', f'{vmin_:.0f} min'])
        ta.tick_params(length=1.0, labelsize=FS_S - 0.6)
        ta.plot([tpos[j_ex] / FPS / 60], [0], marker='|', ms=3.0, mew=0.8, color=C_KEPT, clip_on=False)
        wh = f'{m["src_wh"][0]}×{m["src_wh"][1]}'  # the example video's own source size (ffprobe in the series plan)
        fps0 = m['src_fps']
        used = f'used: {m["S"]}×{m["S"]} px, {FPS:.0f} fps'
        txt(xa, y0 - (top_h - Y_TITLE), f'original: {wh} px, {fps0:.0f} fps\n{used}', fontsize=5.0, color=C_GREY)
        x0 = xa + j_ex * dx + fw * 0.55
        fig.patches.append(FancyArrowPatch((x0 / W, 1 - (top0 + j_ex * dy) / H), ((xs['grid'] - 0.4) / W, 1 - (y0 + 1.5) / H),
                                           transform=fig.transFigure, arrowstyle='-|>', mutation_scale=4.5, lw=0.6,
                                           color=C_KEPT, connectionstyle='arc3,rad=-0.12', shrinkA=0, shrinkB=0))
        # ---- b1: token grid + tight-mask outline
        a = img(xs['grid'], y0, sz)
        a.imshow(g, cmap='gray', vmin=0, vmax=1, extent=(0, G, G, 0), interpolation='antialiased')
        gridlines(a, G, 0.1 * 32 / G, 0.55)
        edge(a, mk, C_KEPT, 0.5)
        arrow(xs['grid'] + sz + 0.3, xs['zoom'] - 0.3, yc)
        # ---- b2: zoom, tokens outside the tight mask blanked, the chosen token outlined
        a = img(xs['zoom'], y0, sz)
        a.imshow(np.where(upK, g, 0.93), cmap='gray', vmin=0, vmax=1, extent=(0, G, G, 0), interpolation='antialiased')
        gridlines(a, G, 0.15, 0.6)
        edge(a, mk, C_KEPT, 0.4)
        a.add_patch(Rectangle((sx_, sy), 1, 1, fill=False, ec=C_TOK, lw=0.9))
        a.set_xlim(zx, zx + zs); a.set_ylim(zy + zs, zy)
        zoom_ax = a
        # ---- b3: the chosen token z_t (DINOv3-L/16 block 20, 1024-d)
        vy, vh = y0 + 0.6, sz - 3.2
        vh_d = 0.6 * vh
        vy_d = vy + (vh - vh_d) / 2
        lim = float(np.percentile(np.abs(A['tok_z']), 98))
        xg = xs['vec'] + 0.7 + VPAD / 2
        g_ = ax_mm(xg, vy_d, gw, vh_d)
        g_.imshow(A['tok_z'][:, None], aspect='auto', cmap='gray_r', vmin=-lim, vmax=lim, interpolation='nearest')
        g_.set_xticks([]); g_.set_yticks([])
        for s in g_.spines.values():
            s.set_linewidth(0.5); s.set_color(C_DARK)
        txt(xg + gw / 2, vy_d + vh_d + 0.3, 'z$_t$', ha='center', fontsize=FS_S - 0.6)
        txt(xg + gw / 2, vy + vh + 0.3, f'd = {len(A["tok_z"])}', ha='center', fontsize=5.0, color='#a0a0a0')
        txt(xs['pre'], vy + vh + 0.3, f'd = {len(A["pre"])}, k = {K}', fontsize=5.0, color='#a0a0a0')
        txt((xs['vec'] + xs['pre'] + bw + 2.0) / 2, vy + vh + 2.2, 'token representation', ha='center', color=C_TOK)
        for k_, lab_ in (('grid', f'{G} × {G} tokens'), ('zoom', 'animal mask'), ('spatial', 'neural activation')):
            txt(xs[k_], y0 + sz + 0.5, lab_, color=C_DARK)
        fig.add_artist(ConnectionPatch(xyA=(sx_ + 1, sy + 0.5), coordsA=zoom_ax.transData, xyB=(0, 0.5),
                                       coordsB=g_.transAxes, color=C_TOK, lw=0.5, arrowstyle='-|>', mutation_scale=4))
        txt(xg + gw / 2, vy - 0.3, 'DINOv3-L', va='bottom', ha='center', color=C_DARK)
        txt(xs['pre'], vy - 0.3, 'SAE (Matryoshka)', va='bottom', ha='left', color=C_DARK)
        # ---- b4: dense pre-activations -> sparse code (theta*), prefixes marked, the neuron highlighted
        pa = ax_mm(xs['pre'], vy, bw + 2.0, vh)
        bars(pa, A['pre'], len(A['pre']), hi=key, thr=m['theta_star'])
        for p_ in (m.get('prefixes') or [])[:-1]:
            pa.plot([0], [p_], marker='_', ms=2.0, mew=0.4, color=C_DARK, clip_on=False)
            if p_ in (256, 2048):  # 128 / 512 sit too close to 256 at 4096 rows for a readable label
                pa.text(-0.06, p_, str(p_), transform=pa.get_yaxis_transform(), ha='right', va='center',
                        fontsize=3.6, color='#a0a0a0')
        arrow(xg + gw + 0.3, xs['pre'] - 0.9, yc)
        # ---- b5 (c): the neuron on every kept token
        a = img(xs['spatial'], y0, sz, ec='k', lw=0.5)
        hm = A['heat'].reshape(G, G)
        overlay(a, np.where(upK, g, 0.93), hm, mk, C_N, max(float(hm.max()), 1e-6), G, amax=0.9)
        gridlines(a, G, 0.15, 0.6)
        edge(a, mk, C_KEPT, 0.4)
        a.set_xlim(zx, zx + zs); a.set_ylim(zy + zs, zy)
        # the arc bulges upwards (as before) unless the token sits at the top of the zoom, where an upward arc would cross
        # the 'SAE (Matryoshka)' label: then it bulges downwards
        y_src = vy + vh * key / len(A['pre'])
        y_dst = y0 + sz * (sy + 0.5 - zy) / zs
        rad = -0.15 if y_dst > y_src + 2.0 else 0.15
        fig.add_artist(ConnectionPatch(xyA=(float(A['pre'][key]), float(key)), coordsA=pa.transData,
                                       xyB=(sx_ + 0.5, sy + 0.5), coordsB=a.transData, color=C_N, lw=0.6,
                                       arrowstyle='-|>', mutation_scale=5, shrinkA=2.0, shrinkB=2.5,
                                       connectionstyle=f'arc3,rad={rad}'))
        arrow(xs['spatial'] + sz + 0.5, xs['trace'] - 3.4, yc, 'max\npooling', color=C_TOK, label_color=C_TOK)
        # ---- c: 10 s of frame values (the stored codes_max the search reads; no smoothing), frame t marked
        R, mr = rd[d]
        assert mr['key'] == key
        raw = A['raw']
        assert np.allclose(raw, R['raw'].astype(np.float32))
        lo, hi = m['win']
        t = m['frame']
        tt = (np.arange(lo, hi) - lo) / FPS
        t1 = txt(xs['trace'], y0 - 0.2, f'Neuron {key}: ', color=C_N)
        bb = t1.get_window_extent(renderer=fig.canvas.get_renderer())
        txt(xs['trace'] + bb.width / fig.dpi / MM, y0 - 0.2, m['short'], color=C_N, style='italic')
        a = ax_mm(xs['trace'], y0 + 2.3, wt, sz - 6.4)
        ymax = float(raw[lo:hi].max()) * 1.3  # headroom for the band label
        a.axvspan((t - 0.5 - lo) / FPS, (t + 0.5 - lo) / FPS, color=C_KEPT, alpha=0.18, lw=0)
        a.plot(tt, raw[lo:hi], color=C_N, lw=0.7)
        a.plot([(t - lo) / FPS], [raw[t]], 'o', ms=2.0, mfc='none', mec=C_N, mew=0.6)
        a.set_xlim(0, WIN / FPS); a.set_ylim(0, ymax)
        a.set_xticks([0, WIN / FPS]); a.set_xticklabels(['0', f'{WIN / FPS:.0f} s'])
        a.tick_params(axis='x', length=1.0, labelsize=FS_S - 0.6)
        a.set_yticks([0, max(1, int(round(ymax / 1.3 / 5) * 5))])
        a.text((t - lo) / FPS, ymax * 0.985, 't', ha='center', va='top', fontsize=FS_S - 1.2, color='#b07800')
        for s in ('top', 'right'):
            a.spines[s].set_visible(False)
        # whole-video frame value c_j(t) under the trace: continuous intensity strip (no threshold), 10 s window marked
        smo = raw
        n = len(smo)
        vmin_ = n / FPS / 60
        r = ax_mm(xs['trace'], y0 + sz - 1.1, wt, 1.1)
        nb = 600  # bins over the video (max of s_j in each bin, so short peaks stay visible)
        e = np.linspace(0, n, nb + 1).astype(int)
        sb = np.array([smo[e[i]:max(e[i + 1], e[i] + 1)].max() for i in range(nb)])
        cmap = matplotlib.colors.LinearSegmentedColormap.from_list('s', ['#ffffff', C_N])
        r.imshow(sb[None], aspect='auto', cmap=cmap, vmin=0, vmax=float(np.percentile(smo, 99.5)) or 1.0,
                 extent=(0, vmin_, 0, 1), interpolation='nearest')
        r.axvspan(lo / FPS / 60, hi / FPS / 60, ymin=-0.35, ymax=0, color=C_KEPT, lw=0, clip_on=False)
        r.set_xlim(0, vmin_); r.set_ylim(0, 1); r.set_yticks([])
        for s in ('top', 'right', 'left'):
            r.spines[s].set_visible(False)
        r.set_xticks([0, vmin_]); r.set_xticklabels(['0', f'{vmin_:.0f} min'])
        r.tick_params(length=1.0, labelsize=FS_S - 0.6)
        arrow(xs['trace'] + wt + 0.6, xs['vid'] - 0.7, yc, color=C_KEPT)
        # ---- d: the three continuous-readout summaries of ALL neurons in this video
        V = R['V']
        s_ = mr
        assert abs(V[0, key] - s_['mean']) < 1e-5 and abs(V[1, key] - s_['bout_rate_per_min']) < 1e-4 \
            and abs(V[2, key] - s_['latency_s']) < 1e-4, (d, V[:3, key], s_)
        lat = f'{s_["latency_s"]:.1f} s' if not s_['censored'] else f'> {s_["latency_s"]:.0f} s'
        vals = (f'{V[0, key]:.1f}', f'{V[1, key]:.1f}/min', lat)
        for i in range(3):
            va_ = ax_mm(xs['vid'] + i * (vw + vg), vy, vw, vh)
            v_ = V[i].copy()
            if i == 2:  # latency of neurons never above their q95 in the video (censored) left blank
                v_[V[3] > 0] = np.nan
            bars(va_, v_, V.shape[1], hi=key)
            va_.annotate(vals[i], (0, key), xytext=(0.6, 0.7), textcoords='offset points', ha='left', va='bottom',
                         fontsize=4.2, color=C_N, annotation_clip=False,
                         bbox=dict(fc='white', ec='none', pad=0.25, alpha=0.85))
            txt(xs['vid'] + i * (vw + vg), vy + vh + 0.3, ('mean', 'bouts', 'latency')[i], fontsize=FS_S - 0.6,
                color=C_DARK)
        txt(xs['vid'], vy + vh + 2.2, f'd = 3 × {V.shape[1]}', fontsize=5.0, color='#a0a0a0')
        if ri == len(doms) - 1:
            txt(xs['vid'], vy + vh + 4.2, 'bouts, latency: c > pooled 95th pct', fontsize=4.4, color='#a0a0a0')
        assert V.shape[1] == WL
    out = OUT / 'fig_pipeline_v2f.png'
    fig.savefig(out, dpi=args.dpi)
    from PIL import Image
    im = Image.open(out)
    im.convert('RGB').resize((1600, round(im.height * 1600 / im.width)), Image.LANCZOS).save(
        OUT / 'fig_pipeline_v2f_preview.png')
    log(f'saved {out} ({im.width} x {im.height} px, {W:.0f} x {H:.0f} mm) + preview')
    # block-column crops for the page's step rows (a..d), cut at the gaps between the blocks
    px = im.width / W
    cuts = [0.0, xb - 2.0, xs['spatial'] - 0.25, xs['vid'] - 2.6, W]  # b|c just right of the 'SAE (Matryoshka)' label
    for i, lab in enumerate('abcd'):
        im.crop((int(cuts[i] * px) if i else 0, 0, int(cuts[i + 1] * px), im.height)).save(OUT / f'crop_{lab}.png')
    log(f'saved crop_a..crop_d.png (x cuts mm {[round(c, 1) for c in cuts]})')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('compute', 'readout', 'plot', 'all'))
    ap.add_argument('--domains', default='ants,mice,frogs')
    ap.add_argument('--dpi', type=int, default=600)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage in ('compute', 'all'):
        if not os.environ.get('SLURM_JOB_ID'):
            raise SystemExit('compute runs through Slurm (scripts/eci/fig_pipeline_v2.sh): GPU encoder + large reads')
        import torch
        dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', 8)))
        log(f'device {dev}')
        facts = {d: compute_domain(d, dev) for d in args.domains.split(',')}
        (OUT / 'facts.json').write_text(json.dumps(facts, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
    if args.stage in ('readout', 'all'):
        if not os.environ.get('SLURM_JOB_ID'):
            raise SystemExit('readout runs through Slurm (reads the stored codes of each example video)')
        ro = {d: readout_domain(d) for d in args.domains.split(',')}
        (OUT / 'readout.json').write_text(json.dumps(ro, indent=1))
    if args.stage in ('plot', 'all'):
        plot(args)


if __name__ == '__main__':
    main()
