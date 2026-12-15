"""
ECI v2.13 clip gallery: for each (domain, behaviour, dictionary, neuron) the top-K held-out peaks of the neuron's R1 readout
(v2.12t official readout = centred mean of the frame code over 5 frames = +-0.4 s at 5 fps), each rendered as a short clip
(animated GIF + MP4) with the neuron's per-patch heat map, an activation trace with a moving time marker, and the human
label state as a coloured border. Plus a contact sheet per neuron, gallery.json (precision vs base rate) per neuron, and a
per-domain index.html + precision.json covering every gallery rendered so far in that domain. POST HOC illustration; no
neuron selection here (the neuron list is an input).

Frames (same held-out sets as the v2.8 / v2.9 sheets, v28_sheets.table):
  mice = the 12 non-SG annotated pools (edge-excluded eval table, 5 fps; nose-nose = mutual | passive, nose-tail);
  ants = half B of v3 + v4 (v23_ants split; the A -> B direction #33 was picked in). Ant codes are read at 5 fps
         (<BEE>/ants/codes/<key>_max.npy, rows.parquet), labels are 1 fps: a 5 fps frame takes the label of the nearest
         labelled frame of its video if it is <= 2 frames (0.4 s) away, else "no label".
Frame code = max over the frame's mask-v5 tokens of the neuron's SAE code (the stored code); R1 is computed per contiguous
run of code rows (video change or frame-index jump restarts it), truncated at the run ends (v212_bench.pool 'mean5').
Peaks: candidate rows = held-out, labelled, not edge frames; order by R1 descending (ties -> earlier row); pass 1 at most one
peak per video; pass 2 (only if fewer than K) further peaks >= GAP s from every peak of the same video; R1 > 0 only.
Deterministic.
Gallery precision = fraction of the K peaks whose +-1 s window (+-5 frames at 5 fps) contains a human-labelled frame of the
target behaviour. Base rate = the same indicator averaged over ALL candidate rows (= the expected precision of clips centred
on uniformly random candidate frames; exact, no sampling). Also: label at the peak frame vs the frame prevalence.
Identity: per clip, max of the recomputed per-token map == stored frame code (fp16) on every clip frame that has a code row.

Neuron spec: BEH:KEY:J, comma-separated, e.g. nose_nose:PREDk16_s2903:471,nt:v1_s0:414. BEH in {nose_nose, nt} (mice) or
{groom_any} (ants). KEY = a v2 dictionary (PREDk16/8/32 -> v2.9 paths; PREDc/d/h/k/PRED26 -> v2.7; PRED/SMOOTH/RW/N0x/N0wc
-> v2.6; N0/W1/Wh/C1 -> v2.5; V_s10xx via the v2.1 store) or v1_s0 (mice only: maps by re-encoding the jpgs with v1's own
pipeline, v25_sheet.v1_maps; ants v1 has 1 fps codes only and is not supported). All v2 keys of one call must map to the same
version (one process patches one version's paths).
Inputs are staged to $LOCAL_DIR (parallel block copy) before reading; outputs are written there and copied once to
results/vision/eci_v213_clips/<dom>/<behaviour>/<KEY>_n<J>/.
usage (via Slurm: scripts/eci/v2/v213_clips.sh <same args>):
  v213_clips.py --dom mice --neurons nose_nose:PREDk16_s2903:471,nt:PREDk16_s2901:135 [--k 8] [--clip-s 3] [--gap-s 30]
  v213_clips.py --dom ants --neurons groom_any:PREDk_s2703:33
  v213_clips.py --dom mice --index-only          (rebuild index.html / precision.json from the galleries on disk)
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
import v28_sheets as SH  # noqa: E402

OUT = REPO / 'results/vision/eci_v213_clips'
BEEC = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes')
FIRST512 = BEEC / 'v2_12s/first512'
COLS = BEEC / 'v2_13/clips_cols'  # cached code columns (float32, aligned to the domain's code rows)
FPS = 5
NAME = {'nose_nose': 'nose-nose', 'nt': 'nose-tail', 'groom_any': 'grooming-to-focal',
        'Y2F': 'yellow grooms focal', 'B2F': 'blue grooms focal'}
OTHER = {'nose_nose': ['nt'], 'nt': ['nose_nose'], 'groom_any': ['Y2F', 'B2F']}
BEHS = {'mice': ('nose_nose', 'nt'), 'ants': ('groom_any',)}
VER_OF = {**{a: '29' for a in ('PREDk16', 'PREDk8', 'PREDk32')}, **{a: '27' for a in ('PREDc', 'PREDd', 'PREDh', 'PREDk', 'PRED26')},
          **{a: '26' for a in ('PRED', 'SMOOTH', 'RW', 'N0x', 'N0wc')}, **{a: '25' for a in ('N0', 'W1', 'Wh', 'C1')}}
SHORT = {'nose_nose': 'nose-nose', 'nt': 'nose-tail', 'Y2F': 'yellow', 'B2F': 'blue'}  # contact-sheet captions
COL = {1: '#22b14c', 0: '#555555', -1: '#bbbbbb'}  # border: target labelled / not labelled / no label for this frame
G = SH.G


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ---------------------------------------------------------------------------------------------- setup
def init(keys):
    vs = {VER_OF.get(k.split('_s')[0]) for k in keys if not k.startswith(('v1_', 'V_'))}
    if None in vs:
        raise SystemExit(f'unsupported dictionary in {keys} (known arms: {sorted(VER_OF)}, V, v1)')
    if len(vs) > 1:
        raise SystemExit(f'keys {keys} span versions {vs}: run one call per version')
    ver = vs.pop() if vs else '29'
    if ver == '25':  # v2.5 arms: the unpatched v25_train paths
        import v25_sheet as S
        import v24_top3 as T3
        G.update(S=S, T3=T3, EV=S.EV25, C=S.C, AN=S.AN, TR=S.TR, XS=S.XS, log=S.log)
    else:
        SH.init(ver)
    return ver


def stage(src, local, nthreads=16, bs=8 << 20):
    """parallel block copy of src into local/ (BeeGFS is slow per stream); first / last MB compared."""
    src = Path(os.path.realpath(src))
    dst = Path(local) / 'in' / src.name
    if dst.exists() and dst.stat().st_size == src.stat().st_size:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    sz = src.stat().st_size
    t0 = time.time()
    fi, fo = os.open(src, os.O_RDONLY), os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    os.ftruncate(fo, sz)

    def one(off):
        b = os.pread(fi, min(bs, sz - off), off)
        os.pwrite(fo, b, off)
    with ThreadPoolExecutor(nthreads) as ex:
        list(ex.map(one, range(0, sz, bs)))
    os.close(fi)
    os.close(fo)
    with open(src, 'rb') as a, open(dst, 'rb') as b:
        assert a.read(1 << 20) == b.read(1 << 20)
        a.seek(max(0, sz - (1 << 20)))
        b.seek(max(0, sz - (1 << 20)))
        assert a.read() == b.read()
    log(f'staged {src} ({sz / 1e9:.2f} GB) in {time.time() - t0:.0f}s')
    return dst


def starts_of(obs, k):
    """contiguous runs: a new run at every video change or frame-index jump."""
    br = np.r_[True, (obs[1:] != obs[:-1]) | (np.diff(k) != 1)]
    return np.r_[np.flatnonzero(br), len(obs)].astype(np.int64)


def r1_of(x, st):
    import v212_bench as VB
    return VB.pool(np.asarray(x, np.float32)[:, None], st, 'mean5')[:, 0]


# ---------------------------------------------------------------------------------------------- frame tables
def domain(dom):
    """-> D (code-row table: obs, ser, k, fi, T, run starts), lab {beh: int8 per D row (1 / 0 / -1 no label)}, cand (bool),
    pos_k {beh: {obs: sorted k of human-labelled frames}}, F (sheet table), code row space name."""
    S = G['S']
    F, ev, _ = SH.table(dom)
    if dom == 'mice':
        D = pd.DataFrame({'obs': F.obs.values.astype(str), 'k': F.k.values.astype(np.int64), 'fi': F.fi.values.astype(np.int64),
                          'T': F['T'].values.astype(np.int64)})
        D['ser'] = 'v1'
        held = np.zeros(len(F), bool)
        held[ev] = True
        lab, pos_k = {}, {}
        for b in ('nose_nose', 'nt'):
            y, v = F[f'y_{b}'].values.astype(bool), F[f'v_{b}'].values.astype(bool)
            lab[b] = np.where(v, y.astype(np.int8), -1).astype(np.int8)
            m = y & v
            pos_k[b] = {o: np.sort(g.values) for o, g in D.k[m].groupby(D.obs[m])}
        cand = held.copy()
        D.attrs['rows'] = 'mice edge-excluded eval table (v25_eval.mice_table), 5 fps'
        return D, lab, cand, pos_k, F
    TR = G['TR']
    Ra = pd.read_parquet(TR.BEE25 / 'ants' / 'codes' / 'rows.parquet')
    D = pd.DataFrame({'obs': Ra.obs.values.astype(str), 'k': Ra.k.values.astype(np.int64), 'fi': Ra.fi.values.astype(np.int64),
                      'T': Ra['T'].values.astype(np.int64), 'ser': Ra.series.values.astype(str)})
    Fo = F.obs.values.astype(str)
    half = dict(zip(Fo, F.half.values))
    lab = {b: np.full(len(D), -1, np.int8) for b in ('groom_any', 'Y2F', 'B2F')}
    pos_k = {b: {} for b in lab}
    dobs = D.obs.values
    dst = np.r_[np.flatnonzero(np.r_[True, dobs[1:] != dobs[:-1]]), len(D)]
    assert len(dst) - 1 == len(set(dobs)), 'ants code rows not contiguous per video'
    fst = np.r_[np.flatnonzero(np.r_[True, Fo[1:] != Fo[:-1]]), len(F)]
    frng = {Fo[a]: (a, b) for a, b in zip(fst[:-1], fst[1:])}
    for a, b in zip(dst[:-1], dst[1:]):
        o = dobs[a]
        if o not in frng:
            continue
        fa, fb = frng[o]
        k1 = F.k.values[fa:fb].astype(np.int64)
        assert (np.diff(k1) > 0).all()
        kk = D.k.values[a:b]
        i = np.clip(np.searchsorted(k1, kk), 1, len(k1) - 1)
        i = np.where(np.abs(k1[i - 1] - kk) <= np.abs(k1[i] - kk), i - 1, i)
        ok = np.abs(k1[i] - kk) <= 2
        for q in lab:
            y1 = F[f'y_{q}'].values[fa:fb].astype(bool)
            lab[q][a:b] = np.where(ok, y1[i].astype(np.int8), -1)
            pos_k[q][o] = k1[y1]
    edge = Ra.edge.values.astype(bool)
    cand = np.array([half.get(o) == 'B' for o in dobs]) & (lab['groom_any'] >= 0) & ~edge
    D.attrs['rows'] = f'ants 5 fps code rows {TR.BEE25 / "ants/codes/rows.parquet"}; labels 1 fps (nearest labelled frame <= 0.4 s)'
    return D, lab, cand, pos_k, F


def overlap(D, rows, pk, tol=FPS):
    """per row: a human-labelled frame of the behaviour within +-tol frames (same video)."""
    o, k = D.obs.values[rows], D.k.values[rows]
    out = np.zeros(len(rows), bool)
    for v in np.unique(o):
        m = o == v
        p = pk.get(v)
        if p is None or not len(p):
            continue
        i = np.searchsorted(p, k[m] - tol)
        out[m] = (i < len(p)) & (p[np.minimum(i, len(p) - 1)] <= k[m] + tol)
    return out


def raw_source(dom, key, js):
    TR = G['TR']
    if dom == 'ants':
        if key.startswith('v1_'):
            raise SystemExit('ants v1: only 1 fps codes exist; not supported')
        return TR.BEE25 / 'ants' / 'codes' / f'{key}_max.npy'
    if key.startswith('v1_'):
        return BEEC / 'v2_5/mice/cache' / f'{key}_raw.npy'
    if max(js) < 512 and (FIRST512 / f'{key}.npy').exists():
        return FIRST512 / f'{key}.npy'
    return G['C'].cache_paths(key)[0]


def pick_peaks(score, cand, D, K, gap):
    rows = np.flatnonzero(cand & (score > 0))
    o = rows[np.lexsort((rows, -score[rows].astype(np.float64)))]
    obs, k = D.obs.values, D.k.values
    got = []
    for p2 in (False, True):
        for r in o:
            if len(got) == K:
                break
            same = [g for g in got if obs[g] == obs[r]]
            if (not p2 and same) or r in got or any(abs(int(k[g]) - int(k[r])) < gap for g in same):
                continue
            got.append(int(r))
        if len(got) == K:
            break
    return got


# ---------------------------------------------------------------------------------------------- maps per clip
class V1Maps:
    """mice v1: maps on code rows (= F rows) by re-encoding the jpgs (v25_sheet.v1_maps)."""

    def __init__(self, F, rot):
        self.F, self.rot = F, rot

    def clip(self, rows, j):
        import torch
        from PIL import Image
        maps, fp, arow, rr = G['S'].v1_maps('mice', self.F, {int(r): {j} for r in rows}, torch.device('cpu'))
        jpg = {int(r): REPO / 'dataset' / fp[a] for r, a in zip(rr, arow)}
        out = {}
        for r in rows:
            img = np.asarray(Image.open(jpg[int(r)]).convert('RGB'))
            out[int(r)] = (np.ascontiguousarray(np.rot90(img, self.rot.get(str(self.F.obs.values[r]), 0))), maps[(int(r), j)])
        return out


def v2_clip_maps(enc, dom, ser, obs, f0, f1, T_, j, ks):
    """store frames f0..f1-1 of one video -> {fi: (G, G) map of neuron j}, store side S."""
    import torch
    TR, XS = G['TR'], G['XS']
    out = {}
    if enc.kind == 'v25':
        x, d, _, fic, (W, I) = enc.store.load_xd((ser, obs, f0, f1, T_), dev=torch.device('cpu'), keep=True)
        z = np.load(TR.STORE / dom / TR.VER / 'videos' / ser / obs / 'index.npz')
        Gs, Ss = int(z['G']), int(z['S'])
        with torch.no_grad():
            cc = enc.sae.encode(enc.norm(TR.feats_t(x, d, enc.arm, enc.alpha).float()), mode='threshold')[:, j].numpy()
        pos = W['pos'][I['c']]
        for f in range(f0, f1):
            m = np.zeros(Gs * Gs, np.float32)
            s = fic == f
            m[pos[s]] = cc[s]
            out[f] = m.reshape(Gs, Gs)
        return out, Ss
    from v21_freeze import feats_np
    T = XS.T
    Vd = T.Video(dom, ser, obs)
    Ss = int(np.load(T.STORE / dom / T.VER / 'videos' / ser / obs / 'index.npz')['S'])
    for f, k in zip(range(f0, f1), ks):
        i = int(np.flatnonzero(Vd.k == k)[0])
        W = Vd.window(i, i + 1)
        sel = ((W['flag'] & 1) > 0) & (W['fi'] == i)
        x, cd = feats_np(W['tok'], W['fi'], W['pos'], sel)
        with torch.no_grad():
            c = enc.sae.encode(enc.norm(torch.from_numpy(x + cd).float()), mode='threshold')[:, j].numpy()
        m = np.zeros(Vd.G * Vd.G, np.float32)
        m[W['pos'][sel]] = c
        out[f] = m.reshape(Vd.G, Vd.G)
    return out, Ss


def decode_clip(dom, ser, obs, ks, S, plans, rot):
    from src.eci.v2.video import decode
    v = plans[(ser, obs)]
    off = int(v.get('offset', 2))
    ks = list(map(int, ks))
    if all(b - a == 1 for a, b in zip(ks[:-1], ks[1:])):
        im = decode(v['path'], off + 6 * ks[0], len(ks), 6, S, v['hflip'], 30, threads=4)
    else:
        im = np.stack([decode(v['path'], off + 6 * k, 1, 6, S, v['hflip'], 30, threads=2)[0] for k in ks])
    return [np.ascontiguousarray(np.rot90(x, rot.get(obs, 0))) for x in im]


# ---------------------------------------------------------------------------------------------- rendering
def crop_box(m, H, frac):
    Gs = m.shape[0]
    q = int(np.argmax(m))
    pr, pc = q // Gs, q % Gs
    ps = H / Gs
    hw = frac * H / 2
    cy, cx = (pr + 0.5) * ps, (pc + 0.5) * ps
    return int(np.clip(cy - hw, 0, H - 2 * hw)), int(np.clip(cx - hw, 0, H - 2 * hw)), int(2 * hw), (pr, pc, ps)


def render_clip(frames, maps, labs, tr_t, tr_r1, tr_raw, tr_lab, t_cur, title, vmax, box, path_png_dir):
    """frames / maps / labs per clip frame -> list of RGB uint8 arrays (one per frame)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    y0, x0, s, (pr, pc, ps) = box
    fig = plt.figure(figsize=(6.4, 4.0), dpi=80)
    a1 = fig.add_axes([0.01, 0.27, 0.48, 0.62])
    a2 = fig.add_axes([0.51, 0.27, 0.48, 0.62])
    at = fig.add_axes([0.07, 0.05, 0.9, 0.17])
    out = []
    ymax = max(np.nanmax(tr_raw) if np.isfinite(tr_raw).any() else 0, np.nanmax(tr_r1) if np.isfinite(tr_r1).any() else 0, 1e-6) * 1.08
    for i, (img, m, lb) in enumerate(zip(frames, maps, labs)):
        for ax in (a1, a2, at):
            ax.cla()
        H, Wd = img.shape[:2]
        mm = np.ma.masked_less_equal(m, 0)
        for ax, lim in ((a1, (0, Wd, H, 0)), (a2, (x0, x0 + s, y0 + s, y0))):
            ax.imshow(img, extent=(0, Wd, H, 0))
            ax.imshow(mm, extent=(0, Wd, H, 0), cmap='inferno', alpha=0.45, interpolation='nearest', vmin=0, vmax=vmax)
            ax.set_xlim(lim[0], lim[1])
            ax.set_ylim(lim[2], lim[3])
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color(COL[int(lb)])
                sp.set_linewidth(5)
        a1.add_patch(Rectangle((x0, y0), s, s, fill=False, ec='white', lw=0.8, ls='--'))
        if m.max() > 0:
            q = int(np.argmax(m))
            Gs = m.shape[0]
            for ax in (a1, a2):
                ax.add_patch(Rectangle(((q % Gs) * H / Gs, (q // Gs) * H / Gs), H / Gs, H / Gs, fill=False, ec='cyan', lw=1.2))
        lbtxt = {1: 'LABELLED', 0: 'not labelled', -1: 'no label'}[int(lb)]
        fig.suptitle(f'{title}\nframe t = {tr_t[i] - t_cur:+.1f} s  |  code {m.max():.2f}  |  human: {lbtxt}', fontsize=8.5, y=0.995)
        # trace: labelled spans, raw code (thin), R1 (thick), time marker
        for t_, l_ in zip(tr_t, tr_lab):
            if l_ == 1:
                at.axvspan(t_ - 0.1, t_ + 0.1, color='#b9f0c4', lw=0)
        at.plot(tr_t, tr_raw, color='#999999', lw=0.9)
        at.plot(tr_t, tr_r1, color='#d9480f', lw=2.0)
        at.axvline(tr_t[i], color='#1c7ed6', lw=2)
        at.axvline(t_cur, color='k', lw=0.6, ls=':')
        at.set_xlim(tr_t[0] - 0.1, tr_t[-1] + 0.1)
        at.set_ylim(0, ymax)
        at.tick_params(labelsize=6.5, length=2)
        at.set_yticks([])
        at.text(0.002, 0.97, 'orange = R1 (5-frame mean), grey = frame code, green = labelled, blue = now', transform=at.transAxes,
                fontsize=6.2, va='top')
        fig.canvas.draw()
        out.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    return out


def write_media(frames, gif, mp4, slow):
    from PIL import Image
    import subprocess
    ff = shutil.which('ffmpeg')  # the crl env's build has libx264 (the ffmpeg611 decoder build does not)
    ims = [Image.fromarray(f).convert('P', palette=Image.ADAPTIVE, colors=128) for f in frames]
    ims[0].save(gif, save_all=True, append_images=ims[1:], duration=int(1000 / FPS * slow), loop=0, optimize=True)
    H, W = frames[0].shape[:2]
    H2, W2 = H - H % 2, W - W % 2
    cmd = [ff, '-nostdin', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W2}x{H2}', '-r', f'{FPS / slow:g}',
           '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23', str(mp4)]
    buf = b''.join(np.ascontiguousarray(f[:H2, :W2]).tobytes() for f in frames)
    p = subprocess.run(cmd, input=buf, capture_output=True)
    if p.returncode:
        raise RuntimeError(p.stderr.decode()[-400:])


def contact_sheet(path, tiles, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    n = len(tiles)
    nc = 4
    nr = max(1, (n + nc - 1) // nc)
    fig, axs = plt.subplots(nr, nc, figsize=(nc * 2.6, nr * 2.95 + 0.8), squeeze=False)
    for ax in axs.ravel():
        ax.axis('off')
    for i, t in enumerate(tiles):
        ax = axs[i // nc, i % nc]
        img, m, (y0, x0, s, (pr, pc, ps)) = t['img'], t['map'], t['box']
        H, Wd = img.shape[:2]
        ax.imshow(img, extent=(0, Wd, H, 0))
        ax.imshow(np.ma.masked_less_equal(m, 0), extent=(0, Wd, H, 0), cmap='inferno', alpha=0.45, interpolation='nearest', vmin=0,
                  vmax=max(float(m.max()), 1e-6))
        ax.add_patch(Rectangle((pc * ps, pr * ps), ps, ps, fill=False, ec='cyan', lw=1.3))
        ax.set_xlim(x0, x0 + s)
        ax.set_ylim(y0 + s, y0)
        ax.axis('on')
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color('#22b14c' if t['overlap'] else '#d62728')
            sp.set_linewidth(4)
        ax.set_title(t['caption'], fontsize=6.6, color='#1a7f1a' if t['overlap'] else '#c00000')
    fig.suptitle(title, fontsize=8.5, x=0.01, ha='left', y=0.995)
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - 0.95 / (nr * 2.95 + 0.8), bottom=0.01, hspace=0.35, wspace=0.05)
    fig.savefig(path, dpi=80)
    plt.close(fig)


def mmss(t):
    return f'{int(t // 60):02d}:{t % 60:04.1f}'


# ---------------------------------------------------------------------------------------------- index
def build_index(dom):
    root = OUT / dom
    gal = sorted(root.glob('*/*/gallery.json'))
    G_ = [json.loads(p.read_text()) for p in gal]
    G_.sort(key=lambda g: (g['behaviour'], g['key'], g['neuron']))
    prec = [{k: g[k] for k in ('behaviour', 'behaviour_name', 'key', 'neuron', 'K', 'n_overlap', 'precision', 'base_rate',
                               'peak_labelled', 'prevalence', 'n_candidate_frames', 'n_videos', 'readout', 'identity_max_abs_diff',
                               'created')} for g in G_]
    (root / 'precision.json').write_text(json.dumps(prec, indent=1, default=float))
    h = ['<!DOCTYPE html><html><head><meta charset="utf-8"><title>ECI v2.13 clip gallery - ' + dom + '</title>',
         '<style>body{font-family:sans-serif;margin:16px;background:#fafafa;color:#222}h2{margin-top:34px}'
         '.g{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:10px}'
         'figure{margin:0;background:#fff;border:1px solid #ddd;padding:6px}figure img{width:100%}'
         'figcaption{font-size:13px;line-height:1.35}.y{color:#1a7f1a;font-weight:bold}.n{color:#c00000;font-weight:bold}'
         'table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:3px 8px;font-size:14px}</style></head><body>',
         f'<h1>ECI v2.13 clip gallery: {dom}</h1>',
         '<p>For each neuron: the top held-out peaks of the R1 readout (centred mean of the frame code over 5 frames, &plusmn;0.4 s), '
         'at most one per video. Each clip is 3 s centred on the peak. Left = whole frame, right = zoom on the peak patch; heat = the '
         'neuron\'s activation per image patch (same colour scale over the clip), cyan box = strongest patch. Border: green = the '
         'target behaviour is human-labelled in this frame, dark grey = not labelled, light grey = no label for this frame. '
         '<b>Gallery precision</b> = share of the clips whose peak &plusmn;1 s overlaps a human bout of the target behaviour; '
         '<b>base rate</b> = the same share for clips centred on uniformly random held-out frames.</p>',
         '<table><tr><th>behaviour</th><th>dictionary</th><th>neuron</th><th>gallery precision</th><th>base rate</th>'
         '<th>peak frame labelled</th><th>frame prevalence</th></tr>']
    for g in G_:
        h.append(f'<tr><td>{g["behaviour_name"]}</td><td>{g["key"]}</td><td>#{g["neuron"]}</td><td>{g["n_overlap"]}/{g["K"]} = '
                 f'{g["precision"]:.2f}</td><td>{g["base_rate"]:.2f}</td><td>{g["peak_labelled"]}/{g["K"]}</td><td>{g["prevalence"]:.3f}</td></tr>')
    h.append('</table>')
    for g in G_:
        rel = Path(g['dir']).relative_to(root)
        h.append(f'<h2 id="{g["key"]}_n{g["neuron"]}">{g["behaviour_name"]} | {g["key"]} neuron #{g["neuron"]} | gallery precision '
                 f'{g["n_overlap"]}/{g["K"]} = {g["precision"]:.2f} vs base rate {g["base_rate"]:.2f}</h2>')
        h.append(f'<p>{g["held_out"]}; <a href="{rel}/contact_sheet.png">contact sheet</a></p><div class="g">')
        for c in g['clips']:
            ov = '<span class="y">overlaps a human bout</span>' if c['overlap'] else '<span class="n">no human bout within &plusmn;1 s</span>'
            oth = ', '.join(f'{NAME.get(b, b)} {"yes" if v == 1 else ("no" if v == 0 else "n/a")}' for b, v in c['other_at_peak'].items())
            h.append(f'<figure><img src="{rel}/{c["gif"]}" loading="lazy"><figcaption>#{c["rank"]} neuron #{g["neuron"]} ({g["key"]}), '
                     f'{g["behaviour_name"]} | video {c["obs"]} at {mmss(c["time_s"])} | R1 {c["r1"]:.2f} (frame code {c["code"]:.2f}) | {ov}'
                     f'{" | at peak: " + oth if oth else ""} | <a href="{rel}/{c["mp4"]}">mp4</a></figcaption></figure>')
        h.append('</div>')
    h.append('</body></html>')
    (root / 'index.html').write_text('\n'.join(h))
    log(f'index -> {root / "index.html"} ({len(G_)} galleries)')


# ---------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dom', required=True, choices=('mice', 'ants'))
    ap.add_argument('--neurons', default='', help='BEH:KEY:J,...')
    ap.add_argument('--k', type=int, default=8)
    ap.add_argument('--clip-s', type=float, default=3.0)
    ap.add_argument('--gap-s', type=float, default=30.0)
    ap.add_argument('--slow', type=float, default=1.0, help='playback slow-down (1 = real time)')
    ap.add_argument('--crop', type=float, default=0.5, help='zoom panel side as a fraction of the frame side')
    ap.add_argument('--index-only', action='store_true')
    a = ap.parse_args()
    dom = a.dom
    if a.index_only:
        build_index(dom)
        return
    specs = []
    for s in a.neurons.split(','):
        b, key, j = s.split(':')
        if b not in BEHS[dom]:
            raise SystemExit(f'behaviour {b} not in {BEHS[dom]} for {dom}')
        specs.append((b, key, int(j)))
    ver = init([k for _, k, _ in specs])
    import torch
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', 8)))
    local = Path(os.environ.get('LOCAL_DIR', '/tmp')) / f'v213_clips_{dom}'
    local.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    D, lab, cand, pos_k, F = domain(dom)
    st = starts_of(D.obs.values, D.k.values)
    log(f'{dom} (paths v{ver}): {len(D):,} code rows, {len(st) - 1} contiguous runs, {int(cand.sum()):,} candidate held-out rows in '
        f'{len(set(D.obs.values[cand]))} videos ({time.time() - t0:.0f}s)')
    plans = G['XS'].plans_of(dom)
    rot = {}
    if dom == 'mice':
        from src.eci.foreground import ODOR_ROT90
        oc = pd.read_csv(REPO / 'dataset/mice/v1/eci/odor_corner.csv').set_index('observation_id')['odor_corner']
        rot = {o: int(ODOR_ROT90[oc[o]]) for o in set(D.obs.values)}
    byk = {}
    for key in dict.fromkeys(k for _, k, _ in specs):
        js = sorted({j for _, k, j in specs if k == key})
        src = raw_source(dom, key, js)
        cp = {j: COLS / dom / f'{key}_n{j}.npy' for j in js}
        need = [j for j in js if not cp[j].exists()]
        if need:  # stage the code matrix once, keep the needed columns (a few MB) on BeeGFS for fast re-runs
            p = stage(src, local)
            R = G['T3'].cols_chunked(p, need)
            os.remove(p)
            COLS.joinpath(dom).mkdir(parents=True, exist_ok=True)
            for i, j in enumerate(need):
                np.save(cp[j], R[:, i])
        cols = {j: np.load(cp[j]) for j in js}
        assert all(len(c) == len(D) for c in cols.values()), (src, len(D))
        byk[key] = (src, cols)
    half = int(round(a.clip_s * FPS)) // 2
    gap = int(round(a.gap_s * FPS))
    rowmap = {(o, int(f)): i for i, (o, f) in enumerate(zip(D.obs.values, D.fi.values))}
    L = G['TR'].L
    done = []
    for b, key, j in specs:
        t1 = time.time()
        src, cols = byk[key]
        raw = cols[j]
        r1 = r1_of(raw, st)
        peaks = pick_peaks(r1, cand, D, a.k, gap)
        crow = np.flatnonzero(cand)
        ov_all = overlap(D, crow, pos_k[b])
        base = float(ov_all.mean())
        prev = float((lab[b][crow] == 1).mean())
        ov_pk = overlap(D, np.array(peaks, np.int64), pos_k[b]) if peaks else np.zeros(0, bool)
        bname = NAME[b]
        od_rel = Path(dom) / bname / f'{key}_n{j}'
        od = local / 'out' / od_rel
        od.mkdir(parents=True, exist_ok=True)
        enc = None if key.startswith('v1_') else SH.Enc(dom, key)
        v1m = V1Maps(F, rot) if key.startswith('v1_') else None
        clips, tiles, idm = [], [], 0.0
        for n_, r in enumerate(peaks):
            obs, ser, fp_, T_ = D.obs.values[r], D.ser.values[r], int(D.fi.values[r]), int(D['T'].values[r])
            if v1m is None:
                f0, f1 = max(L, fp_ - half), min(T_ - L, fp_ + half + 1)
                fis = list(range(f0, f1))
            else:  # v1: code rows of the same contiguous run only (maps need the jpgs of eval rows)
                ri = np.searchsorted(st, r, side='right') - 1
                fis = [int(D.fi.values[q]) for q in range(max(st[ri], r - half), min(st[ri + 1], r + half + 1))]
            zk = np.load(G['TR'].STORE / dom / G['TR'].VER / 'videos' / ser / obs / 'index.npz')['k'] if v1m is None else None
            rows = [rowmap.get((obs, f), -1) for f in fis]
            ks = [int(zk[f]) for f in fis] if v1m is None else [int(D.k.values[q]) for q in rows]
            if v1m is None:
                mp, Ss = v2_clip_maps(enc, dom, ser, obs, fis[0], fis[-1] + 1, T_, j, ks)
                frames = decode_clip(dom, ser, obs, ks, Ss, plans, rot)
                maps = [mp[f] for f in fis]
            else:
                got = v1m.clip(rows, j)
                frames, maps = [got[q][0] for q in rows], [got[q][1] for q in rows]
            # identity: recomputed frame max vs stored code, every clip frame with a code row
            d_ = [abs(float(np.float16(max(float(m.max()), 0.0))) - float(np.float16(raw[q]))) for m, q in zip(maps, rows) if q >= 0]
            idm = max([idm] + d_)
            labs = [int(lab[b][q]) if q >= 0 else -1 for q in rows]
            tr_t = np.array(ks, float) / FPS
            tr_r1 = np.array([r1[q] if q >= 0 else np.nan for q in rows], float)
            tr_raw = np.array([float(m.max()) for m in maps])
            ic = fis.index(fp_)
            vmax = max(max(float(m.max()) for m in maps), 1e-6)
            box = crop_box(maps[ic], frames[ic].shape[0], a.crop)
            t_pk = int(D.k.values[r]) / FPS
            title = f'{dom} | {bname} | {key} neuron #{j} | peak #{n_ + 1}: {obs} {mmss(t_pk)}, R1 {r1[r]:.2f}'
            ims = render_clip(frames, maps, labs, tr_t, tr_r1, tr_raw, labs, t_pk, title, vmax, box, od)
            gif, mp4 = f'clip{n_ + 1:02d}.gif', f'clip{n_ + 1:02d}.mp4'
            write_media(ims, od / gif, od / mp4, a.slow)
            from PIL import Image
            Image.fromarray(ims[ic]).save(od / f'clip{n_ + 1:02d}_peak.png')
            oth = {q: int(lab[q][r]) for q in OTHER[b]}
            clips.append({'rank': n_ + 1, 'row': int(r), 'obs': obs, 'series': ser, 'k': int(D.k.values[r]), 'time_s': t_pk,
                          'r1': float(r1[r]), 'code': float(raw[r]), 'label_at_peak': int(lab[b][r]), 'overlap': bool(ov_pk[n_]),
                          'other_at_peak': oth, 'n_frames': len(fis), 'frames_with_label': int(sum(x >= 0 for x in labs)),
                          'frames_labelled': int(sum(x == 1 for x in labs)), 'gif': gif, 'mp4': mp4,
                          'gif_mb': (od / gif).stat().st_size / 1e6, 'identity_max_abs_diff': max(d_ or [0.0])})
            cap = (f'#{n_ + 1} {obs} {mmss(t_pk)} R1 {r1[r]:.2f}\n{"bout within 1 s" if ov_pk[n_] else "NO bout within 1 s"}'
                   + ''.join(f' | {SHORT[q]} {"y" if v == 1 else "n"}' for q, v in oth.items()))
            tiles.append({'img': frames[ic], 'map': maps[ic], 'box': box, 'overlap': bool(ov_pk[n_]), 'caption': cap})
        prec = float(ov_pk.mean()) if len(peaks) else float('nan')
        title = (f'{dom} | {bname} | {key} neuron #{j} | top-{len(peaks)} held-out peaks of R1 (5-frame mean), 1 per video | '
                 f'gallery precision {int(ov_pk.sum())}/{len(peaks)} = {prec:.2f} vs base rate {base:.2f}\n'
                 'green border = a human bout of the behaviour within +-1 s of the peak; heat = per-patch activation, cyan = max patch')
        contact_sheet(od / 'contact_sheet.png', tiles, title)
        held = ('held-out mice: the 12 non-SG annotated pools' if dom == 'mice' else 'held-out ants: half B of v3 + v4 (selection was on half A)')
        res = {'dom': dom, 'behaviour': b, 'behaviour_name': bname, 'key': key, 'neuron': j, 'K': len(peaks), 'K_requested': a.k,
               'n_overlap': int(ov_pk.sum()), 'precision': prec, 'base_rate': base,
               'peak_labelled': int(sum(c['label_at_peak'] == 1 for c in clips)), 'prevalence': prev,
               'n_candidate_frames': int(len(crow)), 'n_videos': len(set(D.obs.values[crow])), 'held_out': held,
               'readout': 'R1 = centred mean of the stored frame code over 5 frames per contiguous run (v212_bench.pool mean5)',
               'peak_rule': f'R1 desc (ties earlier row), R1 > 0, pass 1 one per video, pass 2 >= {a.gap_s:g} s apart within a video',
               'overlap_rule': f'human-labelled frame of {bname} within +-{FPS} frames (1 s) of the peak; base rate = same over all candidate frames',
               'clip_s': a.clip_s, 'raw_codes': str(src), 'code_rows': D.attrs['rows'], 'paths_version': ver,
               'identity_max_abs_diff': idm, 'clips': clips, 'dir': str(OUT / od_rel), 'runtime_s': time.time() - t1,
               'created': time.strftime('%Y-%m-%d %H:%M')}
        (od / 'gallery.json').write_text(json.dumps(res, indent=1, default=float))
        dest = OUT / od_rel
        if dest.exists():
            shutil.rmtree(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(od, dest)
        shutil.rmtree(od)
        done.append(res)
        log(f'{bname} {key} #{j}: precision {int(ov_pk.sum())}/{len(peaks)} = {prec:.2f}, base rate {base:.3f}, peak labelled '
            f'{res["peak_labelled"]}/{len(peaks)} (prevalence {prev:.3f}), identity {idm:.4g}, GIF max '
            f'{max([c["gif_mb"] for c in clips] or [0]):.2f} MB ({time.time() - t1:.0f}s) -> {dest}')
    build_index(dom)
    shutil.rmtree(local, ignore_errors=True)
    log(f'done {len(done)} galleries ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
