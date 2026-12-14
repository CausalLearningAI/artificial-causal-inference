"""
ECI v2.12d (discoveries): top-frame sheets for FROGS neurons (juveniles 'frogs', tadpoles 44-48 'tadpoles') of a v2.10
frogs dictionary, in the v2.8 sheet layout (scripts/eci/v2/v28_sheets.py: 12 tiles, frame + per-token heat map, cyan box
= max token, top frames picked by v28_sheets.pick_top: 1 per video first, then up to 2, never < 2 s apart, code > 0).

v28_sheets covers mice / ants only (annotated held-out frames, v2.5+ token path); frogs have no labels, so here:
  frames   ALL layout frames of the domain (NES codes, scripts/eci/v2/v212d_frogs_codes.py), tadpoles minus the r4 QC
           exclusion; the pool can be restricted to one group (--group FoxP1 ...) or split per arm (--per-arm: 6 top
           frames from each arm of the contrast, e.g. WT and FoxP1, side by side).
  maps     the dictionary's own input path (PREDk16: x_t = the M_t tokens of the frame, v210_bench.x_only), through
           sae.encode(mode='threshold'); identity per tile: max of the map == the stored frame code (fp16).
  images   decoded from the source video exactly as the store saw it (configs/eci_v2/frogs.json): juveniles = whole frame
           at S 800 with the lab hflip (mutant side -> the frog's RIGHT; experiment.csv hflip); tadpoles = the 96-px
           blob-track crop (src.eci.v2.pipeline boxes_of / crop_np) resized to S 384.
Caption: video (group), time mm:ss of the 5 fps index, raw code. Header: dictionary, neuron, Matryoshka level, firing
rate over all frames, share of each arm's frames with code > 0.
  python v212d_frog_sheets.py --dom frogs --key PREDk16_s3001 --neurons 12,345 [--per-arm WT,FoxP1] [--name ...]
Outputs: results/vision/eci_v212d/sheets/<dom>/<name>/n<j>.png + sheets.json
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
sys.path.insert(0, str(HERE))
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
import v28_sheets as S28  # noqa: E402  (pick_top, read_rows, level_of, NTOP / PER_VID / GAP)

BEEN = Path(os.environ.get('V212D_BEEN', '/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_nes'))  # staged jobs: /localhome copy
SAE_DIR = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_10/frogs/sae')
OUT = REPO / 'results/vision/eci_v212d/sheets'
SER = {'frogs': 'juv', 'tadpoles': 'tad'}
LAY = {'frogs': REPO / 'dataset/frogs/eci', 'tadpoles': REPO / 'dataset/frogs/eci_tadpole_r4'}
CROP = {'frogs': 0.45, 'tadpoles': 1.0}
QC = REPO / 'results/vision/eci_rollout_r4/frogs_tadpole/qc.json'


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def series_cfg(ser):
    c = json.loads((REPO / 'configs/eci_v2/frogs.json').read_text())
    return next(s for s in c['series'] if s['name'] == ser)


class Frames:
    def __init__(self, dom, key):
        import torch
        import v21_train as T
        from src.eci.v2 import sae as SA
        self.T, self.dom, self.ser = T, dom, SER[dom]
        self.cfg = series_cfg(self.ser)
        self.plan = {v['obs']: v for v in json.loads((REPO / self.cfg['plan']).read_text())['videos']}
        self.sae, self.norm = SA.load(SAE_DIR / key / 'sae_theta.pt', torch.device('cpu'))
        self.prefixes = tuple(int(p) for p in self.sae.prefixes)
        self._loc = {}

    def map(self, obs, k, j):
        import torch
        V = self.T.Video('frogs', self.ser, obs)
        i = int(np.flatnonzero(V.k == k)[0])
        W = V.window(i, i + 1)
        c = np.flatnonzero(((W['flag'] & 1) > 0) & (W['fi'] >= W['i0']) & (W['fi'] < W['i1']))
        m = np.zeros(V.G * V.G, np.float32)
        if len(c):
            x = torch.from_numpy(W['tok'][c]).float()  # = v210_bench.x_only (the codes job's input rows)
            with torch.no_grad():
                cc = self.sae.encode(self.norm(x), mode='threshold')[:, j].numpy()
            m[W['pos'][c]] = cc
        return m.reshape(V.G, V.G)

    def image(self, obs, k):
        from src.eci.v2.video import decode
        from src.eci.v2.pipeline import decode_native, boxes_of, crop_np
        v, c = self.plan[obs], self.cfg
        s0 = int(v.get('offset', c['offset'])) + c['step'] * int(k)
        if c.get('geometry', 'frame') == 'crop':
            fr = decode_native(v['path'], s0, 1, c['step'], v['w'], v['h'], c['fps'], threads=2)[0]
            if obs not in self._loc:
                L = np.load(Path(c['crop']['locate']) / f'{obs}.npz')
                self._loc[obs] = boxes_of(L['sx'], L['sy'], c['crop']['side'])
            x0, y0 = self._loc[obs]
            cr = crop_np(fr, int(x0[k]), int(y0[k]), c['crop']['side'])
            from PIL import Image
            return np.asarray(Image.fromarray(np.ascontiguousarray(cr)).resize((c['S'], c['S']), Image.BICUBIC))
        return decode(v['path'], s0, 1, c['step'], c['S'], v['hflip'], c['fps'], threads=2)[0]


def render(path, fr, tiles_in, j, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig, axs = plt.subplots(3, 4, figsize=(4 * 2.5, 3 * 2.85 + 1.45))
    for ax in axs.ravel():
        ax.axis('off')
    tiles = []
    for n_, (obs, grp, k, code) in enumerate(tiles_in):
        ax = axs[n_ // 4, n_ % 4]
        m = fr.map(obs, k, j)
        img = fr.image(obs, k)
        H, Wd = img.shape[:2]
        Gs = m.shape[0]
        q = int(np.argmax(m))
        pr, pc = q // Gs, q % Gs
        ps = H / Gs
        hw = CROP[fr.dom] * H / 2
        cy, cx = (pr + 0.5) * ps, (pc + 0.5) * ps
        y0, x0 = int(np.clip(cy - hw, 0, H - 2 * hw)), int(np.clip(cx - hw, 0, Wd - 2 * hw))
        ax.imshow(img, extent=(0, Wd, H, 0))
        ax.imshow(np.ma.masked_less_equal(m, 0), extent=(0, Wd, H, 0), cmap='inferno', alpha=0.45, interpolation='nearest',
                  vmin=0, vmax=max(float(m.max()), 1e-6))
        ax.add_patch(Rectangle((pc * ps, pr * ps), ps, ps, fill=False, ec='cyan', lw=1.4))
        ax.set_xlim(x0, x0 + 2 * hw)
        ax.set_ylim(y0 + 2 * hw, y0)
        t = k / 5.0
        ax.set_title(f'#{n_ + 1} {obs} ({grp}) {int(t // 60):02d}:{t % 60:04.1f}  code {code:.2f}', fontsize=6.4)
        c16 = float(np.float16(code))
        tiles.append({'obs': obs, 'group': grp, 'k': int(k), 'time_s': t, 'code': c16, 'map_max': float(m.max()),
                      'peak_token_rc': [int(pr), int(pc)], 'identity_abs_diff': abs(float(np.float16(m.max())) - c16)})
    fig.suptitle(title, fontsize=8.2, x=0.01, ha='left', y=0.995)
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - 1.5 / (3 * 2.85 + 1.45), bottom=0.01, hspace=0.32, wspace=0.04)
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return tiles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dom', required=True, choices=tuple(SER))
    ap.add_argument('--key', required=True)
    ap.add_argument('--neurons', required=True)
    ap.add_argument('--per-arm', default='', help='two groups, e.g. WT,FoxP1: 6 top frames from each (first 2 rows / last)')
    ap.add_argument('--name', default='')
    a = ap.parse_args()
    import torch
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', 8)))
    js = sorted({int(x) for x in a.neurons.split(',') if x})
    name = a.name or f'v212d_{a.key}'
    od = OUT / a.dom / name
    od.mkdir(parents=True, exist_ok=True)
    A = pd.read_csv(LAY[a.dom] / 'annotations.csv', usecols=['observation_id', 'frame_idx'])
    E = pd.read_csv(LAY[a.dom] / 'experiment.csv').set_index('observation_id')
    obs, fi = A.observation_id.values, A.frame_idx.values
    grp = E['group'].reindex(obs).values
    ok = np.ones(len(A), bool)
    if a.dom == 'tadpoles':
        ok &= ~np.isin(obs, json.loads(QC.read_text())['excluded'])
    rows_all = np.flatnonzero(ok)
    cdir = BEEN / a.dom / 'nes_codes' / f'v2tmp_{a.key}'
    t0 = time.time()
    X = S28.read_rows(cdir / 'codes_max.npy', np.arange(len(A)), js).astype(np.float32)
    log(f'{a.dom} {a.key}: {len(A):,} frames x {len(js)} neurons read in {time.time() - t0:.0f}s')
    fr = Frames(a.dom, a.key)
    arms = a.per_arm.split(',') if a.per_arm else []
    out = {'dom': a.dom, 'key': a.key, 'codes': str(cdir), 'per_arm': arms, 'neurons': {}}
    for q, j in enumerate(js):
        code = X[:, q]
        if arms:
            picks = []
            for g in arms:
                S28.NTOP = 6
                picks += S28.pick_top(code, rows_all[grp[rows_all] == g], obs, fi)
            S28.NTOP = 12
        else:
            picks = S28.pick_top(code, rows_all, obs, fi)
        lv, lo, hi = S28.level_of(fr.prefixes, j)
        fire = {g: float((code[rows_all[grp[rows_all] == g]] > 0).mean()) for g in sorted(set(grp[rows_all]))}
        title = (f'frogs {a.dom} | {a.key} | neuron #{j} (level {lv}: {lo}-{hi - 1}) | firing rate all frames '
                 f'{(code[rows_all] > 0).mean():.2%} | by group: ' + ', '.join(f'{g} {v:.1%}' for g, v in fire.items()) +
                 ('' if not arms else f'\nrows 1-2 (tiles 1-6): top {arms[0]} frames; tiles 7-12: top {arms[1]} frames'))
        tl = render(od / f'n{j}.png', fr, [(str(obs[r]), str(grp[r]), int(fi[r]), float(code[r])) for r in picks], j, title)
        mx = max([t['identity_abs_diff'] for t in tl] or [0.0])
        out['neurons'][str(j)] = {'level': lv, 'fire_all': float((code[rows_all] > 0).mean()), 'fire_by_group': fire,
                                  'tiles': tl, 'identity_max_abs_diff': mx}
        log(f'n{j}: {len(tl)} tiles, identity max |diff| {mx:.4g}')
    (od / 'sheets.json').write_text(json.dumps(out, indent=1))
    log(f'done -> {od}')


if __name__ == '__main__':
    main()
