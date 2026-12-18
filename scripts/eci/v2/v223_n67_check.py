"""ECI v2.23 check of the mice v2 neuron #67 maps (PI: 'its heat sits on the bottom of all mice'): where are its active
tokens on its top clips, in the turned frame (odour corner at the top right), WITHOUT the page code: the stored per-token
heat (v2f_heat.py, eci_atlas_v222 patch cache) on the raw frame turned by the odour corner (ODOR_ROT90).
  dark share: share of active token cells whose 8x8 px block is dark (mean grey < 80: black fur on white bedding), with
              the active cells shifted by (dy, dx) token rows / cols; a coordinate bug shows as a peak away from (0, 0)
  frame-max vs mass ranking: active tokens per top frame of the v2.20 (frame max) and v2.22 (activation mass) caches
  arena: share of the mean code per cell (103,680 sampled frames) in each quarter of the turned frame
-> results/vision/eci_v223_page/n67_check.json, n67_top4_raw_vs_turned.png
  python scripts/eci/v2/v223_n67_check.py"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from src.eci.foreground import ODOR_ROT90, rotate_image  # noqa: E402

J = 67
REL = 'res/v2f_mice_raw/v2tmp_PREDk16_s2901/_cache/explorer'
W = REPO / 'results/vision/eci_atlas_v222' / REL
W20 = REPO / 'results/vision/eci_atlas_v220' / REL
OUT = REPO / 'results/vision/eci_v223_page'
DS = REPO / 'dataset'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    z = np.load(W / 'patch' / f'x{J:04d}.npz')
    p = json.loads((W / 'picks.json').read_text())
    oc = pd.read_csv(DS / 'mice/v1/eci/odor_corner.csv').set_index('observation_id')['odor_corner']
    sh, n, rows = {}, 0, []
    ims = []
    for L, w in (('frame', 1), ('1s', 5)):
        clips = p['by_key']['max'][str(J)]['clips']['all'][L]['top'][:8]
        M = z[f'all__{L}__top'].astype(np.float32)
        for k, c in enumerate(clips):
            for t, r in enumerate(c['rows']):
                im = Image.open(DS / p['frame_path'][str(r)]).convert('RGB')
                tu = rotate_image(im, ODOR_ROT90[oc[c['obs']]])
                g = np.asarray(tu.convert('L'), np.float32)
                dark = g.reshape(64, 8, 64, 8).mean((1, 3)) < 80
                m = M[k * w + t]
                a = m > 0
                if not a.any():
                    continue
                n += 1
                ys, xs = np.nonzero(a)
                rows.append({'L': L, 'clip': k, 'obs': c['obs'], 'corner': oc[c['obs']], 'tokens': int(a.sum()),
                             'peak_row_col': [int(v) for v in np.unravel_index(m.argmax(), m.shape)],
                             'rows': [int(ys.min()), int(ys.max())], 'cols': [int(xs.min()), int(xs.max())]})
                for dy in range(-3, 4):
                    for dx in range(-3, 4):
                        sh.setdefault((dy, dx), []).append(float(dark[np.roll(np.roll(a, dy, 0), dx, 1)].mean()))
                if L == 'frame' and k < 4:
                    for base, lab in ((im, 'raw (as stored on disk)'), (tu, 'turned (odour corner top right)')):
                        b = base.copy()
                        d = ImageDraw.Draw(b)
                        for y, x in zip(ys, xs):
                            v = m[y, x] / m.max()
                            d.rectangle([x * 8, y * 8, x * 8 + 7, y * 8 + 7], outline=(255, int(255 * (1 - v)), 0))
                        d.text((4, 4), f'#{J} {lab} {c["obs"]} corner {oc[c["obs"]]}', fill=(255, 255, 0))
                        ims.append(b)
    G = Image.new('RGB', (1024, 512 * len(ims) // 2))
    for i, b in enumerate(ims):
        G.paste(b, ((i % 2) * 512, (i // 2) * 512))
    G.resize((512, 256 * len(ims) // 2)).save(OUT / f'n{J}_top4_raw_vs_turned.png')
    dsh = {f'{dy},{dx}': round(float(np.mean(v)), 3) for (dy, dx), v in sh.items()}
    best = max(dsh, key=dsh.get)
    tok = {}
    for tag, root in (('v220_frame_max_ranking', W20), ('v222_mass_ranking', W)):
        M = np.load(root / 'patch' / f'x{J:04d}.npz')['all__frame__top'].astype(np.float32)
        tok[tag] = [int((m > 0).sum()) for m in M]
    A = np.load(W / 'arena.npz')
    a = A['act'][:, J].reshape(int(A['grid']), -1)
    h = a.shape[0] // 2
    q = {'top_right': a[:h, h:].sum(), 'top_left': a[:h, :h].sum(), 'bottom_right': a[h:, h:].sum(), 'bottom_left': a[h:, :h].sum()}
    tot = sum(q.values())
    out = {'neuron': J, 'frames_checked': n, 'frames': rows,
           'dark_share_by_shift_dy_dx (dy > 0 moves the active cells down)': dsh, 'dark_share_best_shift': best,
           'active_tokens_per_top_frame': tok,
           'arena_quarter_share': {k: round(float(v / tot), 3) for k, v in q.items()},
           'arena_argmax_row_col': [int(v) for v in np.unravel_index(a.argmax(), a.shape)], 'arena_note': str(A['note'])}
    (OUT / f'n{J}_check.json').write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != 'frames'}, indent=1))


if __name__ == '__main__':
    main()
