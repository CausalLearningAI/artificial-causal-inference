"""
ECI v2.20 M2 rendered visibility + the crop honesty check (scripts/eci/v2/v220_prereg.md section 4), on the frozen-v2 clip
heat maps of the v2.20 build (merged per-token maps, <res>/_cache/explorer/patch/x<j>.npz; the same maps the page renders).
  hot area of a tile = cells >= 0.2 x the tile's map max, in rendered tile pixels; hard-to-see tile := < 100 px^2.
  before = the published geometry (whole frame: mice 224 px tile, ants 320 px tile); after = the context crop (mice 192 px
  of the 512 px frame shown at 224 px; ants 320 px of the 512 px frame at 320 px; amendment A1: frame clips only).
  honesty: every frame of every rendered top clip (frame and 1 s) has its max patch inside the clip's crop square.
  python v220_render_check.py  -> results/vision/eci_v220/render_check.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'scripts/eci'))
sys.path.insert(0, str(REPO))
B = REPO / 'results/vision/eci_atlas_v220/res'
GEO = {'mice': ('v2f_mice_raw/v2tmp_PREDk16_s2901', 224, 192, 224), 'ants': ('v2f_ants_raw/v2tmp_PREDk16_s2903', 320, 320, 320)}
# amendment A1 (v220_prereg.md): the crop applies to the 'frame' clips only; 1 s clips stay whole-frame as published
CROPPED = ('frame',)
LEN = {'frame': 1, '1s': 5}
KR = 8


def main():
    import build_explorer as BE
    from src.eci.viz import frame_box
    out = {}
    for dom, (rel, tile0, crop, tile1) in GEO.items():
        W = B / rel / '_cache/explorer'
        picks = json.loads((W / 'picks.json').read_text())
        fp = picks['frame_path']
        r0 = next(iter(fp))
        Wf, Hf = Image.open(REPO / 'dataset' / fp[r0]).size
        bx, by, bc = frame_box('fg448', Wf, Hf)
        before, after = [], []
        inside, tot = {L: 0 for L in LEN}, {L: 0 for L in LEN}
        for j, n in picks['by_key']['max'].items():
            f = W / 'patch' / f'x{int(j):04d}.npz'
            if not f.exists():
                continue
            z = np.load(f)
            for L, w in LEN.items():
                M = z[f'all__{L}__top'].astype(np.float32)
                ncl = min(len(M) // w, KR)
                for k in range(ncl):
                    m = M[k * w:(k + 1) * w]
                    org = BE.crop_origin(m, 'fg448', Wf, Hf, crop)
                    G = m.shape[1]
                    for t in range(w):
                        mm = np.clip(m[t], 0, None)
                        if mm.max() <= 0:
                            continue
                        if L == 'frame':
                            nh = int((mm >= 0.2 * mm.max()).sum())
                            before.append(nh * ((bc / G) * (tile0 / max(Wf, Hf))) ** 2)
                            after.append(nh * ((bc / G) * (tile1 / crop)) ** 2)
                        if org is not None and L in CROPPED:
                            iy, ix = np.unravel_index(int(np.argmax(mm)), mm.shape)
                            cx, cy = bx + (ix + 0.5) * bc / G, by + (iy + 0.5) * bc / G
                            tot[L] += 1
                            inside[L] += (org[0] <= cx <= org[0] + crop) and (org[1] <= cy <= org[1] + crop)
        b, a = np.array(before), np.array(after)
        out[dom] = {'frame_px': [Wf, Hf], 'frame_box': [bx, by, bc], 'grid': int(G), 'n_tiles': int(len(b)),
                    'hot_area_px2_median_before': float(np.median(b)), 'hot_area_px2_median_after': float(np.median(a)),
                    'hard_to_see_share_before (<100 px2)': float((b < 100).mean()),
                    'hard_to_see_share_after (<100 px2)': float((a < 100).mean()),
                    'honesty_max_patch_inside_crop': {L: f'{inside[L]}/{tot[L]}' for L in LEN}}
        print(dom, json.dumps(out[dom]), flush=True)
    (REPO / 'results/vision/eci_v220/render_check.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
