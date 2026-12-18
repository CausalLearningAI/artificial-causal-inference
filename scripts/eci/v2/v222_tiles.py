"""ECI v2.22 measurement (prereg R11-R13 'measure'): crop share and hard-to-see tile share of the rendered top 1 s clips of
the v2 neurons with clips, before (v2.20 caches: frame-max ranking, whole frame) and after (v2.22 caches: mass ranking,
320 px crop kept only when every frame keeps >= 80% of its activation mass). Hard to see = hot area (cells >= 0.2 x tile
max, in tile px) < 100 px^2, as results/vision/eci_v221/interpretability.md (same 512 px frame geometry as v221_crop1s)."""
import glob, json, sys
import numpy as np
REPO = '/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference'
sys.path.insert(0, REPO); sys.path.insert(0, REPO + '/scripts/eci')
import build_explorer as BE
GEO = {'mice': ('v2f_mice_raw/v2tmp_PREDk16_s2901', 224), 'ants': ('v2f_ants_raw/v2tmp_PREDk16_s2903', 320)}
out = {}
for dom, (rel, tile) in GEO.items():
    for tag, root, rule in (('v220_before', 'eci_atlas_v220', False), ('v222_after', 'eci_atlas_v222', True)):
        hot, ncl, ncrop = [], 0, 0
        files = sorted(glob.glob(f'{REPO}/results/vision/{root}/res/{rel}/_cache/explorer/patch/x*.npz'))
        for f in files:
            z = np.load(f)
            if 'all__1s__top' not in z:
                continue
            M = z['all__1s__top'].astype(np.float32)
            for k in range(len(M) // 5):
                m = np.clip(M[k * 5:(k + 1) * 5], 0, None)
                if m.max() <= 0:
                    continue
                G = m.shape[1]; c = 512 / G; ncl += 1
                cr = 512
                if rule:
                    org = BE.crop_origin(m, 'fg448', 512, 512, 320)
                    if org is not None and BE.crop_share(m, 'fg448', 512, 512, org, 320) >= 0.8:
                        cr = 320; ncrop += 1
                for mm in m:
                    if mm.max() > 0:
                        hot.append(int((mm >= 0.2 * mm.max()).sum()) * (c * tile / cr) ** 2)
        h = np.array(hot)
        out[f'{dom}_{tag}'] = dict(neurons=len(files), clips=ncl, clips_cropped=ncrop, frames=len(h),
                                   hot_px2_median=float(np.median(h)), hard_lt100_share=float((h < 100).mean()))
        print(dom, tag, out[f'{dom}_{tag}'], flush=True)
json.dump(out, open(f'{REPO}/results/vision/eci_v222/tiles.json', 'w'), indent=1)
