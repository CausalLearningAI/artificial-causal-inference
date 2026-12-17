"""ECI v2.22 R10: token coverage of the frozen-v2 neurons = median number of active tokens (code > 0) in a frame where the
neuron fires, over EVERY frame of the domain (the v2.22 mass pass, <BEE>/<dom>/nact.npy). -> results/vision/eci_v222/tokcov.json
  python v222_tokcov.py   (in a job: reads 2 x ~0.7 GB)"""
import json
from pathlib import Path

import numpy as np

BEE = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_v222/mass')
OUT = Path(__file__).resolve().parents[3] / 'results/vision/eci_v222/tokcov.json'
res = {}
for dom in ('mice', 'ants'):
    js = np.load(BEE / dom / 'js.npy')
    A = np.load(BEE / dom / 'nact.npy', mmap_mode='r')
    d = {}
    for k, j in enumerate(js):
        x = np.asarray(A[:, k])
        a = x[x > 0]
        d[str(int(j))] = {'median_tokens_when_active': float(np.median(a)) if len(a) else 0.0,
                          'share_frames_active': float(len(a) / len(x)),
                          'single_token_share_of_active': float((a == 1).mean()) if len(a) else 0.0}
    res[dom] = d
    print(dom, len(js), 'neurons; median over neurons of the median tokens when active',
          float(np.median([v['median_tokens_when_active'] for v in d.values()])), flush=True)
OUT.write_text(json.dumps(res, indent=0))
