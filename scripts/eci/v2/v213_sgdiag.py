# SG-ONLY diagnostic (no held-out values read): validity of the v2.13 joint pick under a rate constraint and disc gates
import sys
sys.path.insert(0, '/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/scripts/eci/v2')
import numpy as np
import v213_report as R
keys = [l.split()[0] for l in (R.OUT / 'keys.txt').read_text().splitlines() if l.strip()]
prev = {'nose_nose': 0.02592890209634706, 'nt': 0.012814098287747388}
for k in keys:
    d = R.Dict(k)
    out = []
    for g in (0.5, 0.55, 0.6):
        best = None
        fn = {}
        for b in R.BEH:
            i = d.nfg_index(b)
            fn[b] = max(float(d.f1(rn, 'sg', b, ps=True)[0][i]) for rn in d.R
                        if 0.5 <= d.z[f'ps:{rn}|sg_rate_{b}'][i] / prev[b] <= 2)
        for rn in d.R:
            s = {}
            for b in R.BEH:
                f = d.f1(rn, 'sg', b)[0]
                rate = d.z[f'{rn}|sg_rate_{b}'] / prev[b]
                ok = d.el & (d.z[f'{rn}|sg_disc_{b}'] > g) & (f > fn[b]) & (rate >= 0.5) & (rate <= 2)
                s[b] = np.where(ok, f, -np.inf)
            o = {b: np.argsort(-s[b]) for b in R.BEH}
            a, c = o['nose_nose'][0], o['nt'][0]
            if a == c:
                c = o['nt'][1]
            sc = s['nose_nose'][a] + s['nt'][c]
            if np.isfinite(sc) and (best is None or sc > best[0]):
                best = (sc, rn)
        out.append(f'g{g}: ' + (f'{best[0]:.3f} {best[1]}' if best else 'invalid'))
    print(k, '| nfg', {b: round(v, 3) for b, v in fn.items()}, '|', ' ; '.join(out), flush=True)
