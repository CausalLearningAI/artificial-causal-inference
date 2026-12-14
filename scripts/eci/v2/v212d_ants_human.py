"""
ECI v2.12d (discoveries): the HUMAN-LABEL positive control for the ants treatment contrasts. Does annotated
grooming-to-focal (single / double / or; feedback: always all three) differ between the treatment arms at all?
If the human labels show no treatment effect, the grooming neuron (#33 in v2.7 PREDk_s2703) is not expected to move.
Per video (annotated frames only = rows with non-missing Y_Y2F and Y_B2F; v2: 10 min, v3 / v4: first 10 min, v4_infested
has 21 of 41 videos annotated): occupancy = fraction of annotated frames with the behaviour; bout rate = bouts / min (a bout = an
uninterrupted run of positive frames at 5 fps). Contrast = Welch t-test treatment minus control, 95% CI.
Contrasts: the discovery targets (v2 1 vs 2, v3 2 vs 6, v3 2 vs 8, v4 2 vs 6, v4_infested 2 vs 6).
  python v212d_ants_human.py   (CPU, ~1 min; reads dataset/ants/eci30/annotations.csv)
Output: results/vision/eci_v212d/ants_human_controls.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference')
OUT = REPO / 'results/vision/eci_v212d/ants_human_controls.json'
CONTRASTS = {'v2_1_vs_2': ('v2', 1, 2), 'v3_2_vs_6': ('v3', 2, 6), 'v3_2_vs_8': ('v3', 2, 8), 'v4_2_vs_6': ('v4', 2, 6),
             'v4_infested_2_vs_6': ('v4_infested', 2, 6)}


def bouts(x):
    x = np.asarray(x, bool)
    return int(np.sum(x[1:] & ~x[:-1]) + (x[0] if len(x) else 0))


def welch(a, b):
    t, p = stats.ttest_ind(b, a, equal_var=False)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if se > 0 else np.nan
    d = b.mean() - a.mean()
    h = stats.t.ppf(0.975, df) * se if se > 0 else np.nan
    return {'diff': float(d), 'ci': [float(d - h), float(d + h)], 'p': float(p), 'mean_control': float(a.mean()),
            'mean_treatment': float(b.mean()), 'n_control': int(len(a)), 'n_treatment': int(len(b))}


def main():
    A = pd.read_csv(REPO / 'dataset/ants/eci30/annotations.csv', usecols=['observation_id', 'frame_idx', 'experiment', 'Y_Y2F', 'Y_B2F'])
    E = pd.read_csv(REPO / 'dataset/ants/eci30/experiment.csv')
    tcol = 'T' if 'T' in E.columns else None
    A = A[A.Y_Y2F.notna() & A.Y_B2F.notna()]
    rows = []
    for obs, g in A.groupby('observation_id', sort=False):
        g = g.sort_values('frame_idx')
        y, b = g.Y_Y2F.values > 0, g.Y_B2F.values > 0
        beh = {'single': y ^ b, 'double': y & b, 'or': y | b}
        mins = len(g) / 5.0 / 60.0
        rows.append({'observation_id': obs, 'experiment': g.experiment.values[0], 'minutes': mins,
                     **{f'occ_{k}': float(v.mean()) for k, v in beh.items()},
                     **{f'rate_{k}': bouts(v) / mins for k, v in beh.items()}})
    V = pd.DataFrame(rows).merge(E[['observation_id', tcol]], on='observation_id')
    out = {'note': __doc__.strip().splitlines()[0], 'videos_annotated': {k: int(v) for k, v in V.experiment.value_counts().items()},
           'contrasts': {}}
    for cid, (ex, c, t) in CONTRASTS.items():
        S = V[V.experiment == ex]
        a, b = S[S[tcol] == c], S[S[tcol] == t]
        out['contrasts'][cid] = {f'{m}_{k}': welch(a[f'{m}_{k}'].values, b[f'{m}_{k}'].values)
                                 for m in ('occ', 'rate') for k in ('single', 'double', 'or')} if len(a) > 1 and len(b) > 1 else \
            {'skipped': f'{len(a)} control / {len(b)} treatment annotated videos'}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    for cid, d in out['contrasts'].items():
        o = d.get('rate_or')
        print(cid, d.get('skipped') or f"grooming-to-focal (or) bouts/min {o['mean_control']:.2f} -> {o['mean_treatment']:.2f}, "
              f"diff {o['diff']:+.2f} [{o['ci'][0]:+.2f}, {o['ci'][1]:+.2f}] p={o['p']:.2g} (n {o['n_control']}/{o['n_treatment']})")


if __name__ == '__main__':
    main()
