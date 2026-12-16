"""
ECI v2.12d, frozen ants dictionary: day-matched check of the infested-vs-healthy colony hits.
Infested (v4_infested) and healthy (v4) colonies share only recording day F; elsewhere colony and day are the same partition.
For each listed neuron and outcome: the runner's full-window per-video summary (NES cache of the frozen dictionary), mean
difference infested - healthy and Welch t-test on (a) all videos of the contrast (identity: must reproduce the runner's
round-1 tau) and (b) day F videos only. Treatment value t = 2, 6 or both (as the runner's infested_vs_healthy_* analyses).
Reads only the NES cache (per-video summaries); no codes.
  python scripts/eci/v2/v212d_ants_dayF.py [--key PREDk16_s2903] [--cols mean:84,mean:13,mean:5,bouts:244]
Writes results/vision/eci_v212d/ants_dayF_<key>.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference')
FPS = 5.0
TV = {'infested_vs_healthy_t2': (2,), 'infested_vs_healthy_t6': (6,), 'infested_vs_healthy_t2_6': (2, 6)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--key', default='PREDk16_s2903')
    ap.add_argument('--cols', default='mean:84,mean:13,mean:5,bouts:244,bouts:5')
    a = ap.parse_args()
    sae = f'v2tmp_{a.key}'
    root = REPO / f'results/vision/eci_v212d/ants/nes/{sae}'
    c = root / '_cache'
    v = np.load(c / 'video_summaries_max.npz')
    ids = list(v['observation_id'])
    b = np.load(c / 'bout_summaries_max.npz')
    assert list(b['observation_id']) == ids
    nf = np.load(c / 'latency.npz')['nf__full']
    Y = {'mean': v['full__mean'].astype(np.float64),
         'bouts': b['full__0.95__0__count'].astype(np.float64) / (nf[:, None] / FPS / 60.0)}
    E = pd.read_csv(REPO / 'dataset/ants/eci30/experiment.csv').set_index('observation_id').loc[ids]
    t = E['T']  # treatment value
    out = {'key': a.key, 'note': 'Welch t-test, infested - healthy; day F = the only day both colonies were filmed', 'rows': []}
    for aid, tv in TV.items():
        R = json.loads((root / aid / 'result.json').read_text())['p4096_max_mean_t_bonferroni_full']
        fr = R['first_round']
        tau_runner = dict(zip(map(int, fr['neuron']), fr['tau']))
        for spec in a.cols.split(','):
            oc, j = spec.split(':')
            j = int(j)
            m = E.experiment.isin(['v4', 'v4_infested']).values & t.isin(tv).values
            inf = E.experiment.values == 'v4_infested'
            row = {'analysis': aid, 'outcome': oc, 'neuron': j}
            for nm, sel in (('all', m), ('day_F', m & (E.recording_date.values == 'F'))):
                x, y = Y[oc][sel & inf, j], Y[oc][sel & ~inf, j]
                r = stats.ttest_ind(x, y, equal_var=False)
                row[nm] = {'diff': float(x.mean() - y.mean()), 'p': float(r.pvalue), 'n_infested': int(len(x)),
                           'n_healthy': int(len(y))}
            if oc == 'mean':
                row['runner_round1_tau'] = tau_runner.get(j)
                assert abs(row['all']['diff'] - tau_runner[j]) < 1e-6 * max(1, abs(tau_runner[j])), (aid, j, row, tau_runner[j])
            out['rows'].append(row)
            print(aid, oc, j, {k: row[k] for k in ('all', 'day_F')})
    (REPO / f'results/vision/eci_v212d/ants_dayF_{a.key}.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
