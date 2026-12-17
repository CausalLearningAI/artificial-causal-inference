"""
ECI v2.19 diagnosis of the C3 result (bootstrap first-pick stability, mice, mean activation, budget 256): which neurons
compete for the NES first pick in the resamples, their |tau| margin, and how similar they are (Pearson correlation of
the per-video summaries over the 432 videos, a content proxy). Diagnosis only: prints, writes diag_c3.json.
"""
import json
from collections import Counter

import numpy as np

import v219_consistency as V

RNG = np.random.default_rng(2190)


def main():
    import pandas as pd
    e = pd.read_csv(V.REPO / 'data/mice/v1/experiment.csv')
    pools = sorted(set(e.pool))
    geno = {p: e[e.pool == p].genotype.iloc[0] for p in pools}
    out = {}
    for m, (res, W) in V.MICE.items():
        obs, S = V.summaries(res, 'mean')
        ix = {o: i for i, o in enumerate(obs)}
        ex = e.set_index('observation_id')
        Vd = {(r.pool, r.odor, r.phase): ix[o] for o, r in ex.iterrows()}
        allv = np.concatenate([S['full']], 0)
        Cz = np.corrcoef(allv[:, :256].T)
        for g in ('wt', 'het'):
            for tr, (od, a, b) in V.TR.items():
                ps = [p for p in pools if geno[p] == g]
                wa = 'last' if a == 'H' else 'full'
                d = np.stack([S['full'][Vd[(p, od, b)]] - S[wa][Vd[(p, od, a)]] for p in ps])[:, :256]
                tau, t, p = V.ttest(d)
                f1 = V.nes_top(tau, p, 256, 5)
                cnt = Counter()
                for _ in range(500):
                    db = d[RNG.integers(0, len(d), len(d))]
                    tb, _, pb = V.ttest(db)
                    k = V.nes_top(tb, pb, 256, 1)
                    cnt[k[0] if k else -1] += 1
                comp = [(j, c / 500, float(tau[j]) if j >= 0 else None, float(t[j]) if j >= 0 else None,
                         float(Cz[f1[0], j]) if j >= 0 else None) for j, c in cnt.most_common(4)]
                out[f'{m}_{g}_{tr}'] = {'full_top5': f1, 'full_top5_tau': [float(tau[j]) for j in f1],
                                        'full_top5_t': [float(t[j]) for j in f1], 'competitors': comp}
                print(m, g, tr, 'top5', f1, 'tau', np.round(tau[f1], 2), 't', np.round(t[f1], 1))
                print('    boot picks (neuron, share, tau, t, r with full pick over 432 video means):',
                      [(j, s, round(ta, 2), round(tt, 1), round(r, 2)) for j, s, ta, tt, r in comp])
    (V.OUT / 'diag_c3.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
