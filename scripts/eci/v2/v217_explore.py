"""
ECI v2.17 EXPLORATORY (post hoc, written after the pre-declared V_s1001 SG2HO pick = #453 WC/raw was seen; not a decision
input): precision at the top-K held-out events (v217_score.precision_table, same definition / bootstrap) for diagnostic
nose-tail readouts of V_s1001:
  #453 under WC / C12 / C13 (is the tail neuron, read only at contact, more nose-tail?),
  CJ(453, 222) raw / R1 (the A->B cross-fit pick: tail latent on one animal, nose-nose latent #222 on the other),
  #216 WC/R1 (the B->A cross-fit pick).
-> results/vision/eci_v217/explore.json, explore.md, events_explore.json (top 50 per readout, for v217_sheets.py)
usage (Slurm):
  sbatch scripts/eci/v2/v217_explore.sh
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v214_contact as VC  # noqa: E402
import v217_score as S  # noqa: E402

KEY = 'V_s1001'


def main():
    local = Path(os.environ['LOCAL_DIR'])
    t0 = time.time()
    D = S.Data(local)
    pools = sorted(set(D.vpool[D.vho]))
    bidx = np.random.default_rng(S.RNG).integers(0, len(pools), (S.NBOOT, len(pools)))
    RO = {r: D.readout(KEY, r) for r in ('WC', 'C12', 'C13')}
    WC = RO['WC']
    q = np.quantile(WC[D.sg], 0.999, axis=0).astype(np.float32)
    q = np.where(q > 0, q, 1.0)
    cols = np.array([222, 453])
    fr, PA, PB = D.pairs(KEY, cols)
    PA /= q[cols][None]
    PB /= q[cols][None]
    v = np.maximum(np.minimum(PA[:, 1], PB[:, 0]), np.minimum(PB[:, 1], PA[:, 0]))   # T = 453, H = 222
    ust, inv = np.unique(fr, return_index=True)
    cj = np.zeros(D.n, np.float32)
    cj[ust] = np.maximum.reduceat(v, inv)
    specs = {'#453 WC/raw': WC[:, 453], '#453 C12/raw': RO['C12'][:, 453], '#453 C13/raw': RO['C13'][:, 453],
             'CJ(453,222)/raw': cj, 'CJ(453,222)/R1': VC.r1(cj[:, None], D.st)[:, 0],
             '#216 WC/R1': VC.r1(WC[:, [216]], D.st)[:, 0]}
    out, EV = {}, {}
    for nm, s in specs.items():
        tab, ev = S.precision_table(D, s, 'nt', bidx, pools)
        out[nm] = tab
        EV[f'{KEY}|x:{nm}'] = [{'rank': i + 1, 'row': int(r), 'obs': str(D.obs[r]), 'fi': int(D.fi[r]), 'k': int(D.k[r]),
                                'score': float(s[r]), 'hit': bool(D.Hd['nt'][r]), 'nn_1s': bool(D.Hd['nose_nose'][r]),
                                'nt_1s': bool(D.Hd['nt'][r]), 'contact_C12': bool(D.geo['nc_C12'][r] > 0),
                                'near_3s': bool(S.near(D, r, 'nt', 15))} for i, r in enumerate(ev[:50])]
        VC.log(f'{nm}: ' + ', '.join(f'P@{K} {tab["K"][K]["precision"]:.2f}' for K in S.KS) + f' (base {tab["base_rate"]:.3f}); '
               f'top-50 nn/nt/other/none {tab["K"][50]["share_nose_nose"]:.2f}/{tab["K"][50]["share_nt_only"]:.2f}/'
               f'{tab["K"][50]["share_other_contact"]:.2f}/{tab["K"][50]["share_no_contact"]:.2f}')
    (S.OUT / 'explore.json').write_text(json.dumps(out, indent=1))
    (S.OUT / 'events_explore.json').write_text(json.dumps(EV, indent=1))
    L = ['# v2.17 EXPLORATORY (post hoc): nose-tail readouts of V_s1001, precision at the top-K held-out events', '',
         'Not pre-declared; written after the primary pick was seen. Same event / bootstrap definitions as tables.md Task 1.', '',
         '| readout | base rate | P@8 | P@24 | P@50 [CI] | P@100 [CI] | P@200 [CI] | top-50: nn / nt / other contact / none |',
         '|---|---|---|---|---|---|---|---|']
    for nm, t in out.items():
        K = t['K']
        c = K[50]
        L.append(f'| {nm} | {t["base_rate"]:.3f} | {K[8]["precision"]:.2f} | {K[24]["precision"]:.2f} | '
                 + ' | '.join(f'{K[k]["precision"]:.2f} [{K[k]["ci"][0]:.2f}, {K[k]["ci"][1]:.2f}]' for k in (50, 100, 200))
                 + f' | {c["share_nose_nose"]:.2f} / {c["share_nt_only"]:.2f} / {c["share_other_contact"]:.2f} / {c["share_no_contact"]:.2f} |')
    (S.OUT / 'explore.md').write_text('\n'.join(L) + '\n')
    VC.log(f'done ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
