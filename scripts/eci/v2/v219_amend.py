"""
ECI v2.19 amendment A1 (scripts/eci/v2/v219_prereg.md): C1 (first pick), C2, C3 under the NES pick rule 'tau' (largest
|tau|, the runners' rule) and 'p' (smallest p = largest |t|, scale-free), and A1b concept-level C3 (resample pick counts
if its per-video mean activation correlates >= 0.8 with the full-data pick). Mice, both models, budgets 256 and full.
  python v219_amend.py -> results/vision/eci_v219/amend_a1.json, amend_a1.md
"""
import json

import numpy as np
import pandas as pd

import v219_consistency as V


def top(tau, p, B, k, rule):
    sig = np.where(p[:B] < 0.05 / B)[0]
    key = -np.abs(tau[sig]) if rule == 'tau' else p[sig]
    return [int(x) for x in sig[np.argsort(key, kind='stable')][:k]]


def main():
    rng = np.random.default_rng(219)
    e = pd.read_csv(V.REPO / 'data/mice/v1/experiment.csv')
    ann = set(e[e.annotation_file.notna()].pool)
    pools = sorted(set(e.pool))
    geno = {p: e[e.pool == p].genotype.iloc[0] for p in pools}
    out = {}
    for oc in ('mean', 'bouts'):
        for m, (res, W) in V.MICE.items():
            obs, S = V.summaries(res, oc)
            ix = {o: i for i, o in enumerate(obs)}
            ex = e.set_index('observation_id')
            Vd = {(r.pool, r.odor, r.phase): ix[o] for o, r in ex.iterrows()}
            Cv = np.corrcoef(S['full'].T)  # content proxy: per-video summary correlation over 432 videos

            def delta(ps, tr):
                od, a, b = V.TR[tr]
                wa = 'last' if a == 'H' else 'full'
                return np.stack([S['full'][Vd[(p, od, b)]] - S[wa][Vd[(p, od, a)]] for p in ps])
            D = {(g, tr): delta([p for p in pools if geno[p] == g], tr) for g in ('wt', 'het') for tr in V.TR}
            for B in (256, W):
                Bk = '256' if B == 256 else 'full'
                T = {k: V.ttest(d[:, :B]) for k, d in D.items()}
                for rule in ('tau', 'p'):
                    r = {}
                    c1s, c1t = [], []
                    for (g, tr) in D:
                        tauX, _, pX = T[(g, tr)]
                        j = top(tauX, pX, B, 1, rule)
                        if not j:
                            continue
                        j = j[0]
                        for Y in [('het' if g == 'wt' else 'wt', tr), (g, V.MATCH_ODOUR[tr])]:
                            tau, _, p = T[Y]
                            c1s.append(bool(p[j] < 0.05 / B and np.sign(tau[j]) == np.sign(tauX[j])))
                            c1t.append(j in top(tau, p, B, 5, rule))
                    r['C1_first_sig'] = float(np.mean(c1s))
                    r['C1_first_top5'] = float(np.mean(c1t))
                    c2 = []
                    c2f = []
                    for tr in V.TR:
                        oth = delta([p for p in pools if p not in ann], tr)[:, :B]
                        an = delta([p for p in pools if p in ann], tr)[:, :B]
                        to, _, po = V.ttest(oth)
                        ta, _, pa = V.ttest(an)
                        tt = top(to, po, B, 10, rule)
                        rep = [bool(pa[j] < 0.05 and np.sign(ta[j]) == np.sign(to[j])) for j in tt]
                        c2.append(float(np.mean(rep)))
                        c2f.append(rep[0])
                    r['C2_top10'] = c2
                    r['C2_first'] = c2f
                    c3, c3c, picks = [], [], {}
                    for k, d in D.items():
                        d = d[:, :B]
                        tau, _, p = T[k]
                        f1 = top(tau, p, B, 1, rule)
                        same, conc = [], []
                        for _ in range(V.NBOOT):
                            tb, _, pb = V.ttest(d[rng.integers(0, len(d), len(d))])
                            q = top(tb, pb, B, 1, rule)
                            ok = bool(f1) and bool(q)
                            same.append(ok and q[0] == f1[0])
                            conc.append(ok and (q[0] == f1[0] or Cv[q[0], f1[0]] >= 0.8))
                        c3.append(float(np.mean(same)))
                        c3c.append(float(np.mean(conc)))
                        picks[f'{k[0]}_{k[1]}'] = f1
                    r['C3'] = c3
                    r['C3_concept'] = c3c
                    r['first_picks'] = picks
                    out.setdefault(oc, {}).setdefault(Bk, {}).setdefault(rule, {})[m] = r
    L = ['# v2.19 amendment A1: NES pick rule |tau| (runners) vs smallest p (scale-free), and concept-level stability', '',
         'Mice, 8 phase transitions; C1 on the first pick only (matched contrasts: other genotype, other odour); C2 = '
         'select on 48 other-day pools, test on 24 annotated-day pools (same sign, p < 0.05), 4 transitions; C3 = 500 pool '
         'resamples per transition. Diffs = v2 - v1 with 95% bootstrap CI over transitions.', '']
    S = {}
    for oc in out:
        for Bk in out[oc]:
            L += [f'## {oc}, budget {Bk}', '', '| rule | metric | v1 | v2 | v2 - v1 [95% CI] |', '|---|---|---|---|---|']
            for rule in ('tau', 'p'):
                a, b = out[oc][Bk][rule]['v1'], out[oc][Bk][rule]['v2']
                for k, lab in (('C1_first_sig', 'C1 first pick sig. same sign in matched contrast (rate, 16 pairs)'),
                               ('C1_first_top5', "C1 first pick in matched contrast's top 5 (rate)"),
                               ('C2_top10', 'C2 day-split top-10 replication'), ('C2_first', 'C2 day-split first pick replicates'),
                               ('C3', 'C3 first-pick stability'), ('C3_concept', 'C3 concept-level stability (r >= 0.8)')):
                    if isinstance(a[k], list):
                        dd = V.boot_diff(a[k], b[k])
                        S[f'{oc}_{Bk}_{rule}_{k}'] = dd
                        L.append(f'| {rule} | {lab} | {np.mean(a[k]):.3f} | {np.mean(b[k]):.3f} | {dd[0]:+.3f} '
                                 f'[{dd[1][0]:+.3f}, {dd[1][1]:+.3f}] |')
                    else:
                        L.append(f'| {rule} | {lab} | {a[k]:.3f} | {b[k]:.3f} | |')
                L.append(f"| {rule} | first picks | {a['first_picks']} | {b['first_picks']} | |")
            L.append('')
    (V.OUT / 'amend_a1.json').write_text(json.dumps({'results': out, 'diffs': S}, indent=1))
    (V.OUT / 'amend_a1.md').write_text('\n'.join(L))
    print('\n'.join(L))


if __name__ == '__main__':
    main()
