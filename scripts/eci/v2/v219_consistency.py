"""
ECI v2.19 consistency metrics C1-C4 (scripts/eci/v2/v219_prereg.md) for v1 and the frozen v2. CPU, seconds-minutes.

Inputs: the NES runners' per-video summaries (<res>/_cache/video_summaries_max.npz, bout_summaries_max.npz) and
result.json first rounds; no codes. Mice test = the runners' paired test (within-pool change of the per-video summary,
habituation 'last' window, odour / post 'full'; one-sample t over pools), NES pick = largest |tau| among the
Bonferroni-significant (alpha 0.05 / B). Identity: recomputed full-data round-1 t == result.json first_round t.
  python v219_consistency.py -> results/vision/eci_v219/consistency.json, consistency.md
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference')
RV = REPO / 'results/vision'
OUT = RV / 'eci_v219'
MICE = {'v1': (RV / 'mice/eci/nes/matryoshka_btk_1024_k16_fg448al_s0', 1024),
        'v2': (RV / 'eci_v2_nes/mice/nes/v2tmp_PREDk16_s2901', 4096)}
ANTS = {'v1': ([RV / 'ants/eci30/nes/matryoshka_btk_1024_k16_antsfg_s0',
                RV / 'ants/eci_c1v4_noday/nes/matryoshka_btk_1024_k16_antsfg_s0'], 1024),
        'v2': ([RV / 'eci_v212d/ants/nes/v2tmp_PREDk16_s2903'], 4096)}
TR = {'1to2': ('S', 'H', 'O'), '2to3': ('S', 'O', 'P'), '4to5': ('F', 'H', 'O'), '5to6': ('F', 'O', 'P')}
MATCH_ODOUR = {'1to2': '4to5', '4to5': '1to2', '2to3': '5to6', '5to6': '2to3'}
FPS = 5.0
NBOOT = 500
RNG = np.random.default_rng(219)
KEY = {'mean': 'p{P}_max_mean_t_bonferroni_full', 'bouts': 'p{P}_bout_rate_q0.95_g0_t_bonferroni_full'}
SUB = {'mean': '.', 'bouts': 'maxpool_bouts'}


def summaries(res, outcome):
    if outcome == 'mean':
        z = np.load(res / '_cache/video_summaries_max.npz')
        return list(z['observation_id']), {'last': z['last__mean'], 'full': z['full__mean']}
    z = np.load(res / '_cache/bout_summaries_max.npz')
    return list(z['observation_id']), {w: z[f'{w}__0.95__0__count'] / (z[f'{w}__n_frames'][:, None] / FPS / 60.0)
                                       for w in ('last', 'full')}


def ttest(D):
    """D (n_units, W) -> tau, t, p (one-sample t, NaN-safe columns of zero variance -> p 1)."""
    n = D.shape[0]
    m = D.mean(0)
    sd = D.std(0, ddof=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = m / (sd / np.sqrt(n))
    t = np.where(sd > 0, t, 0.0)
    p = 2 * stats.t.sf(np.abs(t), n - 1)
    return m, t, p


def nes_top(tau, p, B, k=1):
    """NES round-1 order: Bonferroni-significant (alpha 0.05 / B) neurons by |tau| desc; first k."""
    sig = np.where(p[:B] < 0.05 / B)[0]
    return [int(x) for x in sig[np.argsort(-np.abs(tau[sig]))][:k]]


def mice():
    e = pd.read_csv(REPO / 'data/mice/v1/experiment.csv')
    ann = set(e[e.annotation_file.notna()].pool)
    pools = sorted(set(e.pool))
    geno = {p: e[e.pool == p].genotype.iloc[0] for p in pools}
    out = {}
    for m, (res, W) in MICE.items():
        out[m] = {}
        for oc in ('mean', 'bouts'):
            obs, S = summaries(res, oc)
            ix = {o: i for i, o in enumerate(obs)}
            ex = e.set_index('observation_id')
            V = {(r.pool, r.odor, r.phase): ix[o] for o, r in ex.iterrows()}

            def delta(ps, tr):
                od, a, b = TR[tr]
                wa = 'last' if a == 'H' else 'full'
                return np.stack([S['full'][V[(p, od, b)]] - S[wa][V[(p, od, a)]] for p in ps])

            D = {(g, tr): delta([p for p in pools if geno[p] == g], tr) for g in ('wt', 'het') for tr in TR}
            # identity vs result.json first round (full dictionary prefix W and the 256 prefix)
            idd = 0.0
            for (g, tr), d in D.items():
                R = json.loads((res / SUB[oc] / f'A_{g}_{tr}' / 'result.json').read_text())
                for P in (256, W):
                    fr = R[KEY[oc].format(P=P)]['first_round']
                    _, t, _ = ttest(d[:, :P])
                    nn = np.asarray(fr['neuron'], int)
                    idd = max(idd, float(np.nanmax(np.abs(np.asarray(fr['t'], float) - t[nn]))))
            if idd > 1e-6:
                raise SystemExit(f'identity failed {m} {oc}: max |t diff| {idd}')
            res_m = {'identity_max_abs_t_diff': idd}
            for B in (256, W):
                r = {}
                T = {k: ttest(d[:, :B]) for k, d in D.items()}
                picks = {}
                for k in D:
                    RR = json.loads((res / SUB[oc] / f'A_{k[0]}_{k[1]}' / 'result.json').read_text())
                    picks[k] = [int(x) for x in RR[KEY[oc].format(P=B)]['rounds'].get('neuron', [])]
                # C1
                c1s, c1t = [], []
                for (g, tr), pj in picks.items():
                    for Y in [('het' if g == 'wt' else 'wt', tr), (g, MATCH_ODOUR[tr])]:
                        tau, t, p = T[Y]
                        tauX = T[(g, tr)][0]
                        top5 = nes_top(tau, p, B, 5)
                        for j in pj:
                            c1s.append(bool(p[j] < 0.05 / B and np.sign(tau[j]) == np.sign(tauX[j])))
                            c1t.append(j in top5)
                r['C1'] = {'n_pairs': len(c1s), 'sig_same_sign_rate': float(np.mean(c1s)), 'in_top5_rate': float(np.mean(c1t)),
                           'picks': {f'{g}_{tr}': v for (g, tr), v in picks.items()}}
                # C2 day split, genotypes pooled
                c2 = {}
                for tr in TR:
                    oth = delta([p for p in pools if p not in ann], tr)[:, :B]
                    an = delta([p for p in pools if p in ann], tr)[:, :B]
                    tau_o, _, p_o = ttest(oth)
                    tau_a, _, p_a = ttest(an)
                    top = nes_top(tau_o, p_o, B, 10)
                    rep = [bool(p_a[j] < 0.05 and np.sign(tau_a[j]) == np.sign(tau_o[j])) for j in top]
                    c2[tr] = {'n_other': oth.shape[0], 'n_annot': an.shape[0], 'top10': top, 'replicates': rep,
                              'first_pick_replicates': rep[0] if rep else None,
                              'top10_rate': float(np.mean(rep)) if rep else float('nan'),
                              'spearman_t_other_vs_annot': float(stats.spearmanr(ttest(oth)[1], ttest(an)[1])[0])}
                r['C2'] = c2
                # C3 bootstrap stability per contrast
                c3 = {}
                for k, d in D.items():
                    d = d[:, :B]
                    tau, _, p = T[k]
                    full1 = nes_top(tau, p, B, 1)
                    full5 = set(nes_top(tau, p, B, 5))
                    same, jac = [], []
                    n = d.shape[0]
                    for _ in range(NBOOT):
                        db = d[RNG.integers(0, n, n)]
                        tb, _, pb = ttest(db)
                        t5 = nes_top(tb, pb, B, 5)
                        same.append(bool(full1) and bool(t5) and t5[0] == full1[0])
                        jac.append(len(full5 & set(t5)) / max(len(full5 | set(t5)), 1))
                    c3[f'{k[0]}_{k[1]}'] = {'full_pick': full1, 'pick_stability': float(np.mean(same)),
                                            'top5_jaccard': float(np.mean(jac))}
                r['C3'] = c3
                # C4 profile agreement
                c4 = {}
                for tr in TR:
                    c4[f'wt_vs_het_{tr}'] = float(stats.spearmanr(T[('wt', tr)][1], T[('het', tr)][1])[0])
                for g in ('wt', 'het'):
                    for a_, b_ in (('1to2', '4to5'), ('2to3', '5to6')):
                        c4[f'{g}_social_vs_fear_{a_}_{b_}'] = float(stats.spearmanr(T[(g, a_)][1], T[(g, b_)][1])[0])
                r['C4'] = c4
                res_m[str(B)] = r
            out[m][oc] = res_m
    return out


def ants():
    out = {}
    C = ['v3_2_vs_6', 'v4_2_vs_6', 'v4_infested_2_vs_6', 'v2_1_vs_2']
    for m, (roots, W) in ANTS.items():
        out[m] = {}
        for oc in ('mean', 'bouts'):
            T = {}
            for B in (256, W):
                for a in C:
                    f = next(rt / SUB[oc] / a / 'result.json' for rt in roots if (rt / SUB[oc] / a / 'result.json').exists())
                    fr = json.loads(f.read_text())[KEY[oc].format(P=B)]['first_round']
                    t = np.full(B, np.nan)
                    p = np.full(B, np.nan)
                    t[np.asarray(fr['neuron'], int)] = fr['t']
                    p[np.asarray(fr['neuron'], int)] = fr['p']
                    T[(a, B)] = (t, p)
                r = {}
                for i, a in enumerate(C[:3]):
                    for b in C[:3][i + 1:]:
                        ta, tb = T[(a, B)][0], T[(b, B)][0]
                        ok = np.isfinite(ta) & np.isfinite(tb)
                        r[f'spearman_{a}__{b}'] = float(stats.spearmanr(ta[ok], tb[ok])[0])
                for a in C[:3]:
                    ta, pa = T[(a, B)]
                    top = [int(x) for x in np.argsort(np.where(np.isfinite(pa), pa, 9))[:10]]
                    for b in C[:3]:
                        if b == a:
                            continue
                        tb, pb = T[(b, B)]
                        rep = [bool(pb[j] < 0.05 and np.sign(tb[j]) == np.sign(ta[j])) for j in top]
                        r[f'top10_{a}_in_{b}'] = float(np.mean(rep))
                r['n_bonferroni_round1'] = {a: int(np.nansum(T[(a, B)][1] < 0.05 / B)) for a in C}
                out[m].setdefault(oc, {})[str(B)] = r
    return out


def boot_diff(a, b, n=5000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a  # paired over the same units (transitions / contrasts)
    bs = [np.mean(d[RNG.integers(0, len(d), len(d))]) for _ in range(n)]
    return float(np.mean(d)), [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]


def main():
    M, A = mice(), ants()
    L = ['# v2.19 consistency (C1-C4), v1 vs frozen v2', '',
         'Mice: 8 phase transitions (36 pools each), NES round-1 rule; ants: round-1 t of the treatment contrasts. '
         'Budget 256 = primary (same Bonferroni divisor for both); full = 1024 (v1) / 4096 (v2).', '']
    summ = {}
    for oc in ('mean', 'bouts'):
        L += [f'## mice, outcome {oc}', '']
        for Bk in ('256', 'full'):
            row = {}
            for m in ('v1', 'v2'):
                B = Bk if Bk == '256' else str(MICE[m][1])
                r = M[m][oc][B]
                c2r = [v['top10_rate'] for v in r['C2'].values()]
                c2f = [v['first_pick_replicates'] for v in r['C2'].values()]
                c3s = [v['pick_stability'] for v in r['C3'].values()]
                c3j = [v['top5_jaccard'] for v in r['C3'].values()]
                c4 = list(r['C4'].values())
                row[m] = dict(c1s=r['C1']['sig_same_sign_rate'], c1t=r['C1']['in_top5_rate'], c1n=r['C1']['n_pairs'],
                              c2r=c2r, c2f=c2f, c3s=c3s, c3j=c3j, c4=c4,
                              c2sp=[v['spearman_t_other_vs_annot'] for v in r['C2'].values()])
            d2 = boot_diff(row['v1']['c2r'], row['v2']['c2r'])
            d3 = boot_diff(row['v1']['c3s'], row['v2']['c3s'])
            summ[f'{oc}_{Bk}'] = {'C2_top10_diff_v2_minus_v1': d2, 'C3_pick_stability_diff_v2_minus_v1': d3}
            L += [f'### budget {Bk}', '', '| metric | v1 | v2 | v2 - v1 [95% CI] |', '|---|---|---|---|']
            f = lambda x: f'{np.mean(x):.3f}'
            L.append(f"| C1 pick significant same sign in matched contrast (rate; n pairs v1 {row['v1']['c1n']}, v2 "
                     f"{row['v2']['c1n']}) | {row['v1']['c1s']:.3f} | {row['v2']['c1s']:.3f} | |")
            L.append(f"| C1 pick in matched contrast's NES top 5 (rate) | {row['v1']['c1t']:.3f} | {row['v2']['c1t']:.3f} | |")
            L.append(f"| C2 day split: first pick replicates (of 4 transitions) | {sum(row['v1']['c2f'])}/4 | "
                     f"{sum(row['v2']['c2f'])}/4 | |")
            L.append(f"| C2 day split: top-10 replication rate (mean of 4 transitions) PRIMARY | {f(row['v1']['c2r'])} | "
                     f"{f(row['v2']['c2r'])} | {d2[0]:+.3f} [{d2[1][0]:+.3f}, {d2[1][1]:+.3f}] |")
            L.append(f"| C2 day split: Spearman of t, other-day vs annotated-day pools (mean) | {f(row['v1']['c2sp'])} | "
                     f"{f(row['v2']['c2sp'])} | |")
            L.append(f"| C3 bootstrap first-pick stability (mean of 8) PRIMARY | {f(row['v1']['c3s'])} | {f(row['v2']['c3s'])} | "
                     f"{d3[0]:+.3f} [{d3[1][0]:+.3f}, {d3[1][1]:+.3f}] |")
            L.append(f"| C3 bootstrap top-5 Jaccard (mean of 8) | {f(row['v1']['c3j'])} | {f(row['v2']['c3j'])} | |")
            L.append(f"| C4 Spearman of t between matched contrasts (mean of 8 pairs) | {f(row['v1']['c4'])} | "
                     f"{f(row['v2']['c4'])} | |")
            L.append('')
            L.append('per-transition C3 pick stability: ' + '; '.join(
                f"{k}: v1 {M['v1'][oc][Bk if Bk == '256' else '1024']['C3'][k]['pick_stability']:.2f} "
                f"(#{M['v1'][oc][Bk if Bk == '256' else '1024']['C3'][k]['full_pick']}) / v2 "
                f"{M['v2'][oc][Bk if Bk == '256' else '4096']['C3'][k]['pick_stability']:.2f} "
                f"(#{M['v2'][oc][Bk if Bk == '256' else '4096']['C3'][k]['full_pick']})" for k in M['v1'][oc]['256']['C3']))
            L.append('')
    for oc in ('mean', 'bouts'):
        L += [f'## ants, outcome {oc} (treatment t=2 vs 6 in v3 / v4 / v4_infested)', '', '| metric | budget | v1 | v2 |',
              '|---|---|---|---|']
        for Bk in ('256', 'full'):
            b1, b2 = (Bk, Bk) if Bk == '256' else ('1024', '4096')
            for k in A['v1'][oc][b1]:
                if k == 'n_bonferroni_round1':
                    continue
                L.append(f"| {k} | {Bk} | {A['v1'][oc][b1][k]:.3f} | {A['v2'][oc][b2][k]:.3f} |")
            L.append(f"| round-1 Bonferroni hits | {Bk} | {A['v1'][oc][b1]['n_bonferroni_round1']} | "
                     f"{A['v2'][oc][b2]['n_bonferroni_round1']} |")
        L.append('')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'consistency.json').write_text(json.dumps({'mice': M, 'ants': A, 'summary': summ}, indent=1))
    (OUT / 'consistency.md').write_text('\n'.join(L))
    print('\n'.join(L))


if __name__ == '__main__':
    main()
