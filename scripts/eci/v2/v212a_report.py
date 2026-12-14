"""
v2.12a audit report: part A tables (alignment by neuron budget + chance references), part B (phase-transition effects of
selected neurons vs the human effects, 4 video summaries + mean activation), and the across-neuron test of whether
alignment metrics (AP / AUROC / VA) predict causal agreement with the humans. Light CPU (run in a job).

Phase-transition effect (src/mice_behavior/phase_ate.py classical estimator): per pool and odour, D = value(stage b) -
value(stage a) for consecutive phases (H->O, O->P), mean over pools, paired t-test (df = n - 1). Windows: 'decided' =
habituation on its LAST 15 min (src/mice_behavior/window.py, the NES primary since 2026-10-07); 'hwhole' = habituation
on its whole 30 min (the window of the human table quoted in the question: +0.65 / -0.28 / ...).
Causal agreement of a neuron for behaviour b (4 cells = 2 odours x 2 transitions):
  sign agreement = share of the 16 (cell x summary) effects on all 72 pools with the sign of the human effect on the
    24 annotated pools (decided window);
  pool-level r = within-cell Pearson r across the 24 annotated pools between the neuron's and the human's D, averaged
    over the 4 cells x 4 summaries (what PPI's variance reduction depends on).
-> results/vision/eci_v212a/report.json, tables.md
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

REPO = Path('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference')
OUT = REPO / 'results/vision/eci_v212a'
BEH = ('nose_nose', 'nt')
BN = {'nose_nose': 'nose-nose', 'nt': 'nose-tail'}
SUMS = ('events', 'time', 'latency', 'duration')
SU = {'events': 'events/min', 'time': 'total time % frames', 'latency': 'latency s', 'duration': 'mean duration s',
      'mean': 'mean activation (code units)'}
CELLS = (('social', 'H->O', 1, 2), ('social', 'O->P', 2, 3), ('fear', 'H->O', 4, 5), ('fear', 'O->P', 5, 6))
PREF = (128, 256, 512, 1024, 2048, 4096)
KEYS16 = [f'PREDk16_s{s}' for s in range(2901, 2907)]
KEYS27 = [f'PREDk_s{s}' for s in (2701, 2702, 2703)]
EXPECT_HWHOLE_EVENTS = {('nose_nose', 'fear', 'H->O'): 0.65, ('nose_nose', 'fear', 'O->P'): -0.28,
                        ('nose_nose', 'social', 'H->O'): 0.47, ('nose_nose', 'social', 'O->P'): -0.70,
                        ('nt', 'fear', 'H->O'): 0.35, ('nt', 'fear', 'O->P'): -0.11,
                        ('nt', 'social', 'H->O'): -0.36, ('nt', 'social', 'O->P'): 0.27}


def f(x, d=3):
    return 'nan' if x is None or not np.isfinite(x) else f'{x:+.{d}f}' if d else f'{x:.0f}'


def g(x, d=3):
    return 'nan' if x is None or not np.isfinite(x) else f'{x:.{d}f}'


class Phase:
    def __init__(self, path):
        z = np.load(path)
        self.z = z
        self.pool, self.geno, self.stage = z['pool'], z['genotype'], z['stage']
        self.ann = np.isfinite(z['h_time_nt_full'])
        self.idx = {}
        for c in CELLS:
            a, b = c[2], c[3]
            ia = {p: i for i, (p, s) in enumerate(zip(self.pool, self.stage)) if s == a}
            ib = {p: i for i, (p, s) in enumerate(zip(self.pool, self.stage)) if s == b}
            pools = sorted(ia)
            assert sorted(ib) == pools and len(pools) == 72
            self.idx[c] = (np.array([ia[p] for p in pools]), np.array([ib[p] for p in pools]))
        ra = self.idx[CELLS[0]][0]
        self.sets = {'all72': np.ones(72, bool), 'wt36': self.geno[ra] == 'wt', 'het36': self.geno[ra] == 'het',
                     'ann24': self.ann[ra]}
        assert self.sets['ann24'].sum() == 24 and self.sets['wt36'].sum() == 36

    def val(self, name, c, win, side):
        """(432, ...) value of the stage on `side` (0 = a, 1 = b) under window scheme win."""
        st = c[2 + side]
        w = 'last' if (win == 'decided' and st in (1, 4)) else 'full'
        return self.z[name.replace('@', w)]

    def D(self, name, c, win, cols=None):
        ia, ib = self.idx[c]
        A, B = self.val(name, c, win, 0), self.val(name, c, win, 1)
        if cols is not None:
            A, B = A[:, cols], B[:, cols]
        return B[ib] - A[ia]


def ttest(D):
    """mean, p over axis 0 (NaN-aware, per column)."""
    m = np.nanmean(D, 0)
    n = np.isfinite(D).sum(0)
    se = np.nanstd(D, 0, ddof=1) / np.sqrt(n)
    with np.errstate(invalid='ignore', divide='ignore'):
        p = 2 * stats.t.sf(np.abs(m / se), np.maximum(n - 1, 1))
    return m, p


def human(P):
    H = {}
    for win in ('decided', 'hwhole'):
        for b in BEH:
            for s in SUMS + ('frac',):
                for c in CELLS:
                    D = P.D(f'h_{s}_{b}_@', c, win)
                    for sn in ('ann24', 'wt36', 'het36'):
                        m = P.sets['ann24'] & (P.sets[sn] if sn != 'ann24' else True)
                        mu, p = ttest(D[m])
                        H[(win, b, s, c[0], c[1], sn)] = (float(mu), float(p), int(np.isfinite(D[m]).sum()))
    return H


def neuron_effects(P, j, b, win='decided'):
    """{(summary, cell, set): (est, p)} for neuron j read as behaviour b (threshold thr_b)."""
    E = {}
    for s in ('mean',) + SUMS:
        name = 'mean_@' if s == 'mean' else f'{s}_{b}_@'
        for c in CELLS:
            D = P.D(name, c, win, [j])[:, 0]
            for sn, m in P.sets.items():
                mu, p = ttest(D[m][:, None])
                E[(s, c, sn)] = (float(mu[0]), float(p[0]))
            Dh = P.D(f'h_{"events" if s == "mean" else s}_{b}_@', c, win)
            mm = P.sets['ann24'] & np.isfinite(Dh) & np.isfinite(D)
            E[(s, c, 'r24')] = float(np.corrcoef(D[mm], Dh[mm])[0, 1]) if np.ptp(D[mm]) > 0 else np.nan
    return E


def agreement_all(P, H, b, W):
    """per neuron (W,): sign agreement (16 effects, 72 pools vs human 24, decided) and mean pool-level r (24 pools)."""
    sg = np.zeros(W)
    nsg = np.zeros(W)
    rr = np.zeros(W)
    nr = np.zeros(W)
    a24 = P.sets['ann24']
    for s in SUMS:
        for c in CELLS:
            D = P.D(f'{s}_{b}_@', c, 'decided').astype(np.float64)
            hs = np.sign(H[('decided', b, s, c[0], c[1], 'ann24')][0])
            mu = D.mean(0)
            sg += (np.sign(mu) == hs)
            nsg += 1
            Dh = P.D(f'h_{s}_{b}_@', c, 'decided')
            m = a24 & np.isfinite(Dh)
            X = D[m] - D[m].mean(0)
            y = Dh[m] - Dh[m].mean()
            den = np.sqrt((X ** 2).sum(0) * (y ** 2).sum())
            with np.errstate(invalid='ignore', divide='ignore'):
                r = np.where(den > 0, (X * y[:, None]).sum(0) / den, np.nan)
            rr += np.nan_to_num(r)
            nr += np.isfinite(r)
    return sg / nsg, np.where(nr > 0, rr / np.maximum(nr, 1), np.nan)


def main():
    L = []
    rep = {}
    al = {}
    for k in ['v1_s0'] + KEYS16 + KEYS27:
        p = OUT / 'align' / f'{k}.json'
        if p.exists():
            al[k] = json.loads(p.read_text())
    missing = [k for k in ['v1_s0'] + KEYS16 + KEYS27 if k not in al]
    L.append('# v2.12a audit: is v2\'s alignment real and useful for discovery?\n')
    L.append('Generated by scripts/eci/v2/v212a_report.py. Mouse labels: nose-nose (mutual nn + passive np, union), '
             'nose-tail. Selection set = annotator SG\'s pools (11 pools, 66 videos); held-out = the 12 non-SG annotated '
             'pools (72 videos). Score = raw per-frame max code (not the HMM P(on) readout of the official v2.9 numbers). '
             f'Missing part-A dictionaries: {missing or "none"}.\n')
    # ------------------------------------------------------------------ part A
    L.append('## A. Alignment by neuron budget (selection on SG only, held-out = non-SG pools)\n')
    for rule, rn in (('ap', 'max SG AP'), ('va', 'max SG VA'), ('auc', 'max SG AUROC')):
        L.append(f'### rule {rule}: pick = {rn} within the first P latents\n')
        L.append('| dict | behaviour | P | pick | fire % | SG metric (null max: mean / p95) | held-out AP (prevalence) '
                 '[null pick, real labels: mean / p95] | held-out AUROC | prec@top3/video (chance) | held-out VA '
                 '[null mean / p95] | rho time / events / latency / duration | mean-act Pearson / Spearman | calib bias / MAE (% frames) |')
        L.append('|' + '---|' * 13)
        for k, R in al.items():
            for b in BEH:
                for P in PREF:
                    d = R['picks'].get(f'{rule}|{b}|{P}')
                    if d is None:
                        continue
                    if rule in ('ap', 'auc'):
                        ns = d['null_shift']
                        sgm = f"{g(d['sg_' + rule])} ({g(ns['sg_max']['mean'])} / {g(ns['sg_max']['p95'])})"
                        apn = f"[{g(ns['ho_real_ap']['mean'])} / {g(ns['ho_real_ap']['p95'])}]"
                        van = f"[{g(ns['ho_real_va']['mean'])} / {g(ns['ho_real_va']['p95'])}]"
                    else:
                        nn = d['null_perm']
                        sgm = f"{g(d['sg_va'])} ({g(nn['sg_max']['mean'])} / {g(nn['sg_max']['p95'])})"
                        apn = f"[{g(nn['ho_real_ap']['mean'])} / {g(nn['ho_real_ap']['p95'])}]"
                        van = f"[{g(nn['ho_real_va']['mean'])} / {g(nn['ho_real_va']['p95'])}]"
                    L.append(f"| {k} | {BN[b]} | {P} | #{d['neuron']} | {100 * d['fire_all']:.1f} | {sgm} | "
                             f"{g(d['ho_ap'])} ({g(d['ho_prevalence'], 4)}) {apn} | {g(d['ho_auc'])} | "
                             f"{g(d['ho_top3'])} ({g(d['ho_top3_chance'])}) | {g(d['ho_va'])} {van} | "
                             f"{g(d['ho_rho_time'], 2)} / {g(d['ho_rho_events'], 2)} / {g(d['ho_rho_latency'], 2)} / {g(d['ho_rho_duration'], 2)} | "
                             f"{g(d['ho_mean_pearson'], 2)} / {g(d['ho_mean_spearman'], 2)} | "
                             f"{f(d['ho_calib_bias_pct'], 2)} / {g(d['ho_calib_mae_pct'], 2)} (true {g(d['ho_true_frac_pct'], 2)}) |")
        L.append('')
    # seed summary
    L.append('### PREDk16 seeds s2901-s2906 (v2.9) and PREDk s2701-s2703 (v2.7): held-out metrics of the pick, mean [min, max] over seeds\n')
    L.append('| family | rule | behaviour | P | held-out AP | held-out AUROC | held-out VA | n seeds |')
    L.append('|---|---|---|---|---|---|---|---|')
    seedsum = {}
    for fam, keys in (('PREDk16', KEYS16), ('PREDk', KEYS27), ('v1', ['v1_s0'])):
        for rule in ('ap', 'va'):
            for b in BEH:
                for P in PREF:
                    ds = [al[k]['picks'][f'{rule}|{b}|{P}'] for k in keys if k in al and f'{rule}|{b}|{P}' in al[k]['picks']]
                    if not ds:
                        continue
                    row = {}
                    for m in ('ho_ap', 'ho_auc', 'ho_va'):
                        v = np.array([d[m] for d in ds])
                        row[m] = (float(v.mean()), float(v.min()), float(v.max()))
                    seedsum[f'{fam}|{rule}|{b}|{P}'] = row
                    L.append(f'| {fam} | {rule} | {BN[b]} | {P} | ' + ' | '.join(
                        f'{g(row[m][0])} [{g(row[m][1])}, {g(row[m][2])}]' for m in ('ho_ap', 'ho_auc', 'ho_va')) + f' | {len(ds)} |')
    L.append('')
    rep['seed_summary'] = seedsum
    # ------------------------------------------------------------------ part B
    phases = {nm: Phase(OUT / 'phase' / f'{nm}.npz') for nm in ('v1', 's2901') if (OUT / 'phase' / f'{nm}.npz').exists()}
    if phases:
        P0 = next(iter(phases.values()))
        H = human(P0)
        rep['human'] = {'|'.join(map(str, k)): v for k, v in H.items()}
        L.append('## B. Phase-transition effects: humans (24 annotated pools, pool = unit, paired t-test)\n')
        L.append('Check vs the human table quoted in the question (bouts/min = events/min, habituation whole 30 min): ' + ', '.join(
            f'{BN[b]} {o} {t}: quoted {v:+.2f} / recomputed {H[("hwhole", b, "events", o, t, "ann24")][0]:+.2f}'
            for (b, o, t), v in EXPECT_HWHOLE_EVENTS.items()) + '\n')
        L.append('| window | behaviour | summary | social H->O | social O->P | fear H->O | fear O->P |')
        L.append('|---|---|---|---|---|---|---|')
        for win in ('decided', 'hwhole'):
            for b in BEH:
                for s in SUMS:
                    L.append(f'| {win} | {BN[b]} | {SU[s]} | ' + ' | '.join(
                        f'{f(H[(win, b, s, c[0], c[1], "ann24")][0], 2)} (p={H[(win, b, s, c[0], c[1], "ann24")][1]:.2g})'
                        for c in CELLS) + ' |')
        L.append('')
        # neurons of interest
        pairs = []
        if 'v1' in phases:
            pairs.append(('v1', 'v1 behaviour neurons (atlas)', 611, 414))
            for rule in ('ap', 'va'):
                for P in (256, 1024):
                    if 'v1_s0' in al:
                        pk = al['v1_s0']['picks']
                        pairs.append(('v1', f'v1 part-A pick rule {rule} P{P}', pk[f'{rule}|nose_nose|{P}']['neuron'], pk[f'{rule}|nt|{P}']['neuron']))
        if 's2901' in phases:
            pairs.append(('s2901', 'v2 s2901 official sgap', 3461, 1780))
            if 'PREDk16_s2901' in al:
                pk = al['PREDk16_s2901']['picks']
                for rule in ('ap', 'va'):
                    for P in (256, 512, 4096):
                        pairs.append(('s2901', f'v2 s2901 part-A pick rule {rule} P{P}', pk[f'{rule}|nose_nose|{P}']['neuron'], pk[f'{rule}|nt|{P}']['neuron']))
        L.append('## B. Neuron phase-transition effects vs humans (decided window: habituation last 15 min)\n')
        L.append('Sign agreement = effect on all 72 pools (pooled genotypes) has the sign of the human effect on the 24 '
                 'annotated pools; x/8 = 2 behaviours x 4 cells. Spearman = across the 8 cells (neuron effect vs human '
                 'effect, same summary). "24 pools" = the neuron effect computed on the 24 annotated pools only, vs the '
                 'humans on the same pools. Mean activation is compared with the human events/min. pool r = mean '
                 'within-cell Pearson r across the 24 annotated pools of the per-pool phase difference.\n')
        L.append('| dictionary / pair | nose-nose # | nose-tail # | summary | signs 72 pools (x/8) | Spearman 72 | signs 24 pools (x/8) | Spearman 24 | signs wt / het (x/8) | pool r (mean of 8) |')
        L.append('|---|---|---|---|---|---|---|---|---|---|')
        rep['partB'] = {}
        detail = []
        for nm, lab, jn, jt in pairs:
            P = phases[nm]
            E = {'nose_nose': neuron_effects(P, jn, 'nose_nose'), 'nt': neuron_effects(P, jt, 'nt')}
            for s in ('mean',) + SUMS:
                hs = 'events' if s == 'mean' else s
                row = {}
                for sn in ('all72', 'ann24', 'wt36', 'het36'):
                    ne = [E[b][(s, c, sn)][0] for b in BEH for c in CELLS]
                    he = [H[('decided', b, hs, c[0], c[1], 'ann24')][0] for b in BEH for c in CELLS]
                    row[sn] = (int(sum(np.sign(x) == np.sign(y) for x, y in zip(ne, he))), float(stats.spearmanr(ne, he)[0]))
                pr = float(np.nanmean([E[b][(s, c, 'r24')] for b in BEH for c in CELLS]))
                rep['partB'][f'{lab}|{s}'] = {'nn': jn, 'nt': jt, **{k: v for k, v in row.items()}, 'pool_r': pr}
                L.append(f'| {lab} | #{jn} | #{jt} | {SU[s]} | {row["all72"][0]}/8 | {f(row["all72"][1], 2)} | {row["ann24"][0]}/8 | '
                         f'{f(row["ann24"][1], 2)} | {row["wt36"][0]} / {row["het36"][0]} | {f(pr, 2)} |')
                if s in ('mean', 'events'):
                    for b, j in (('nose_nose', jn), ('nt', jt)):
                        detail.append(f'| {lab} | {BN[b]} #{j} | {SU[s]} | ' + ' | '.join(
                            f'{f(E[b][(s, c, "all72")][0], 3)} (p={E[b][(s, c, "all72")][1]:.1g}); 24p {f(E[b][(s, c, "ann24")][0], 3)}; human {f(H[("decided", b, hs, c[0], c[1], "ann24")][0], 2)}'
                            for c in CELLS) + ' |')
        L.append('')
        L.append('### effect sizes (72 pools pooled, p; the same neuron on the 24 annotated pools; human on the 24 pools, decided window)\n')
        L.append('| pair | neuron | summary | social H->O | social O->P | fear H->O | fear O->P |')
        L.append('|---|---|---|---|---|---|---|')
        L += detail
        L.append('')
        # ------------------------------------------------------------- across neurons
        L.append('## C-input. Do alignment metrics predict causal agreement? (across ALL eligible neurons of a dictionary)\n')
        L.append('Causal agreement per neuron and behaviour: sign agreement (share of 16 effects = 4 cells x 4 summaries, 72 pools, '
                 'vs the human sign on the 24 pools, decided window) and pool r (mean within-cell Pearson r across the 24 '
                 'annotated pools, 4 cells x 4 summaries). Table: Spearman across eligible neurons between each alignment '
                 'metric and each agreement score; then the agreement of the top-1 / mean of the top-10 neurons ranked by '
                 'each SG metric (the deployable selection).\n')
        L.append('| dictionary | behaviour | neurons | metric | Spearman vs sign agreement | Spearman vs pool r | top-1 by metric: sign / pool r | top-10 mean: sign / pool r |')
        L.append('|---|---|---|---|---|---|---|---|')
        rep['across'] = {}
        for nm, key in (('v1', 'v1_s0'), ('s2901', 'PREDk16_s2901')):
            if nm not in phases or not (OUT / 'align' / f'{key}_neurons.npz').exists():
                continue
            Z = np.load(OUT / 'align' / f'{key}_neurons.npz')
            W = len(Z['fire'])
            for b in BEH:
                sgn, pr = agreement_all(phases[nm], H, b, W)
                for cap in sorted({min(512, W), W}):
                    el = Z['eligible'].copy()
                    el[cap:] = False
                    for m in ('sg_ap', 'ho_ap', 'sg_auc', 'ho_auc', 'sg_va', 'ho_va', 'ho_meanpearson'):
                        v = Z[f'{m}_{b}']
                        ok = el & np.isfinite(v) & np.isfinite(pr)
                        r1 = stats.spearmanr(v[ok], sgn[ok])[0]
                        r2 = stats.spearmanr(v[ok], pr[ok])[0]
                        o = np.flatnonzero(ok)[np.argsort(-v[ok])]
                        rep['across'][f'{nm}|{b}|{cap}|{m}'] = {'rho_sign': float(r1), 'rho_poolr': float(r2), 'n': int(ok.sum()),
                                                                'top1': [int(o[0]), float(sgn[o[0]]), float(pr[o[0]])],
                                                                'top10': [float(sgn[o[:10]].mean()), float(pr[o[:10]].mean())]}
                        L.append(f'| {nm} | {BN[b]} | first {cap} ({ok.sum()} eligible) | {m} | {f(r1, 2)} | {f(r2, 2)} | '
                                 f'#{o[0]}: {g(sgn[o[0]], 2)} / {f(pr[o[0]], 2)} | {g(sgn[o[:10]].mean(), 2)} / {f(pr[o[:10]].mean(), 2)} |')
                    ok = el & np.isfinite(pr)
                    L.append(f'| {nm} | {BN[b]} | first {cap} | (all eligible: mean, best) | | | best pool r #{np.flatnonzero(ok)[np.argmax(pr[ok])]}: {f(np.nanmax(pr[ok]), 2)} | mean sign {g(sgn[ok].mean(), 2)} / pool r {f(np.nanmean(pr[ok]), 2)} |')
        L.append('')
    (OUT / 'tables.md').write_text('\n'.join(L) + '\n')
    (OUT / 'report.json').write_text(json.dumps(rep, indent=1, default=float))
    print('\n'.join(L))


if __name__ == '__main__':
    sys.exit(main())
