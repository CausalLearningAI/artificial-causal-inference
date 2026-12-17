"""
ECI v2.22 page rules R1-R4, R6, R7 (scripts/eci/v2/v222_prereg.md) on the existing search outputs of the do-pilot explorer.
For one SPEC (v2f_mice v1_mice v2f_ants v1_ants30 v2f_frogs v1_frogs v2f_tad), every discovery row the page could show
(primary setting, budgets 128 / 256, round >= 1, a neuron) of
  NES   results/vision/eci_v220/nes/<spec>/<sae>[/pairs]  (+ v1 mice line / sex subsets)
  NESS  frozen v2: results/vision/eci_v212d/ness/<dom>/<sae>/dines; v1: the v2.20 build's mirror
        results/vision/eci_atlas_v220/res/online_<dom>/<sae>/dines (DINES + family C DINES)
  nesC  v1 mice family C NES: results/vision/eci_atlas_v220/res/online_mice/<sae>/nesC
gets the measured rule inputs and a decision (`drop` = the first rule that hides it, or null). Same per-video caches and
statistics as the page runs and the v2.21 audit (scripts/eci/v2/v221_null.py helpers). Validation (fails loud): the
recomputed round-1 p of every round-1 NES pick equals the row's own p, and the round-1 Bonferroni level equals the row's
round-1 threshold.
  python v222_rules.py --spec v2f_mice --out results/vision/eci_v222/rules      (in a job; NES_CODE_ROOT = code tree)
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v221_null as N  # noqa: E402

RV = N.RV
SUBS = {'mean': '.', 'bouts': 'maxpool_bouts', 'latency': 'maxpool_latency'}
PRIM = {'mean': 'max_mean_t_bonferroni_full', 'bouts': 'bout_rate_q0.95_g0_t_bonferroni_full',
        'latency': 'latency_q0.95_t_bonferroni_common'}
NESS = {'v2f_mice': RV / 'eci_v212d/ness/mice/v2tmp_PREDk16_s2901/dines',
        'v2f_ants': RV / 'eci_v212d/ness/ants_eci30/v2tmp_PREDk16_s2903/dines',
        'v2f_frogs': RV / 'eci_v212d/ness/frogs/v2tmp_PREDk16_s3001/dines',
        'v2f_tad': RV / 'eci_v212d/ness/frogs_tadpole/v2tmp_PREDk16_s3001/dines',
        'v1_mice': RV / 'eci_atlas_v220/res/online_mice/matryoshka_btk_1024_k16_fg448al_s0/dines',
        'v1_ants30': RV / 'eci_atlas_v220/res/online_ants/matryoshka_btk_1024_k16_antsfg_s0/dines',
        'v1_frogs': RV / 'eci_atlas_v220/res/online_frogs/matryoshka_btk_1024_k16_frogsfg_s0/dines'}
NESC = {'v1_mice': RV / 'eci_atlas_v220/res/online_mice/matryoshka_btk_1024_k16_fg448al_s0/nesC'}
HAB_ONLY_WHOLE = ('B_stage1', 'B_stage4', 'C_1to2', 'C_4to5')  # R4: v1 DINES / family C exist only on whole30
B_PERM = 10000
ACT_MIN = 0.01


def base_of(spec):
    s = N.SPECS[spec]
    r = RV / 'eci_v220/nes' / spec / s['sae']
    return r / 'pairs' if (r / 'pairs' / 'summary.csv').exists() else r


def load_rows(spec):
    """every candidate page row: dict(meth, sub_name, readout, analysis, setting, prefix, round, neuron, p, threshold,
    status, n_tested)."""
    out = []
    srcs = [('nes', None, base_of(spec))]
    if spec == 'v1_mice':
        srcs += [('nes', d.name, d) for d in sorted((base_of(spec) / 'subsets').iterdir()) if d.is_dir()]
    if spec in NESS:
        srcs.append(('ness', None, NESS[spec]))
    if spec in NESC:
        srcs.append(('nesC', None, NESC[spec]))
    for meth, sub, root in srcs:
        for rd, sd in SUBS.items():
            f = (root / sd / 'summary.csv') if sd != '.' else root / 'summary.csv'
            if not f.exists():
                continue
            t = pd.read_csv(f)
            if 'neuron' not in t.columns:  # a result set without any selection (no neuron column)
                continue
            suf = PRIM[rd]
            for pr in N.PREFIXES:
                q = t[(t['setting'] == f'p{pr}_{suf}') & t['neuron'].notna()]
                if 'round' in q.columns:
                    q = q[q['round'] >= 1]
                for _, r in q.iterrows():
                    out.append(dict(meth=meth, subset=sub, readout=rd, analysis=str(r['analysis_id']),
                                    setting=f'p{pr}_{suf}', prefix=pr, round=int(r.get('round', 1)),
                                    neuron=int(r['neuron']), tau=float(r['tau']), p=float(r['p']),
                                    threshold=float(r['threshold']), n_tested=int(r['n_tested']),
                                    status=None if 'status' not in r or pd.isna(r['status']) else str(r['status']),
                                    file=str(f.relative_to(N.REPO))))
    return out


def welch_all(Z, T):
    z1, z0 = Z[T == 1], Z[T == 0]
    n1, n0 = len(z1), len(z0)
    v1, v0 = z1.var(0, ddof=1) / n1, z0.var(0, ddof=1) / n0
    se = np.sqrt(v1 + v0)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.where(se > 0, (z1.mean(0) - z0.mean(0)) / se, 0.0)
        df = np.where(se > 0, (v1 + v0) ** 2 / (v1 ** 2 / (n1 - 1) + v0 ** 2 / (n0 - 1)), 1.0)
    return t, 2 * stats.t.sf(np.abs(t), df)


class Search:
    """round-1 statistics of one search (analysis x readout x budget [x subset]): tested columns, t, p, Bonferroni level,
    maxT p (+ stratified), censoring per arm (latency)."""

    def __init__(self, aid, readout, prefix, subset=None):
        from eci.nes import active_neurons
        G = N.G
        full = G['design']
        if subset:
            line, sex = subset.split('_')
            G['design'] = G['D'].subset(full, line, sex)
        try:
            an = G['D'].analysis(aid)
            self.family = an.family
            rng = np.random.default_rng([abs(hash((aid, readout, prefix, subset))) % (2 ** 31), 222])
            if an.family == 'A':
                pools, Za, Zb = N.data_a(aid, readout, prefix)
                Dd = Zb - Za
                keep = active_neurons(np.vstack([Za, Zb])) & (Dd.std(0) > 1e-8)
                self.cols = np.flatnonzero(keep)
                Dk = Dd[:, self.cols]
                n = len(Dd)
                self.t = N.one_sample_t(Dk)
                self.pv = 2 * stats.t.sf(np.abs(self.t), n - 1)
                E = rng.choice([-1.0, 1.0], size=(B_PERM, n))
                self.mx = N.flip_t(Dk, E).max(1)
                self.mx_strat = None
                if readout == 'latency':
                    d = an.select(G['design'])
                    ra = d.loc[d['stage'] == an.stages[0], 'obs_row'].values
                    rb = d.loc[d['stage'] == an.stages[1], 'obs_row'].values
                    wa, wb = G['D'].window_map(an)['full']
                    L = int(min(G['nf'][wa][ra].min(), G['nf'][wb][rb].min()))
                    self.cens = [(f'stage {an.stages[0]}', G['lat'][wa][ra] >= L), (f'stage {an.stages[1]}', G['lat'][wb][rb] >= L)]
            elif an.family == 'C':
                self._family_c(an, readout, prefix, rng, active_neurons)
            else:
                units, Z, T, W, st, d = N.data_b(aid, readout, prefix)
                keep = active_neurons(Z)
                self.cols = np.flatnonzero(keep)
                Zk = Z[:, self.cols]
                self.t, self.pv = welch_all(Zk, T)
                P = N.label_mats(T, None, B_PERM, rng)
                self.mx = N.perm_welch_t(Zk, P).max(1)
                self.mx_strat = None
                if st is not None and G['dom'] == 'mice':
                    P = N.label_mats(T, st, B_PERM, rng)
                    self.mx_strat = N.perm_welch_t(Zk, P).max(1)
                if readout == 'latency':
                    rows = an.select(G['design'])
                    wa, _ = G['D'].window_map(an)['full']
                    L = int(G['nf'][wa][rows['obs_row'].values].min())
                    trt = rows['T'].values
                    lat = G['lat'][wa][rows['obs_row'].values] >= L
                    mt = an.meta if isinstance(an.meta, dict) else {}
                    names = (str(mt.get('control', an.control[0] if an.control else 'control')),
                             str(mt.get('treatment', an.treatment[0] if an.treatment else 'treatment')))
                    self.cens = [(names[0], lat[trt == 0]), (names[1], lat[trt == 1])]
            self.level = 0.05 / len(self.cols)
            self.nsig = int((self.pv <= self.level).sum())
        finally:
            G['design'] = full

    def _family_c(self, an, readout, prefix, rng, active_neurons):
        """family C (v1 mice): per-pool change of one transition, het vs wt, Welch t (NES family C round 1)."""
        G = N.G
        sm, wa, wb = N.summ_of(readout, an)
        out = []
        for g in ('het', 'wt'):
            _, Za, Zb = G['C'].paired(sm, G['design'], g, *an.stages, 'v', wa, wb, prefix)
            out.append((Za, Zb))
        Zc = np.vstack([out[0][1] - out[0][0], out[1][1] - out[1][0]])
        T = np.r_[np.ones(len(out[0][0]), int), np.zeros(len(out[1][0]), int)]
        keep = active_neurons(np.vstack([out[0][0], out[0][1], out[1][0], out[1][1]])) & (Zc.std(0) > 1e-8)
        self.cols = np.flatnonzero(keep)
        Zk = Zc[:, self.cols]
        self.t, self.pv = welch_all(Zk, T)
        P = N.label_mats(T, None, B_PERM, rng)
        self.mx = N.perm_welch_t(Zk, P).max(1)
        self.mx_strat = None

    def of(self, j):
        k = np.flatnonzero(self.cols == j)
        if not len(k):
            return None
        k = int(k[0])
        a = abs(self.t[k])
        o = dict(t1=float(self.t[k]), p1=float(self.pv[k]), level1=float(self.level), n_round1=int(len(self.cols)),
                 nsig=self.nsig, maxT=float((1 + (self.mx >= a * (1 - 1e-10)).sum()) / (1 + len(self.mx))))
        if self.mx_strat is not None:
            o['maxT_strat'] = float((1 + (self.mx_strat >= a * (1 - 1e-10)).sum()) / (1 + len(self.mx_strat)))
        if hasattr(self, 'cens'):
            o['cens'] = [[lab, int(m[:, j].sum()), int(len(m))] for lab, m in self.cens]
        return o


def placebo_t(geno, stage, readout, prefix):
    _, Za, Zb = N.placebo_a(geno, stage, readout, prefix)
    return N.one_sample_t(Zb - Za)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--spec', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    t0 = time.time()
    spec = a.spec
    N.setup(spec)
    G = N.G
    D = G['D']
    sae = N.SPECS[spec]['sae']
    # R1: per-neuron activity over ALL videos of the domain (window 'full') and the q0.95 bout threshold
    rate = G['rate'][('full', 'v')]
    act_med = np.median(rate, axis=0)
    cache = RV / 'eci_v220/nes' / spec / sae / '_cache'
    bt = np.load(cache / 'bout_thresholds_n2000000.npz')
    qi = int(np.flatnonzero(np.isclose(bt['qs'], 0.95))[0])
    thr = bt['thr'][qi]
    rows = load_rows(spec)
    known = {x.id for x in D.analyses}
    S, PL = {}, {}
    out, bad = [], []
    for r in rows:
        aid = r['analysis']
        j = r['neuron']
        r['act_median'] = float(act_med[j])
        r['bout_thr'] = float(thr[j])
        r['eligible'] = bool(act_med[j] >= ACT_MIN and thr[j] > 0)
        if aid not in known:
            r['note'] = 'analysis not in the domain (not on the page)'
            r['drop'] = 'not_page'
            out.append(r)
            continue
        fam = D.analysis(aid).family
        key = (aid, r['readout'], r['prefix'], r['subset'])
        if fam == 'A' and r['meth'] == 'ness':
            r['drop'] = 'ness_family_A_blocked'  # the page never shows NESS on paired transitions (as v2.20)
            out.append(r)
            continue
        if key not in S:
            S[key] = Search(*key)
        s = S[key].of(j)
        if s is None:
            r['note'] = 'neuron not among the round-1 tested neurons'
        else:
            r.update(s)
            if r['meth'] in ('nes', 'nesC') and r['round'] == 1:  # validation: our round 1 == the search's round 1
                if not (np.isclose(s['p1'], r['p'], rtol=1e-3, atol=1e-12) and np.isclose(s['level1'], r['threshold'], rtol=1e-6)):
                    bad.append({k: r[k] for k in ('meth', 'subset', 'readout', 'analysis', 'prefix', 'neuron', 'p', 'threshold')}
                               | {'p1': s['p1'], 'level1': s['level1']})
        # R6: transition drift ratio (mean / bout rate, family A, full cohort)
        if fam == 'A' and r['readout'] in ('mean', 'bouts') and r['subset'] is None and 't1' in r:
            an = D.analysis(aid)
            st = 1 if an.stages[0] in (1, 2) and an.stages[1] in (2, 3) else 4
            pk = (an.genotype, st, r['readout'], r['prefix'])
            if pk not in PL:
                PL[pk] = placebo_t(*pk)
            tp = float(PL[pk][j])
            r['t_placebo'] = tp
            r['placebo_stage'] = st
            r['drift_ratio'] = float(abs(r['t1']) / abs(tp)) if tp != 0 else None
        # decisions, in the declared order
        drop = None
        if spec == 'v1_mice' and r['meth'] in ('ness', 'nesC') and aid in HAB_ONLY_WHOLE:
            drop = 'R4_whole30_not_recomputed'
        elif aid == 'v3_2_vs_6_8':
            drop = 'R7_pooled_v3_2_vs_6_8'
        elif not r['eligible']:
            drop = 'R1_activity_floor'
        elif r['meth'] in ('nes', 'nesC') and r['round'] >= 2 and not ('p1' in r and r['p1'] <= r['level1']):
            drop = 'R2_marginal_fails_bonferroni'
        elif r['meth'] == 'ness' and not (r['status'] == 'kept' and r['p'] <= r['threshold']):
            drop = 'R3_ness_not_kept_or_above_level'
        elif r['readout'] == 'latency' and 'cens' in r and any(c > n / 2 for _, c, n in r['cens']):
            drop = 'R7_latency_censored_over_half'
        r['drop'] = drop
        out.append(r)
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    rep = {'spec': spec, 'sae': sae, 'n_rows': len(out), 'validation_round1_mismatch': bad,
           'n_searches': len(S), 'elapsed_s': round(time.time() - t0, 1), 'act_min': ACT_MIN, 'b_perm': B_PERM,
           'ineligible_neurons_lt256': [int(j) for j in range(min(256, len(thr))) if not (act_med[j] >= ACT_MIN and thr[j] > 0)],
           'commit': os.environ.get('CODE_COMMIT', ''), 'rows': out}
    (o / f'{spec}.json').write_text(json.dumps(rep, indent=0, default=float))
    from collections import Counter
    print(spec, len(out), 'rows;', dict(Counter(str(r['drop']) for r in out)), '; validation mismatches', len(bad),
          f'({time.time() - t0:.0f}s)', flush=True)
    for b in bad[:20]:
        print('  MISMATCH', b, flush=True)
    if bad:
        raise SystemExit('round-1 validation failed')


if __name__ == '__main__':
    main()
