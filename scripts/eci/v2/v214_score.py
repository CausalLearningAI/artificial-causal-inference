"""
ECI v2.14 scoring with SG cross-fit (pre-registration scripts/eci/v2/v214_prereg.md, Amendment 1 = user decision 2026-12-15:
SG is the most reliable annotator; judge and evaluate on SG).

Folds (selection set -> test set), all in run (window) space:
  A2B, B2A   PRIMARY: SG halves A / B (sorted SG pool ids, alternating; each half has one wt pool)
  lopo_<p>   leave-one-SG-pool-out (11 folds; the 11 test pools pooled)
  SG2HO      SECONDARY: pick on all 11 SG pools, test on the 12 non-SG pools (per annotator; nose-tail sensitivity without
             pools of nose-tail prevalence < 0.002)
Per fold: thresholds rate-matched to the selection set's prevalence; pick rule = v214_prereg (eligible, rate within
[0.5, 1.25] x prevalence, disc > gate, event F1 > best activity baseline; distinct pair maximising the F1 sum); selector =
arm median over seeds then best seed (NEW family); comparators: same dictionary WC family, v1_s0 WC family.
"""
import json
import time

import numpy as np

import v214_contact as VC

SG_A = ['het_ash1l_f_3', 'het_ash1l_m_2', 'het_kdm6b_f_1', 'het_kdm6b_m_3', 'het_kmt5b_f_2', 'wt_kmt5b_f_1']
SG_B = ['het_ash1l_m_1', 'het_ash1l_m_3', 'het_kdm6b_m_2', 'het_kmt5b_f_1', 'wt_ash1l_f_1']
BEH, NAME, TEMP, P = VC.BEH, VC.NAME, VC.TEMP, VC.P
log = VC.log


class Runs:
    def __init__(self, T):
        w = T.win.values
        assert (np.diff(w) >= 0).all()
        self.T = T
        self.st = np.r_[np.flatnonzero(np.r_[True, w[1:] != w[:-1]]), len(T)].astype(np.int64)
        s0 = self.st[:-1]
        self.rset, self.rpool, self.rann = T.set.values[s0], T.pool.values[s0], T.annotator.values[s0]
        self.rntok = T.ntprev_pool.values[s0] >= VC.NT_MIN
        self.frun = np.repeat(np.arange(len(s0)), np.diff(self.st))
        self.Y = {b: T[f'y_{b}'].values.astype(bool) for b in BEH}
        self.one = self.Y['nose_nose'] ^ self.Y['nt']
        sgp = sorted(set(self.rpool[self.rset == 1]))
        assert sorted(SG_A + SG_B) == sgp, (sgp, SG_A, SG_B)
        isA, isB = np.isin(self.rpool, SG_A), np.isin(self.rpool, SG_B)
        self.folds = {'A2B': (isA, isB), 'B2A': (isB, isA)}
        for p in sgp:
            self.folds[f'lopo_{p}'] = ((self.rset == 1) & (self.rpool != p), self.rpool == p)
        self.folds['SG2HO'] = (self.rset == 1, self.rset == 2)
        self.fsel = {f: s[self.frun] for f, (s, _) in self.folds.items()}
        self.ftest = {f: t[self.frun] for f, (_, t) in self.folds.items()}
        self.prev = {f: {b: float(self.Y[b][self.fsel[f]].mean()) for b in BEH} for f in self.folds}
        self.rc = VC._numba()


def fold_stats(Ru, X, f):
    """X (n, w) float32 -> selection stats + test-run counts / test disc for fold f."""
    sel_r, test_r = Ru.folds[f]
    fs, ft = Ru.fsel[f], Ru.ftest[f]
    o = {}
    for nm, fm in (('sel', fs), ('test', ft)):
        rr = np.flatnonzero(fm & Ru.one)
        d = VC.auroc_cols(X[rr], Ru.Y['nose_nose'][rr])
        o[f'{nm}_disc_nose_nose'], o[f'{nm}_disc_nt'] = d, 1 - d
    keep = np.flatnonzero(sel_r | test_r)
    fk = np.concatenate([np.arange(Ru.st[r], Ru.st[r + 1]) for r in keep])
    stk = np.r_[0, np.cumsum(Ru.st[keep + 1] - Ru.st[keep])].astype(np.int64)
    Xk = X[fk]
    for b in BEH:
        thr = VC.rate_thr(X[fs], Ru.prev[f][b])
        B = np.ascontiguousarray((Xk >= thr[None]).T)
        o[f'rate_{b}'] = B[:, fs[fk]].mean(1)
        o[f'test_rate_{b}'] = B[:, ft[fk]].mean(1)
        rc = Ru.rc(B, Ru.Y[b][fk], stk, VC.TAU)
        sm = sel_r[keep] & (Ru.rntok[keep] if b == 'nt' else True)  # nose-tail selection: pools >= NT_MIN only
        o[f'sel_f1_{b}'] = VC.f1_of(rc[:, sm].sum(1))[0]
        o[f'test_rc_{b}'] = rc[:, test_r[keep]].astype(np.int32)
    o['test_runs'] = np.flatnonzero(test_r)
    return o


def pick_pair(st, el, fb, gate, prev):
    cand, f1 = {}, {}
    for b in BEH:
        r = st[f'rate_{b}']
        adm = (r >= VC.RATE_LO * prev[b]) & (r <= VC.RATE_HI * prev[b])
        f1[b] = st[f'sel_f1_{b}']
        cand[b] = el & adm & (st[f'sel_disc_{b}'] > gate) & (f1[b] > fb[b])
    if not cand['nose_nose'].any() or not cand['nt'].any():
        return None
    order = {b: np.flatnonzero(cand[b])[np.argsort(-f1[b][cand[b]], kind='stable')] for b in BEH}
    a, c = order['nose_nose'], order['nt']
    if a[0] != c[0]:
        pr = (int(a[0]), int(c[0]))
    else:
        opts = ([(int(a[0]), int(c[1]))] if len(c) > 1 else []) + ([(int(a[1]), int(c[0]))] if len(a) > 1 else [])
        if not opts:
            return None
        pr = max(opts, key=lambda p: (f1['nose_nose'][p[0]] + f1['nt'][p[1]], -opts.index(p)))
    return float(f1['nose_nose'][pr[0]] + f1['nt'][pr[1]]), pr[0], pr[1]


def pool_counts(Ru, rc_runs, runs, pools):
    """per-test-run counts (nr, 4) -> (len(pools), 4) summed per pool."""
    rp = Ru.rpool[runs]
    return np.stack([rc_runs[rp == p].sum(0) for p in pools])


def score(T, R, keys, out=None):
    out = out or VC.OUT
    t0 = time.time()
    Ru = Runs(T)
    folds = list(Ru.folds)
    # ---- SG per-pool prevalence (reported first)
    prevtab = {}
    for p in sorted(set(Ru.rpool)):
        m = T.pool.values == p
        prevtab[p] = {'annotator': str(T.annotator.values[m][0]), 'set': int(T.set.values[m][0]),
                      'nose_nose_pilot': float(Ru.Y['nose_nose'][m].mean()), 'nt_pilot': float(Ru.Y['nt'][m].mean()),
                      'nt_full_pool': float(T.ntprev_pool.values[m][0]), 'nose_nose_full_pool': float(T.nnprev_pool.values[m][0]),
                      'half': 'A' if p in SG_A else ('B' if p in SG_B else '-')}
    # ---- baselines per fold
    base = {f: {} for f in folds}
    for nm in ['n_fg'] + [f'nc_{c}' for c in VC.CNAMES]:
        v = T[nm].values.astype(np.float32)
        for f in folds:
            for b in BEH:
                au = VC.auroc_cols(v[Ru.fsel[f]][:, None], Ru.Y[b][Ru.fsel[f]])[0]
                vo = v if au >= 0.5 else (v.max() - v)
                for tp in TEMP:
                    X = VC.r1((vo[:, None] + 1e-3), Ru.st) if tp == 'R1' else (vo[:, None] + 1e-3)
                    st = fold_stats(Ru, X.astype(np.float32), f)
                    base[f][(nm, b, tp)] = {'rate': float(st[f'rate_{b}'][0]), 'sel_f1': float(st[f'sel_f1_{b}'][0]),
                                            'test_rc': st[f'test_rc_{b}'][0], 'test_runs': st['test_runs']}
    fb, fbk = {}, {}
    for f in folds:
        fb[f], fbk[f] = {}, {}
        for b in BEH:
            pv = Ru.prev[f][b]
            ok = [(k, v) for k, v in base[f].items() if k[1] == b and VC.RATE_LO * pv <= v['rate'] <= VC.RATE_HI * pv]
            k_, v_ = max(ok, key=lambda kv: kv[1]['sel_f1'])
            fb[f][b], fbk[f][b] = v_['sel_f1'], k_
    log(f'baselines per fold done ({time.time() - t0:.0f}s); A2B: {fbk["A2B"]} {fb["A2B"]}')
    # ---- per model x setting x fold statistics
    models = keys + ['v1_s0']
    ST, EL = {}, {}
    for m in models:
        EL[m] = np.load(VC.AL / f'{m}_neurons.npz')['eligible'][:P].astype(bool)
        for s in R[m]:
            for tp in TEMP:
                X = R[m][s].astype(np.float32)
                X = VC.r1(X, Ru.st) if tp == 'R1' else X
                for f in folds:
                    ST[(m, s, tp, f)] = fold_stats(Ru, X, f)
        log(f'  scored {m} ({time.time() - t0:.0f}s)')
    fam = {'NEW': [s for s in VC.SNAMES if s != 'WC'], 'WC': ['WC']}
    arms = {}
    for k in keys:
        arms.setdefault(k.split('_s')[0], []).append(k)

    def best(m, family, gate, f):
        res = None
        for s in fam[family]:
            if s not in R[m]:
                continue
            for tp in TEMP:
                p = pick_pair(ST[(m, s, tp, f)], EL[m], fb[f], gate, Ru.prev[f])
                if p and (res is None or p[0] > res[0]):
                    res = (p[0], p[1], p[2], s, tp)
        return res

    def first_valid(m, family, f):
        for g in VC.GATES:
            p = best(m, family, g, f)
            if p:
                return {'key': m, 'gate': g, 'pick': p}
        return None

    picks = {}
    for f in folds:
        pk = {}
        for family in ('NEW', 'WC'):
            for g in VC.GATES:
                sc = {k: best(k, family, g, f) for k in keys}
                med = {a_: float(np.median([sc[k][0] if sc[k] else 0.0 for k in ks])) for a_, ks in arms.items()}
                arm = max(med, key=lambda a_: (med[a_], -list(arms).index(a_)))
                kk = max(arms[arm], key=lambda k: (sc[k][0] if sc[k] else 0.0, -arms[arm].index(k)))
                if sc[kk] is not None:
                    pk[family] = {'key': kk, 'gate': g, 'pick': sc[kk], 'arm_median': med,
                                  'per_dict': {k: (list(v) if v else None) for k, v in sc.items()}}
                    break
        pk['wc_same_dict'] = first_valid(pk['NEW']['key'], 'WC', f) if 'NEW' in pk else None
        pk['v1'] = first_valid('v1_s0', 'WC', f)
        picks[f] = pk
        log(f'fold {f}: NEW {pk.get("NEW", {}).get("key")} {pk.get("NEW", {}).get("pick")} | WC same dict '
            f'{(pk["wc_same_dict"] or {}).get("pick")} | v1 {(pk["v1"] or {}).get("pick")}')

    def counts(entry, f, b):
        """test-run counts (nr_test, 4) of an entry's pick for behaviour b in fold f, and test disc."""
        sc_, jn, jt, s, tp = entry['pick']
        j = jn if b == 'nose_nose' else jt
        st = ST[(entry['key'], s, tp, f)]
        return st[f'test_rc_{b}'][j], st['test_runs'], float(st[f'test_disc_{b}'][j]), int(j)

    def base_counts(f, b):
        v = base[f][fbk[f][b]]
        return v['test_rc'], v['test_runs']

    rng = np.random.default_rng(VC.BOOT_RNG)
    comps = ('NEW', 'wc_same_dict', 'v1', 'WC')

    def entry_of(f, c):
        return picks[f].get(c)

    # ---- PRIMARY: 2-fold SG cross-fit
    prim = {'directions': {}, 'mean': {}, 'diff_vs': {}}
    boot_idx = {}
    for f in ('A2B', 'B2A'):
        tp_ = sorted(set(Ru.rpool[Ru.folds[f][1]]))
        boot_idx[f] = (tp_, rng.integers(0, len(tp_), (VC.NBOOT, len(tp_))))
    PC = {}  # (f, comp, b) -> per test pool counts
    for f in ('A2B', 'B2A'):
        d = {}
        for c in comps + ('baseline',):
            e = entry_of(f, c) if c != 'baseline' else True
            if e is None:
                d[c] = None
                continue
            row = {} if c == 'baseline' else {'key': e['key'], 'gate': e['gate'], 'setting': f'{e["pick"][3]}/{e["pick"][4]}',
                                                'sel_score': e['pick'][0]}
            for b in BEH:
                if c == 'baseline':
                    rc, runs = base_counts(f, b)
                    disc, j = float('nan'), -1
                    row[b] = {'which': list(fbk[f][b])}
                else:
                    rc, runs, disc, j = counts(e, f, b)
                    row[b] = {'neuron': j, 'test_disc': disc}
                pc = pool_counts(Ru, rc, runs, boot_idx[f][0])
                PC[(f, c, b)] = pc
                f1, rec, pre = VC.f1_of(pc.sum(0))
                row[b].update({'test_f1': float(f1), 'test_rec': float(rec), 'test_pre': float(pre),
                               'test_bouts': int(pc.sum(0)[0])})
            if c not in ('baseline',):
                row['functionally_distinct'] = bool(row['nose_nose']['test_disc'] > 0.5 and row['nt']['test_disc'] > 0.5)
            d[c] = row
        prim['directions'][f] = d

    def boot_mean_f1(c):
        """mean over the 2 directions of test F1 per behaviour: point + bootstrap draws (pools resampled within each half)."""
        out = {}
        for b in BEH:
            if any((f, c, b) not in PC for f in ('A2B', 'B2A')):
                return None
            pts = [VC.f1_of(PC[(f, c, b)].sum(0))[0] for f in ('A2B', 'B2A')]
            draws = [VC.f1_of(PC[(f, c, b)][boot_idx[f][1]].sum(1))[0] for f in ('A2B', 'B2A')]
            out[b] = (float(np.mean(pts)), (draws[0] + draws[1]) / 2)
        return out
    MB = {c: boot_mean_f1(c) for c in comps + ('baseline',)}
    for c, v in MB.items():
        if v:
            prim['mean'][c] = {b: {'f1': v[b][0], 'ci': [float(np.quantile(v[b][1], 0.025)), float(np.quantile(v[b][1], 0.975))]}
                               for b in BEH}
    if MB['NEW']:
        for c in ('wc_same_dict', 'v1', 'WC', 'baseline'):
            if MB[c]:
                prim['diff_vs'][c] = {b: {'diff': MB['NEW'][b][0] - MB[c][b][0],
                                          'ci': [float(np.quantile(MB['NEW'][b][1] - MB[c][b][1], 0.025)),
                                                 float(np.quantile(MB['NEW'][b][1] - MB[c][b][1], 0.975))]} for b in BEH}
    win = None
    if MB['NEW'] and MB['wc_same_dict'] and MB['v1']:
        dv = prim['diff_vs']
        c1 = all(dv['wc_same_dict'][b]['diff'] > 0 and dv['v1'][b]['diff'] > 0 for b in BEH) and \
            any(dv['wc_same_dict'][b]['ci'][0] > 0 for b in BEH)
        c2 = all(prim['directions'][f]['NEW']['functionally_distinct'] for f in ('A2B', 'B2A'))
        c3 = all(dv['baseline'][b]['diff'] > 0 for b in BEH)
        win = {'i_beats_wc_same_dict_and_v1': bool(c1), 'ii_functionally_distinct_both_directions': bool(c2),
               'iii_beats_activity_baseline': bool(c3), 'WIN': bool(c1 and c2 and c3)}
    prim['win'] = win
    # ---- LOPO (reported)
    lopo = {}
    sgp = SG_A + SG_B
    li = rng.integers(0, len(sgp), (VC.NBOOT, len(sgp)))
    LP = {}
    for c in comps + ('baseline',):
        ok = True
        pcs = {b: [] for b in BEH}
        neur = {b: [] for b in BEH}
        for p in sgp:
            f = f'lopo_{p}'
            e = entry_of(f, c) if c != 'baseline' else True
            if e is None:
                ok = False
                break
            for b in BEH:
                if c == 'baseline':
                    rc, runs = base_counts(f, b)
                else:
                    rc, runs, _, j = counts(e, f, b)
                    neur[b].append(f'{e["key"]}#{j}@{e["pick"][3]}/{e["pick"][4]}')
                pcs[b].append(rc.sum(0))
        if not ok:
            lopo[c] = None
            continue
        LP[c] = {b: np.stack(pcs[b]) for b in BEH}
        lopo[c] = {b: {'f1': float(VC.f1_of(LP[c][b].sum(0))[0]),
                       'ci': [float(q) for q in np.quantile(VC.f1_of(LP[c][b][li].sum(1))[0], [0.025, 0.975])],
                       'picks': neur[b]} for b in BEH}
    for c in ('wc_same_dict', 'v1', 'baseline'):
        if 'NEW' in LP and c in LP:
            for b in BEH:
                d_ = VC.f1_of(LP['NEW'][b][li].sum(1))[0] - VC.f1_of(LP[c][b][li].sum(1))[0]
                lopo[f'diff_vs_{c}_{b}'] = {'diff': lopo['NEW'][b]['f1'] - lopo[c][b]['f1'],
                                            'ci': [float(q) for q in np.quantile(d_, [0.025, 0.975])]}
    # ---- SECONDARY: SG -> non-SG
    sec = {}
    f = 'SG2HO'
    hop = sorted(set(Ru.rpool[Ru.rset == 2]))
    hok = [p for p in hop if prevtab[p]['nt_full_pool'] >= VC.NT_MIN]
    hi_all = rng.integers(0, len(hop), (VC.NBOOT, len(hop)))
    hi_ok = rng.integers(0, len(hok), (VC.NBOOT, len(hok)))
    for c in comps + ('baseline',):
        e = entry_of(f, c) if c != 'baseline' else True
        if e is None:
            sec[c] = None
            continue
        row = {} if c == 'baseline' else {'key': e['key'], 'gate': e['gate'], 'setting': f'{e["pick"][3]}/{e["pick"][4]}'}
        for b in BEH:
            if c == 'baseline':
                rc, runs = base_counts(f, b)
                row[b] = {'which': list(fbk[f][b])}
            else:
                rc, runs, disc, j = counts(e, f, b)
                row[b] = {'neuron': j, 'test_disc': disc}
            pc = pool_counts(Ru, rc, runs, hop)
            pk_ = pool_counts(Ru, rc, runs, hok)
            row[b]['test_f1'] = float(VC.f1_of(pc.sum(0))[0])
            row[b]['test_f1_ci'] = [float(q) for q in np.quantile(VC.f1_of(pc[hi_all].sum(1))[0], [0.025, 0.975])]
            row[b]['test_f1_sens'] = float(VC.f1_of(pk_.sum(0))[0])
            row[b]['test_f1_sens_ci'] = [float(q) for q in np.quantile(VC.f1_of(pk_[hi_ok].sum(1))[0], [0.025, 0.975])]
            ra = Ru.rann[runs]
            row[b]['per_annotator'] = {an: {'f1': float(VC.f1_of(rc[ra == an].sum(0))[0]), 'bouts': int(rc[ra == an].sum(0)[0])}
                                       for an in sorted(set(ra))}
        sec[c] = row
    sec['nt_low_pools_excluded_in_sens'] = [p for p in hop if p not in hok]
    # ---- exploratory: per dictionary in the 2 directions (NEW vs WC family, own gate fallback), fixed neurons on SG2HO
    per = {}
    for k in keys:
        per[k] = {}
        for f in ('A2B', 'B2A'):
            for family in ('NEW', 'WC'):
                e = first_valid(k, family, f)
                if e is None:
                    per[k][f'{f}|{family}'] = None
                    continue
                r_ = {'gate': e['gate'], 'setting': f'{e["pick"][3]}/{e["pick"][4]}'}
                for b in BEH:
                    rc, runs, disc, j = counts(e, f, b)
                    r_[b] = {'neuron': j, 'test_f1': float(VC.f1_of(rc.sum(0))[0]), 'test_disc': disc}
                per[k][f'{f}|{family}'] = r_
    fixed = {}
    for (m, j, b) in (('PREDk16_s2903', 471, 'nose_nose'), ('PREDk16_s2901', 135, 'nt'), ('PREDk16_s2903', 463, 'nt'),
                      ('V_s1001', 222, 'nose_nose'), ('V_s1001', 453, 'nt')):
        if m not in R:
            continue
        fixed[f'{m}#{j}|{b}'] = {}
        for s in VC.SNAMES:
            for tp in TEMP:
                vals = {}
                for f in ('A2B', 'B2A', 'SG2HO'):
                    st = ST[(m, s, tp, f)]
                    vals[f] = float(VC.f1_of(st[f'test_rc_{b}'][j].sum(0))[0])
                vals['test_disc_SG2HO'] = float(ST[(m, s, tp, 'SG2HO')][f'test_disc_{b}'][j])
                fixed[f'{m}#{j}|{b}'][f'{s}/{tp}'] = vals
    rep = {'sg_halves': {'A': SG_A, 'B': SG_B}, 'pool_prevalence': prevtab, 'prevalence_sel': Ru.prev,
           'primary_2fold': prim, 'lopo': lopo, 'secondary_SG2HO': sec, 'per_dict_2fold': per, 'fixed_neurons': fixed,
           'baseline_choice': {f: {b: list(fbk[f][b]) for b in BEH} for f in folds},
           'picks': {f: {c: (None if v is None else {kk: (list(vv) if isinstance(vv, tuple) else vv) for kk, vv in v.items()})
                         for c, v in pk.items()} for f, pk in picks.items()}}
    out.mkdir(parents=True, exist_ok=True)
    (out / 'report.json').write_text(json.dumps(rep, indent=1, default=float))
    write_tables(rep, out)
    log(f'score done ({time.time() - t0:.0f}s) -> {out / "report.json"}')
    return rep


def _f(x, ci=None):
    return f'{x:.3f}' + (f' [{ci[0]:.3f}, {ci[1]:.3f}]' if ci else '')


def write_tables(rep, out):
    L = ['# v2.14 pilot: contact-local readouts, SG cross-fit (mice v1, label-blind 60 s windows, first 512 latents)', '',
         'Pre-declared: scripts/eci/v2/v214_prereg.md (incl. Amendment 1: SG cross-fit primary). Generated by '
         'scripts/eci/v2/v214_score.py. Metric = event F1 at +-1 s (v2.12s bout definition) on the pilot windows. '
         'disc = nose-nose vs nose-tail AUROC on frames with one behaviour, pick\'s own direction.', '',
         '## Per-pool prevalence (pilot frames / full pool)', '', '| pool | annotator | SG half | nose-nose pilot | nose-nose full | '
         'nose-tail pilot | nose-tail full |', '|---|---|---|---|---|---|---|']
    for p, v in sorted(rep['pool_prevalence'].items(), key=lambda kv: (kv[1]['set'], kv[1]['annotator'], kv[0])):
        L.append(f'| {p} | {v["annotator"]} | {v["half"]} | {v["nose_nose_pilot"]:.4f} | {v["nose_nose_full_pool"]:.4f} | '
                 f'{v["nt_pilot"]:.4f} | {v["nt_full_pool"]:.4f} |')
    pr = rep['primary_2fold']
    L += ['', '## PRIMARY: SG 2-fold cross-fit (pick on one half, test on the other)', '',
          '| direction | model | key | gate | readout | nose-nose # | test F1 (R / P, bouts) | test disc | nose-tail # | '
          'test F1 (R / P, bouts) | test disc | func. distinct |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for f, d in pr['directions'].items():
        for c, row in d.items():
            if row is None:
                L.append(f'| {f} | {c} | no valid pair | | | | | | | | | |')
                continue
            if c == 'baseline':
                L.append(f'| {f} | activity baseline | {row["nose_nose"]["which"][0]}/{row["nose_nose"]["which"][2]} ; '
                         f'{row["nt"]["which"][0]}/{row["nt"]["which"][2]} | | | | {row["nose_nose"]["test_f1"]:.3f} | | | '
                         f'{row["nt"]["test_f1"]:.3f} | | |')
                continue
            q = [row[b] for b in BEH]
            L.append(f'| {f} | {c} | {row["key"]} | {row["gate"]:.2f} | {row["setting"]} | ' + ' | '.join(
                f'#{x["neuron"]} | {x["test_f1"]:.3f} ({x["test_rec"]:.2f} / {x["test_pre"]:.2f}, {x["test_bouts"]}) | '
                f'{x["test_disc"]:.3f}' for x in q) + f' | {row["functionally_distinct"]} |')
    L += ['', 'Mean of the two directions (95% CI: pools resampled within each test half, 2,000 draws):', '',
          '| model | nose-nose test F1 | nose-tail test F1 |', '|---|---|---|']
    for c, v in pr['mean'].items():
        L.append(f'| {c} | {_f(v["nose_nose"]["f1"], v["nose_nose"]["ci"])} | {_f(v["nt"]["f1"], v["nt"]["ci"])} |')
    L += ['', '| NEW minus | nose-nose | nose-tail |', '|---|---|---|']
    for c, v in pr['diff_vs'].items():
        L.append(f'| {c} | {v["nose_nose"]["diff"]:+.3f} [{v["nose_nose"]["ci"][0]:+.3f}, {v["nose_nose"]["ci"][1]:+.3f}] | '
                 f'{v["nt"]["diff"]:+.3f} [{v["nt"]["ci"][0]:+.3f}, {v["nt"]["ci"][1]:+.3f}] |')
    L += ['', f'**Win test (primary): {pr["win"]}**', '', '## Leave-one-SG-pool-out (11 test pools pooled; pool bootstrap)', '',
          '| model | nose-nose test F1 | nose-tail test F1 |', '|---|---|---|']
    for c in ('NEW', 'wc_same_dict', 'v1', 'WC', 'baseline'):
        v = rep['lopo'].get(c)
        if v:
            L.append(f'| {c} | {_f(v["nose_nose"]["f1"], v["nose_nose"]["ci"])} | {_f(v["nt"]["f1"], v["nt"]["ci"])} |')
    for k, v in rep['lopo'].items():
        if k.startswith('diff_vs_'):
            L.append(f'- NEW {k[5:]}: {v["diff"]:+.3f} [{v["ci"][0]:+.3f}, {v["ci"][1]:+.3f}]')
    if rep['lopo'].get('NEW'):
        L.append('- NEW picks per left-out pool: nose-nose ' + ', '.join(rep['lopo']['NEW']['nose_nose']['picks']) +
                 ' | nose-tail ' + ', '.join(rep['lopo']['NEW']['nt']['picks']))
    sec = rep['secondary_SG2HO']
    L += ['', '## SECONDARY: pick on all SG, test on the 12 non-SG pools', '',
          f'Nose-tail sensitivity excludes pools with full-pool nose-tail prevalence < {VC.NT_MIN}: '
          f'{sec["nt_low_pools_excluded_in_sens"]}', '',
          '| model | key / readout | behaviour | neuron | test F1 [pool CI] | sens. F1 [CI] | disc | per annotator F1 (bouts) |',
          '|---|---|---|---|---|---|---|---|']
    for c in ('NEW', 'wc_same_dict', 'v1', 'WC', 'baseline'):
        row = sec.get(c)
        if not row:
            continue
        for b in BEH:
            x = row[b]
            kk = f'{row["key"]} {row["setting"]}' if c != 'baseline' else f'{x["which"][0]}/{x["which"][2]}'
            L.append(f'| {c} | {kk} | {NAME[b]} | {"#" + str(x["neuron"]) if "neuron" in x else ""} | '
                     f'{_f(x["test_f1"], x["test_f1_ci"])} | {_f(x["test_f1_sens"], x["test_f1_sens_ci"])} | '
                     f'{x.get("test_disc", float("nan")):.3f} | ' +
                     '; '.join(f'{an} {v["f1"]:.3f} ({v["bouts"]})' for an, v in x['per_annotator'].items()) + ' |')
    L += ['', '## Per dictionary (exploratory, 2-fold directions): test F1 nose-nose / nose-tail (disc)', '',
          '| key | A2B NEW | A2B WC | B2A NEW | B2A WC |', '|---|---|---|---|---|']
    for k, d in rep['per_dict_2fold'].items():
        cells = []
        for f in ('A2B', 'B2A'):
            for fam in ('NEW', 'WC'):
                r_ = d.get(f'{f}|{fam}')
                cells.append('-' if not r_ else f'{r_["setting"]} #{r_["nose_nose"]["neuron"]} {r_["nose_nose"]["test_f1"]:.3f} '
                             f'({r_["nose_nose"]["test_disc"]:.2f}) / #{r_["nt"]["neuron"]} {r_["nt"]["test_f1"]:.3f} '
                             f'({r_["nt"]["test_disc"]:.2f})')
        L.append(f'| {k} | ' + ' | '.join(cells) + ' |')
    L += ['', '## Fixed neurons under every readout (exploratory): test F1 A2B / B2A / SG2HO', '']
    for nm, d in rep['fixed_neurons'].items():
        L.append(f'- {nm}: ' + '; '.join(f'{s} {v["A2B"]:.3f}/{v["B2A"]:.3f}/{v["SG2HO"]:.3f}' for s, v in d.items()))
    (out / 'tables.md').write_text('\n'.join(L) + '\n')
