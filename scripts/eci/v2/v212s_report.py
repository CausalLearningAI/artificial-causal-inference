"""
v2.12s report: neuron pick rules (SG only) -> held-out outcomes, win test, C-input validation. Pre-declared in
scripts/eci/v2/v212s_prereg.md. Reads results/vision/eci_v212s/score/<key>.npz (v212s_score.py) and the v2.12a lab-check
bootstrap draws (labcheck/<key>_boot.npz: the same 2,000 resamples of the 12 non-SG pools, rng 20261214). Seconds of CPU.
-> results/vision/eci_v212s/tables.md, report.json
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats

REPO = Path('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference')
SC = REPO / 'results/vision/eci_v212s/score'
LC = REPO / 'results/vision/eci_v212a/labcheck'
OUT = REPO / 'results/vision/eci_v212s'
SEEDS = [f'PREDk16_s{s}' for s in range(2901, 2907)]
KEYS = ['v1_s0'] + SEEDS
BEH = ('nose_nose', 'nt')
BN = {'nose_nose': 'nose-nose', 'nt': 'nose-tail'}
OTHER = {'nose_nose': 'nt', 'nt': 'nose_nose'}
CELLS4 = {'nose_nose': [0, 1, 2, 3], 'nt': [4, 5, 6, 7]}  # ALL8 order: S H->O, S O->P, F H->O, F O->P
SIG = {'nose_nose': [0, 1, 2, 3], 'nt': [5, 6]}  # the v2.12a lab-check significant human cells
TAU1 = 1  # index of tau = 5 frames (1 s) in TAUS = [2, 5]
RULES = ['ap', 'spec', 'ap_joint', 'sauc', 'evf1', 'sgpc', 'spec_pc']
PRIMARY_NEW = 'spec'


def f1(ev, s, ti):
    """ev (w, 2, ntau, 4) counts -> event F1 (w,) on set s (0 sg, 1 ho), tolerance index ti; also recall / precision."""
    b, h, e, c = (ev[:, s, ti, k].astype(float) for k in range(4))
    r = np.divide(h, b, out=np.zeros_like(h), where=b > 0)
    p = np.divide(c, e, out=np.zeros_like(c), where=e > 0)
    return np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0), r, p


def rcols(D, h):
    X = D - D.mean(0)
    y = h - h.mean()
    den = np.sqrt((X ** 2).sum(0) * (y ** 2).sum())
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, (X * y[:, None]).sum(0) / den, np.nan)


def load(key):
    z = dict(np.load(SC / f'{key}.npz'))
    el = z['eligible'].astype(bool)
    pnon, psg = z['pnon'].astype(bool), z['psg'].astype(bool)
    H = z['H_events']
    heff = H.mean(1)  # human effect on the 24 annotated pools
    m = {'el': el, 'fire': z['fire'], 'pnon': pnon, 'psg': psg, 'D': z['D_events'], 'H': H, 'heff': heff,
         'Dps': z['ps_D_events'], 'pseudo': list(z['pseudo'])}
    for nm in ('sg', 'ho'):
        for b in BEH:
            for k in ('ap', 'auc', 'sauc', 'disc'):
                m[f'{nm}_{k}_{b}'] = z[f'{nm}_{k}_{b}']
                m[f'ps_{nm}_{k}_{b}'] = z[f'ps_{nm}_{k}_{b}']
            m[f'{nm}_spec_{b}'] = 0.5 * (z[f'{nm}_sauc_{b}'] + z[f'{nm}_disc_{b}'])
            m[f'ps_{nm}_spec_{b}'] = 0.5 * (z[f'ps_{nm}_sauc_{b}'] + z[f'ps_{nm}_disc_{b}'])
            si = 0 if nm == 'sg' else 1
            m[f'{nm}_evf1_{b}'], m[f'{nm}_evrec_{b}'], m[f'{nm}_evprec_{b}'] = f1(z[f'ev_{b}'], si, TAU1)
            m[f'{nm}_evf1s_{b}'] = f1(z[f'ev_{b}'], si, 0)[0]
            m[f'ps_{nm}_evf1_{b}'], m[f'ps_{nm}_evrec_{b}'], m[f'ps_{nm}_evprec_{b}'] = f1(z[f'ps_ev_{b}'], si, TAU1)
            m[f'{nm}_va_{b}'] = z[f'{nm}_va_{b}']
    for b in BEH:
        for nm, pm in (('ho', pnon), ('sg', psg)):
            m[f'{nm}_pc_{b}'] = np.nanmean([rcols(m['D'][k][pm], H[k][pm]) for k in SIG[b]], 0)
            m[f'ps_{nm}_pc_{b}'] = np.nanmean([rcols(m['Dps'][k][pm], H[k][pm]) for k in SIG[b]], 0)
            m[f'{nm}_signs4_{b}'] = sum((np.sign(m['D'][k][pm].mean(0)) == np.sign(heff[k])).astype(int) for k in CELLS4[b])
            m[f'{nm}_signsig_{b}'] = sum((np.sign(m['D'][k][pm].mean(0)) == np.sign(heff[k])).astype(int) for k in SIG[b])
            m[f'ps_{nm}_signs4_{b}'] = sum((np.sign(m['Dps'][k][pm].mean(0)) == np.sign(heff[k])).astype(int)
                                           for k in CELLS4[b])
    return m


def ranks(v, ok):
    r = np.full(len(v), np.nan)
    r[ok] = stats.rankdata(v[ok]) / ok.sum()
    return r


def pick(m, rule):
    """-> {b: neuron} from SG statistics only."""
    el = m['el']
    if rule == 'ap':
        return {b: int(np.argmax(np.where(el, np.nan_to_num(m[f'sg_ap_{b}'], nan=-np.inf), -np.inf))) for b in BEH}
    sc, ok = {}, {}
    for b in BEH:
        if rule == 'spec':
            ok[b] = el & (m[f'sg_sauc_{b}'] > 0.5) & (m[f'sg_disc_{b}'] > 0.5)
            sc[b] = m[f'sg_spec_{b}']
        elif rule == 'ap_joint':
            ok[b], sc[b] = el.copy(), m[f'sg_ap_{b}']
        elif rule == 'sauc':
            ok[b], sc[b] = el.copy(), m[f'sg_sauc_{b}']
        elif rule == 'evf1':
            ok[b], sc[b] = el.copy(), m[f'sg_evf1_{b}']
        elif rule == 'sgpc':
            ok[b], sc[b] = el.copy(), m[f'sg_pc_{b}']
        elif rule == 'spec_pc':
            ok[b] = el & (m[f'sg_sauc_{b}'] > 0.5) & (m[f'sg_disc_{b}'] > 0.5) & np.isfinite(m[f'sg_pc_{b}'])
            sc[b] = 0.5 * (ranks(m[f'sg_spec_{b}'], ok[b]) + ranks(m[f'sg_pc_{b}'], ok[b]))
        ok[b] &= np.isfinite(sc[b])
    s = {b: np.where(ok[b], sc[b], -np.inf) for b in BEH}
    o = {b: np.argsort(-s[b]) for b in BEH}
    a, c = int(o['nose_nose'][0]), int(o['nt'][0])
    if a != c:
        return {'nose_nose': a, 'nt': c}
    a2, c2 = int(o['nose_nose'][1]), int(o['nt'][1])
    if s['nose_nose'][a] + s['nt'][c2] >= s['nose_nose'][a2] + s['nt'][c]:
        return {'nose_nose': a, 'nt': c2}
    return {'nose_nose': a2, 'nt': c}


def boot_pc(m, j, b, bidx):
    """pool-bootstrap PC_b (events, held-out pools) of neuron j -> (NB,), as v212a_labcheck (nan -> 0)."""
    inon = np.flatnonzero(m['pnon'])
    tot = np.zeros(len(bidx))
    for k in SIG[b]:
        d, h = m['D'][k][inon, j][bidx], m['H'][k][inon][bidx]
        d = d - d.mean(1, keepdims=True)
        h = h - h.mean(1, keepdims=True)
        with np.errstate(invalid='ignore', divide='ignore'):
            tot += np.nan_to_num((d * h).sum(1) / np.sqrt((d ** 2).sum(1) * (h ** 2).sum(1)))
    return tot / len(SIG[b])


def boot_pc_ps(m, i, b, bidx):
    inon = np.flatnonzero(m['pnon'])
    tot = np.zeros(len(bidx))
    for k in SIG[b]:
        d, h = m['Dps'][k][inon, i][bidx], m['H'][k][inon][bidx]
        d = d - d.mean(1, keepdims=True)
        h = h - h.mean(1, keepdims=True)
        with np.errstate(invalid='ignore', divide='ignore'):
            tot += np.nan_to_num((d * h).sum(1) / np.sqrt((d ** 2).sum(1) * (h ** 2).sum(1)))
    return tot / len(SIG[b])


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def fmt(x, d=2, sign=True):
    if x is None or not np.isfinite(x):
        return 'n/a'
    return f'{x:+.{d}f}' if sign else f'{x:.{d}f}'


def main():
    M = {k: load(k) for k in KEYS}
    bidx = np.load(LC / 'PREDk16_s2901_boot.npz')['bidx']
    for k in KEYS:
        assert (np.load(LC / f'{k}_boot.npz')['bidx'] == bidx).all()
    rep = {'keys': KEYS, 'rules': RULES, 'primary_new': PRIMARY_NEW, 'repro': {}, 'picks': {}, 'activity': {}}
    L = []
    # ---------------- reproduction of the lab check (current rule)
    repro_ok = True
    for k in KEYS:
        lc = json.loads((LC / f'{k}.json').read_text())['budgets']['512']
        pk = pick(M[k], 'ap')
        e = lc['readouts']['events']
        pc = {b: float(M[k][f'ho_pc_{b}'][pk[b]]) for b in BEH}
        comb = float(np.nanmean([rcols(M[k]['D'][c][M[k]['pnon']][:, [pk[BEH[0] if c < 4 else BEH[1]]]],
                                       M[k]['H'][c][M[k]['pnon']])[0] for c in SIG['nose_nose'] + SIG['nt']]))
        bc = (boot_pc(M[k], pk['nose_nose'], 'nose_nose', bidx) * 4 + boot_pc(M[k], pk['nt'], 'nt', bidx) * 2) / 6
        ok = (pk == lc['picks'] and all(abs(pc[b] - e['PC_non_beh'][b]) < 1e-6 for b in BEH)
              and abs(comb - e['PC_non']) < 1e-6 and np.allclose(ci(bc), e['PC_non_ci'], atol=1e-6))
        repro_ok &= ok
        rep['repro'][k] = {'picks': pk, 'labcheck_picks': lc['picks'], 'pc': pc, 'labcheck_pc': e['PC_non_beh'],
                           'pc6': comb, 'labcheck_pc6': e['PC_non'], 'ci6': ci(bc), 'labcheck_ci6': e['PC_non_ci'], 'ok': bool(ok)}
    rep['repro_all_ok'] = bool(repro_ok)
    # ---------------- picks and held-out outcomes
    BOOT = {}
    for k in KEYS:
        m = M[k]
        el = m['el']
        fe = m['fire'][el]
        dec = np.quantile(fe, np.linspace(0, 1, 11))
        fdec = np.clip(np.searchsorted(dec, m['fire'], side='right') - 1, 0, 9)
        rep['picks'][k] = {}
        for r in RULES:
            pk = pick(m, r)
            d = {'picks': pk, 'distinct': pk['nose_nose'] != pk['nt']}
            for b in BEH:
                j = pk[b]
                bt = boot_pc(m, j, b, bidx)
                BOOT[(k, r, b)] = bt
                mt = el & (fdec == fdec[j])
                mt[j] = False
                d[b] = {'neuron': j, 'fire': float(m['fire'][j]),
                        **{f'sg_{x}': float(m[f'sg_{x}_{b}'][j]) for x in ('ap', 'auc', 'sauc', 'disc', 'spec', 'evf1', 'pc', 'va')},
                        **{f'ho_{x}': float(m[f'ho_{x}_{b}'][j]) for x in ('ap', 'auc', 'sauc', 'disc', 'spec', 'evf1', 'evrec',
                                                                          'evprec', 'evf1s', 'pc', 'va')},
                        'ho_pc_ci': ci(bt), 'ho_signs4': int(m[f'ho_signs4_{b}'][j]), 'ho_signsig': int(m[f'ho_signsig_{b}'][j]),
                        'pc_cells': [float(rcols(m['D'][c][m['pnon']][:, [j]], m['H'][c][m['pnon']])[0]) for c in SIG[b]],
                        'null_matched': {'n': int(mt.sum()),
                                         'ho_pc': float(np.nanmean(m[f'ho_pc_{b}'][mt])),
                                         'ho_evf1': float(np.nanmean(m[f'ho_evf1_{b}'][mt])),
                                         'ho_ap': float(np.nanmean(m[f'ho_ap_{b}'][mt])),
                                         'pct_ho_pc': float((m[f'ho_pc_{b}'][mt] < m[f'ho_pc_{b}'][j]).mean() * 100),
                                         'pct_ho_evf1': float((m[f'ho_evf1_{b}'][mt] < m[f'ho_evf1_{b}'][j]).mean() * 100)},
                        'pct_ho_pc_all': float((m[f'ho_pc_{b}'][el] < m[f'ho_pc_{b}'][j]).mean() * 100)}
            rep['picks'][k][r] = d
        # activity baselines: orientation by SG AUROC (> 0.5), per behaviour
        rep['activity'][k] = {}
        for b in BEH:
            ab = {}
            for base in ('n_fg', 'motion'):
                i_p, i_n = m['pseudo'].index(base), m['pseudo'].index('-' + base)
                i = i_p if m[f'ps_sg_auc_{b}'][i_p] > 0.5 else i_n
                ab[base] = {'oriented': m['pseudo'][i], 'ho_ap': float(m[f'ps_ho_ap_{b}'][i]), 'ho_auc': float(m[f'ps_ho_auc_{b}'][i]),
                            'ho_sauc': float(m[f'ps_ho_sauc_{b}'][i]), 'ho_disc': float(m[f'ps_ho_disc_{b}'][i]),
                            'ho_evf1': float(m[f'ps_ho_evf1_{b}'][i]), 'ho_pc': float(m[f'ps_ho_pc_{b}'][i]),
                            'ho_pc_ci': ci(boot_pc_ps(m, i, b, bidx)), 'ho_signs4': int(m[f'ps_ho_signs4_{b}'][i])}
            rep['activity'][k][b] = ab
        for r in RULES:
            for b in BEH:
                d = rep['picks'][k][r][b]
                ab = rep['activity'][k][b]
                d['beats_activity_pc'] = bool(d['ho_pc'] > max(ab[x]['ho_pc'] for x in ab))
                d['beats_activity_evf1'] = bool(d['ho_evf1'] > max(ab[x]['ho_evf1'] for x in ab))
            rep['picks'][k][r]['func_distinct'] = bool(rep['picks'][k][r]['distinct'] and
                                                       rep['picks'][k][r]['nose_nose']['ho_disc'] > 0.5 and
                                                       rep['picks'][k][r]['nt']['ho_disc'] > 0.5)
    # ---------------- seed medians, win test
    win = {}
    for r in RULES:
        win[r] = {}
        for b in BEH:
            pts = [rep['picks'][k][r][b]['ho_pc'] for k in SEEDS]
            bt = np.median(np.stack([BOOT[(k, r, b)] for k in SEEDS]), 0)
            b0 = np.median(np.stack([BOOT[(k, 'ap', b)] for k in SEEDS]), 0)
            v1b = BOOT[('v1_s0', r, b)]
            v1a = BOOT[('v1_s0', 'ap', b)]
            win[r][b] = {'seed_median_pc': float(np.median(pts)), 'seed_pcs': pts,
                         'minus_current': float(np.median(pts) - np.median([rep['picks'][k]['ap'][b]['ho_pc'] for k in SEEDS])),
                         'minus_current_ci': ci(bt - b0),
                         'minus_v1_same_rule': float(np.median(pts) - rep['picks']['v1_s0'][r][b]['ho_pc']),
                         'minus_v1_same_rule_ci': ci(bt - v1b),
                         'minus_v1_current': float(np.median(pts) - rep['picks']['v1_s0']['ap'][b]['ho_pc']),
                         'minus_v1_current_ci': ci(bt - v1a)}
        win[r]['n_distinct'] = int(sum(rep['picks'][k][r]['distinct'] for k in SEEDS))
        win[r]['n_func_distinct'] = int(sum(rep['picks'][k][r]['func_distinct'] for k in SEEDS))
        w_nt, w_nn = win[r]['nt'], win[r]['nose_nose']
        win[r]['W1_nt_credible'] = bool(w_nt['minus_current_ci'][0] > 0)
        win[r]['W1_nt_point'] = bool(w_nt['minus_current'] > 0)
        win[r]['W2_no_nn_loss'] = bool(w_nn['minus_current'] >= -0.05 and w_nn['minus_current_ci'][1] > 0)
        win[r]['W3_distinct'] = bool(win[r]['n_func_distinct'] >= 5)
        win[r]['verdict'] = ('WIN' if win[r]['W1_nt_credible'] and win[r]['W2_no_nn_loss'] and win[r]['W3_distinct'] else
                             'BETTER, NOT RESOLVED' if win[r]['W1_nt_point'] and win[r]['W2_no_nn_loss'] and win[r]['W3_distinct']
                             else 'NO WIN')
    rep['win'] = win
    # ---------------- C-input validation
    SGM = ['ap', 'auc', 'sauc', 'disc', 'spec', 'evf1', 'evf1s', 'pc', 'va']
    HOM = ['ap', 'auc', 'sauc', 'disc', 'spec', 'evf1', 'evf1s']
    cin = {}
    for k in KEYS:
        m = M[k]
        for b in BEH:
            tgt = {'pc': m[f'ho_pc_{b}'], 'signs4': m[f'ho_signs4_{b}'].astype(float)}
            for src, mets in (('sg', SGM), ('ho', HOM)):
                for x in mets:
                    v = m[f'{src}_{x}_{b}']
                    for tn, t in tgt.items():
                        ok = m['el'] & np.isfinite(v) & np.isfinite(t)
                        rho = float(stats.spearmanr(v[ok], t[ok])[0])
                        o = np.flatnonzero(ok)[np.argsort(-v[ok])][:10]
                        cin[(k, b, src, x, tn)] = {'rho': rho, 'top10': float(np.nanmean(t[o]))}
    rep['cinput'] = {'|'.join(kk): v for kk, v in cin.items()}
    cval = {}
    for b in BEH:
        for src, mets in (('sg', SGM), ('ho', HOM)):
            for x in mets:
                for tn in ('pc', 'signs4'):
                    rr = [cin[(k, b, src, x, tn)]['rho'] for k in SEEDS]
                    ra = [cin[(k, b, src, 'ap', tn)]['rho'] for k in SEEDS]
                    cval[(b, src, x, tn)] = {'seed_median_rho': float(np.median(rr)), 'seed_rhos': rr,
                                             'n_seeds_gt_ap': int(sum(a_ > c_ for a_, c_ in zip(rr, ra))),
                                             'v1_rho': cin[('v1_s0', b, src, x, tn)]['rho'],
                                             'seed_median_top10': float(np.median([cin[(k, b, src, x, tn)]['top10'] for k in SEEDS]))}
    rep['cval'] = {'|'.join(kk): v for kk, v in cval.items()}
    crit = {}
    for x in SGM:
        crit[x] = bool(all(cval[(b, 'sg', x, 'pc')]['seed_median_rho'] > cval[(b, 'sg', 'ap', 'pc')]['seed_median_rho'] and
                           cval[(b, 'sg', x, 'pc')]['n_seeds_gt_ap'] >= 4 for b in BEH)) if x != 'ap' else None
    rep['cval_beats_ap'] = crit

    # ---------------- tables
    L.append('# v2.12s: specificity-aware neuron selection and event-level alignment (mice v1, first 512 latents)\n')
    L.append('Pre-declared: scripts/eci/v2/v212s_prereg.md. Generated by scripts/eci/v2/v212s_report.py from '
             'results/vision/eci_v212s/score/*.npz. Selection on annotator SG\'s 11 pools only; held-out = the 12 non-SG '
             'annotated pools. Labels: nose-nose (mutual + passive), nose-tail. PC = within-pool phase-difference '
             'correlation with the humans (events/min, rate-matched; mean Pearson r over the behaviour\'s significant human '
             'cells: nose-nose 4, nose-tail 2), 95% CI = 2,000 resamples of the 12 held-out pools (lab-check draws). '
             'signs = of the 4 cells (social / fear x H->O / O->P), the neuron\'s mean held-out phase change has the human '
             'sign (24 pools). disc = held-out nose-nose vs nose-tail AUROC in the pick\'s own direction. event F1 = bout '
             'F1 at +-1 s tolerance, rate-matched threshold, held-out.\n')
    L.append(f'## Reproduction of the v2.12a lab check (current rule = max SG AP): {"PASS" if repro_ok else "FAIL"} (tolerance 1e-6: phase differences are stored as float32 here, float64 in the lab check; observed max abs difference ~1e-8)\n')
    L.append('| key | picks (here) | picks (lab check) | PC nose-nose here / lab | PC nose-tail here / lab | 6-cell PC here / lab | CI here / lab | ok |')
    L.append('|---|---|---|---|---|---|---|---|')
    for k in KEYS:
        q = rep['repro'][k]
        L.append(f'| {k} | #{q["picks"]["nose_nose"]} / #{q["picks"]["nt"]} | #{q["labcheck_picks"]["nose_nose"]} / '
                 f'#{q["labcheck_picks"]["nt"]} | {q["pc"]["nose_nose"]:+.4f} / {q["labcheck_pc"]["nose_nose"]:+.4f} | '
                 f'{q["pc"]["nt"]:+.4f} / {q["labcheck_pc"]["nt"]:+.4f} | {q["pc6"]:+.4f} / {q["labcheck_pc6"]:+.4f} | '
                 f'[{q["ci6"][0]:+.3f}, {q["ci6"][1]:+.3f}] / [{q["labcheck_ci6"][0]:+.3f}, {q["labcheck_ci6"][1]:+.3f}] | '
                 f'{"yes" if q["ok"] else "NO"} |')
    L.append('')
    L.append('## Win test (pre-declared; decided on rule `spec` only; other rules are exploratory)\n')
    L.append('| rule | nose-tail PC seed median | minus current [95% CI] | nose-nose PC seed median | minus current [95% CI] | '
             'distinct (func. distinct) /6 | nose-tail minus v1 same rule [CI] | nose-nose minus v1 same rule [CI] | verdict |')
    L.append('|---|---|---|---|---|---|---|---|---|')
    for r in RULES:
        w = win[r]
        a_, c_ = w['nt'], w['nose_nose']
        L.append(f'| {r}{" (PRIMARY)" if r == PRIMARY_NEW else " (current)" if r == "ap" else ""} | {a_["seed_median_pc"]:+.2f} | '
                 f'{a_["minus_current"]:+.2f} [{a_["minus_current_ci"][0]:+.2f}, {a_["minus_current_ci"][1]:+.2f}] | '
                 f'{c_["seed_median_pc"]:+.2f} | {c_["minus_current"]:+.2f} [{c_["minus_current_ci"][0]:+.2f}, '
                 f'{c_["minus_current_ci"][1]:+.2f}] | {w["n_distinct"]} ({w["n_func_distinct"]}) | '
                 f'{a_["minus_v1_same_rule"]:+.2f} [{a_["minus_v1_same_rule_ci"][0]:+.2f}, {a_["minus_v1_same_rule_ci"][1]:+.2f}] | '
                 f'{c_["minus_v1_same_rule"]:+.2f} [{c_["minus_v1_same_rule_ci"][0]:+.2f}, {c_["minus_v1_same_rule_ci"][1]:+.2f}] | '
                 f'{w["verdict"] if r != "ap" else "-"} |')
    L.append('')
    for r in RULES:
        L.append(f'## Per dictionary, rule `{r}`\n')
        L.append('| key | behaviour | pick | fire % | SG spec | held-out AP (prev.) | held-out AUROC | held-out sAUROC | held-out disc | '
                 'held-out event F1 (recall / precision) | PC [95% CI] | signs /4 | matched-null PC / event F1 | '
                 'beats activity PC / F1 | distinct |')
        L.append('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
        for k in KEYS:
            d = rep['picks'][k][r]
            for b in BEH:
                x = d[b]
                L.append(f'| {k} | {BN[b]} | #{x["neuron"]} | {100 * x["fire"]:.1f} | {x["sg_spec"]:.3f} | {x["ho_ap"]:.3f} | '
                         f'{x["ho_auc"]:.3f} | {x["ho_sauc"]:.3f} | {x["ho_disc"]:.3f} | {x["ho_evf1"]:.3f} ({x["ho_evrec"]:.2f} / '
                         f'{x["ho_evprec"]:.2f}) | {x["ho_pc"]:+.2f} [{x["ho_pc_ci"][0]:+.2f}, {x["ho_pc_ci"][1]:+.2f}] | '
                         f'{x["ho_signs4"]} | {x["null_matched"]["ho_pc"]:+.2f} / {x["null_matched"]["ho_evf1"]:.3f} | '
                         f'{"yes" if x["beats_activity_pc"] else "no"} / {"yes" if x["beats_activity_evf1"] else "no"} | '
                         f'{"yes" if d["distinct"] else "NO"}{"" if d["func_distinct"] or not d["distinct"] else " (disc fails)"} |')
        L.append('')
    L.append('## Activity baselines (pseudo-neurons, orientation chosen on SG AUROC), held-out\n')
    L.append('| key | behaviour | baseline | AP | AUROC | sAUROC | disc | event F1 | PC [95% CI] | signs /4 |')
    L.append('|---|---|---|---|---|---|---|---|---|---|')
    for k in ['v1_s0', 'PREDk16_s2901']:  # dictionary-independent: identical for every key
        for b in BEH:
            for base, x in rep['activity'][k][b].items():
                L.append(f'| (any) | {BN[b]} | {x["oriented"]} | {x["ho_ap"]:.3f} | {x["ho_auc"]:.3f} | {x["ho_sauc"]:.3f} | '
                         f'{x["ho_disc"]:.3f} | {x["ho_evf1"]:.3f} | {x["ho_pc"]:+.2f} [{x["ho_pc_ci"][0]:+.2f}, '
                         f'{x["ho_pc_ci"][1]:+.2f}] | {x["ho_signs4"]} |')
        break
    L.append('')
    L.append('## C-input validation: Spearman across eligible first-512 neurons between a metric and held-out causal agreement\n')
    L.append('SG metric -> held-out PC (selection validity) and held-out metric -> held-out PC (measurement validity). '
             'Seed median over PREDk16 s2901-s2906 [n seeds where rho > rho of AP]; v1 alongside; top-10 = mean held-out PC of '
             'the 10 best neurons by the metric (seed median).\n')
    L.append('| behaviour | source | metric | rho vs held-out PC | seeds > AP | v1 rho | rho vs signs/4 | top-10 held-out PC |')
    L.append('|---|---|---|---|---|---|---|---|')
    for b in BEH:
        for src, mets in (('sg', SGM), ('ho', HOM)):
            for x in mets:
                c, s4 = cval[(b, src, x, 'pc')], cval[(b, src, x, 'signs4')]
                L.append(f'| {BN[b]} | {src} | {x} | {c["seed_median_rho"]:+.2f} | {c["n_seeds_gt_ap"]}/6 | {c["v1_rho"]:+.2f} | '
                         f'{s4["seed_median_rho"]:+.2f} | {c["seed_median_top10"]:+.2f} |')
    L.append('')
    L.append('Pre-declared C-input criterion (SG metric beats SG AP: higher seed-median rho vs held-out PC for BOTH behaviours '
             'and higher in >= 4/6 seeds for each): ' + ', '.join(f'{x}: {"YES" if v else "no"}' for x, v in crit.items() if v is not None))
    (OUT / 'tables.md').write_text('\n'.join(L) + '\n')
    (OUT / 'report.json').write_text(json.dumps(rep, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else float(o)))
    print('\n'.join(L[:40]))


if __name__ == '__main__':
    main()
