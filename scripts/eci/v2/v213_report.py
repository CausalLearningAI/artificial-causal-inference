"""
v2.13 report (pre-declared in scripts/eci/v2/v213_prereg.md): per-dictionary joint pick on SG, model selection (PRIMARY
robust arm-median, SECONDARY best single), held-out evaluation vs v1 with pool and video bootstraps, win test.
Reads BeeGFS eci_codes/v2_13/score/<key>.npz + pv/<key>.npz (v213_score.py) and the lab-check pool resamples.
-> results/vision/eci_v213/tables.md, report.json, picks.json
"""
import json
from pathlib import Path

import numpy as np

REPO = Path('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference')
BEE = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_13')
OUT = REPO / 'results/vision/eci_v213'
LC = REPO / 'results/vision/eci_v212a/labcheck'
BEH = ('nose_nose', 'nt')
BN = {'nose_nose': 'nose-nose', 'nt': 'nose-tail'}
SIG = {'nose_nose': [0, 1, 2, 3], 'nt': [5, 6]}
CELLS4 = {'nose_nose': [0, 1, 2, 3], 'nt': [4, 5, 6, 7]}
DISC_MIN = 0.60
# Amendment 1 (v213_prereg.md change log): rate validity of a readout = achieved SG positive rate within RATE_BOUNDS x the
# human SG prevalence (overlap event F1 is maximised by an always-on readout); applies to neurons and to the n_fg baseline.
RATE_BOUNDS = (0.5, 1.25)
PREV_SG = json.loads((REPO / 'results/vision/eci_v212a/align/v1_s0.json').read_text())['prev_sg']
GATES = (0.60, 0.55, 0.50)  # Amendment 1: the highest gate at which v1 has a valid pair (SG only)
NB_V, RNG_V = 2000, 2013


def f1c(c):
    """c (..., 4) counts (bouts, hit, events, correct) -> F1, recall, precision."""
    c = np.asarray(c, float)
    r = np.divide(c[..., 1], c[..., 0], out=np.zeros(c.shape[:-1]), where=c[..., 0] > 0)
    p = np.divide(c[..., 3], c[..., 2], out=np.zeros(c.shape[:-1]), where=c[..., 2] > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    return f, r, p


def rcol(d, h):
    d, h = d - d.mean(), h - h.mean()
    den = np.sqrt((d ** 2).sum() * (h ** 2).sum())
    return float((d * h).sum() / den) if den > 0 else float('nan')


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


class Dict:
    def __init__(self, key):
        self.key = key
        z = np.load(BEE / 'score' / f'{key}.npz')
        self.z = z
        self.R = list(z['readouts'])
        self.el = z['eligible'].astype(bool)
        self.fire = z['fire']
        self.pnon = z['pnon'].astype(bool)
        self.vnon = z['vnon'].astype(bool)
        self.vpool = z['vpool']
        self.H = z['H_events']
        self.pn = list(z['pseudo'])
        self._pv = None

    def pv(self):
        if self._pv is None:
            self._pv = np.load(BEE / 'pv' / f'{self.key}.npz')
        return self._pv

    def f1(self, rn, nm, b, ps=False):
        return f1c(self.z[f'{"ps:" if ps else ""}{rn}|{nm}_ev_{b}'])

    def nfg_index(self, b):
        a = self.z[f'ps:R0|sg_auc_{b}']
        i = self.pn.index('n_fg')
        return i if a[i] > 0.5 else self.pn.index('-n_fg')

    def nfg_best(self, b):
        """best SG event F1 of the oriented n_fg over the readouts -> (F1, readout)."""
        i = self.nfg_index(b)
        v = [(float(self.f1(rn, 'sg', b, ps=True)[0][i]), rn) for rn in self.R
             if RATE_BOUNDS[0] <= self.z[f'ps:{rn}|sg_rate_{b}'][i] / PREV_SG[b] <= RATE_BOUNDS[1]]
        return max(v, key=lambda t: t[0])

    def joint(self, gate=DISC_MIN):
        """pre-declared joint pick (+ Amendment 1 rate validity) -> dict(score, readout, picks) or None."""
        best = None
        fn = {b: self.nfg_best(b)[0] for b in BEH}
        for rn in self.R:
            s, ok = {}, {}
            for b in BEH:
                f = self.f1(rn, 'sg', b)[0]
                rr = self.z[f'{rn}|sg_rate_{b}'] / PREV_SG[b]
                ok[b] = (self.el & (self.z[f'{rn}|sg_disc_{b}'] > gate) & (f > fn[b]) &
                         (rr >= RATE_BOUNDS[0]) & (rr <= RATE_BOUNDS[1]))
                s[b] = np.where(ok[b], f, -np.inf)
            if not all(ok[b].any() for b in BEH):
                continue
            o = {b: np.argsort(-s[b], kind='stable') for b in BEH}
            a, c = int(o['nose_nose'][0]), int(o['nt'][0])
            if a == c:
                a2, c2 = int(o['nose_nose'][1]), int(o['nt'][1])
                cand = [(a, c2), (a2, c)]
                cand = [(x, y) for x, y in cand if np.isfinite(s['nose_nose'][x]) and np.isfinite(s['nt'][y])]
                if not cand:
                    continue
                a, c = max(cand, key=lambda t: s['nose_nose'][t[0]] + s['nt'][t[1]])
            sc = float(s['nose_nose'][a] + s['nt'][c])
            if best is None or sc > best['score']:
                best = {'score': sc, 'readout': rn, 'picks': {'nose_nose': a, 'nt': c}}
        return best

    def pc(self, rn, b, j, pm, ps=False):
        D = self.z[f'{"ps:" if ps else ""}{rn}|D_events']
        return float(np.nanmean([rcol(D[k][pm, j], self.H[k][pm]) for k in SIG[b]]))

    def pc_all(self, rn, b, pm):
        D = self.z[f'{rn}|D_events']
        out = []
        for k in SIG[b]:
            d = D[k][pm]
            h = self.H[k][pm]
            d = d - d.mean(0)
            hh = h - h.mean()
            den = np.sqrt((d ** 2).sum(0) * (hh ** 2).sum())
            with np.errstate(invalid='ignore', divide='ignore'):
                out.append(np.where(den > 0, (d * hh[:, None]).sum(0) / den, np.nan))
        return np.nanmean(out, 0)

    def pc_boot(self, rn, b, j, bidx, ps=False):
        D = self.z[f'{"ps:" if ps else ""}{rn}|D_events']
        inon = np.flatnonzero(self.pnon)
        tot = np.zeros(len(bidx))
        for k in SIG[b]:
            d, h = D[k][inon, j][bidx], self.H[k][inon][bidx]
            d = d - d.mean(1, keepdims=True)
            h = h - h.mean(1, keepdims=True)
            with np.errstate(invalid='ignore', divide='ignore'):
                tot += np.nan_to_num((d * h).sum(1) / np.sqrt((d ** 2).sum(1) * (h ** 2).sum(1)))
        return tot / len(SIG[b])

    def counts_pv(self, rn, b, j, ps=False):
        return self.pv()[f'{"ps:" if ps else ""}{rn}|{b}'][j].astype(np.int64)  # (144, 4)

    def evaluate(self, pick, bidx, vb):
        rn = pick['readout']
        o = {'readout': rn, 'picks': pick['picks'], 'sg_score': pick['score'],
             'distinct': pick['picks']['nose_nose'] != pick['picks']['nt']}
        inon = np.flatnonzero(self.pnon)
        hv = np.flatnonzero(self.vnon)
        pool_of = self.vpool
        for bi, b in enumerate(BEH):
            j = pick['picks'][b]
            f, r, p = self.f1(rn, 'ho', b)
            cont = not rn.startswith('R3')
            va = self.z[f'{rn}|ho_va2_{b}']
            rng = np.random.default_rng([2013, bi, sum(map(ord, self.key))])
            e = np.flatnonzero(self.el)
            e = e[e != j]
            null = rng.choice(e, min(50, len(e)), replace=False)
            dec = np.quantile(self.fire[self.el], np.linspace(0, 1, 11))
            fd = np.clip(np.searchsorted(dec, self.fire, side='right') - 1, 0, 9)
            mt = self.el & (fd == fd[j])
            mt[j] = False
            pcall = self.pc_all(rn, b, self.pnon)
            cpv = self.counts_pv(rn, b, j)
            # pool-level and video-level bootstrap of F1
            pc_cnt = np.stack([cpv[pool_of == q].sum(0) for q in inon])  # (12, 4)
            fb = f1c(pc_cnt[bidx].sum(1))[0]
            fv = f1c(cpv[hv][vb].sum(1))[0]
            ni = self.nfg_index(b)
            nrn = self.nfg_best(b)[1]
            ncpv = self.counts_pv(nrn, b, ni, ps=True)
            nfb = f1c(np.stack([ncpv[pool_of == q].sum(0) for q in inon])[bidx].sum(1))[0]
            d = {'neuron': int(j), 'fire': float(self.fire[j]),
                 'sg_evf1': float(self.f1(rn, 'sg', b)[0][j]), 'sg_disc': float(self.z[f'{rn}|sg_disc_{b}'][j]),
                 'ho_evf1': float(f[j]), 'ho_recall': float(r[j]), 'ho_precision': float(p[j]),
                 'ho_evf1_poolci': ci(fb), 'ho_evf1_vidci': ci(fv),
                 'ho_rate': float(self.z[f'{rn}|ho_rate_{b}'][j]),
                 'ho_sauc': float(self.z[f'{rn if cont else "R0"}|ho_sauc_{b}'][j]), 'sauc_from': rn if cont else 'R0',
                 'ho_auc': float(self.z[f'{rn if cont else "R0"}|ho_auc_{b}'][j]),
                 'ho_ap': float(self.z[f'{rn if cont else "R0"}|ho_ap_{b}'][j]),
                 'ho_disc': float(self.z[f'{rn}|ho_disc_{b}'][j]),
                 'ho_va2': float(va[j]), 'ho_va2_null': float(np.nanmean(va[null])),
                 'ho_va2_excess': float(va[j] - np.nanmean(va[null])),
                 'ho_pc': self.pc(rn, b, j, self.pnon), 'ho_pc_ci': ci(self.pc_boot(rn, b, j, bidx)),
                 'ho_signs4': int(sum(np.sign(self.z[f'{rn}|D_events'][k][self.pnon, j].mean()) == np.sign(self.H[k].mean())
                                      for k in CELLS4[b])),
                 'pct_ho_pc': float((pcall[self.el] < pcall[j]).mean() * 100),
                 'null_matched': {'n': int(mt.sum()), 'ho_evf1': float(f[mt].mean()), 'ho_pc': float(np.nanmean(pcall[mt]))},
                 'nfg': {'oriented': self.pn[ni], 'readout': nrn, 'ho_evf1': float(self.f1(nrn, 'ho', b, ps=True)[0][ni]),
                         'ho_pc': self.pc(nrn, b, ni, self.pnon, ps=True)},
                 '_fb': fb, '_fv': fv, '_pcb': self.pc_boot(rn, b, j, bidx), '_nfb': nfb}
            d['beats_nfg_evf1'] = bool(d['ho_evf1'] > d['nfg']['ho_evf1'])
            o[b] = d
        o['func_distinct'] = bool(o['nose_nose']['ho_disc'] > 0.5 and o['nt']['ho_disc'] > 0.5)
        return o


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if not k.startswith('_')}
    return o


def main():
    keys = [l.split()[0] for l in (OUT / 'keys.txt').read_text().splitlines() if l.strip()]
    missing = [k for k in keys if not (BEE / 'score' / f'{k}.npz').exists()]
    keys = [k for k in keys if k not in missing]
    D = {k: Dict(k) for k in keys}
    bidx = np.load(LC / 'PREDk16_s2901_boot.npz')['bidx']
    vb = np.random.default_rng(RNG_V).integers(0, 72, (NB_V, 72))
    gate = next((g for g in GATES if D['v1_s0'].joint(g) is not None), GATES[-1])
    J = {k: D[k].joint(gate) for k in keys}
    J60 = {k: D[k].joint(0.60) for k in keys}
    v2 = [k for k in keys if k != 'v1_s0']
    arm = {}
    for k in v2:
        arm.setdefault(k.rsplit('_s', 1)[0], []).append(k)
    sc = {k: (J[k]['score'] if J[k] else 0.0) for k in keys}
    armmed = {a: float(np.median([sc[k] for k in ks])) for a, ks in arm.items()}
    best_arm = max(armmed, key=lambda a: armmed[a])
    prim = max(arm[best_arm], key=lambda k: sc[k])
    sec = max(v2, key=lambda k: sc[k])
    rep = {'missing': missing, 'n_keys': len(keys), 'disc_min': gate, 'rate_bounds': RATE_BOUNDS,
           'sg_scores_gate060': {k: (J60[k]['score'] if J60[k] else 0.0) for k in keys}, 'sg_scores': sc, 'arm_median': armmed,
           'best_arm': best_arm, 'primary': prim, 'secondary': sec,
           'joint': {k: J[k] for k in keys}}
    EV = {}
    for k in sorted({prim, sec, 'v1_s0'}):
        if J[k] is None:
            EV[k] = None
            continue
        EV[k] = D[k].evaluate(J[k], bidx, vb)
    v1 = EV.get('v1_s0')
    tests = {}
    for nm, k in (('primary', prim), ('secondary', sec)):
        t = {'key': k}
        if EV[k] is None or v1 is None:
            t['verdict'] = 'NO VALID PICK'
            tests[nm] = t
            continue
        for b in BEH:
            a_, c_ = EV[k][b], v1[b]
            t[b] = {'ho_evf1': a_['ho_evf1'], 'v1_ho_evf1': c_['ho_evf1'], 'diff': a_['ho_evf1'] - c_['ho_evf1'],
                    'diff_poolci': ci(a_['_fb'] - c_['_fb']), 'diff_vidci': ci(a_['_fv'] - c_['_fv']),
                    'pc_diff': a_['ho_pc'] - c_['ho_pc'], 'pc_diff_poolci': ci(a_['_pcb'] - c_['_pcb']),
                    'minus_nfg_poolci': ci(a_['_fb'] - a_['_nfb'])}
        both = all(t[b]['diff'] > 0 for b in BEH)
        one = any(t[b]['diff_poolci'][0] > 0 for b in BEH)
        nfg = all(EV[k][b]['beats_nfg_evf1'] for b in BEH)
        t.update({'i_both_point': both, 'i_one_ci': one, 'ii_distinct': EV[k]['distinct'], 'iii_beats_nfg': nfg,
                  'verdict': 'WIN' if both and one and EV[k]['distinct'] and nfg else 'NO WIN'})
        tests[nm] = t
    rep['tests'] = tests
    rep['eval'] = {k: strip(v) if v else None for k, v in EV.items()}
    # selection validity across dictionaries (exploratory): SG score vs held-out F1 sum of each dictionary's pick
    from scipy.stats import spearmanr
    hs = {}
    for k in keys:
        if J[k]:
            rn, pk = J[k]['readout'], J[k]['picks']
            hs[k] = float(sum(D[k].f1(rn, 'ho', b)[0][pk[b]] for b in BEH))
    kk = [k for k in v2 if k in hs]
    rep['heldout_f1sum'] = hs
    rep['sg_vs_ho_spearman'] = float(spearmanr([sc[k] for k in kk], [hs[k] for k in kk])[0]) if len(kk) > 3 else None
    # ---------------- tables
    L = ['# v2.13 mice: dictionary x readout x distinct neuron pair chosen on SG, tested vs v1 on the 12 non-SG pools\n',
         f'Pre-declared: scripts/eci/v2/v213_prereg.md. Generated by scripts/eci/v2/v213_report.py. Dictionaries scored: '
         f'{len(keys)} (missing: {missing or "none"}). Event F1 = bout F1 at +-1 s (v2.12s definition). disc = nose-nose vs '
         f'nose-tail AUROC in the pick\'s own direction (gate SG disc > {gate}, Amendment 1). Readout rate validity (Amendment 1): '
         f'achieved SG rate within {RATE_BOUNDS} x the human SG prevalence. PC = within-pool phase-difference '
         'correlation with the humans (events/min). CIs: pool bootstrap (12 held-out pools, 2,000 lab-check draws); video '
         'bootstrap (72 held-out videos, 2,000) alongside.\n',
         f'PRIMARY selector (arm median of SG score, then best seed): arm **{best_arm}** -> **{prim}**. SECONDARY (best single '
         f'SG score): **{sec}**. Spearman across v2 dictionaries between SG score and held-out event F1 sum of the pick '
         f'(exploratory): {rep["sg_vs_ho_spearman"] if rep["sg_vs_ho_spearman"] is None else round(rep["sg_vs_ho_spearman"], 2)}\n']
    L.append('## Win test (decided on PRIMARY)\n')
    L.append('| selector | key | behaviour | held-out event F1 | v1 | diff [pool CI] | diff [video CI] | PC diff [pool CI] | '
             'minus n_fg F1 [pool CI] | verdict |')
    L.append('|---|---|---|---|---|---|---|---|---|---|')
    for nm, t in tests.items():
        if 'nose_nose' not in t:
            L.append(f'| {nm} | {t["key"]} | - | - | - | - | - | - | - | {t["verdict"]} |')
            continue
        for b in BEH:
            x = t[b]
            L.append(f'| {nm} | {t["key"]} | {BN[b]} | {x["ho_evf1"]:.3f} | {x["v1_ho_evf1"]:.3f} | {x["diff"]:+.3f} '
                     f'[{x["diff_poolci"][0]:+.3f}, {x["diff_poolci"][1]:+.3f}] | [{x["diff_vidci"][0]:+.3f}, '
                     f'{x["diff_vidci"][1]:+.3f}] | {x["pc_diff"]:+.2f} [{x["pc_diff_poolci"][0]:+.2f}, '
                     f'{x["pc_diff_poolci"][1]:+.2f}] | [{x["minus_nfg_poolci"][0]:+.3f}, {x["minus_nfg_poolci"][1]:+.3f}] | '
                     f'{t["verdict"] if b == "nose_nose" else ""} |')
    L.append('')
    L.append('## Held-out metrics of the picks\n')
    L.append('| key | readout | behaviour | neuron | SG event F1 | SG disc | held-out event F1 [pool CI] (recall / precision) | rate | '
             'sAUROC | AUROC | AP | disc | VA2 (null) excess | PC [CI] | signs /4 | matched-null F1 / PC | n_fg F1 / PC (readout) | '
             'beats n_fg F1 |')
    L.append('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for k, e in EV.items():
        if e is None:
            L.append(f'| {k} | no valid pair | | | | | | | | | | | | | | | | |')
            continue
        for b in BEH:
            x = e[b]
            L.append(f'| {k} | {e["readout"]} | {BN[b]} | #{x["neuron"]} | {x["sg_evf1"]:.3f} | {x["sg_disc"]:.3f} | '
                     f'{x["ho_evf1"]:.3f} [{x["ho_evf1_poolci"][0]:.3f}, {x["ho_evf1_poolci"][1]:.3f}] ({x["ho_recall"]:.2f} / '
                     f'{x["ho_precision"]:.2f}) | {100 * x["ho_rate"]:.2f}% | {x["ho_sauc"]:.3f}{"*" if x["sauc_from"] == "R0" else ""} | '
                     f'{x["ho_auc"]:.3f} | {x["ho_ap"]:.3f} | {x["ho_disc"]:.3f} | {x["ho_va2"]:+.2f} ({x["ho_va2_null"]:+.2f}) '
                     f'{x["ho_va2_excess"]:+.2f} | {x["ho_pc"]:+.2f} [{x["ho_pc_ci"][0]:+.2f}, {x["ho_pc_ci"][1]:+.2f}] | '
                     f'{x["ho_signs4"]} | {x["null_matched"]["ho_evf1"]:.3f} / {x["null_matched"]["ho_pc"]:+.2f} | '
                     f'{x["nfg"]["ho_evf1"]:.3f} / {x["nfg"]["ho_pc"]:+.2f} ({x["nfg"]["readout"]}) | '
                     f'{"yes" if x["beats_nfg_evf1"] else "no"} |')
        L.append(f'| {k} | | distinct: {"yes" if e["distinct"] else "NO"}; functionally distinct (exploratory, held-out disc > 0.5 '
                 f'both): {"yes" if e["func_distinct"] else "no"} | | | | | | | | | | | | | | | |')
    L.append('\n* = R3 readout: sAUROC / AUROC / AP of the raw code (R0) of the same neuron.\n')
    L.append('## SG scores (selection inputs; SG only)\n')
    L.append('| arm | median SG score | seeds: key score (readout, nose-nose # / nose-tail #) |')
    L.append('|---|---|---|')
    for a_ in sorted(armmed, key=lambda a: -armmed[a]):
        L.append(f'| {a_} | {armmed[a_]:.3f} | ' + '; '.join(
            f'{k} {sc[k]:.3f} ({J[k]["readout"]}, #{J[k]["picks"]["nose_nose"]} / #{J[k]["picks"]["nt"]})' if J[k] else f'{k} invalid'
            for k in arm[a_]) + ' |')
    L.append(f'| v1 | {sc["v1_s0"]:.3f} | ' + (f'v1_s0 ({J["v1_s0"]["readout"]}, #{J["v1_s0"]["picks"]["nose_nose"]} / '
                                               f'#{J["v1_s0"]["picks"]["nt"]})' if J['v1_s0'] else 'invalid') + ' |')
    (OUT / 'tables.md').write_text('\n'.join(L) + '\n')
    (OUT / 'report.json').write_text(json.dumps(rep, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else float(o)))
    print('\n'.join(L[:30]))


if __name__ == '__main__':
    main()
