"""
ECI v2.18 mice scoring, single recipe PREDk16 (pre-registration scripts/eci/v2/v218_prereg.md). Reuses the v2.17 data /
statistics code (v217_score.py) unchanged; codes: eci_codes/v2_17/videos (s2901, s2903) and eci_codes/v2_18/videos (s2902,
s2904-s2906), WC = eci_codes/v2_12s/first512.
-> results/vision/eci_v218/{report.json, tables.md, events.json}
usage (Slurm): scripts/eci/v2/v218_score.sh
"""
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v214_contact as VC  # noqa: E402
import v217_score as S  # noqa: E402

OUT = VC.REPO / 'results/vision/eci_v218'
B18 = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_18/videos')
KEYS = [f'PREDk16_s{s}' for s in range(2901, 2907)]
IN17 = ('PREDk16_s2901', 'PREDk16_s2903')
SETS = [(r, t) for r in ('WC', 'C12', 'C13') for t in ('raw', 'R1')]
GATES = (0.55, 0.50)
BEH, NAME = S.BEH, S.NAME
log = VC.log


class Data18(S.Data):
    def stage(self, local):
        super().stage(local)
        dst = Path(local) / 'videos18'
        dst.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        miss = [o for o in self.vids if not (B18 / f'{o}.npz').exists()]
        assert not miss, f'missing v2.18 videos: {miss}'
        with ThreadPoolExecutor(16) as ex:
            list(ex.map(lambda o: shutil.copy(B18 / f'{o}.npz', dst / f'{o}.npz'), self.vids))
        self.vdir18 = dst
        for o in self.vids:
            self.identity[o].update({k: v for k, v in json.loads(str(np.load(dst / f'{o}.npz')['identity'])).items()})
        log(f'staged v2.18 npz ({time.time() - t0:.0f}s)')

    def readout(self, key, r):
        if r == 'WC' or key in IN17:
            return super().readout(key, r)
        X = np.zeros((self.n, VC.P), np.float32)
        for o in self.vids:
            z = np.load(self.vdir18 / f'{o}.npz')
            X[z['rows']] = z[f'{key}|{r}']
        return X


def pick(ST):
    """ST {setting: stats} -> {b: (gate, setting, j, sel_f1)} distinct pair, SG score; None if a behaviour has no candidate."""
    cand = {}
    for b in BEH:
        for g in GATES:
            lst = []
            for s, o in ST.items():
                adm = S.admissible(o, b, g)
                for j in np.flatnonzero(adm):
                    lst.append((float(o[f'self1_{b}'][j]), s, int(j)))
            if lst:
                lst.sort(key=lambda x: (-x[0], SETS.index(x[1]), x[2]))
                cand[b] = (g, lst)
                break
        if b not in cand:
            return None, None
    a, c = cand['nose_nose'][1], cand['nt'][1]
    if a[0][2] != c[0][2]:
        pa, pc = a[0], c[0]
    else:
        nxt_c = next((x for x in c if x[2] != a[0][2]), None)
        nxt_a = next((x for x in a if x[2] != c[0][2]), None)
        opts = [p for p in ((a[0], nxt_c), (nxt_a, c[0])) if p[0] and p[1]]
        pa, pc = max(opts, key=lambda p: p[0][0] + p[1][0])
    res = {'nose_nose': (cand['nose_nose'][0], pa[1], pa[2], pa[0]), 'nt': (cand['nt'][0], pc[1], pc[2], pc[0])}
    return res, pa[0] + pc[0]


def main():
    local = Path(os.environ['LOCAL_DIR'])
    t0 = time.time()
    D = Data18(local)
    rc = VC._numba()
    FO = S.folds(D)
    pools_ho = sorted(set(D.vpool[D.vho]))
    rng = np.random.default_rng(S.RNG)
    bidx_ho = rng.integers(0, len(pools_ho), (S.NBOOT, len(pools_ho)))
    half = {f: sorted(set(D.vpool[FO[f][1]])) for f in ('A2B', 'B2A')}
    bidx_half = {f: rng.integers(0, len(half[f]), (S.NBOOT, len(half[f]))) for f in half}
    rep = {'frames': {'held_out_frames': int(D.ho.sum()), 'held_out_videos': int(D.vho.sum()), 'sg_frames': int(D.sg.sum()),
                      'sg_videos': int(D.vsg.sum()), 'eval_table': D.n}}
    nbad = sum(any(isinstance(x, dict) and x['n_diff_gt_1e-2'] > 0 for x in v.values()) for v in D.identity.values())
    maxd = max((x['max_abs_diff'] for v in D.identity.values() for x in v.values() if isinstance(x, dict)), default=0)
    flips = sum(x['flips'] for v in D.identity.values() for x in v.values() if isinstance(x, dict))
    rep['identity'] = {'videos_with_diff_gt_1e-2': nbad, 'max_abs_diff': maxd, 'zero_nonzero_flips': flips}
    log(f'identity: {rep["identity"]}')
    # comparators: v1 #164 / #414, V_s1001 #222 / #453 (WC raw), per fold
    comp = {}
    scores = {}
    for nm, key, cols in (('v1', 'v1_s0', [164, 414]), ('V_s1001', 'V_s1001', [222, 453])):
        X = D.readout(key, 'WC')[:, cols]
        scores[f'{nm}|nose_nose'], scores[f'{nm}|nt'] = X[:, 0].copy(), X[:, 1].copy()
        for f, (sv, tv) in FO.items():
            o = S.stats(D, X, sv, rc=rc)
            comp[(nm, f)] = {'nose_nose': o['cnt_nose_nose'][0], 'nt': o['cnt_nt'][1]}
        del X
    per = {}
    for key in KEYS:
        tk = time.time()
        RO = {}
        for r in ('WC', 'C12', 'C13'):
            Xr = D.readout(key, r)
            RO[(r, 'raw')] = Xr
            RO[(r, 'R1')] = S.r1(D, Xr)
        per[key] = {}
        for f, (sv, tv) in FO.items():
            ST = {s: S.stats(D, RO[s], sv, rc=rc) for s in SETS}
            pk, sc = pick(ST)
            ent = {'score': sc, 'picks': {}}
            if pk:
                for b in BEH:
                    g, s, j, f1 = pk[b]
                    ent['picks'][b] = {'gate': g, 'setting': '/'.join(s), 'j': j, 'sel_f1': f1,
                                       'cnt': ST[s][f'cnt_{b}'][j], 'disc_sel': float(ST[s][f'disc_{b}'][j])}
                    if f == 'SG2HO':
                        scores[f'{key}|{b}'] = RO[s][:, j].copy()
                        one = np.flatnonzero(D.one & D.ho)
                        d = VC.auroc_cols(RO[s][one][:, [j]], D.Y['nose_nose'][one])[0]
                        ent['picks'][b]['disc_ho'] = float(d if b == 'nose_nose' else 1 - d)
            per[key][f] = ent
            log(f'{key} {f}: score {sc}, ' + '; '.join(f'{b} {v["setting"]} #{v["j"]} sel F1 {v["sel_f1"]:.3f} (gate {v["gate"]})'
                                                     for b, v in ent['picks'].items()))
            del ST
        del RO
        log(f'  {key} done ({time.time() - tk:.0f}s)')

    def best_key(f):
        ok = [k for k in KEYS if per[k][f]['score'] is not None]
        return max(ok, key=lambda k: (per[k][f]['score'], -KEYS.index(k)))
    # PRIMARY
    kp = best_key('SG2HO')
    prim = {'key': kp, 'sg_scores': {k: per[k]['SG2HO']['score'] for k in KEYS}, 'behaviours': {}}
    tv = FO['SG2HO'][1]
    for b in BEH:
        p = per[kp]['SG2HO']['picks'][b]
        pc = S.pool_counts(D, p['cnt'], tv, pools_ho)
        f1, rcl, pre = VC.f1_of(pc.sum(0))
        dr = VC.f1_of(pc[bidx_ho].sum(1))[0]
        row = {'setting': p['setting'], 'neuron': p['j'], 'gate': p['gate'], 'sel_f1': p['sel_f1'], 'disc_ho': p['disc_ho'],
               'f1': float(f1), 'rec': float(rcl), 'pre': float(pre), 'ci': [float(np.quantile(dr, .025)), float(np.quantile(dr, .975))]}
        for nm in ('v1', 'V_s1001'):
            qc = S.pool_counts(D, comp[(nm, 'SG2HO')][b], tv, pools_ho)
            g1 = VC.f1_of(qc.sum(0))[0]
            dq = VC.f1_of(qc[bidx_ho].sum(1))[0]
            row[f'vs_{nm}'] = {'other_f1': float(g1), 'diff': float(f1 - g1),
                               'ci': [float(np.quantile(dr - dq, .025)), float(np.quantile(dr - dq, .975))]}
        prim['behaviours'][b] = row
    lo_nn = prim['behaviours']['nose_nose']['vs_v1']['ci'][0]
    lo_nt = prim['behaviours']['nt']['vs_v1']['ci'][0]
    prim['verdict'] = 'STRONG WIN' if lo_nn > 0 and lo_nt > 0 else ('WIN' if lo_nn > 0 and lo_nt > -0.03 else 'NO WIN')
    # held-out of every seed (report)
    allho = {}
    for k in KEYS:
        e = per[k]['SG2HO']
        if not e['picks']:
            continue
        allho[k] = {b: {'setting': e['picks'][b]['setting'], 'neuron': e['picks'][b]['j'],
                        'f1': float(VC.f1_of(S.pool_counts(D, e['picks'][b]['cnt'], tv, pools_ho).sum(0))[0])} for b in BEH}
    # cross-fit (seed + readouts picked on one half)
    cf = {}
    for b in BEH:
        pts, pv, drs = [], [], []
        for f in ('A2B', 'B2A'):
            k = best_key(f)
            tvf = FO[f][1]
            pc = S.pool_counts(D, per[k][f]['picks'][b]['cnt'], tvf, half[f])
            qc = S.pool_counts(D, comp[('v1', f)][b], tvf, half[f])
            pts.append(VC.f1_of(pc.sum(0))[0])
            pv.append(VC.f1_of(qc.sum(0))[0])
            drs.append(VC.f1_of(pc[bidx_half[f]].sum(1))[0] - VC.f1_of(qc[bidx_half[f]].sum(1))[0])
            cf.setdefault('picks', {}).setdefault(f, {})[b] = f'{k} {per[k][f]["picks"][b]["setting"]} #{per[k][f]["picks"][b]["j"]}'
        dr = np.mean(drs, 0)
        cf[b] = {'f1': float(np.mean(pts)), 'v1_f1': float(np.mean(pv)), 'diff': float(np.mean(pts) - np.mean(pv)),
                 'ci': [float(np.quantile(dr, .025)), float(np.quantile(dr, .975))]}
    # precision at the top-K events
    T1, EV = {}, {}
    for nm, b in [(f'{kp}|nose_nose', 'nose_nose'), (f'{kp}|nt', 'nt'), ('v1|nose_nose', 'nose_nose'), ('v1|nt', 'nt'),
                  ('V_s1001|nose_nose', 'nose_nose'), ('V_s1001|nt', 'nt')]:
        tab, ev = S.precision_table(D, scores[nm], b, bidx_ho, pools_ho)
        T1[nm] = tab
        s = scores[nm]
        EV[nm] = [{'rank': i + 1, 'row': int(r), 'obs': str(D.obs[r]), 'fi': int(D.fi[r]), 'k': int(D.k[r]), 'score': float(s[r]),
                   'hit': bool(D.Hd[b][r]), 'nn_1s': bool(D.Hd['nose_nose'][r]), 'nt_1s': bool(D.Hd['nt'][r]),
                   'contact_C12': bool(D.geo['nc_C12'][r] > 0), 'near_3s': bool(S.near(D, r, b, 15))} for i, r in enumerate(ev[:50])]
        log(f'P@K {nm}: ' + ', '.join(f'P@{K} {tab["K"][K]["precision"]:.2f}' for K in S.KS))
    for k in per:
        for f in per[k]:
            for b in per[k][f]['picks']:
                per[k][f]['picks'][b].pop('cnt')
    rep.update({'primary': prim, 'per_dict': per, 'heldout_all_seeds': allho, 'crossfit': cf, 'topk': T1})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'report.json').write_text(json.dumps(rep, indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)))
    (OUT / 'events.json').write_text(json.dumps(EV, indent=1))
    tables(rep)
    log(f'done ({time.time() - t0:.0f}s)')


def tables(rep):
    p = rep['primary']
    fr = rep['frames']
    ci = lambda c: f'[{c[0]:+.3f}, {c[1]:+.3f}]'  # noqa: E731
    L = ['# v2.18 mice: single recipe PREDk16 (seed + readouts chosen on SG only, tested on all held-out frames)', '',
         'Pre-declared: scripts/eci/v2/v218_prereg.md. Generated by scripts/eci/v2/v218_score.py. Event F1 = bout F1 at +-1 s. '
         f'Held-out = {fr["held_out_frames"]:,} frames of {fr["held_out_videos"]} non-SG videos (all frames); selection = '
         f'{fr["sg_frames"]:,} SG frames ({fr["sg_videos"]} videos). CIs: 2,000 pool-bootstrap draws. Identity: {rep["identity"]}.', '',
         f'**Pick: {p["key"]}. Verdict (declared rule): {p["verdict"]}.**', '',
         '| behaviour | readout | SG F1 | held-out event F1 [CI] (R / P) | held-out disc | v1 F1 | diff vs v1 [CI] | V_s1001 F1 | diff vs V_s1001 [CI] |',
         '|---|---|---|---|---|---|---|---|---|']
    for b, r in p['behaviours'].items():
        L.append(f'| {NAME[b]} | {r["setting"]} #{r["neuron"]} | {r["sel_f1"]:.3f} | {r["f1"]:.3f} [{r["ci"][0]:.3f}, {r["ci"][1]:.3f}] '
                 f'({r["rec"]:.2f} / {r["pre"]:.2f}) | {r["disc_ho"]:.3f} | {r["vs_v1"]["other_f1"]:.3f} | {r["vs_v1"]["diff"]:+.3f} {ci(r["vs_v1"]["ci"])} | '
                 f'{r["vs_V_s1001"]["other_f1"]:.3f} | {r["vs_V_s1001"]["diff"]:+.3f} {ci(r["vs_V_s1001"]["ci"])} |')
    cf = rep['crossfit']
    L += ['', '## SG 2-fold cross-fit (seed and readouts picked on one half, tested on the other; mean of directions)', '',
          '| behaviour | test F1 | v1 | diff [CI] | picks A2B ; B2A |', '|---|---|---|---|---|']
    for b in BEH:
        L.append(f'| {NAME[b]} | {cf[b]["f1"]:.3f} | {cf[b]["v1_f1"]:.3f} | {cf[b]["diff"]:+.3f} {ci(cf[b]["ci"])} | '
                 f'{cf["picks"]["A2B"][b]} ; {cf["picks"]["B2A"][b]} |')
    L += ['', '## Precision at the top-K held-out events (v2.17 definition)', '',
          '| readout | behaviour | base rate | P@24 | P@50 [CI] | P@200 [CI] | top-50: nn / nt / other contact / none |', '|---|---|---|---|---|---|---|']
    for nm, t in rep['topk'].items():
        K = t['K']
        c = K[50]
        L.append(f'| {nm} | {NAME[t["behaviour"]] if "behaviour" in t else nm.split("|")[1]} | {t["base_rate"]:.3f} | {K[24]["precision"]:.2f} | '
                 f'{K[50]["precision"]:.2f} [{K[50]["ci"][0]:.2f}, {K[50]["ci"][1]:.2f}] | {K[200]["precision"]:.2f} [{K[200]["ci"][0]:.2f}, {K[200]["ci"][1]:.2f}] | '
                 f'{c["share_nose_nose"]:.2f} / {c["share_nt_only"]:.2f} / {c["share_other_contact"]:.2f} / {c["share_no_contact"]:.2f} |')
    L += ['', '## SG scores and held-out F1 of every seed (report only)', '',
          '| dictionary | SG score (nn + nt F1) | nose-nose pick, held-out F1 | nose-tail pick, held-out F1 |', '|---|---|---|---|']
    for k, sc in p['sg_scores'].items():
        h = rep['heldout_all_seeds'].get(k)
        if h:
            L.append(f'| {k} | {sc:.3f} | {h["nose_nose"]["setting"]} #{h["nose_nose"]["neuron"]} {h["nose_nose"]["f1"]:.3f} | '
                     f'{h["nt"]["setting"]} #{h["nt"]["neuron"]} {h["nt"]["f1"]:.3f} |')
        else:
            L.append(f'| {k} | none | | |')
    (OUT / 'tables.md').write_text('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
