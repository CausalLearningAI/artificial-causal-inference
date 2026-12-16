"""
ECI v2.11 amendment (scripts/eci/v2/v211_amend_v218.md): the v2.18 mice protocol applied unchanged to ISAE_s2901-s2906.
Reuses v217_score (data, statistics) and v218_score.pick (rule) unchanged; codes = eci_codes/v2_11/mice/v218_videos
(v211_enc218.py: first 512 signed latents = 1,024 channels; candidate pool doubled, disclosed). Comparators (same 2,000
pool-bootstrap draws): v1 #164 / #414 (WC raw) and the frozen v2 picks PREDk16_s2901 nose-nose C12/raw #127, nose-tail
C13/R1 #287 (codes eci_codes/v2_17/videos). Seed spread: held-out event F1 of every seed's SG pick, ISAE vs the six PREDk16
seeds (results/vision/eci_v218/report.json); decoder cosine between per-seed picks (signed atoms; for the split view,
decoder row j of sae_theta.pt is the signed atom of channel j).
-> results/vision/eci_v2_11/v218/{report.json, tables.md}
usage (Slurm): sbatch scripts/eci/v2/v211_score218.sh
"""
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v214_contact as VC  # noqa: E402
VC.P = 1024
import v217_score as S  # noqa: E402
import v218_score as M  # noqa: E402

OUT = VC.REPO / 'results/vision/eci_v2_11/v218'
B11 = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_11/mice/v218_videos')
B17 = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_17/videos')
SAE11 = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_11/mice/sae')
KEYS = [f'ISAE_s{s}' for s in range(2901, 2907)]
SETS, BEH, NAME = M.SETS, S.BEH, S.NAME
FROZEN = {'nose_nose': ('C12', 'raw', 127), 'nt': ('C13', 'R1', 287)}   # PREDk16_s2901, v2.18 pick
log = VC.log


class Data11(S.Data):
    def stage(self, local):
        dst = Path(local) / 'videos11'
        dst.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        miss = [o for o in self.vids if not (B11 / f'{o}.npz').exists()]
        assert not miss, f'missing v2.11 videos: {miss}'
        with ThreadPoolExecutor(16) as ex:
            list(ex.map(lambda o: shutil.copy(B11 / f'{o}.npz', dst / f'{o}.npz'), self.vids))
        log(f'staged {len(self.vids)} v2.11 npz ({time.time() - t0:.0f}s)')
        self.vdir = dst
        geo = {c: np.zeros(self.n, np.int32) for c in ('n_fg', 'nc_C12', 'nc_C13', 'npair')}
        ident = {}
        for o in self.vids:
            z = np.load(dst / f'{o}.npz')
            for c in geo:
                geo[c][z['rows']] = z[c]
            ident[o] = json.loads(str(z['identity']))
        self.geo, self.identity = geo, ident

    def frozen(self):
        """frozen PREDk16_s2901 picks (n, 2): nose-nose C12 raw #127, nose-tail C13 R1 #287; geometry identity vs v2.17."""
        X = np.zeros((self.n, 2), np.float32)
        ngeo = 0
        for o in self.vids:
            z = np.load(B17 / f'{o}.npz')
            r = z['rows']
            ngeo += int((z['nc_C13'] != self.geo['nc_C13'][r]).sum() + (z['nc_C12'] != self.geo['nc_C12'][r]).sum())
            X[r, 0] = z['PREDk16_s2901|C12'][:, 127]
            X[r, 1] = z['PREDk16_s2901|C13'][:, 287]
        X[:, 1] = S.r1(self, X[:, [1]])[:, 0]
        log(f'frozen PREDk16_s2901 picks loaded; contact-geometry mismatches vs v2.17 npz: {ngeo}')
        return X, ngeo


def dec_cos(paths_cols):
    """{key: (sae_theta path, channel)} -> {pair: cosine} of the signed unit decoder rows."""
    import torch
    W = {}
    for k, (p, j) in paths_cols.items():
        Wd = torch.load(p, map_location='cpu', weights_only=False)['state_dict']['W_dec'].float()
        W[k] = (Wd[j] / Wd[j].norm()).numpy()
    return {f'{a}|{b}': float(W[a] @ W[b]) for a, b in combinations(sorted(W), 2)}


def spread(v):
    v = np.asarray(v, float)
    return {'median': float(np.median(v)), 'min': float(v.min()), 'max': float(v.max()), 'sd': float(v.std(ddof=1)), 'n': int(len(v))}


def main():
    local = Path(os.environ['LOCAL_DIR'])
    t0 = time.time()
    D = Data11(local)
    rc = VC._numba()
    FO = S.folds(D)
    pools_ho = sorted(set(D.vpool[D.vho]))
    rng = np.random.default_rng(S.RNG)
    bidx_ho = rng.integers(0, len(pools_ho), (S.NBOOT, len(pools_ho)))
    half = {f: sorted(set(D.vpool[FO[f][1]])) for f in ('A2B', 'B2A')}
    bidx_half = {f: rng.integers(0, len(half[f]), (S.NBOOT, len(half[f]))) for f in half}
    rep = {'frames': {'held_out_frames': int(D.ho.sum()), 'held_out_videos': int(D.vho.sum()), 'sg_frames': int(D.sg.sum()),
                      'sg_videos': int(D.vsg.sum()), 'eval_table': D.n}, 'channels_per_dictionary': VC.P}
    comp, scores = {}, {}
    Xv1 = D.readout('v1_s0', 'WC')[:, [164, 414]]
    Xfz, ngeo = D.frozen()
    rep['geometry_mismatch_vs_v217'] = ngeo
    for nm, X in (('v1', Xv1), ('PREDk16_s2901', Xfz)):
        scores[f'{nm}|nose_nose'], scores[f'{nm}|nt'] = X[:, 0].copy(), X[:, 1].copy()
        for f, (sv, tv) in FO.items():
            o = S.stats(D, X, sv, rc=rc)
            comp[(nm, f)] = {'nose_nose': o['cnt_nose_nose'][0], 'nt': o['cnt_nt'][1]}
    del Xv1, Xfz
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
            pk, sc = M.pick(ST)
            ent = {'score': sc, 'picks': {}}
            if pk:
                for b in BEH:
                    g, s, j, f1 = pk[b]
                    ent['picks'][b] = {'gate': g, 'setting': '/'.join(s), 'j': j, 'latent': j // 2, 'sign': '+' if j % 2 == 0 else '-',
                                       'sel_f1': f1, 'cnt': ST[s][f'cnt_{b}'][j], 'disc_sel': float(ST[s][f'disc_{b}'][j])}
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

    def diff_row(cnt, other, tv):
        pc = S.pool_counts(D, cnt, tv, pools_ho)
        f1, rcl, pre = VC.f1_of(pc.sum(0))
        dr = VC.f1_of(pc[bidx_ho].sum(1))[0]
        row = {'f1': float(f1), 'rec': float(rcl), 'pre': float(pre), 'ci': [float(np.quantile(dr, .025)), float(np.quantile(dr, .975))]}
        for nm, oc in other.items():
            qc = S.pool_counts(D, oc, tv, pools_ho)
            g1 = VC.f1_of(qc.sum(0))[0]
            dq = VC.f1_of(qc[bidx_ho].sum(1))[0]
            row[f'vs_{nm}'] = {'other_f1': float(g1), 'diff': float(f1 - g1),
                               'ci': [float(np.quantile(dr - dq, .025)), float(np.quantile(dr - dq, .975))]}
        return row

    tv = FO['SG2HO'][1]
    kp = best_key('SG2HO')
    prim = {'key': kp, 'sg_scores': {k: per[k]['SG2HO']['score'] for k in KEYS}, 'behaviours': {}}
    for b in BEH:
        p = per[kp]['SG2HO']['picks'][b]
        row = diff_row(p['cnt'], {nm: comp[(nm, 'SG2HO')][b] for nm in ('v1', 'PREDk16_s2901')}, tv)
        row.update({'setting': p['setting'], 'neuron': p['j'], 'latent': p['latent'], 'sign': p['sign'], 'gate': p['gate'],
                    'sel_f1': p['sel_f1'], 'disc_ho': p['disc_ho']})
        prim['behaviours'][b] = row
    lo_nn = prim['behaviours']['nose_nose']['vs_v1']['ci'][0]
    lo_nt = prim['behaviours']['nt']['vs_v1']['ci'][0]
    prim['verdict_vs_v1'] = 'STRONG WIN' if lo_nn > 0 and lo_nt > 0 else ('WIN' if lo_nn > 0 and lo_nt > -0.03 else 'NO WIN')
    # frozen comparator itself (sanity: must reproduce v2.18 held-out F1 0.287 / 0.235)
    prim['frozen_f1'] = {b: float(VC.f1_of(S.pool_counts(D, comp[('PREDk16_s2901', 'SG2HO')][b], tv, pools_ho).sum(0))[0]) for b in BEH}
    prim['v1_f1'] = {b: float(VC.f1_of(S.pool_counts(D, comp[('v1', 'SG2HO')][b], tv, pools_ho).sum(0))[0]) for b in BEH}
    # every seed (held-out) + diff vs the frozen pick
    allho = {}
    for k in KEYS:
        e = per[k]['SG2HO']
        if not e['picks']:
            continue
        allho[k] = {}
        for b in BEH:
            r = diff_row(e['picks'][b]['cnt'], {'PREDk16_s2901': comp[('PREDk16_s2901', 'SG2HO')][b]}, tv)
            allho[k][b] = {'setting': e['picks'][b]['setting'], 'neuron': e['picks'][b]['j'], 'f1': r['f1'], 'ci': r['ci'],
                           'vs_frozen': r['vs_PREDk16_s2901']}
    # seed spread vs PREDk16 (v2.18 report)
    r18 = json.loads((VC.REPO / 'results/vision/eci_v218/report.json').read_text())['heldout_all_seeds']
    sp = {}
    for b in BEH:
        sp[b] = {'ISAE': spread([allho[k][b]['f1'] for k in allho]), 'PREDk16': spread([r18[k][b]['f1'] for k in r18])}
    # decoder cosine between per-seed picks
    dc = {}
    for b in BEH:
        ci_ = dec_cos({k: (SAE11 / k / 'sae_theta.pt', allho[k][b]['neuron']) for k in allho})
        cp_ = dec_cos({k: (VC.sae_dir(k) / 'sae_theta.pt', r18[k][b]['neuron']) for k in r18})
        dc[b] = {'ISAE': ci_, 'PREDk16': cp_,
                 'ISAE_summary': spread(list(ci_.values())), 'PREDk16_summary': spread(list(cp_.values()))}
    # cross-fit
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
    T1 = {}
    for nm, b in [(f'{kp}|nose_nose', 'nose_nose'), (f'{kp}|nt', 'nt'), ('PREDk16_s2901|nose_nose', 'nose_nose'), ('PREDk16_s2901|nt', 'nt')]:
        tab, _ = S.precision_table(D, scores[nm], b, bidx_ho, pools_ho)
        T1[nm] = tab
        log(f'P@K {nm}: ' + ', '.join(f'P@{K} {tab["K"][K]["precision"]:.2f}' for K in S.KS))
    for k in per:
        for f in per[k]:
            for b in per[k][f]['picks']:
                per[k][f]['picks'][b].pop('cnt')
    rep.update({'primary': prim, 'per_dict': per, 'heldout_all_seeds': allho, 'seed_spread': sp, 'pick_decoder_cos': dc,
                'crossfit': cf, 'topk': T1})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'report.json').write_text(json.dumps(rep, indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)))
    tables(rep)
    log(f'done ({time.time() - t0:.0f}s)')


def tables(rep):
    p = rep['primary']
    fr = rep['frames']
    ci = lambda c: f'[{c[0]:+.3f}, {c[1]:+.3f}]'  # noqa: E731
    L = ['# v2.11 amendment: iSAE (ISAE_s2901-6) under the v2.18 mice protocol', '',
         'Pre-declared: scripts/eci/v2/v211_amend_v218.md. Generated by scripts/eci/v2/v211_score218.py. Event F1 = bout F1 at +-1 s. '
         f'Held-out = {fr["held_out_frames"]:,} frames of {fr["held_out_videos"]} non-SG videos (all frames); selection = '
         f'{fr["sg_frames"]:,} SG frames ({fr["sg_videos"]} videos). CIs: 2,000 pool-bootstrap draws (12 pools). '
         f'Candidates: {rep["channels_per_dictionary"]} signed channels per dictionary (first 512 latents x 2 signs; PREDk16: 512) - doubled pool, disclosed. '
         f'Contact-geometry mismatches vs v2.17 npz: {rep["geometry_mismatch_vs_v217"]}. Frozen PREDk16_s2901 picks reproduced here: '
         f'nose-nose {p["frozen_f1"]["nose_nose"]:.3f}, nose-tail {p["frozen_f1"]["nt"]:.3f} (v2.18: 0.287 / 0.235).', '',
         f'**SG pick: {p["key"]}. Rule vs v1 (v2.18 win rule): {p["verdict_vs_v1"]}.**', '',
         '| behaviour | readout (latent, sign) | SG F1 | held-out event F1 [CI] (R / P) | held-out disc | v1 F1 | diff vs v1 [CI] | frozen PREDk16_s2901 F1 | diff vs frozen [CI] |',
         '|---|---|---|---|---|---|---|---|---|']
    for b, r in p['behaviours'].items():
        L.append(f'| {NAME[b]} | {r["setting"]} #{r["neuron"]} ({r["latent"]}{r["sign"]}) | {r["sel_f1"]:.3f} | {r["f1"]:.3f} [{r["ci"][0]:.3f}, {r["ci"][1]:.3f}] '
                 f'({r["rec"]:.2f} / {r["pre"]:.2f}) | {r["disc_ho"]:.3f} | {r["vs_v1"]["other_f1"]:.3f} | {r["vs_v1"]["diff"]:+.3f} {ci(r["vs_v1"]["ci"])} | '
                 f'{r["vs_PREDk16_s2901"]["other_f1"]:.3f} | {r["vs_PREDk16_s2901"]["diff"]:+.3f} {ci(r["vs_PREDk16_s2901"]["ci"])} |')
    L += ['', '## Seed spread of held-out event F1 (each seed\'s own SG pick)', '',
          '| behaviour | arm | median | range | SD | pick decoder cosine across seed pairs: median [min, max] |', '|---|---|---|---|---|---|']
    for b in BEH:
        for arm in ('ISAE', 'PREDk16'):
            s, c = rep['seed_spread'][b][arm], rep['pick_decoder_cos'][b][f'{arm}_summary']
            L.append(f'| {NAME[b]} | {arm} | {s["median"]:.3f} | [{s["min"]:.3f}, {s["max"]:.3f}] | {s["sd"]:.3f} | '
                     f'{c["median"]:.2f} [{c["min"]:.2f}, {c["max"]:.2f}] |')
    L += ['', '| dictionary | SG score | nose-nose pick, held-out F1 [CI], diff vs frozen [CI] | nose-tail pick, held-out F1 [CI], diff vs frozen [CI] |',
          '|---|---|---|---|']
    for k, sc in p['sg_scores'].items():
        h = rep['heldout_all_seeds'].get(k)
        if not h:
            L.append(f'| {k} | none | | |')
            continue
        c = [f'{h[b]["setting"]} #{h[b]["neuron"]} {h[b]["f1"]:.3f} [{h[b]["ci"][0]:.3f}, {h[b]["ci"][1]:.3f}], '
             f'{h[b]["vs_frozen"]["diff"]:+.3f} {ci(h[b]["vs_frozen"]["ci"])}' for b in BEH]
        L.append(f'| {k} | {sc:.3f} | {c[0]} | {c[1]} |')
    cf = rep['crossfit']
    L += ['', '## SG 2-fold cross-fit (seed and readouts picked on one half, tested on the other; mean of directions)', '',
          '| behaviour | test F1 | v1 | diff [CI] | picks A2B ; B2A |', '|---|---|---|---|---|']
    for b in BEH:
        L.append(f'| {NAME[b]} | {cf[b]["f1"]:.3f} | {cf[b]["v1_f1"]:.3f} | {cf[b]["diff"]:+.3f} {ci(cf[b]["ci"])} | '
                 f'{cf["picks"]["A2B"][b]} ; {cf["picks"]["B2A"][b]} |')
    L += ['', '## Precision at the top-K held-out events (v2.17 definition)', '',
          '| readout | base rate | P@50 [CI] | P@200 [CI] |', '|---|---|---|---|']
    for nm, t in rep['topk'].items():
        K = t['K']
        L.append(f'| {nm} | {t["base_rate"]:.3f} | {K[50]["precision"]:.2f} [{K[50]["ci"][0]:.2f}, {K[50]["ci"][1]:.2f}] | '
                 f'{K[200]["precision"]:.2f} [{K[200]["ci"][0]:.2f}, {K[200]["ci"][1]:.2f}] |')
    (OUT / 'tables.md').write_text('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
