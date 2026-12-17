"""
ECI v2.21: why NESS misses the odour-corner effect on mice, cross-contrast consistency of NES / NESS (v1 vs frozen v2),
and the concept-level / pooled fixes declared in scripts/eci/v2/v221_prereg.md. CPU only.

  python v221_consistency.py --work /localhome/$USER/$SLURM_JOB_ID   -> results/vision/eci_v221/consistency_ness.json

Stage 1 (frame sample; cached on BeeGFS eci_codes/v221/frames_<model>.npz): the v2.20 200,000-frame sample, codes of
every latent, "mouse at the odour corner" from the v2 token store (all stages); frame-code correlation matrix and the
per-latent AUROC for the corner indicator.
Stage 2: sections 1-4 of the prereg on the per-video mean activations (NES caches).
Identity checks (fail loud): NES p-rule first picks recomputed here == the v2.20 NES summary.csv (window full, budgets
128 / 256, both models, families A and B); NESS with W = centred n_fg on v2 family A == the stored hidden run
(results/vision/eci_v212d/ness/mice/v2tmp_PREDk16_s2901/dines) selected sets.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / 'src'))
RV = REPO / 'results/vision'
OUT = RV / 'eci_v221'
BEE = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes')
STORE = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_tokens/v2_full/mice/v2.1_m5/videos')
V1S = 'matryoshka_btk_1024_k16_fg448al_s0'
M = {  # model -> (NES cache dir, n_fg, codes_max, v2.20 p-rule NES dir, corner neuron)
    'v1': (RV / 'mice/eci/nes' / V1S / '_cache', REPO / 'dataset/mice/v1/eci/codes' / V1S / 'n_fg.npy',
           REPO / 'dataset/mice/v1/eci/codes' / V1S / 'codes_max.npy', RV / 'eci_v220/nes/v1_mice' / V1S, 49),
    'v2': (RV / 'eci_v2_nes/mice/nes/v2tmp_PREDk16_s2901/_cache', BEE / 'v2_nes/mice/nes_codes/v2tmp_PREDk16_s2901/n_fg.npy',
           BEE / 'v2_nes/mice/nes_codes/v2tmp_PREDk16_s2901/codes_max.npy', RV / 'eci_v220/nes/v2f_mice/v2tmp_PREDk16_s2901', 67),
}
NESS_V2_STORED = RV / 'eci_v212d/ness/mice/v2tmp_PREDk16_s2901/dines'
DINES_KW = dict(alpha=0.05, delta=0.0, gate='bonferroni', learner='ridge', seed=0, keep_first=True, min_active=0.01)
TR = {'1to2': (1, 2), '2to3': (2, 3), '4to5': (4, 5), '5to6': (5, 6)}
A_IDS = [f'A_{g}_{t}' for g in ('wt', 'het') for t in TR]
B_IDS = [f'B_stage{s}' for s in range(1, 7)]
BUDGETS = (256, 128)
R_CUT = 0.5
AUC_CORNER = 0.70
N_BOOT, N_FLIP, N_PERM = 200, 20, 10000


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ------------------------------------------------------------------------------------------------- stage 1: frames
def frame_stage(m, work):
    f = BEE / 'v221' / f'frames_{m}.npz'
    if f.exists():
        z = np.load(f)
        return {k: z[k] for k in z.files}
    import v219_interp as I
    vids, win, lab, annot = I.layout()
    rng = np.random.default_rng(220)
    samp = np.sort(rng.choice(np.where(win)[0], 200_000, replace=False))
    corner, stage_of = corner_flags(samp)
    p = I.stage(M[m][2], work)
    X = I.codes_pass(m, p, [M[m][4]], vids, win, annot, samp)['samp_codes']
    if p != M[m][2]:
        p.unlink()
    log(m, 'sample codes', X.shape)
    W = X.shape[1]
    Xf = X.astype(np.float32)
    mu = Xf.mean(0)
    Xf -= mu
    sd = np.sqrt((Xf ** 2).mean(0))
    Xf /= np.where(sd > 0, sd, 1.0)
    R = (Xf.T @ Xf) / len(Xf)
    R[:, sd == 0] = 0
    R[sd == 0, :] = 0
    np.fill_diagonal(R, 1.0)
    log(m, 'corr done')
    auc = np.full(W, np.nan)
    n1, n0 = corner.sum(), (~corner).sum()
    for c0 in range(0, W, 128):
        rk = stats.rankdata(X[:, c0:c0 + 128].astype(np.float32), axis=0)
        auc[c0:c0 + 128] = (rk[corner].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)
    auc[sd == 0] = np.nan
    log(m, 'auroc done')
    out = {'R': R.astype(np.float16), 'auc_corner': auc, 'sd': sd, 'corner_share': np.array(corner.mean()),
           'stage_of': stage_of, 'corner': corner}
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, **out)
    return out


def corner_flags(samp):
    lay = pd.read_parquet(BEE / 'v2_nes/mice/layout.parquet')
    lo = lay.ann_lo.values.astype(np.int64)
    by_v = {}
    for i, r in enumerate(samp):
        by_v.setdefault(int(np.searchsorted(lo, r, side='right') - 1), []).append(i)
    corner = np.zeros(len(samp), bool)
    stage_of = np.zeros(len(samp), int)
    for vi, ii in by_v.items():
        ser, obs, a0 = lay.iloc[vi][['series', 'obs', 'ann_lo']]
        z = np.load(STORE / ser / obs / 'index.npz')
        ptr, idx, G = z['ptr'], z['idx'], int(z['G'])
        assert G == 64, G
        st = {'S_H': 1, 'S_O': 2, 'S_P': 3, 'F_H': 4, 'F_O': 5, 'F_P': 6}[str(obs)[-3:]]
        for i in ii:
            f = int(samp[i] - a0)
            t = idx[ptr[f]:ptr[f + 1]].astype(np.int64)
            corner[i] = bool(((t // G < 12) & (t % G >= G - 12)).any())
            stage_of[i] = st
    log('corner flags: share', corner.mean())
    return corner, stage_of


def concepts(R, k):
    """average-linkage clusters of the first k latents on 1 - r, cut at 1 - R_CUT -> labels (k,)"""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    Rk = np.clip(R[:k, :k].astype(np.float64), -1, 1)
    Dm = 1 - Rk
    np.fill_diagonal(Dm, 0)
    Dm = (Dm + Dm.T) / 2
    Z = linkage(squareform(Dm, checks=False), 'average')
    return fcluster(Z, t=1 - R_CUT, criterion='distance')


# ------------------------------------------------------------------------------------------------- stage 2 helpers
def paired_t(D):
    n = len(D)
    sd = D.std(0, ddof=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.where(sd > 0, D.mean(0) / (sd / np.sqrt(n)), 0.0)
    return t, 2 * stats.t.sf(np.abs(t), n - 1)


def nes_paired(Za, Zb, **kw):
    from eci.nes import paired_effect_search
    r = paired_effect_search(Za, Zb, select='p', **kw)
    rows = r['rounds'].to_dict('records') if len(r['rounds']) else []
    return [(int(x['neuron']), float(x['tau']), float(x['p'])) for x in rows], r


def nes_two(Z, T):
    from eci.nes import neural_effect_search
    r = neural_effect_search(Z, T, select='p')
    rows = r['rounds'].to_dict('records') if len(r['rounds']) else []
    return [(int(x['neuron']), float(x['tau']), float(x['p'])) for x in rows]


def csum(Z, lab):
    """(n, k) -> (n, n_concepts) sums of the members (concept ids 1..max in order)"""
    ids = np.unique(lab)
    return np.column_stack([Z[:, lab == c].sum(1) for c in ids]), ids


def agreement(firsts, key):
    """firsts: {contrast: neuron or None}; key maps a neuron to its identity (itself or concept) -> (largest set, share
    of contrast pairs with the same identity, mode identity)"""
    ks = [key(v) if v is not None else None for v in firsts.values()]
    vals = [k for k in ks if k is not None]
    if not vals:
        return {'largest': 0, 'pair_share': 0.0, 'mode': None, 'n': len(ks)}
    s = pd.Series(vals).value_counts()
    n = len(ks)
    same = sum(1 for i in range(n) for j in range(i + 1, n) if ks[i] is not None and ks[i] == ks[j])
    return {'largest': int(s.iloc[0]), 'pair_share': same / (n * (n - 1) / 2), 'mode': str(s.index[0]), 'n': n}


def flip(Za, Zb, rng):
    f = rng.random(len(Za)) < 0.5
    A, B = Za.copy(), Zb.copy()
    A[f], B[f] = Zb[f], Za[f]
    return A, B


# ------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', required=True)
    args = ap.parse_args()
    work = Path(args.work)
    from eci import contrasts as C
    from eci.dines import dines
    import eci.domain as Dm
    D = Dm.get_domain('mice', 'core')
    design = D.load_design()
    ex = pd.read_csv(D.experiment_csv)
    month = ex.assign(mo=ex['date'].astype(str).str[:7]).groupby('pool')['mo'].agg(lambda s: s.value_counts().index[0])
    res = {'prereg': 'scripts/eci/v2/v221_prereg.md', 'settings': {'R_CUT': R_CUT, 'AUC_CORNER': AUC_CORNER,
           'N_BOOT': N_BOOT, 'N_FLIP': N_FLIP, 'N_PERM': N_PERM, 'DINES_KW': DINES_KW}}
    checks = {}
    for m in ('v1', 'v2'):
        cache, nfg_p, _, nes_dir, cn = M[m]
        fr = frame_stage(m, work)
        R = fr['R']
        W = R.shape[0]
        f = np.load(cache / 'video_summaries_max.npz')
        assert np.array_equal(f['observation_id'], design['observation_id'].values.astype(str))
        summ = {(w, 'v'): f[f'{w}__mean'] for w in C.WINDOWS}
        nfg = C.video_nfg(nfg_p, design, D.n_match)
        cov = {(w, 'v'): nfg[w][:, None] for w in C.WINDOWS}
        lab = {b: concepts(R, b) for b in BUDGETS}
        lab_full = concepts(R, W) if W <= 1024 else None
        rm = {}
        # ---- K3 corner neurons
        auc = fr['auc_corner']
        cn_list = [int(j) for j in np.argsort(-np.nan_to_num(auc, nan=0)) if auc[j] >= AUC_CORNER]
        rm['K3'] = {'corner_frame_share': float(fr['corner_share']), 'corner_neuron': cn,
                    'corner_neuron_auc': float(auc[cn]),
                    'neurons_auc_ge': [{'j': j, 'auc': round(float(auc[j]), 3), 'r_with_corner_neuron': round(float(R[cn, j]), 3)}
                                       for j in cn_list[:40]],
                    'n_auc_ge': len(cn_list), 'n_auc_ge_in_256': int(sum(j < 256 for j in cn_list)),
                    'top_r_with_corner_neuron': [{'j': int(j), 'r': round(float(R[cn, j]), 3), 'auc': round(float(auc[j]), 3)}
                                                 for j in np.argsort(-R[cn].astype(np.float32))[1:16]],
                    'concept_of_corner_neuron': {str(b): [int(j) for j in np.flatnonzero(lab[b] == lab[b][cn])] for b in BUDGETS}}
        log(m, 'K3', json.dumps(rm['K3'])[:600])

        # ---- per-transition data
        def pa(aid, prefix=None, s=summ):
            an = D.analysis(aid)
            wa, wb = D.window_map(an)['full']
            return C.paired(s, design, an.genotype, *an.stages, 'v', wa, wb, prefix)

        A = {}
        for aid in A_IDS:
            pools, Za, Zb = pa(aid)
            _, Na, Nb = pa(aid, s=cov)
            A[aid] = (pools, Za, Zb, Na[:, 0], Nb[:, 0])
        # ---- D1 n_fg
        d1 = {}
        from sklearn.metrics import roc_auc_score
        for aid, (pools, Za, Zb, Na, Nb) in A.items():
            dn = Nb - Na
            t, p = paired_t(dn[:, None])
            Mn = (Na + Nb) / 2
            d1[aid] = {'share_pools_up': float((dn > 0).mean()), 't': float(t[0]), 'p': float(p[0]),
                       'auroc_centred_nfg_for_stage_signed': float(roc_auc_score(np.r_[np.zeros(len(Na)), np.ones(len(Na))],
                                                                          np.r_[Na - Mn, Nb - Mn]))}
        rm['D1_nfg'] = d1
        log(m, 'D1', json.dumps(d1))
        # ---- D2 / F3 NESS on A, D3 NES round 1
        d2, d3, nes_A, ness_A = {}, {}, {}, {}
        for b in BUDGETS:
            for aid, (pools, Za, Zb, Na, Nb) in A.items():
                za, zb = Za[:, :b], Zb[:, :b]
                n = len(za)
                Mz, Mn = (za + zb) / 2, (Na + Nb) / 2
                Zs = np.vstack([za - Mz, zb - Mz])
                T = np.r_[np.zeros(n, int), np.ones(n, int)]
                cl = np.r_[np.arange(n), np.arange(n)]
                for arm, Wc in (('W_nfg', np.r_[Na - Mn, Nb - Mn]), ('W_none', None)):
                    o = dines(Zs, T, W=Wc, clusters=cl, **DINES_KW)
                    fr1 = o['first_round']
                    atoms = np.asarray(fr1['atom'])
                    lp = np.asarray(fr1['logp'])
                    order = np.argsort(lp)
                    cpos = np.flatnonzero(atoms[order] == cn)
                    term = {r['atom']: r['status'] for r in o['terminal']}
                    d2[f'{arm}|{aid}|{b}'] = {
                        'round1_atom': int(atoms[order[0]]), 'round1_p': float(np.exp(lp[order[0]])),
                        'corner_round1_p': float(np.exp(lp[order][cpos[0]])) if len(cpos) else None,
                        'corner_round1_rank': int(cpos[0]) + 1 if len(cpos) else None,
                        'forward_ess_round1': o['forward'][0].get('ess') if o['forward'] else None,
                        'reported': [int(j) for j in o['selected']], 'kept': [int(j) for j in o['kept']],
                        'undetermined': [int(j) for j in o['undetermined']], 'n_set_aside': len(o['set_aside']),
                        'corner_status': term.get(cn, 'not in forward set'), 'level': o['level']}
                    if arm == 'W_nfg':
                        ness_A[(aid, b)] = [int(j) for j in o['selected']]
                # D3 NES round 1
                t, p = paired_t(zb - za)
                order = np.argsort(p)
                rk = int(np.flatnonzero(order == cn)[0]) + 1 if cn < b else None
                from eci.nes import paired_effect_search
                rr = paired_effect_search(za, zb, select='p', max_rounds=1, nuisance=(Na, Nb))
                rn = rr['first_round']
                if rn is None:  # the n_fg change has no overlap (NES check_overlap_paired): nothing testable
                    rn = pd.DataFrame({'neuron': [-1], 'p': [np.nan]})
                rn = rn.sort_values('p')
                cpn = rn[rn.neuron == cn]
                d3[f'{aid}|{b}'] = {'round1_neuron': int(order[0]), 'round1_p': float(p[order[0]]),
                                    'corner_p': float(p[cn]) if cn < b else None, 'corner_rank': rk,
                                    'corner_tau': float((zb - za)[:, cn].mean()) if cn < b else None,
                                    'nfg_nuisance_stopped': rr.get('stopped'),
                                    'nfg_nuisance_round1_neuron': int(rn.neuron.iloc[0]),
                                    'nfg_nuisance_round1_p': float(rn.p.iloc[0]),
                                    'nfg_nuisance_corner_p': float(cpn.p.iloc[0]) if len(cpn) else None,
                                    'nfg_nuisance_corner_rank': int(np.flatnonzero(rn.neuron.values == cn)[0]) + 1 if len(cpn) else None}
                nes_A[(aid, b)] = nes_paired(za, zb)[0]
        rm['D2_ness_A'] = d2
        rm['D3_nes_round1'] = d3
        log(m, 'D2/D3 done')
        # identity: NES p picks == v2.20 files; NESS W_nfg (v2) == stored
        s = pd.read_csv(nes_dir / 'summary.csv')
        bad = []
        for (aid, b), picks in nes_A.items():
            q = s[(s.analysis_id == aid) & (s.setting == f'p{b}_max_mean_t_bonferroni_full') & (s['round'] >= 1)].sort_values('round')
            if [int(x) for x in q.neuron] != [x[0] for x in picks]:
                bad.append((aid, b, list(q.neuron), [x[0] for x in picks]))
        checks[f'{m}_nes_A_vs_v220'] = {'n': len(nes_A), 'mismatch': bad}
        if bad:
            raise SystemExit(f'identity NES {m}: {bad}')
        if m == 'v2':
            bad = []
            for (aid, b), sel in ness_A.items():
                st = json.loads((NESS_V2_STORED / aid / 'dines.json').read_text())[f'p{b}_max_mean_t_bonferroni_full']['selected']
                if [int(x) for x in st] != sel:
                    bad.append((aid, b, st, sel))
            checks['v2_ness_A_vs_stored'] = {'n': len(ness_A), 'mismatch': bad}
            if bad:
                raise SystemExit(f'identity NESS v2: {bad}')
        log(m, 'identity ok', checks)

        # ---- family B: NES and NESS (W = n_fg), month check
        nes_B, ness_B, b4 = {}, {}, []
        for b in BUDGETS:
            for aid in B_IDS:
                an = D.analysis(aid)
                wa = D.window_map(an)['full'][0]
                rows = an.select(design)
                units, Z, T = C.two_sample(summ, rows, 'v', wa, b, an.unit)
                Wn = C.two_sample(cov, rows, 'v', wa, unit=an.unit)[1]
                nes_B[(aid, b)] = nes_two(Z, T)
                o = dines(Z, T, W=Wn, **DINES_KW)
                ness_B[(aid, b)] = [int(j) for j in o['selected']]
                mo = month.loc[units].values
                rng = np.random.default_rng(221)
                for meth, picks in (('NES', [x[0] for x in nes_B[(aid, b)]]), ('NESS', ness_B[(aid, b)])):
                    for j in picks:
                        y = Z[:, j]
                        obs = y[T == 1].mean() - y[T == 0].mean()
                        cnt = 0
                        for _ in range(N_PERM):
                            Tp = T.copy()
                            for g in np.unique(mo):
                                k = np.flatnonzero(mo == g)
                                Tp[k] = rng.permutation(T[k])
                            cnt += abs(y[Tp == 1].mean() - y[Tp == 0].mean()) >= abs(obs) - 1e-12
                        b4.append({'method': meth, 'contrast': aid, 'budget': b, 'neuron': int(j),
                                   'welch_p': float(stats.ttest_ind(y[T == 1], y[T == 0], equal_var=False).pvalue),
                                   'within_month_perm_p': (cnt + 1) / (N_PERM + 1)})
        s2 = bad = []
        for (aid, b), picks in nes_B.items():
            q = s[(s.analysis_id == aid) & (s.setting == f'p{b}_max_mean_t_bonferroni_full') & (s['round'] >= 1)].sort_values('round')
            if [int(x) for x in q.neuron] != [x[0] for x in picks]:
                bad.append((aid, b, list(q.neuron), [x[0] for x in picks]))
        checks[f'{m}_nes_B_vs_v220'] = {'n': len(nes_B), 'mismatch': bad}
        if bad:
            raise SystemExit(f'identity NES B {m}: {bad}')
        rm['B4_month'] = b4
        rm['picks'] = {'NES_A': {f'{a}|{b}': v for (a, b), v in nes_A.items()},
                       'NESS_A': {f'{a}|{b}': v for (a, b), v in ness_A.items()},
                       'NES_B': {f'{a}|{b}': v for (a, b), v in nes_B.items()},
                       'NESS_B': {f'{a}|{b}': v for (a, b), v in ness_B.items()}}
        log(m, 'family B done')

        # ---- F1 concept NES on A, F2 pooled
        F1, K2, K4, nulls = {}, {}, {}, {}
        for b in BUDGETS:
            L = lab[b]
            for aid, (pools, Za, Zb, Na, Nb) in A.items():
                za, zb = Za[:, :b], Zb[:, :b]
                ca, ids = csum(za, L)
                cb, _ = csum(zb, L)
                picks, _ = nes_paired(ca, cb)
                F1[f'{aid}|{b}'] = [{'concept': int(ids[c]), 'members': [int(j) for j in np.flatnonzero(L == ids[c])],
                                     'tau': tau, 'p': p} for c, tau, p in picks]
                # K2 splitting
                t, p = paired_t(zb - za)
                thr = 0.05 / b
                mem = np.flatnonzero(L == L[cn]) if cn < b else np.array([], int)
                tc, pc = paired_t(cb - ca)
                ci = int(np.flatnonzero(ids == L[cn])[0]) if cn < b else None
                K2[f'{aid}|{b}'] = {'n_sig': int((p < thr).sum()), 'corner_concept_size': int(len(mem)),
                                    'corner_concept_n_sig': int((p[mem] < thr).sum()) if len(mem) else 0,
                                    'best_member': int(mem[np.argmin(p[mem])]) if len(mem) else None,
                                    'best_member_p': float(p[mem].min()) if len(mem) else None,
                                    'concept_sum_p': float(pc[ci]) if ci is not None else None,
                                    'round1_first': int(np.argmin(p)),
                                    'round1_first_in_corner_concept': bool(int(np.argmin(p)) in set(mem.tolist()))}
                # K4 bootstrap
                rng = np.random.default_rng(219)
                D_ = zb - za
                Dc = cb - ca
                act = (np.abs(np.vstack([za, zb])) > 1e-8).mean(0) >= 0.01
                fn, fc = [], []
                for _ in range(N_BOOT):
                    ix = rng.integers(0, len(D_), len(D_))
                    tt, _ = paired_t(D_[ix])
                    tt = np.where(act, np.abs(tt), -1)
                    fn.append(int(np.argmax(tt)))
                    tc_, _ = paired_t(Dc[ix])
                    fc.append(int(ids[np.argmax(np.abs(tc_))]))
                t0, _ = paired_t(D_)
                n0 = int(np.argmax(np.where(act, np.abs(t0), -1)))
                tc0, _ = paired_t(Dc)
                c0 = int(ids[np.argmax(np.abs(tc0))])
                K4[f'{aid}|{b}'] = {'neuron_first': n0, 'neuron_stability': float(np.mean(np.array(fn) == n0)),
                                    'neuron_first_concept_stability': float(np.mean(L[np.array(fn)] == L[n0])),
                                    'concept_first': c0, 'concept_stability': float(np.mean(np.array(fc) == c0))}
                # null: sign flips, neuron NES and concept NES
                rng = np.random.default_rng(2210)
                nn = nc = 0
                for _ in range(N_FLIP):
                    A_, B_ = flip(za, zb, rng)
                    nn += len(nes_paired(A_, B_)[0]) > 0
                    nc += len(nes_paired(csum(A_, L)[0], csum(B_, L)[0])[0]) > 0
                nulls[f'{aid}|{b}'] = {'neuron_NES_any': nn, 'concept_NES_any': nc, 'n': N_FLIP}
            log(m, 'F1/K2/K4/null budget', b)
        rm['F1_concept_NES_A'] = F1
        rm['K2_splitting'] = K2
        rm['K4_bootstrap'] = K4
        rm['null_signflip_A'] = nulls
        if W > 256:  # K2 at full width (v2 4096 / v1 1024): the corner concept on all latents, r >= R_CUT to the corner neuron
            k2f = {}
            mem = np.flatnonzero(R[cn].astype(np.float32) >= R_CUT)
            for aid, (pools, Za, Zb, Na, Nb) in A.items():
                t, p = paired_t(Zb - Za)
                thr = 0.05 / W
                k2f[aid] = {'n_sig': int((p < thr).sum()), 'n_r_ge_cut_with_corner': int(len(mem)),
                            'n_sig_r_ge_cut_with_corner': int((p[mem] < thr).sum()),
                            'members_sig': [int(j) for j in mem[p[mem] < thr]][:30],
                            'round1_first': int(np.argmin(np.where(p > 0, p, 1))), 'corner_p': float(p[cn])}
            rm['K2_full_width'] = k2f
        # F2 pooled
        F2 = {}
        pools_all = sorted(design.pool.unique())

        def stage_mat(s, prefix):
            d = design[design.stage == s].set_index('pool').loc[pools_all]
            w = D.stage_window(s, 'full')
            return summ[(w, 'v')][d.obs_row.values][:, :prefix]

        for b in BUDGETS:
            L = lab[b]
            S_ = {s: stage_mat(s, b) for s in range(1, 7)}
            fams = {'onset_both': ((S_[1] + S_[4]) / 2, (S_[2] + S_[5]) / 2),
                    'removal_both': ((S_[2] + S_[5]) / 2, (S_[3] + S_[6]) / 2),
                    'onset_social': (S_[1], S_[2]), 'onset_fear': (S_[4], S_[5]),
                    'removal_social': (S_[2], S_[3]), 'removal_fear': (S_[5], S_[6])}
            comp = {'onset_both': ['1to2', '4to5'], 'removal_both': ['2to3', '5to6']}
            for name, (za, zb) in fams.items():
                pn, _ = nes_paired(za, zb)
                ca, ids = csum(za, L)
                cb, _ = csum(zb, L)
                pc, _ = nes_paired(ca, cb)
                rec = {'neuron_picks': pn, 'concept_picks': [{'concept': int(ids[c]), 'members': [int(j) for j in np.flatnonzero(L == ids[c])],
                                                              'tau': tau, 'p': p} for c, tau, p in pc]}
                if name in comp:
                    rep = []
                    for j, tau, _ in pn:
                        ok = []
                        for tr in comp[name]:
                            for g in ('wt', 'het'):
                                _, a_, b_ = pa(f'A_{g}_{tr}', b)
                                t, p = paired_t((b_ - a_)[:, [j]])
                                ok.append(bool(p[0] < 0.05 and np.sign(t[0]) == np.sign(tau)))
                        rep.append({'neuron': j, 'replicated_4of4': all(ok), 'n_ok': int(sum(ok))})
                    rec['replication'] = rep
                    rng = np.random.default_rng(2211)
                    nn = nc = 0
                    for _ in range(N_FLIP):
                        A_, B_ = flip(za, zb, rng)
                        nn += len(nes_paired(A_, B_)[0]) > 0
                        nc += len(nes_paired(csum(A_, L)[0], csum(B_, L)[0])[0]) > 0
                    rec['null_signflip'] = {'neuron_NES_any': nn, 'concept_NES_any': nc, 'n': N_FLIP}
                F2[f'{name}|{b}'] = rec
        rm['F2_pooled'] = F2
        log(m, 'F2 done')

        # ---- K1 agreement
        K1 = {}
        for b in BUDGETS:
            L = lab[b]
            ckey = lambda j, L=L, b=b: int(L[j]) if j < b else f'n{j}'
            for meth, src, ids_ in (('NES', nes_A, A_IDS), ('NESS', ness_A, A_IDS), ('NES', nes_B, B_IDS), ('NESS', ness_B, B_IDS)):
                fam = 'A' if ids_ is A_IDS else 'B'
                firsts = {}
                for aid in ids_:
                    v = src[(aid, b)]
                    firsts[aid] = (v[0][0] if meth == 'NES' else v[0]) if v else None
                K1[f'{meth}|{fam}|{b}'] = {'firsts': firsts, 'neuron': agreement(firsts, lambda j: j),
                                          'concept': agreement(firsts, ckey)}
            firsts = {aid: (F1[f'{aid}|{b}'][0]['concept'] if F1[f'{aid}|{b}'] else None) for aid in A_IDS}
            K1[f'F1concept|A|{b}'] = {'firsts': firsts, 'concept': agreement(firsts, lambda c: c)}
        rm['K1'] = K1
        rm['concept_sizes'] = {str(b): {'n_concepts': int(len(np.unique(lab[b]))),
                                        'n_multi': int((pd.Series(lab[b]).value_counts() > 1).sum()),
                                        'largest': int(pd.Series(lab[b]).value_counts().iloc[0])} for b in BUDGETS}
        res[m] = rm
        log(m, 'K1', json.dumps({k: (v['neuron'] if 'neuron' in v else None, v['concept']) for k, v in K1.items()}))
    res['checks'] = checks
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'consistency_ness.json').write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
    log('written', OUT / 'consistency_ness.json')


if __name__ == '__main__':
    main()
