"""
ECI v2.24 audit: does the pipeline recover the behaviour effects the annotators see? (2026-12-18)

Two commands, both on the exact NES inputs of the page (v2.20 NES runs, read by the v2.23 page):
  align     (Slurm, CPU): frame-level alignment of EVERY neuron of v1 (1024) and frozen v2 (4096) with the annotations,
            on the per-frame codes_max values NES averages (no re-encoding). Frames: every annotated frame inside the
            NES window (mice: habituation = its last 15 min, odour / post = full; ants: every annotated frame of the
            eci30 layout), 5 fps, no subsampling. Cross-fitting: units (mice pools, ants videos) sorted, unit i -> half
            i % 2 (the page's rule, scripts/eci/atlas_align.py); a neuron is picked by average precision (AP) on one
            half and scored on the other, both directions. Also writes the per-video annotated time fraction and
            bouts per minute of every annotated video (inputs of the 'contrast' step).
  contrast  (light): for every page contrast, the NES round-1 statistic of every neuron from the NES per-video caches
            (same unit and test as NES: mice A = paired t over pools within genotype, B = Welch het vs wt per stage,
            C = Welch on per-pool changes; ants = Welch treated vs control videos), checked against the stored NES
            first-round t of neurons 0..255, then rank / p / Bonferroni of the best behaviour-aligned neurons, and the
            annotated effect on the same units restricted to annotated videos.

Output: results/vision/eci_v224_annalign/{align_<dom>_<model>.npz, align_<dom>_<model>.json, pervideo_<dom>.csv,
contrast.json, report.md}
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / 'results/vision/eci_v224_annalign'
NES = REPO / 'results/vision/eci_v220/nes'
MODELS = {
    ('mice', 'v1'): dict(codes=REPO / 'dataset/mice/v1/eci/codes/matryoshka_btk_1024_k16_fg448al_s0/codes_max.npy',
                         cache=NES / 'v1_mice/matryoshka_btk_1024_k16_fg448al_s0/_cache/video_summaries_max.npz',
                         nes=NES / 'v1_mice/matryoshka_btk_1024_k16_fg448al_s0'),
    ('mice', 'v2'): dict(codes=Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_nes/mice/nes_codes/'
                                    'v2tmp_PREDk16_s2901/codes_max.npy'),
                         cache=NES / 'v2f_mice/v2tmp_PREDk16_s2901/_cache/video_summaries_max.npz',
                         nes=NES / 'v2f_mice/v2tmp_PREDk16_s2901'),
    ('ants', 'v1'): dict(codes=REPO / 'dataset/ants/eci30/codes/matryoshka_btk_1024_k16_antsfg_s0/codes_max.npy',
                         cache=NES / 'v1_ants30/matryoshka_btk_1024_k16_antsfg_s0/_cache/video_summaries_max.npz',
                         nes=NES / 'v1_ants30/matryoshka_btk_1024_k16_antsfg_s0/pairs'),
    ('ants', 'v2'): dict(codes=Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_nes/ants/nes_codes/'
                                    'v2tmp_PREDk16_s2903/codes_max.npy'),
                         cache=NES / 'v2f_ants/v2tmp_PREDk16_s2903/_cache/video_summaries_max.npz',
                         nes=NES / 'v2f_ants/v2tmp_PREDk16_s2903'),
}
LAYOUT = {'mice': REPO / 'dataset/mice/v1/annotations.csv', 'ants': REPO / 'dataset/ants/eci30/annotations.csv'}
BEH = {'mice': {'nn': ['Y_nn'], 'np': ['Y_np'], 'nn_or_np': ['Y_nn', 'Y_np'], 'nt': ['Y_nt']},
       'ants': {'Y2F': ['Y_Y2F'], 'B2F': ['Y_B2F'], 'groom_any': ['Y_Y2F', 'Y_B2F']}}
NAME = {'nn': 'nose-nose (mutual)', 'np': 'nose-nose (directional)', 'nn_or_np': 'nose-nose (either)',
        'nt': 'nose-tail', 'Y2F': 'grooming by yellow (Y2F)', 'B2F': 'grooming by blue (B2F)',
        'groom_any': 'grooming, either'}
BUDGETS = (128, 256)
FPS = 5.0


def log(*x):
    print(time.strftime('[%H:%M:%S]'), *x, flush=True)


def pool_of(o):
    return o.rsplit('_', 2)[0]


# ---------------------------------------------------------------- annotations
def load_ann(dom):
    cols = sorted({c for v in BEH[dom].values() for c in v})
    a = pd.read_csv(LAYOUT[dom], usecols=['observation_id', 'frame_idx'] + cols, dtype={'observation_id': str})
    a['row'] = np.arange(len(a))
    lab = a[cols].notna().all(1).to_numpy()
    if dom == 'mice':
        win = ~a.observation_id.str.endswith('_H').to_numpy() | (a.frame_idx.to_numpy() >= 4500)
    else:
        win = np.ones(len(a), bool)
    cov = {'layout_rows': int(len(a)), 'annotated_rows_all': int(lab.sum()),
           'annotated_rows_in_window': int((lab & win).sum()),
           'annotated_videos': int(a.observation_id[lab].nunique())}
    a = a[lab & win].reset_index(drop=True)
    return a, cov


def bouts(y):
    """number of runs of 1s in a 0/1 array"""
    y = np.asarray(y, np.int8)
    return int(((y[1:] == 1) & (y[:-1] == 0)).sum() + (y[0] == 1)) if len(y) else 0


def pervideo(a, dom):
    rows = []
    for o, g in a.sort_values(['observation_id', 'frame_idx']).groupby('observation_id', sort=True):
        r = {'observation_id': o, 'n_frames': len(g)}
        for b, cols in BEH[dom].items():
            y = (g[cols].to_numpy() > 0).any(1)
            r[f'{b}_frac'] = float(y.mean())
            r[f'{b}_bpm'] = bouts(y) / (len(g) / FPS / 60.0)
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- frame metrics
def col_metrics(x, Y):
    """x: (n,) values; Y: (n, L) bool labels. -> (L, 3) [AP, AUROC, R-precision] with ties handled (AP as sklearn
    step AP over distinct thresholds; AUROC ties half; R-precision ties pro rata)."""
    o = np.argsort(-x, kind='stable')
    xs = x[o]
    last = np.flatnonzero(np.r_[xs[1:] != xs[:-1], True])  # last index of each tie group
    first = np.r_[0, last[:-1] + 1]
    n = len(x)
    out = np.full((Y.shape[1], 3), np.nan)
    for j in range(Y.shape[1]):
        ys = Y[o, j]
        P = int(ys.sum())
        if P == 0 or P == n:
            continue
        tp = np.cumsum(ys)[last]
        cnt = last + 1
        prec, rec = tp / cnt, tp / P
        ap = float(np.sum(np.diff(np.r_[0.0, rec]) * prec))
        pg = np.diff(np.r_[0, tp])
        ng = (last - first + 1) - pg
        N = n - P
        neg_below = N - np.cumsum(ng)
        auc = float(np.sum(pg * (neg_below + 0.5 * ng)) / (P * N))
        g = np.searchsorted(last, P - 1)  # group holding position P-1
        before = first[g]
        tp_before = tp[g - 1] if g > 0 else 0
        rp = (tp_before + pg[g] * (P - before) / (last[g] - first[g] + 1)) / P
        out[j] = (ap, auc, rp)
    return out


def cmd_align(args):
    OUT.mkdir(parents=True, exist_ok=True)
    stage = Path(os.environ.get('STAGE', '/tmp'))
    for dom in args.dom.split(','):
        a, cov = load_ann(dom)
        log(dom, cov)
        if 'v2' in args.models.split(','):  # one writer per domain
            pervideo(a, dom).to_csv(OUT / f'pervideo_{dom}.csv', index=False)
        units = a.observation_id.map(pool_of) if dom == 'mice' else a.observation_id
        uu = sorted(units.unique())
        half = units.map({u: i % 2 for i, u in enumerate(uu)}).to_numpy()
        bl = list(BEH[dom])
        Y = np.stack([(a[BEH[dom][b]].to_numpy() > 0).any(1) for b in bl], 1)
        rows = a.row.to_numpy()
        res = {'coverage': cov, 'n_units': len(uu), 'units': 'pools' if dom == 'mice' else 'videos',
               'frames_scored': int(len(a)), 'behaviours': bl,
               'base_rate': {b: [float(Y[half == h, i].mean()) for h in (0, 1)] for i, b in enumerate(bl)},
               'positives': {b: int(Y[:, i].sum()) for i, b in enumerate(bl)}, 'models': {}}
        for model in args.models.split(','):
            src = MODELS[(dom, model)]['codes']
            C = np.load(src, mmap_mode='r')
            m = min(C.shape[1], int(os.environ.get('V224_MAXN', C.shape[1])))  # smoke tests only
            t0 = time.time()
            # stage the annotated rows (contiguous runs per video) into RAM once
            X = np.empty((len(rows), m), np.float16)
            br = np.flatnonzero(np.diff(rows) != 1)
            starts, ends = np.r_[0, br + 1], np.r_[br + 1, len(rows)]
            for s, e in zip(starts, ends):
                X[s:e] = C[rows[s]:rows[e - 1] + 1, :m]
            log(dom, model, 'staged', X.shape, f'{time.time() - t0:.0f}s')
            M = np.full((2, m, len(bl), 3), np.nan)  # half, neuron, behaviour, [AP, AUROC, R-prec]
            Mall = np.full((m, len(bl), 3), np.nan)
            frate = np.zeros(m)
            for h in (0, 1):
                sel = half == h
                Xh, Yh = X[sel], Y[sel]
                for j in range(m):
                    M[h, j] = col_metrics(Xh[:, j].astype(np.float32), Yh)
                log(dom, model, 'half', h, f'{time.time() - t0:.0f}s')
            for j in range(m):
                xj = X[:, j].astype(np.float32)
                Mall[j] = col_metrics(xj, Y)
                frate[j] = float((xj > 0).mean())
            np.savez_compressed(OUT / f'align_{dom}_{model}.npz', M=M, Mall=Mall, frate=frate, behaviours=bl)
            mres = {'source': str(src), 'n_neurons': m, 'picks': {}}
            for i, b in enumerate(bl):
                mres['picks'][b] = {}
                for lim in BUDGETS + (m,):
                    dirs = []
                    for s, t in ((0, 1), (1, 0)):
                        ap = np.where(np.isfinite(M[s, :lim, i, 0]), M[s, :lim, i, 0], -1)
                        j = int(np.argmax(ap))
                        dirs.append({'select_half': s, 'neuron': j, 'select_AP': float(M[s, j, i, 0]),
                                     'test_AP': float(M[t, j, i, 0]), 'test_AUROC': float(M[t, j, i, 1]),
                                     'test_Rprec': float(M[t, j, i, 2])})
                    # one neuron per budget for the contrast step: the best mean-of-halves AP
                    apm = np.nanmean(M[:, :lim, i, 0], 0)
                    jb = int(np.nanargmax(apm))
                    mres['picks'][b][str(lim)] = {
                        'dirs': dirs, 'cf_test_AP': float(np.mean([d['test_AP'] for d in dirs])),
                        'cf_test_AUROC': float(np.mean([d['test_AUROC'] for d in dirs])),
                        'cf_test_Rprec': float(np.mean([d['test_Rprec'] for d in dirs])),
                        'mean_half_best': jb, 'mean_half_best_AP': [float(M[0, jb, i, 0]), float(M[1, jb, i, 0])],
                        'mean_half_best_AUROC': [float(M[0, jb, i, 1]), float(M[1, jb, i, 1])],
                        'mean_half_best_firing': frate[jb]}
                # best by AUROC too (the page's earlier criterion), whole dictionary, cross-fitted
                dirs = []
                for s, t in ((0, 1), (1, 0)):
                    au = np.where(np.isfinite(M[s, :, i, 1]), M[s, :, i, 1], -1)
                    j = int(np.argmax(au))
                    dirs.append({'neuron': j, 'test_AUROC': float(M[t, j, i, 1]), 'test_AP': float(M[t, j, i, 0])})
                mres['picks'][b]['auroc_all'] = dirs
            res['models'][model] = mres
            log(dom, model, 'done', f'{time.time() - t0:.0f}s')
            del X
        (OUT / f"align_{dom}_{args.models.replace(',', '_')}.json").write_text(json.dumps(res, indent=1))


# ---------------------------------------------------------------- contrasts
def mice_meta(obs):
    pool = np.array([pool_of(o) for o in obs])
    gt = np.array([o.split('_')[0] for o in obs])
    od, ph = np.array([o.rsplit('_', 2)[1] for o in obs]), np.array([o.rsplit('_', 1)[1] for o in obs])
    stage = np.array([{'S': 0, 'F': 3}[a] + {'H': 1, 'O': 2, 'P': 3}[b] for a, b in zip(od, ph)])
    return pool, gt, stage


MICE_A = [('A', g, s0, s0 + 1) for g in ('het', 'wt') for s0 in (1, 2, 4, 5)]
MICE_B = [('B', None, s, s) for s in range(1, 7)]
MICE_C = [('C', None, s0, s0 + 1) for s0 in (1, 2, 4, 5)]
STAGE_NAME = {1: 'social hab', 2: 'social odour', 3: 'social post', 4: 'fear hab', 5: 'fear odour', 6: 'fear post'}
ANTS = {'v2_1_vs_2': (('v2', '1'), ('v2', '2')), 'v3_2_vs_6': (('v3', '2'), ('v3', '6')),
        'v3_2_vs_8': (('v3', '2'), ('v3', '8')), 'v4_2_vs_6': (('v4', '2'), ('v4', '6')),
        'v4_infested_2_vs_6': (('v4_infested', '2'), ('v4_infested', '6')),
        'infested_vs_healthy_t2': (('v4', '2'), ('v4_infested', '2')),
        'infested_vs_healthy_t6': (('v4', '6'), ('v4_infested', '6'))}


def mice_test(Z, obs, fam, g, s0, s1, keep=None):
    """Z (videos, k). -> (tau, t, p, df, n_ctrl, n_trt) arrays over columns, NES round-1 definitions."""
    pool, gt, st = mice_meta(obs)
    ok = np.ones(len(obs), bool) if keep is None else keep
    if fam == 'B':
        c, t = ok & (st == s0) & (gt == 'wt'), ok & (st == s0) & (gt == 'het')
        r = stats.ttest_ind(Z[t], Z[c], equal_var=False, axis=0)
        return Z[t].mean(0) - Z[c].mean(0), r.statistic, r.pvalue, r.df, int(c.sum()), int(t.sum())
    ps = sorted({p for p in pool[ok] if fam == 'C' or gt[pool == p][0] == g})
    idx = {(p, s): i for i, (p, s) in enumerate(zip(pool, st))}
    pp = [p for p in ps if (p, s0) in idx and (p, s1) in idx and ok[idx[(p, s0)]] and ok[idx[(p, s1)]]]
    D = np.stack([Z[idx[(p, s1)]] - Z[idx[(p, s0)]] for p in pp])
    if fam == 'A':
        r = stats.ttest_1samp(D, 0.0, axis=0)
        return D.mean(0), r.statistic, r.pvalue, np.full(D.shape[1], len(pp) - 1.0), len(pp), len(pp)
    h = np.array([gt[pool == p][0] == 'het' for p in pp])
    r = stats.ttest_ind(D[h], D[~h], equal_var=False, axis=0)
    return D[h].mean(0) - D[~h].mean(0), r.statistic, r.pvalue, r.df, int((~h).sum()), int(h.sum())


def ants_test(Z, obs, arms, keep=None):
    e = pd.read_csv(REPO / 'dataset/ants/eci30/experiment.csv', dtype=str).set_index('observation_id')
    ex, T = e.loc[obs, 'experiment'].to_numpy(), e.loc[obs, 'T'].to_numpy()
    ok = np.ones(len(obs), bool) if keep is None else keep
    c = ok & (ex == arms[0][0]) & (T == arms[0][1])
    t = ok & (ex == arms[1][0]) & (T == arms[1][1])
    r = stats.ttest_ind(Z[t], Z[c], equal_var=False, axis=0)
    return Z[t].mean(0) - Z[c].mean(0), r.statistic, r.pvalue, r.df, int(c.sum()), int(t.sum())


def analyses(dom):
    if dom == 'mice':
        out = {}
        for fam, g, s0, s1 in MICE_A + MICE_B + MICE_C:
            aid = {'A': f'A_{g}_{s0}to{s1}', 'B': f'B_stage{s0}', 'C': f'C_{s0}to{s1}'}[fam]
            out[aid] = (fam, g, s0, s1)
        return out
    return dict(ANTS)


def run_test(dom, Z, obs, spec, keep=None):
    return mice_test(Z, obs, *spec, keep=keep) if dom == 'mice' else ants_test(Z, obs, spec, keep=keep)


def cmd_contrast(args):
    out = {}
    lines = []
    for dom in ('mice', 'ants'):
        AJ = json.loads((OUT / f'align_{dom}_v2.json').read_text())
        PV = pd.read_csv(OUT / f'pervideo_{dom}.csv', dtype={'observation_id': str}).set_index('observation_id')
        out[dom] = {}
        for model in ('v1', 'v2'):
            mm = MODELS[(dom, model)]
            z = np.load(mm['cache'])
            obs = z['observation_id'].astype(str)
            ann = np.isin(obs, PV.index.to_numpy())
            H = np.char.endswith(obs, '_H')
            Zmean = np.where(H[:, None], z['last__mean'], z['full__mean']) if dom == 'mice' else z['full__mean']
            npz = np.load(OUT / f'align_{dom}_{model}.npz')
            M = npz['M']
            res = {}
            for aid, spec in analyses(dom).items():
                rf = mm['nes'] / aid / 'result.json'
                nesr = json.loads(rf.read_text()) if rf.exists() else None
                rr = {}
                for ro in ('mean', 'rate'):
                    # NES window: habituation videos use their last 15 min ('last__'), the others the full stage
                    Z = np.where(H[:, None], z[f'last__{ro}'], z[f'full__{ro}']) if dom == 'mice' else z[f'full__{ro}']
                    tau, t, p, df, nc, nt = run_test(dom, Z, obs, spec)
                    t = np.where(np.isfinite(t), t, 0.0)
                    p = np.where(np.isfinite(p), p, 1.0)
                    ident = None
                    key = f'p256_max_{ro}_t_bonferroni_full'
                    if nesr and key in nesr:
                        fr = nesr[key]['first_round']
                        nn_ = np.array(fr['neuron'])
                        ident = float(np.nanmax(np.abs(np.array(fr['t'], float) - t[nn_])))
                        sel = nesr[key]['selected']
                    else:
                        sel = None
                    # every neuron with |t| ranks
                    order256 = np.argsort(np.argsort(-np.abs(t[:256]))) + 1
                    order_all = np.argsort(np.argsort(-np.abs(t))) + 1
                    nsig256 = int((p[:256] < 0.05 / 256).sum())
                    nsig_all = int((p < 0.05 / len(p)).sum())
                    cand = {}
                    for b in AJ['behaviours']:
                        bi = AJ['behaviours'].index(b)
                        apm = np.nanmean(M[:, :, bi, 0], 0)
                        for lim in (256, len(p)):
                            j = int(np.nanargmax(apm[:lim]))
                            cand[f'{b}|{lim}'] = {
                                'neuron': j, 'AP_halves': [round(float(M[0, j, bi, 0]), 4), round(float(M[1, j, bi, 0]), 4)],
                                'AUROC_halves': [round(float(M[0, j, bi, 1]), 4), round(float(M[1, j, bi, 1]), 4)],
                                'tau': float(tau[j]), 't': float(t[j]), 'p': float(p[j]),
                                'rank_in_256': int(order256[j]) if j < 256 else None,
                                'rank_in_all': int(order_all[j]),
                                'bonf256': bool(j < 256 and p[j] < 0.05 / 256),
                                'bonf_all': bool(p[j] < 0.05 / len(p))}
                    top = int(np.argmin(np.where(np.arange(len(p)) < 256, p, 2)))
                    rr[ro] = {'n_ctrl': nc, 'n_trt': nt, 'nes_identity_max_abs_t_diff': ident, 'nes_selected_256': sel,
                              'n_bonf_256': nsig256, 'n_bonf_all': nsig_all, 'top256': top, 'top256_t': float(t[top]),
                              'top256_p': float(p[top]), 'cand': cand}
                # annotated effect on the same units and test, annotated videos only (time fraction and bouts/min)
                annv = {}
                for b in AJ['behaviours']:
                    for kind in ('frac', 'bpm'):
                        y = PV[f'{b}_{kind}'].reindex(obs).to_numpy()[:, None]
                        keep = np.isfinite(y[:, 0])
                        try:
                            tau, t, pa, df, nc, nt = run_test(dom, np.nan_to_num(y), obs, spec, keep=keep)
                            annv[f'{b}_{kind}'] = [float(tau[0]), float(t[0]), float(pa[0]), nc, nt]
                        except Exception as ex:  # too few units
                            annv[f'{b}_{kind}'] = None
                    # the best whole-dictionary neuron restricted to the annotated videos (same units as the check)
                    j = rr['mean']['cand'][f'{b}|{M.shape[1]}']['neuron']
                    try:
                        tau, t, p_, df, nc, nt = run_test(dom, Zmean[:, [j]], obs, spec, keep=ann)
                        annv[f'{b}_neuron{j}_annvideos'] = [float(tau[0]), float(t[0]), float(p_[0]), nc, nt]
                    except Exception:
                        pass
                rr['annotated'] = annv
                res[aid] = rr
            out[dom][model] = res
    (OUT / 'contrast.json').write_text(json.dumps(out, indent=1))
    log('contrast.json written')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    a1 = sp.add_parser('align')
    a1.add_argument('--dom', default='mice,ants')
    a1.add_argument('--models', default='v1,v2')
    sp.add_parser('contrast')
    a = ap.parse_args()
    {'align': cmd_align, 'contrast': cmd_contrast}[a.cmd](a)
