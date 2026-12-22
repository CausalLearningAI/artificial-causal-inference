"""
ECI v2.26 (CPU-only, ~3 min): Readout (R0 max, R1 max, mass, R1 mass) + NES Exclusion Analysis (docs/eci/ness_theory.md §6)
on frozen v2 (PREDk16: mice s2901, ants s2903) at budget 256, with 500-draw null FWER calibration.

Three questions answered with exact measured numbers:
  1. Readout alignment on annotated lab frames (648k mice, 636k ants, budget 0..255 + L4/L5 sniffing #3461/#1780):
     Does R1 (5-frame centred mean, the v2.12t winner) or activation mass (v2.22 mass.npy) improve frame alignment and
     per-video change agreement (bouts/min & mean) over raw R0 codes_max?
  2. Does #3461 (nose-nose) / #1780 (nose-tail) in R1 bouts/min recover ALL 8 mice odour-transition signs (including social
     onset, where raw mean went negative because bouts get shorter and more frequent)?
  3. NES + Exclusion Analysis (budget 256, mean / bouts / mass):
     When standard NES stops at round r with 'no overlap on conditioning column' (e.g. #67 on mice transitions, #237 on ants
     infested_vs_healthy_t6), what does excluding the saturated marker (single-atom exclusion and within-arm cluster exclusion
     |r| >= 0.7) uncover? And what is the exact empirical FWER across 500 null sign-flips / label permutations?

Output: results/vision/eci_v226/{summary.json, report.md}
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[3]
os.environ['ANTS_ECI'] = 'eci30'
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(REPO / 'scripts/eci/v2'))
import v224_annalign as A24  # noqa: E402
from eci import contrasts as C  # noqa: E402
from eci import domain as Dm  # noqa: E402
from eci import nes as NES  # noqa: E402

OUT = REPO / 'results/vision/eci_v226'
RV = REPO / 'results/vision'
BEE_NES = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_nes')
BEE_MASS = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_v222/mass')
BUDGET = 256
FPS = 5.0
Q_BOUT = 0.95
N_NULL = 500
ANTS_PAGE = ('v2_1_vs_2', 'v3_2_vs_6', 'v3_2_vs_8', 'v4_2_vs_6', 'v4_infested_2_vs_6',
             'infested_vs_healthy_t2', 'infested_vs_healthy_t6')


def log(*a):
    print(time.strftime('[%H:%M:%S]'), *a, flush=True)


def r1_within_videos(X, starts, ends):
    """Centred 5-frame mean within each video segment [s, e) (exact v2.12t R1 readout)."""
    out = np.empty_like(X, dtype=np.float32)
    for s, e in zip(starts, ends):
        seg = X[s:e].astype(np.float32)
        n = len(seg)
        cs = np.vstack([np.zeros((1, seg.shape[1]), np.float32), np.cumsum(seg, axis=0, dtype=np.float64)])
        idx = np.arange(n)
        lo = np.maximum(0, idx - 2)
        hi = np.minimum(n, idx + 3)
        out[s:e] = ((cs[hi] - cs[lo]) / (hi - lo)[:, None]).astype(np.float32)
    return out


def bouts_rate_from_series(X, starts, ends, q=Q_BOUT):
    """Per-video bouts/min for every column of X (n_frames, m) using global q-quantile threshold (matching NES)."""
    # sample up to 2M frames for quantile like NES
    n = len(X)
    step = max(1, n // 500_000)
    th = np.quantile(X[::step], q, axis=0)
    th = np.maximum(th, 0.0)
    V = len(starts)
    out = np.zeros((V, X.shape[1]), np.float64)
    for vi, (s, e) in enumerate(zip(starts, ends)):
        on = X[s:e] > th[None, :]
        if e - s == 0:
            continue
        cnt = on[0].astype(np.int32) + ((on[1:] & ~on[:-1]).sum(0))
        out[vi] = cnt / ((e - s) / FPS / 60.0)
    return out, th


def mean_from_series(X, starts, ends):
    V = len(starts)
    out = np.zeros((V, X.shape[1]), np.float64)
    for vi, (s, e) in enumerate(zip(starts, ends)):
        out[vi] = X[s:e].mean(0, dtype=np.float64)
    return out


# ---------------------------------------------------------------------------------------------- Part 1: Readout alignment
def part1_readout_alignment(dom):
    log(f'=== Part 1: Readout alignment ({dom}) ===')
    a, cov = A24.load_ann(dom)
    bl = list(A24.BEH[dom])
    Y = np.stack([(a[A24.BEH[dom][b]].to_numpy() > 0).any(1) for b in bl], 1)
    units = a.observation_id.map(A24.pool_of) if dom == 'mice' else a.observation_id
    uu = sorted(units.unique())
    half = units.map({u: i % 2 for i, u in enumerate(uu)}).to_numpy()
    rows = a.row.to_numpy()

    # contiguous video runs inside a
    br = np.flatnonzero((np.diff(rows) != 1) | (a.observation_id.values[1:] != a.observation_id.values[:-1]))
    starts, ends = np.r_[0, br + 1], np.r_[br + 1, len(rows)]

    # load codes_max (0..255 + extra special neurons) and mass (0..255)
    src_max = A24.MODELS[(dom, 'v2')]['codes']
    Cmax = np.load(src_max, mmap_mode='r')
    extras = [1780, 3461, 1487] if dom == 'mice' else []
    cols_max = list(range(BUDGET)) + extras

    Xmax = np.empty((len(rows), len(cols_max)), np.float32)
    for s, e in zip(starts, ends):
        Xmax[s:e] = np.asarray(Cmax[rows[s]:rows[e - 1] + 1][:, cols_max], np.float32)
    Xr1 = r1_within_videos(Xmax, starts, ends)

    js_mass = np.load(BEE_MASS / dom / 'js.npy')
    assert np.array_equal(js_mass[:BUDGET], np.arange(BUDGET)), f'mass js[:256] != 0..255'
    Cmass = np.load(BEE_MASS / dom / 'mass.npy', mmap_mode='r')
    Xmass = np.empty((len(rows), BUDGET), np.float32)
    for s, e in zip(starts, ends):
        Xmass[s:e] = np.asarray(Cmass[rows[s]:rows[e - 1] + 1, :BUDGET], np.float32)
    Xmass_r1 = r1_within_videos(Xmass, starts, ends)

    def eval_mat(X, label_cols):
        m = X.shape[1]
        M = np.full((2, m, len(bl), 3), np.nan)
        for h in (0, 1):
            sel = half == h
            Xh, Yh = X[sel], Y[sel]
            for j in range(m):
                M[h, j] = A24.col_metrics(Xh[:, j], Yh)
        out = {}
        for i, b in enumerate(bl):
            # budget 256 cross-fitted
            dirs = []
            for s_, t_ in ((0, 1), (1, 0)):
                ap = np.where(np.isfinite(M[s_, :BUDGET, i, 0]), M[s_, :BUDGET, i, 0], -1)
                j = int(np.argmax(ap))
                dirs.append({'select_half': s_, 'neuron': int(label_cols[j]),
                             'test_AP': float(M[t_, j, i, 0]), 'test_AUROC': float(M[t_, j, i, 1]),
                             'test_Rprec': float(M[t_, j, i, 2])})
            out[b] = {
                'cf_AP': float(np.mean([d['test_AP'] for d in dirs])),
                'cf_AUROC': float(np.mean([d['test_AUROC'] for d in dirs])),
                'cf_Rprec': float(np.mean([d['test_Rprec'] for d in dirs])),
                'picks': [d['neuron'] for d in dirs],
            }
            if len(label_cols) > BUDGET:
                out[b]['extras'] = {
                    int(label_cols[BUDGET + k]): {
                        'AP': float(np.nanmean(M[:, BUDGET + k, i, 0])),
                        'AUROC': float(np.nanmean(M[:, BUDGET + k, i, 1])),
                        'Rprec': float(np.nanmean(M[:, BUDGET + k, i, 2])),
                    } for k in range(len(label_cols) - BUDGET)
                }
        return out

    res = {
        'R0_max': eval_mat(Xmax, cols_max),
        'R1_max': eval_mat(Xr1, cols_max),
        'R0_mass': eval_mat(Xmass, list(range(BUDGET))),
        'R1_mass': eval_mat(Xmass_r1, list(range(BUDGET))),
    }
    for rd, d in res.items():
        log(f'  {dom} {rd}: ' + ', '.join(f'{b} AP={d[b]["cf_AP"]:.4f} AUC={d[b]["cf_AUROC"]:.3f} {d[b]["picks"]}' for b in bl))
    if extras:
        for rd in ('R0_max', 'R1_max'):
            log(f'  {dom} {rd} L4/L5: ' + ', '.join(
                f'{b} #3461 AP={res[rd][b]["extras"][3461]["AP"]:.4f} #1780 AP={res[rd][b]["extras"][1780]["AP"]:.4f}'
                for b in ('nn', 'nn_or_np', 'nt')))
    return res


# ---------------------------------------------------------------------------------------------- Part 2: Special neurons R1 bouts/min on mice transitions
def part2_mice_sniff_r1_bouts():
    log('=== Part 2: Mice sniffing neurons (#3461, #1780, #241, #135, #67) under R0/R1 mean & bouts/min ===')
    D = Dm.get_domain('mice', 'core')
    design = D.load_design()
    obs = design['observation_id'].values.astype(str)
    Cmax = np.load(A24.MODELS[('mice', 'v2')]['codes'], mmap_mode='r')
    js = [67, 135, 241, 1780, 3461]
    # read all 432 videos (2.592M frames x 5 cols = 50 MB -> instant!)
    starts = design['row_start'].values.astype(np.int64)
    ends = design['row_end'].values.astype(np.int64)
    # apply exact NES window: habituation (stages 1 & 4) uses last 15 min (last 4500 frames)
    w_starts = np.where(design['stage'].isin([1, 4]).values, np.maximum(starts, ends - 4500), starts)
    X0 = np.asarray(Cmax[:, js], np.float32)
    X1 = r1_within_videos(X0, starts, ends)

    # video summaries in NES windows
    Z_mean_r0 = mean_from_series(X0, w_starts, ends)
    Z_mean_r1 = mean_from_series(X1, w_starts, ends)
    # bouts/min at q=0.95 (global threshold over NES windows) and rate-matched (~0.975)
    # build contiguous view of NES window rows for global quantile
    idx_w = np.concatenate([np.arange(s, e) for s, e in zip(w_starts, ends)])
    sub_s = np.r_[0, np.cumsum(ends - w_starts)[:-1]]
    sub_e = np.cumsum(ends - w_starts)
    Z_b95_r0, _ = bouts_rate_from_series(X0[idx_w], sub_s, sub_e, q=0.95)
    Z_b95_r1, _ = bouts_rate_from_series(X1[idx_w], sub_s, sub_e, q=0.95)
    Z_b98_r1, _ = bouts_rate_from_series(X1[idx_w], sub_s, sub_e, q=0.98)

    pv = pd.read_csv(A24.OUT / 'pervideo_mice.csv').set_index('observation_id')
    ann_mask = np.array([o in pv.index for o in obs])
    ann_bpm = {b: pv.reindex(obs)[f'{b}_bpm'].values for b in ('nn', 'np', 'nn_or_np', 'nt')}
    ann_frac = {b: pv.reindex(obs)[f'{b}_frac'].values for b in ('nn', 'np', 'nn_or_np', 'nt')}

    out = {'neurons': js, 'transitions': {}, 'profile_corr': {}, 'video_change_spearman': {}}
    readouts = {'mean_R0': Z_mean_r0, 'mean_R1': Z_mean_r1, 'bouts95_R0': Z_b95_r0, 'bouts95_R1': Z_b95_r1, 'bouts98_R1': Z_b98_r1}
    # Annotated t-stats on 8 transitions
    ann_t = {}
    for b in ('nn', 'nn_or_np', 'nt'):
        ann_t[f'{b}_bpm'] = [float(A24.mice_test(ann_bpm[b][:, None], obs, *c, keep=ann_mask)[1][0]) for c in A24.MICE_A]
        ann_t[f'{b}_frac'] = [float(A24.mice_test(ann_frac[b][:, None], obs, *c, keep=ann_mask)[1][0]) for c in A24.MICE_A]
    out['annotated_t'] = ann_t

    for rname, Z in readouts.items():
        tmat = np.zeros((len(A24.MICE_A), len(js)))
        pmat = np.zeros((len(A24.MICE_A), len(js)))
        for ci, c in enumerate(A24.MICE_A):
            _, tv, pv_, _, _, _ = A24.mice_test(Z, obs, *c)
            tmat[ci], pmat[ci] = tv, pv_
        out['transitions'][rname] = {
            f'{c[1]}_{c[2]}to{c[3]}': {str(j): {'t': float(tmat[ci, ji]), 'p': float(pmat[ci, ji])} for ji, j in enumerate(js)}
            for ci, c in enumerate(A24.MICE_A)
        }
        out['profile_corr'][rname] = {
            ak: {str(j): float(np.corrcoef(av, tmat[:, ji])[0, 1]) for ji, j in enumerate(js)}
            for ak, av in ann_t.items()
        }
        # within-pool change Spearman r on annotated pools (pooled across the 4 transitions per pool)
        pool, gt, st = A24.mice_meta(obs)
        idx = {(p, s): i for i, (p, s) in enumerate(zip(pool, st)) if ann_mask[i]}
        dZ, dH = [], {b: [] for b in ('nn', 'nn_or_np', 'nt')}
        for p in sorted({p for p, _ in idx}):
            for s0 in (1, 2, 4, 5):
                if (p, s0) in idx and (p, s0 + 1) in idx:
                    i0, i1 = idx[(p, s0)], idx[(p, s0 + 1)]
                    dZ.append(Z[i1] - Z[i0])
                    for b in dH:
                        dH[b].append(ann_bpm[b][i1] - ann_bpm[b][i0])
        dZ = np.array(dZ)
        out['video_change_spearman'][rname] = {
            b: {str(j): float(stats.spearmanr(dZ[:, ji], dH[b])[0]) for ji, j in enumerate(js)}
            for b in dH
        }
        log(f'  {rname}: profile r(nn_bpm) #3461={out["profile_corr"][rname]["nn_bpm"]["3461"]:+.3f} #1780={out["profile_corr"][rname]["nn_bpm"]["1780"]:+.3f} | '
            f'r(nt_bpm) #3461={out["profile_corr"][rname]["nt_bpm"]["3461"]:+.3f} #1780={out["profile_corr"][rname]["nt_bpm"]["1780"]:+.3f} | '
            f'change rho(nn_or_np) #3461={out["video_change_spearman"][rname]["nn_or_np"]["3461"]:+.3f} (nt) #1780={out["video_change_spearman"][rname]["nt"]["1780"]:+.3f}')
    return out


# ---------------------------------------------------------------------------------------------- Part 3: NES + Exclusion Analysis
def _nes_with_exclusion(mode, data, alpha=0.05, select='p', k_excl=5, cluster_r=None):
    """Run standard NES; ONLY if it stops with 'no overlap', iteratively exclude the non-overlapping selected atom(s)
    (plus optionally within-arm correlated twins |r| >= cluster_r) and re-run NES up to k_excl times.
    Returns dict with standard NES result + exclusion discoveries."""
    if mode == 'paired':
        Za, Zb = data
        n, m = Za.shape
        r0 = NES.paired_effect_search(Za, Zb, alpha=alpha, select=select)
    else:
        Z, T = data
        n, m = Z.shape
        r0 = NES.neural_effect_search(Z, T, alpha=alpha, select=select)

    res = {
        'std_selected': [int(x) for x in r0['selected']],
        'std_stopped': r0.get('stopped', ''),
        'std_n_sig_r1': int(r0['first_round']['significant'].sum()) if r0['first_round'] is not None else 0,
        'excl_steps': [],
        'all_selected': [int(x) for x in r0['selected']],
        'markers': [],
    }
    if 'no overlap' not in res['std_stopped']:
        return res

    excluded = set()
    cur_r = r0
    for step in range(k_excl):
        if 'no overlap' not in cur_r.get('stopped', ''):
            break
        # mark every selected atom of this halted run as a saturated marker
        new_markers = [int(j) for j in cur_r['selected'] if int(j) not in excluded]
        if not new_markers:
            break
        res['markers'].extend(new_markers)
        to_excl = set(new_markers)
        # optional within-arm correlation cluster exclusion (only uses within-arm variation, never leaks T!)
        if cluster_r is not None:
            if mode == 'paired':
                # use demeaned D (within-arm = centered changes) OR pooled levels (Za+Zb)/2 (treatment-invariant!)
                L = 0.5 * (Za + Zb)
                Lc = L - L.mean(0, keepdims=True)
                sd = Lc.std(0)
                for jm in new_markers:
                    if sd[jm] > 1e-10:
                        corr = np.where(sd > 1e-10, (Lc * Lc[:, jm:jm + 1]).mean(0) / (sd * sd[jm]), 0.0)
                        twins = np.flatnonzero(np.abs(corr) >= cluster_r)
                        to_excl.update(int(x) for x in twins)
            else:
                # within-arm centered Z (subtract arm means -> pure within-arm correlation)
                Zc = np.empty_like(Z, dtype=np.float64)
                for t_ in (0, 1):
                    mt = T == t_
                    Zc[mt] = Z[mt] - Z[mt].mean(0, keepdims=True)
                sd = Zc.std(0)
                for jm in new_markers:
                    if sd[jm] > 1e-10:
                        corr = np.where(sd > 1e-10, (Zc * Zc[:, jm:jm + 1]).mean(0) / (sd * sd[jm]), 0.0)
                        twins = np.flatnonzero(np.abs(corr) >= cluster_r)
                        to_excl.update(int(x) for x in twins)
        excluded.update(to_excl)
        rem = np.array([j for j in range(m) if j not in excluded], dtype=np.int64)
        if len(rem) == 0:
            break
        # Keep Bonferroni denominator fixed at the original tested count (conservative: alpha * len(rem) / m_orig)
        alpha_adj = alpha * len(rem) / max(1, m)
        if mode == 'paired':
            cur_r = NES.paired_effect_search(Za[:, rem], Zb[:, rem], alpha=alpha_adj, select=select)
        else:
            cur_r = NES.neural_effect_search(Z[:, rem], T, alpha=alpha_adj, select=select)
        sel_orig = [int(rem[x]) for x in cur_r['selected']]
        res['excl_steps'].append({
            'step': step + 1,
            'n_excluded_total': len(excluded),
            'selected': sel_orig,
            'stopped': cur_r.get('stopped', ''),
        })
        for j in sel_orig:
            if j not in res['all_selected']:
                res['all_selected'].append(j)
    return res


def _null_worker(args):
    mode, data, strata, n_draws, seed, cluster_r = args
    rng = np.random.default_rng(seed)
    fwer_std, fwer_excl, trig_excl = 0, 0, 0
    for _ in range(n_draws):
        if mode == 'paired':
            Za, Zb = data
            fl = rng.choice(np.array([False, True]), size=len(Za))
            Za_p = np.where(fl[:, None], Zb, Za)
            Zb_p = np.where(fl[:, None], Za, Zb)
            out = _nes_with_exclusion('paired', (Za_p, Zb_p), cluster_r=cluster_r)
        else:
            Z, T = data
            if strata is None:
                Tp = rng.permutation(T)
            else:
                Tp = T.copy()
                for s in np.unique(strata):
                    ix = np.flatnonzero(strata == s)
                    Tp[ix] = rng.permutation(Tp[ix])
            out = _nes_with_exclusion('two_sample', (Z, Tp), cluster_r=cluster_r)
        if len(out['std_selected']) > 0:
            fwer_std += 1
        if len(out['all_selected']) > 0:
            fwer_excl += 1
        if len(out['excl_steps']) > 0:
            trig_excl += 1
    return fwer_std, fwer_excl, trig_excl


def load_domain_summaries(dom):
    if dom == 'ants':
        os.environ['ANTS_ECI'] = 'eci30'
    D = Dm.get_domain(dom, 'pairs' if dom == 'ants' else 'core')
    design = D.load_design()
    oid = design['observation_id'].values.astype(str)
    spec = 'v2f_mice' if dom == 'mice' else 'v2f_ants'
    sae = 'v2tmp_PREDk16_s2901' if dom == 'mice' else 'v2tmp_PREDk16_s2903'
    cache = RV / 'eci_v220/nes' / spec / sae / '_cache'
    fm = np.load(cache / 'video_summaries_max.npz')
    assert np.array_equal(fm['observation_id'], oid)
    fb = np.load(cache / 'bout_summaries_max.npz')
    assert np.array_equal(fb['observation_id'], oid)
    mean = {(w, 'v'): fm[f'{w}__mean'] for w in C.WINDOWS}
    bouts = {(w, 'v'): fb[f'{w}__{Q_BOUT:g}__0__count'] / (fb[f'{w}__n_frames'][:, None] / D.fps / 60.0) for w in C.WINDOWS}

    # also compute per-video mean of activation MASS (0..255) from v2.22 mass.npy
    Cmass = np.load(BEE_MASS / dom / 'mass.npy', mmap_mode='r')
    starts = design['row_start'].values.astype(np.int64)
    ends = design['row_end'].values.astype(np.int64)
    mass_d = {}
    for w in C.WINDOWS:
        arr = np.zeros((len(design), BUDGET), np.float64)
        for vi, (s, e) in enumerate(zip(starts, ends)):
            if w == 'full':
                lo, hi = s, e
            elif w == 'last':
                lo, hi = max(s, e - D.n_match), e
            elif w == 'trim':
                lo, hi = min(e, s + 150), e
            else:
                lo, hi = s, e
            arr[vi] = np.asarray(Cmass[lo:hi, :BUDGET], np.float32).mean(0, dtype=np.float64)
        mass_d[(w, 'v')] = arr

    strat = None
    if dom == 'mice':
        oc = pd.read_csv(REPO / 'dataset/mice/v1/eci/odor_corner.csv').set_index('observation_id')['odor_corner']
        strat = oc.reindex(design['observation_id']).astype(str).values
    elif dom == 'ants':
        strat = design['recording_date'].astype(str).values
    return D, design, {'mean': mean, 'bouts': bouts, 'mass': mass_d}, strat


def part3_nes_exclusion(dom, workers=16):
    log(f'=== Part 3: NES + Exclusion Analysis ({dom}, budget {BUDGET}, {N_NULL} null draws) ===')
    D, design, summs, strat = load_domain_summaries(dom)
    aids = [a.id for a in D.analyses if dom != 'ants' or a.id in ANTS_PAGE]
    out = {'contrasts': {}, 'null_fwer': {}}

    # Run observed contrasts across mean, bouts, mass for single-atom exclusion and cluster (|r|>=0.7) exclusion
    for rd, sm in summs.items():
        out['contrasts'][rd] = {}
        for aid in aids:
            an = D.analysis(aid)
            wa, wb = D.window_map(an)['full']
            if an.family == 'A':
                _, Za, Zb = C.paired(sm, design, an.genotype, *an.stages, 'v', wa, wb, BUDGET)
                r_single = _nes_with_exclusion('paired', (Za, Zb), cluster_r=None)
                r_clust = _nes_with_exclusion('paired', (Za, Zb), cluster_r=0.7)
            elif an.family == 'B':
                rows = an.select(design)
                _, Z, T = C.two_sample(sm, rows, 'v', wa, BUDGET, an.unit)
                r_single = _nes_with_exclusion('two_sample', (Z, T), cluster_r=None)
                r_clust = _nes_with_exclusion('two_sample', (Z, T), cluster_r=0.7)
            else:
                continue
            out['contrasts'][rd][aid] = {'family': an.family, 'single': r_single, 'cluster07': r_clust}
            if r_single['std_selected'] or r_single['all_selected']:
                log(f'  {dom} {rd:5s} {aid:24s}: std={r_single["std_selected"]} ({r_single["std_stopped"][:22]}) | '
                    f'excl1={r_single["all_selected"]} | excl_c07={r_clust["all_selected"]}')

    # Null FWER calibration on mean & bouts (parallel across workers)
    with ProcessPoolExecutor(workers) as ex:
        for rd in ('mean', 'bouts'):
            sm = summs[rd]
            out['null_fwer'][rd] = {}
            jobs = []
            meta = []
            for ci, aid in enumerate(aids):
                an = D.analysis(aid)
                wa, wb = D.window_map(an)['full']
                if an.family == 'A':
                    _, Za, Zb = C.paired(sm, design, an.genotype, *an.stages, 'v', wa, wb, BUDGET)
                    jobs.append(('paired', (Za, Zb), None, N_NULL, 22600 + ci, 0.7))
                    meta.append((aid, 'signflip'))
                elif an.family == 'B':
                    rows = an.select(design)
                    _, Z, T = C.two_sample(sm, rows, 'v', wa, BUDGET, an.unit)
                    jobs.append(('two_sample', (Z, T), None, N_NULL, 22600 + ci, 0.7))
                    meta.append((aid, 'free_perm'))
            for (aid, kind), (fs, fe, tr) in zip(meta, ex.map(_null_worker, jobs)):
                out['null_fwer'][rd][aid] = {
                    'kind': kind, 'n_draws': N_NULL,
                    'fwer_std': fs / N_NULL, 'fwer_excl': fe / N_NULL, 'excl_triggered_rate': tr / N_NULL,
                }
            m_std = float(np.mean([v['fwer_std'] for v in out['null_fwer'][rd].values()]))
            m_ex = float(np.mean([v['fwer_excl'] for v in out['null_fwer'][rd].values()]))
            m_tr = float(np.mean([v['excl_triggered_rate'] for v in out['null_fwer'][rd].values()]))
            log(f'  NULL FWER {dom} {rd}: mean std={m_std:.4f}, mean excl={m_ex:.4f}, excl_triggered={m_tr:.4f}')
    return out


def write_report(all_res):
    L = ['# ECI v2.26: Readout (R1 / mass / bouts) & NES Exclusion Analysis on frozen v2 (budget 256)', '',
         f'Generated {time.strftime("%Y-%m-%d %H:%M:%S")}. Frozen v2 (`PREDk16_s2901` mice, `PREDk16_s2903` ants).', '']

    L += ['## 1. Frame alignment on annotated lab frames (budget 0..255, cross-fitted)', '',
          '| domain | behaviour | R0 max AP (AUC) | R1 max AP (AUC) | R0 mass AP (AUC) | R1 mass AP (AUC) |',
          '|---|---|---|---|---|---|']
    for dom in ('mice', 'ants'):
        r1 = all_res['readout'][dom]
        for b in r1['R0_max']:
            vals = [f'{r1[rd][b]["cf_AP"]:.4f} ({r1[rd][b]["cf_AUROC"]:.3f}) {r1[rd][b]["picks"]}'
                    for rd in ('R0_max', 'R1_max', 'R0_mass', 'R1_mass')]
            L.append(f'| {dom} | {b} | ' + ' | '.join(vals) + ' |')

    L += ['', '## 2. Mice L4/L5 sniffing neurons (#3461 nose-nose, #1780 nose-tail): R1 + bouts/min transition recovery', '']
    p2 = all_res['mice_sniff']
    L += ['| readout | profile r(nn_bpm) #3461 / #1780 / #241 / #135 / #67 | profile r(nt_bpm) #3461 / #1780 | video change rho nn_or_np (#3461) / nt (#1780) |',
          '|---|---|---|---|']
    for rname in p2['profile_corr']:
        pc = p2['profile_corr'][rname]
        vc = p2['video_change_spearman'][rname]
        s_nn = ' / '.join(f'{pc["nn_bpm"][str(j)]:+.2f}' for j in (3461, 1780, 241, 135, 67))
        s_nt = ' / '.join(f'{pc["nt_bpm"][str(j)]:+.2f}' for j in (3461, 1780))
        L.append(f'| {rname} | {s_nn} | {s_nt} | {vc["nn_or_np"]["3461"]:+.3f} / {vc["nt"]["1780"]:+.3f} |')

    L += ['', '### Per-transition t-statistics of #3461 (nose-nose) and #1780 (nose-tail) in bouts95_R1 vs human bouts/min', '',
          '| transition | human nn_bpm t | #3461 mean_R0 t | #3461 bouts95_R1 t (p) | human nt_bpm t | #1780 mean_R0 t | #1780 bouts95_R1 t (p) |',
          '|---|---|---|---|---|---|---|']
    for ci, c in enumerate(A24.MICE_A):
        ck = f'{c[1]}_{c[2]}to{c[3]}'
        t_hnn = p2['annotated_t']['nn_bpm'][ci]
        t_hnt = p2['annotated_t']['nt_bpm'][ci]
        m0_3461 = p2['transitions']['mean_R0'][ck]['3461']['t']
        b1_3461 = p2['transitions']['bouts95_R1'][ck]['3461']
        m0_1780 = p2['transitions']['mean_R0'][ck]['1780']['t']
        b1_1780 = p2['transitions']['bouts95_R1'][ck]['1780']
        L.append(f'| {ck} | {t_hnn:+.2f} | {m0_3461:+.2f} | {b1_3461["t"]:+.2f} ({b1_3461["p"]:.1e}) | '
                 f'{t_hnt:+.2f} | {m0_1780:+.2f} | {b1_1780["t"]:+.2f} ({b1_1780["p"]:.1e}) |')

    L += ['', '## 3. NES + Exclusion Analysis (budget 256) and 500-draw Null FWER', '']
    for dom in ('ants', 'mice'):
        p3 = all_res['nes_excl'][dom]
        L += [f'### {dom}', '',
              '| readout | contrast | std NES | std stop | single-excl all | cluster(|r|>=0.7)-excl all | null FWER std / excl (excl trig) |',
              '|---|---|---|---|---|---|---|']
        for rd in ('mean', 'bouts', 'mass'):
            for aid, dv in p3['contrasts'][rd].items():
                s0, s1, sc = dv['single']['std_selected'], dv['single']['all_selected'], dv['cluster07']['all_selected']
                st = dv['single']['std_stopped']
                nf = p3['null_fwer'].get(rd, {}).get(aid)
                nfs = f'{nf["fwer_std"]:.3f} / {nf["fwer_excl"]:.3f} ({nf["excl_triggered_rate"]:.3f})' if nf else '-'
                if s0 or s1 or sc or nf:
                    L.append(f'| {rd} | {aid} | {s0} | {st[:24]} | {s1} | {sc} | {nfs} |')
        L.append('')
    (OUT / 'report.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    workers = int(os.environ.get('SLURM_CPUS_PER_TASK', 16))
    t0 = time.time()
    res = {'readout': {}, 'nes_excl': {}}
    for dom in ('ants', 'mice'):
        res['readout'][dom] = part1_readout_alignment(dom)
    res['mice_sniff'] = part2_mice_sniff_r1_bouts()
    for dom in ('ants', 'mice'):
        res['nes_excl'][dom] = part3_nes_exclusion(dom, workers=workers)
    res['elapsed_s'] = time.time() - t0
    (OUT / 'summary.json').write_text(json.dumps(res, indent=1, default=float))
    write_report(res)
    log(f'ALL DONE in {time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()
