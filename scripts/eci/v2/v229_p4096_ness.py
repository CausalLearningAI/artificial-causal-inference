"""
ECI v2.29 (CPU-only, ~3 min): Full-4096 Matryoshka NESS audit on mice (v2 PREDk16_s2901) across all 8 odour transitions.
Answers:
  1. Do #3461 (nose-nose, AP 0.266) and #1780 (nose-tail, AP 0.203) pass Bonferroni-4096 on the transitions where
     human-annotated nose-nose / nose-tail are significant?
  2. When NESS (smallest-p, cluster_r=0.7 set-aside for non-overlapping markers) searches p4096 (R0/R1 x mean/bouts95),
     what neurons does it discover, and what is the exact nose-nose / nose-tail alignment (AP, AUROC) of EVERY
     discovered neuron?
  3. Null FWER calibration (200 sign-flips) at p4096 to verify zero false-positive explosion.

Output: results/vision/eci_v229_p4096/{summary.json, report.md}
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

REPO = Path(__file__).resolve().parents[3]
os.environ['ANTS_ECI'] = 'eci30'
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(REPO / 'scripts/eci/v2'))
import v224_annalign as A24  # noqa: E402
from eci import contrasts as C  # noqa: E402
from eci import domain as Dm  # noqa: E402
from eci import nes as NES  # noqa: E402

OUT = REPO / 'results/vision/eci_v229_p4096'
RV = REPO / 'results/vision'
CACHE = RV / 'eci_v220/nes/v2f_mice/v2tmp_PREDk16_s2901/_cache'
FPS = 5.0
Q_BOUT = 0.95
M_FULL = 4096


def log(*a):
    print(time.strftime('[%H:%M:%S]'), *a, flush=True)


def paired_ness_rows(Za, Zb, alpha=0.05, k_excl=5, cluster_r=0.7):
    """Exact v2.27 paired NESS (smallest-p selection, treatment-invariant L=(Za+Zb)/2 cluster exclusion on overlap halt)."""
    m_full = Za.shape[1]
    keep_mask = np.isfinite(Za).all(0) & np.isfinite(Zb).all(0) & ((Zb - Za).std(0) > 1e-12)
    m_orig = int(keep_mask.sum())
    if m_orig == 0:
        return [], 0

    rows = []
    excluded = set()
    markers = []
    L = 0.5 * (Za + Zb)
    Lc = L - L.mean(0, keepdims=True)
    sd_L = Lc.std(0)

    def add_run_rows(res, rem_idx, is_marker_step, has_markers):
        if len(res['rounds']) == 0:
            return []
        added = []
        for rec in res['rounds'].to_dict('records'):
            j_orig = int(rem_idx[int(rec['neuron'])])
            st = 'marker' if is_marker_step else ('undetermined' if has_markers else 'kept')
            rows.append({
                'round': len(rows) + 1,
                'neuron': j_orig,
                'tau': float(rec['tau']),
                'p': float(rec['p']),
                'threshold': float(alpha / m_orig),
                'n_tested': int(m_orig),
                'st': st,
            })
            added.append(j_orig)
        return added

    rem = np.arange(m_full, dtype=np.int64)
    r0 = NES.paired_effect_search(Za, Zb, alpha=alpha, select='p')
    stopped = r0.get('stopped', '')
    if 'no overlap' not in stopped:
        add_run_rows(r0, rem, is_marker_step=False, has_markers=False)
        return rows, m_orig

    cur_r = r0
    cur_rem = rem
    for _ in range(k_excl):
        if 'no overlap' not in cur_r.get('stopped', ''):
            add_run_rows(cur_r, cur_rem, is_marker_step=False, has_markers=bool(markers))
            break
        new_m = add_run_rows(cur_r, cur_rem, is_marker_step=True, has_markers=True)
        if not new_m:
            break
        markers.extend(new_m)
        to_excl = set(new_m)
        for jm in new_m:
            if sd_L[jm] > 1e-10:
                corr = np.where(sd_L > 1e-10, (Lc * Lc[:, jm:jm + 1]).mean(0) / (sd_L * sd_L[jm]), 0.0)
                twins = np.flatnonzero(np.abs(corr) >= cluster_r)
                to_excl.update(int(x) for x in twins)
        excluded.update(to_excl)
        cur_rem = np.array([j for j in range(m_full) if j not in excluded], dtype=np.int64)
        if len(cur_rem) == 0:
            break
        n_act_rem = int(keep_mask[cur_rem].sum())
        if n_act_rem == 0:
            break
        alpha_adj = alpha * n_act_rem / m_orig
        cur_r = NES.paired_effect_search(Za[:, cur_rem], Zb[:, cur_rem], alpha=alpha_adj, select='p')
    else:
        if 'no overlap' not in cur_r.get('stopped', ''):
            add_run_rows(cur_r, cur_rem, is_marker_step=False, has_markers=bool(markers))
    return rows, m_orig


def compute_r1_summaries_all4096(design):
    """Stream all 432 mice videos from Cmax (2.592M x 4096 fp16) to compute R1 (5-frame centred mean) video-level
    mean and bouts95/min in exact NES windows (habituation last 15 min, odour/post full)."""
    Cmax = np.load(A24.MODELS[('mice', 'v2')]['codes'], mmap_mode='r')
    assert Cmax.shape[1] == M_FULL, Cmax.shape
    starts = design['row_start'].values.astype(np.int64)
    ends = design['row_end'].values.astype(np.int64)
    w_starts = np.where(design['stage'].isin([1, 4]).values, np.maximum(starts, ends - 4500), starts)
    V = len(design)

    # Pass 1: compute R1 mean per video + collect 1-in-10 subsample of NES-window R1 frames for global q=0.95 threshold
    Z_mean_r1 = np.zeros((V, M_FULL), np.float64)
    sub_list = []
    t0 = time.time()
    for vi, (s, e, ws) in enumerate(zip(starts, ends, w_starts)):
        seg = np.asarray(Cmax[s:e], np.float32)
        n = len(seg)
        cs = np.empty((n + 1, M_FULL), np.float64)
        cs[0] = 0.0
        np.cumsum(seg, axis=0, out=cs[1:])
        idx = np.arange(n)
        lo = np.maximum(0, idx - 2)
        hi = np.minimum(n, idx + 3)
        r1 = ((cs[hi] - cs[lo]) / (hi - lo)[:, None]).astype(np.float32)
        w0 = int(ws - s)
        rw = r1[w0:]
        Z_mean_r1[vi] = rw.mean(0, dtype=np.float64)
        sub_list.append(rw[::20])  # ~100k frames across 432 videos -> ~1.6 GB fp32
    sub_all = np.concatenate(sub_list, axis=0)
    del sub_list
    th = np.maximum(np.quantile(sub_all, Q_BOUT, axis=0), 0.0).astype(np.float32)
    del sub_all
    log(f'R1 pass 1 (mean + q95 threshold) done in {time.time() - t0:.1f}s')

    # Pass 2: bouts/min using global th
    Z_b95_r1 = np.zeros((V, M_FULL), np.float64)
    t1 = time.time()
    for vi, (s, e, ws) in enumerate(zip(starts, ends, w_starts)):
        seg = np.asarray(Cmax[s:e], np.float32)
        n = len(seg)
        cs = np.empty((n + 1, M_FULL), np.float64)
        cs[0] = 0.0
        np.cumsum(seg, axis=0, out=cs[1:])
        idx = np.arange(n)
        lo = np.maximum(0, idx - 2)
        hi = np.minimum(n, idx + 3)
        r1 = ((cs[hi] - cs[lo]) / (hi - lo)[:, None]).astype(np.float32)
        w0 = int(ws - s)
        rw = r1[w0:]
        on = rw > th[None, :]
        cnt = on[0].astype(np.int32) + ((on[1:] & ~on[:-1]).sum(0))
        Z_b95_r1[vi] = cnt / (len(rw) / FPS / 60.0)
    log(f'R1 pass 2 (bouts95/min) done in {time.time() - t1:.1f}s')
    return Z_mean_r1, Z_b95_r1


def score_neurons_on_annotations(neurons):
    """Exact cross-fitted AP / AUROC on all 648k annotated frames (R0 and R1) for a specific list of neuron IDs."""
    neurons = sorted(set(int(j) for j in neurons))
    a, _ = A24.load_ann('mice')
    labs = ['nn', 'np', 'nn_or_np', 'nt']
    Y = np.stack([(a[A24.BEH['mice'][b]].to_numpy() > 0).any(1) for b in labs], 1)
    rows = a.row.to_numpy()
    br = np.flatnonzero((np.diff(rows) != 1) | (a.observation_id.values[1:] != a.observation_id.values[:-1]))
    starts, ends = np.r_[0, br + 1], np.r_[br + 1, len(rows)]
    Cmax = np.load(A24.MODELS[('mice', 'v2')]['codes'], mmap_mode='r')
    X0 = np.empty((len(rows), len(neurons)), np.float32)
    for s, e in zip(starts, ends):
        X0[s:e] = np.asarray(Cmax[rows[s]:rows[e - 1] + 1][:, neurons], np.float32)
    # R1
    X1 = np.empty_like(X0)
    for s, e in zip(starts, ends):
        seg = X0[s:e]
        n = len(seg)
        cs = np.vstack([np.zeros((1, seg.shape[1]), np.float64), np.cumsum(seg, axis=0, dtype=np.float64)])
        idx = np.arange(n)
        lo = np.maximum(0, idx - 2)
        hi = np.minimum(n, idx + 3)
        X1[s:e] = ((cs[hi] - cs[lo]) / (hi - lo)[:, None]).astype(np.float32)

    out = {}
    for ji, j in enumerate(neurons):
        m0 = A24.col_metrics(X0[:, ji], Y)
        m1 = A24.col_metrics(X1[:, ji], Y)
        out[str(j)] = {
            'R0': {b: {'AP': float(m0[i, 0]), 'AUROC': float(m0[i, 1])} for i, b in enumerate(labs)},
            'R1': {b: {'AP': float(m1[i, 0]), 'AUROC': float(m1[i, 1])} for i, b in enumerate(labs)},
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--r0-only', action='store_true', help='Use pre-cached R0_mean and R0_b95 (all 4096 neurons, <1 min)')
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    D = Dm.get_domain('mice', 'core')
    design = D.load_design()
    obs = design['observation_id'].values.astype(str)
    aids = [a.id for a in D.analyses if a.family == 'A']

    # Load R0 cached summaries (all 4096)
    fm = np.load(CACHE / 'video_summaries_max.npz')
    fb = np.load(CACHE / 'bout_summaries_max.npz')
    sm_r0_mean = {(w, 'v'): fm[f'{w}__mean'] for w in C.WINDOWS}
    sm_r0_b95 = {(w, 'v'): fb[f'{w}__0.95__0__count'] / (fb[f'{w}__n_frames'][:, None] / D.fps / 60.0) for w in C.WINDOWS}

    if args.r0_only:
        Z_mean_r1 = Z_b95_r1 = None
        readouts = ('R0_mean', 'R0_b95')
    else:
        Z_mean_r1, Z_b95_r1 = compute_r1_summaries_all4096(design)
        readouts = ('R0_mean', 'R0_b95', 'R1_mean', 'R1_b95')

    # Helper to extract paired (Za, Zb) for any readout and analysis
    def get_pair(rname, aid, px=M_FULL):
        an = D.analysis(aid)
        wa, wb = D.window_map(an)['full']
        if rname == 'R0_mean':
            _, Za, Zb = C.paired(sm_r0_mean, design, an.genotype, *an.stages, 'v', wa, wb, px)
            return Za, Zb
        if rname == 'R0_b95':
            _, Za, Zb = C.paired(sm_r0_b95, design, an.genotype, *an.stages, 'v', wa, wb, px)
            return Za, Zb
        # R1 uses NES window directly on design rows (same pool pairing as C.paired)
        Z = Z_mean_r1 if rname == 'R1_mean' else Z_b95_r1
        sm = {(wa, 'v'): Z, (wb, 'v'): Z}
        _, Za, Zb = C.paired(sm, design, an.genotype, *an.stages, 'v', wa, wb, px)
        return Za, Zb

    # 1. Human-annotated ground-truth t-stats & p-values on the 8 transitions
    pv = pd.read_csv(A24.OUT / 'pervideo_mice.csv').set_index('observation_id')
    ann_mask = np.array([o in pv.index for o in obs])
    human = {}
    for aid in aids:
        an = D.analysis(aid)
        human[aid] = {}
        for b in ('nn', 'nn_or_np', 'nt'):
            for met in ('bpm', 'frac'):
                vals = pv.reindex(obs)[f'{b}_{met}'].values
                _, tv, pv_, _, _, n_ = A24.mice_test(vals[:, None], obs, 'A', an.genotype, an.stages[0], an.stages[1], keep=ann_mask)
                human[aid][f'{b}_{met}'] = {'t': float(tv[0]), 'p': float(pv_[0]), 'n': int(n_)}

    # 2. Marginal t/p of #3461 & #1780 + full p4096 NESS across readouts x 8 transitions
    marginal = {r: {} for r in readouts}
    ness_p4096 = {r: {} for r in readouts}
    ness_p256 = {r: {} for r in readouts}
    discovered_neurons = {3461, 1780, 241, 135, 67}

    for rname in readouts:
        log(f'=== Running p4096 NESS for {rname} ===')
        for aid in aids:
            Za, Zb = get_pair(rname, aid, M_FULL)
            D_ = Zb - Za
            # Marginal paired t-test for #3461 and #1780
            t_res = stats.ttest_1samp(D_[:, [3461, 1780]], 0.0, axis=0)
            # Rank of #3461 and #1780 among all 4096 neurons by |t|
            sd = D_.std(0, ddof=1)
            t_all = np.where(sd > 1e-12, D_.mean(0) / (sd / np.sqrt(len(D_))), 0.0)
            p_all = 2 * stats.t.sf(np.abs(t_all), df=len(D_) - 1)
            rk_3461 = int((p_all < p_all[3461]).sum()) + 1
            rk_1780 = int((p_all < p_all[1780]).sum()) + 1
            n_bonf4096 = int((p_all < 0.05 / M_FULL).sum())
            marginal[rname][aid] = {
                '3461': {'t': float(t_res.statistic[0]), 'p': float(t_res.pvalue[0]), 'rank': rk_3461, 'sig_4096': bool(t_res.pvalue[0] < 0.05 / M_FULL)},
                '1780': {'t': float(t_res.statistic[1]), 'p': float(t_res.pvalue[1]), 'rank': rk_1780, 'sig_4096': bool(t_res.pvalue[1] < 0.05 / M_FULL)},
                'n_sig_bonf4096': n_bonf4096,
            }

            rows_4k, nt_4k = paired_ness_rows(Za, Zb)
            rows_256, nt_256 = paired_ness_rows(Za[:, :256], Zb[:, :256])
            ness_p4096[rname][aid] = {'n_tested': nt_4k, 'rows': rows_4k}
            ness_p256[rname][aid] = {'n_tested': nt_256, 'rows': rows_256}
            for rr in rows_4k:
                discovered_neurons.add(rr['neuron'])
            log(f'  {rname} {aid}: #3461 t={t_res.statistic[0]:+.2f} p={t_res.pvalue[0]:.2e} (rk {rk_3461}) | '
                f'#1780 t={t_res.statistic[1]:+.2f} p={t_res.pvalue[1]:.2e} (rk {rk_1780}) | '
                f'NESS p4096 ({len(rows_4k)}): {[(r["neuron"], r["st"]) for r in rows_4k]}')

    # 3. Score EVERY discovered neuron on human annotations (all 648k frames)
    log(f'Scoring {len(discovered_neurons)} discovered + reference neurons on 648k annotated frames...')
    align = score_neurons_on_annotations(discovered_neurons)

    # 4. Null FWER calibration at p4096 (200 sign-flips on primary bouts readout across 4 representative transitions)
    fwer_rd = 'R1_b95' if 'R1_b95' in readouts else 'R0_b95'
    log(f'Running 200-draw null sign-flip FWER check at p4096 ({fwer_rd})...')
    rng = np.random.default_rng(2026)
    null_fwer = {}
    for aid in ('A_wt_1to2', 'A_wt_2to3', 'A_wt_4to5', 'A_wt_5to6'):
        Za, Zb = get_pair(fwer_rd, aid, M_FULL)
        n_fp = 0
        n_draws = 200
        for _ in range(n_draws):
            flip = rng.choice([-1.0, 1.0], size=(len(Za), 1))
            mid = 0.5 * (Za + Zb)
            half_d = 0.5 * (Zb - Za) * flip
            rr, _ = paired_ness_rows(mid - half_d, mid + half_d)
            if len(rr) > 0:
                n_fp += 1
        null_fwer[aid] = {'n_draws': n_draws, 'n_fp': n_fp, 'fwer': float(n_fp / n_draws)}
        log(f'  null FWER p4096 {fwer_rd} {aid}: {n_fp}/{n_draws} = {n_fp / n_draws:.3f}')

    summary = {
        'readouts': list(readouts),
        'human': human,
        'marginal': marginal,
        'ness_p4096': ness_p4096,
        'ness_p256': ness_p256,
        'align': align,
        'null_fwer': null_fwer,
        'elapsed_s': round(time.time() - t0, 1),
    }
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=1))

    # Clean markdown report
    prim = 'R1_b95' if 'R1_b95' in readouts else 'R0_b95'
    L = ['# ECI v2.29: Full-4096 Matryoshka NESS Audit on Mice (`v2 PREDk16_s2901`)', '',
         f'## 1. Human annotations vs `#3461` (`nose-nose`, R1 AP 0.266) & `#1780` (`nose-tail`, R1 AP 0.203) in `{prim}`',
         f'| transition | human `nn_or_np` bpm t (p) | human `nt` bpm t (p) | `#3461` {prim} t (p, sig4096?) | `#1780` {prim} t (p, sig4096?) | NESS p4096 `{prim}` hits (nn / nt R1 AP) |',
         '|---|---|---|---|---|---|']
    for aid in aids:
        h_nn = human[aid]['nn_or_np_bpm']
        h_nt = human[aid]['nt_bpm']
        m3 = marginal[prim][aid]['3461']
        m1 = marginal[prim][aid]['1780']
        hits = ness_p4096[prim][aid]['rows']
        hit_str = ', '.join(
            f'#{r["neuron"]}({r["st"][0]}, nn={align[str(r["neuron"])]["R1"]["nn_or_np"]["AP"]:.2f}, nt={align[str(r["neuron"])]["R1"]["nt"]["AP"]:.2f})'
            for r in hits
        ) or 'none'
        L.append(
            f'| {aid} | {h_nn["t"]:+.2f} ({h_nn["p"]:.1e}) | {h_nt["t"]:+.2f} ({h_nt["p"]:.1e}) | '
            f'{m3["t"]:+.2f} ({m3["p"]:.1e}, {"YES" if m3["sig_4096"] else "no"}, rk {m3["rank"]}) | '
            f'{m1["t"]:+.2f} ({m1["p"]:.1e}, {"YES" if m1["sig_4096"] else "no"}, rk {m1["rank"]}) | {hit_str} |'
        )
    other_rds = [r for r in readouts if r != prim]
    L += ['', '## 2. Other readouts (NESS p4096 hits)',
          '| transition | ' + ' | '.join(f'NESS p4096 `{r}`' for r in other_rds) + ' |',
          '|---|' + '---|' * len(other_rds)]
    for aid in aids:
        cols = []
        for rn in other_rds:
            hs = ness_p4096[rn][aid]['rows']
            cols.append(', '.join(
                f'#{r["neuron"]}({r["st"][0]}, nn={align[str(r["neuron"])]["R1"]["nn_or_np"]["AP"]:.2f}, nt={align[str(r["neuron"])]["R1"]["nt"]["AP"]:.2f})'
                for r in hs
            ) or 'none')
        L.append(f'| {aid} | ' + ' | '.join(cols) + ' |')

    L += ['', f'## 3. Empirical Null FWER at `p4096` (`{fwer_rd}`, 200 sign-flips each)',
          '| transition | FP / 200 | FWER |', '|---|---|---|']
    for aid, d in null_fwer.items():
        L.append(f'| {aid} | {d["n_fp"]}/{d["n_draws"]} | {d["fwer"]:.3f} |')

    (OUT / 'report.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))
    log(f'DONE in {time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()
