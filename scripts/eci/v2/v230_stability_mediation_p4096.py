"""
ECI v2.30 (CPU-only, ~2 min):
  Part 1: Causal mediation & B/C check for mice sniffing (#3461 nose-nose, #1780 nose-tail vs #67 odour corner).
  Part 2: Cross-seed stability across 6 independent PREDk16 retrainings (s2901..s2906):
          (2a) Decoder cosine stability on mice & ants (all p256 + key discovered neurons + #3461/#1780/#49).
          (2b) End-to-end NESS discovery stability across all 6 independent seeds on mice (144 videos / 24 pools, v2_12s/first512).
  Part 3: p4096 vs p256 discovery count & interpretability audit across mice, ants, and frogs (NES & NESS).

Output: results/vision/eci_v230_audit/{summary.json, report.md}
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

REPO = Path(__file__).resolve().parents[3]
os.environ['ANTS_ECI'] = 'eci30'
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(REPO / 'scripts/eci/v2'))
import v224_annalign as A24  # noqa: E402
import v229_p4096_ness as V29  # noqa: E402
from eci import contrasts as C  # noqa: E402
from eci import domain as Dm  # noqa: E402
from eci import nes as NES  # noqa: E402

OUT = REPO / 'results/vision/eci_v230_audit'
RV = REPO / 'results/vision'
BEE = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes')
SEEDS = [2901, 2902, 2903, 2904, 2905, 2906]
ANTS_PAGE = ('v2_1_vs_2', 'v3_2_vs_6', 'v3_2_vs_8', 'v4_2_vs_6', 'v4_infested_2_vs_6',
             'infested_vs_healthy_t2', 'infested_vs_healthy_t6')


def log(*a):
    print(time.strftime('[%H:%M:%S]'), *a, flush=True)


def unpaired_ness_rows(Z, T, alpha=0.05, k_excl=5, cluster_r=0.7):
    """Unpaired NESS (smallest-p, within-arm cluster exclusion on overlap halt) matching v2.26."""
    m_full = Z.shape[1]
    keep_mask = np.isfinite(Z).all(0) & (Z.std(0) > 1e-12)
    m_orig = int(keep_mask.sum())
    if m_orig == 0:
        return [], 0
    rows, excluded, markers = [], set(), []
    Zc = np.empty_like(Z, dtype=np.float64)
    for t_ in (0, 1):
        mt = T == t_
        Zc[mt] = Z[mt] - Z[mt].mean(0, keepdims=True)
    sd = Zc.std(0)

    def add_run(res, rem_idx, is_m, has_m):
        if len(res['rounds']) == 0:
            return []
        added = []
        for rec in res['rounds'].to_dict('records'):
            j_orig = int(rem_idx[int(rec['neuron'])])
            st = 'marker' if is_m else ('undetermined' if has_m else 'kept')
            rows.append({'round': len(rows) + 1, 'neuron': j_orig, 'tau': float(rec['tau']),
                         'p': float(rec['p']), 'st': st})
            added.append(j_orig)
        return added

    rem = np.arange(m_full, dtype=np.int64)
    r0 = NES.neural_effect_search(Z, T, alpha=alpha, select='p')
    if 'no overlap' not in r0.get('stopped', ''):
        add_run(r0, rem, False, False)
        return rows, m_orig
    cur_r, cur_rem = r0, rem
    for _ in range(k_excl):
        if 'no overlap' not in cur_r.get('stopped', ''):
            add_run(cur_r, cur_rem, False, bool(markers))
            break
        new_m = add_run(cur_r, cur_rem, True, True)
        if not new_m:
            break
        markers.extend(new_m)
        to_excl = set(new_m)
        for jm in new_m:
            if sd[jm] > 1e-10:
                corr = np.where(sd > 1e-10, (Zc * Zc[:, jm:jm + 1]).mean(0) / (sd * sd[jm]), 0.0)
                to_excl.update(int(x) for x in np.flatnonzero(np.abs(corr) >= cluster_r))
        excluded.update(to_excl)
        cur_rem = np.array([j for j in range(m_full) if j not in excluded], dtype=np.int64)
        n_act = int(keep_mask[cur_rem].sum())
        if len(cur_rem) == 0 or n_act == 0:
            break
        cur_r = NES.neural_effect_search(Z[:, cur_rem], T, alpha=alpha * n_act / m_orig, select='p')
    else:
        if 'no overlap' not in cur_r.get('stopped', ''):
            add_run(cur_r, cur_rem, False, bool(markers))
    return rows, m_orig


# ---------------------------------------------------------------------------------------------- Part 1: Mediation & B/C
def part1_mediation():
    log('=== Part 1: Causal mediation (#3461/#1780 vs #67) & B/C genotype contrasts ===')
    D = Dm.get_domain('mice', 'core')
    design = D.load_design()
    obs = design['observation_id'].values.astype(str)
    cache = RV / 'eci_v220/nes/v2f_mice/v2tmp_PREDk16_s2901/_cache'
    fm = np.load(cache / 'video_summaries_max.npz')
    fb = np.load(cache / 'bout_summaries_max.npz')
    sm_mean = {(w, 'v'): fm[f'{w}__mean'] for w in C.WINDOWS}
    sm_b95 = {(w, 'v'): fb[f'{w}__0.95__0__count'] / (fb[f'{w}__n_frames'][:, None] / D.fps / 60.0) for w in C.WINDOWS}

    # Frame-level co-occurrence on 648k annotated frames between #67 and #3461/#1780
    a, _ = A24.load_ann('mice')
    rows = a.row.to_numpy()
    br = np.flatnonzero((np.diff(rows) != 1) | (a.observation_id.values[1:] != a.observation_id.values[:-1]))
    starts, ends = np.r_[0, br + 1], np.r_[br + 1, len(rows)]
    Cmax = np.load(A24.MODELS[('mice', 'v2')]['codes'], mmap_mode='r')
    X3 = np.empty((len(rows), 3), np.float32)
    for s, e in zip(starts, ends):
        X3[s:e] = np.asarray(Cmax[rows[s]:rows[e - 1] + 1][:, [67, 3461, 1780]], np.float32)
    frame_corr = {
        'r_67_3461': float(np.corrcoef(X3[:, 0], X3[:, 1])[0, 1]),
        'r_67_1780': float(np.corrcoef(X3[:, 0], X3[:, 2])[0, 1]),
        'r_3461_1780': float(np.corrcoef(X3[:, 1], X3[:, 2])[0, 1]),
    }
    log(f'  frame-level corr (648k frames): {frame_corr}')

    # Pool-level mediation on A_* transitions (R0_b95)
    med = {}
    for aid in [an.id for an in D.analyses if an.family == 'A']:
        an = D.analysis(aid)
        wa, wb = D.window_map(an)['full']
        _, Za, Zb = C.paired(sm_b95, design, an.genotype, *an.stages, 'v', wa, wb, 4096)
        _, Za_m, Zb_m = C.paired(sm_mean, design, an.genotype, *an.stages, 'v', wa, wb, 4096)
        d67 = Zb_m[:, 67] - Za_m[:, 67]
        frac_pos_67 = float((d67 > 0).mean())
        entry = {'n_pools': int(len(d67)), 'frac_pools_67_up': frac_pos_67}
        for j, nm in ((3461, 'nn_3461'), (1780, 'nt_1780')):
            dy = Zb[:, j] - Za[:, j]
            r_corr, p_corr = stats.pearsonr(d67, dy)
            t_raw, p_raw = stats.ttest_1samp(dy, 0.0)
            # OLS dy = a + b * d67 -> intercept a is effect at d67 = 0 (extrapolation if no overlap!)
            Xmat = np.column_stack([np.ones(len(d67)), d67])
            beta, *_ = np.linalg.lstsq(Xmat, dy, rcond=None)
            resid = dy - Xmat @ beta
            s2 = float((resid ** 2).sum() / (len(d67) - 2))
            se_b0 = float(np.sqrt(s2 * np.linalg.inv(Xmat.T @ Xmat)[0, 0]))
            t_int = float(beta[0] / se_b0) if se_b0 > 0 else 0.0
            p_int = float(2 * stats.t.sf(abs(t_int), df=len(d67) - 2))
            entry[nm] = {'t_raw': float(t_raw), 'p_raw': float(p_raw), 'r_with_d67': float(r_corr),
                         'p_r': float(p_corr), 'ols_intercept_t': t_int, 'ols_intercept_p': p_int}
        med[aid] = entry
        log(f'  {aid}: #67 up={frac_pos_67:.2f} | #3461 t={entry["nn_3461"]["t_raw"]:+.2f} r(d67)={entry["nn_3461"]["r_with_d67"]:+.2f} | '
            f'#1780 t={entry["nt_1780"]["t_raw"]:+.2f} r(d67)={entry["nt_1780"]["r_with_d67"]:+.2f}')

    # B_* and C_* genotype contrasts (human annotations vs #3461/#1780)
    pv = pd.read_csv(A24.OUT / 'pervideo_mice.csv').set_index('observation_id')
    ann_mask = np.array([o in pv.index for o in obs])
    bc = {}
    for fam, specs in (('B', A24.MICE_B), ('C', A24.MICE_C)):
        for sp in specs:
            key = f'{fam}_s{sp[2]}' if fam == 'B' else f'{fam}_{sp[2]}to{sp[3]}'
            rec = {}
            for b in ('nn_or_np', 'nt'):
                vals = pv.reindex(obs)[f'{b}_bpm'].values
                _, tv, pv_, _, _, _ = A24.mice_test(vals[:, None], obs, *sp, keep=ann_mask)
                rec[f'human_{b}'] = {'t': float(tv[0]), 'p': float(pv_[0])}
            for j, nm in ((3461, 'n3461'), (1780, 'n1780')):
                # NES window bouts95
                vals = sm_b95[('full', 'v')][:, j]
                _, tv, pv_, _, _, _ = A24.mice_test(vals[:, None], obs, *sp)
                rec[nm] = {'t': float(tv[0]), 'p': float(pv_[0])}
            bc[key] = rec
    return {'frame_corr': frame_corr, 'mediation_A': med, 'genotype_BC': bc}


# ---------------------------------------------------------------------------------------------- Part 2: Cross-seed stability
def part2_stability():
    log('=== Part 2a: Decoder atom stability across 6 independent PREDk16 seeds (s2901..s2906) ===')
    dec_res = {}
    for dom, ref_s, key_neurons in (('mice', 2901, [67, 119, 122, 135, 241, 1780, 3461]),
                                    ('ants', 2903, [49, 237, 14, 15, 25, 108])):
        Ws = {}
        for s in SEEDS:
            ck = torch.load(BEE / 'v2_9' / dom / 'sae' / f'PREDk16_s{s}' / 'sae_theta.pt',
                            map_location='cpu', weights_only=False)
            W = ck['state_dict']['W_dec'].float()
            W = W / W.norm(dim=1, keepdim=True).clamp_min(1e-8)
            Ws[s] = W.numpy()
        Wref = Ws[ref_s]
        other_seeds = [s for s in SEEDS if s != ref_s]
        per_n = {str(j): {'cos_p256': [], 'cos_p4096': [], 'match_p4096': []} for j in key_neurons}
        med_p256_same, frac85_p256_same, med_p256_all, frac85_p256_all = [], [], [], []
        for s in other_seeds:
            Cmat = Wref @ Ws[s].T  # (4096, 4096)
            m_same = Cmat[:256, :256].max(1)
            m_all = Cmat[:256].max(1)
            med_p256_same.append(float(np.median(m_same)))
            frac85_p256_same.append(float((m_same >= 0.85).mean()))
            med_p256_all.append(float(np.median(m_all)))
            frac85_p256_all.append(float((m_all >= 0.85).mean()))
            for j in key_neurons:
                per_n[str(j)]['cos_p256'].append(float(Cmat[j, :256].max()))
                per_n[str(j)]['cos_p4096'].append(float(Cmat[j].max()))
                per_n[str(j)]['match_p4096'].append(int(np.argmax(Cmat[j])))
        dec_res[dom] = {
            'ref_seed': ref_s,
            'p256_same_prefix_median_cos': float(np.mean(med_p256_same)),
            'p256_same_prefix_frac_ge_085': float(np.mean(frac85_p256_same)),
            'p256_vs_4096_median_cos': float(np.mean(med_p256_all)),
            'p256_vs_4096_frac_ge_085': float(np.mean(frac85_p256_all)),
            'key_neurons': {
                k: {
                    'mean_cos_p256': float(np.mean(v['cos_p256'])),
                    'min_cos_p256': float(np.min(v['cos_p256'])),
                    'mean_cos_p4096': float(np.mean(v['cos_p4096'])),
                    'min_cos_p4096': float(np.min(v['cos_p4096'])),
                    'matches': v['match_p4096'],
                } for k, v in per_n.items()
            },
        }
        log(f'  {dom} (ref s{ref_s}): p256 median max-cos={dec_res[dom]["p256_vs_4096_median_cos"]:.3f} '
            f'(same-prefix {dec_res[dom]["p256_same_prefix_median_cos"]:.3f}, frac>=0.85={dec_res[dom]["p256_vs_4096_frac_ge_085"]:.2f})')
        for k, v in dec_res[dom]['key_neurons'].items():
            log(f'    {dom} #{k}: mean_cos_4096={v["mean_cos_p4096"]:.3f} (min={v["min_cos_p4096"]:.3f}) | p256={v["mean_cos_p256"]:.3f}')

    log('=== Part 2b: End-to-end NESS discovery stability across 6 mice seeds (144 annotated videos, 24 pools, p256) ===')
    R = pd.read_parquet(BEE / 'v2_5/mice/codes/rows.parquet')
    # Build video-level NES-window mean for each of the 6 seeds (first 256 neurons)
    obs_u = R['obs'].values.astype(str)
    fi_u = R['fi'].values
    # Stage from obs suffix: S_H=1, S_O=2, S_P=3, F_H=4, F_O=5, F_P=6
    st_map = {'S_H': 1, 'S_O': 2, 'S_P': 3, 'F_H': 4, 'F_O': 5, 'F_P': 6}
    vids = list(R.groupby('obs', sort=False).indices.items())
    v_obs = [v[0] for v in vids]
    v_stage = np.array([st_map['_'.join(o.split('_')[-2:])] for o in v_obs])
    v_pool = np.array(['_'.join(o.split('_')[:-2]) for o in v_obs])
    # NES window indices per video (habituation stages 1 & 4: fi >= 4500)
    v_idx = []
    for o, ix in vids:
        st = st_map['_'.join(o.split('_')[-2:])]
        if st in (1, 4):
            ix = ix[fi_u[ix] >= 4500]
        v_idx.append(ix)

    # Load all 6 seeds' first-256 codes and compute video means + subsample for cross-seed frame correlations
    V_means = {}
    sub_ix = np.arange(0, len(R), 10)  # 86k frames for fast exact frame-level correlation between seeds
    F_sub = {}
    for s in SEEDS:
        X = np.load(BEE / f'v2_12s/first512/PREDk16_s{s}.npy', mmap_mode='r')[:, :256]
        F_sub[s] = np.asarray(X[sub_ix], np.float32)
        M = np.zeros((len(vids), 256), np.float64)
        for vi, ix in enumerate(v_idx):
            M[vi] = np.asarray(X[ix], np.float32).mean(0, dtype=np.float64)
        V_means[s] = M

    # Run paired NESS (p256) on all 4 transitions (pooled wt+het, n=24 pools) for every seed
    W_mice = {}
    for s in SEEDS:
        ck = torch.load(BEE / 'v2_9/mice/sae' / f'PREDk16_s{s}' / 'sae_theta.pt', map_location='cpu', weights_only=False)
        W = ck['state_dict']['W_dec'][:256].float()
        W_mice[s] = (W / W.norm(dim=1, keepdim=True).clamp_min(1e-8)).numpy()

    def seed_frame_corr(sA, jA, sB, jsB):
        if not jsB:
            return 0.0, -1
        a_ = F_sub[sA][:, jA]
        a_ = a_ - a_.mean()
        sa = a_.std()
        if sa < 1e-10:
            return 0.0, -1
        B_ = F_sub[sB][:, jsB]
        Bc = B_ - B_.mean(0, keepdims=True)
        sb = Bc.std(0)
        r = np.where(sb > 1e-10, (Bc * a_[:, None]).mean(0) / (sb * sa), 0.0)
        bi = int(np.argmax(np.abs(r)))
        return float(r[bi]), int(jsB[bi])

    e2e = {}
    for s0, s1 in ((1, 2), (2, 3), (4, 5), (5, 6)):
        tkey = f'all24_{s0}to{s1}'
        p_map = {(p, st): i for i, (p, st) in enumerate(zip(v_pool, v_stage))}
        pools = sorted({p for p in v_pool if (p, s0) in p_map and (p, s1) in p_map})
        ia = [p_map[(p, s0)] for p in pools]
        ib = [p_map[(p, s1)] for p in pools]
        hits_by_seed = {}
        for s in SEEDS:
            rr, _ = V29.paired_ness_rows(V_means[s][ia], V_means[s][ib])
            hits_by_seed[s] = [r['neuron'] for r in rr]
        # For each neuron discovered by ref s2901, measure best frame corr & decoder cos among each other seed's hits
        ref_hits = hits_by_seed[2901]
        per_hit = []
        for j_ref in ref_hits:
            rs, cs = [], []
            for s in SEEDS[1:]:
                r_best, j_best = seed_frame_corr(2901, j_ref, s, hits_by_seed[s])
                c_best = float((W_mice[2901][j_ref] @ W_mice[s][hits_by_seed[s]].T).max()) if hits_by_seed[s] else 0.0
                rs.append(abs(r_best))
                cs.append(c_best)
            per_hit.append({
                'ref_neuron': j_ref,
                'mean_best_frame_r': float(np.mean(rs)),
                'frac_seeds_r_ge_07': float(np.mean([x >= 0.7 for x in rs])),
                'mean_best_dec_cos': float(np.mean(cs)),
                'frac_seeds_cos_ge_07': float(np.mean([x >= 0.7 for x in cs])),
            })
        e2e[tkey] = {'n_pools': len(pools), 'hits_by_seed': {str(k): v for k, v in hits_by_seed.items()}, 'ref_match': per_hit}
        log(f'  {tkey}: ref s2901={ref_hits} | mean_best_r={[round(h["mean_best_frame_r"], 2) for h in per_hit]} | '
            f'mean_best_cos={[round(h["mean_best_dec_cos"], 2) for h in per_hit]}')
    return {'decoder_stability': dec_res, 'end_to_end_mice_p256': e2e}


# ---------------------------------------------------------------------------------------------- Part 3: p4096 audit across all 3 domains
def part3_p4096_audit():
    log('=== Part 3: p4096 vs p256 discovery count & unique neuron audit across mice, ants, frogs ===')
    out = {}
    specs = [
        ('mice', 'core', RV / 'eci_v220/nes/v2f_mice/v2tmp_PREDk16_s2901/_cache', None),
        ('ants', 'core', RV / 'eci_v220/nes/v2f_ants/v2tmp_PREDk16_s2903/_cache', ANTS_PAGE),
        ('frogs', 'core', RV / 'eci_v220/nes/v2f_frogs/v2tmp_PREDk16_s3001/_cache', None),
        ('tadpoles', 'core', RV / 'eci_v220/nes/v2f_tad/v2tmp_PREDk16_s3001/_cache', None),
    ]
    for dom, spec_name, cache, keep_aids in specs:
        if not cache.exists():
            continue
        D = Dm.get_domain(dom, spec_name)
        design = D.load_design()
        fm = np.load(cache / 'video_summaries_max.npz')
        fb = np.load(cache / 'bout_summaries_max.npz')
        sm_mean = {(w, 'v'): fm[f'{w}__mean'] for w in C.WINDOWS if f'{w}__mean' in fm}
        sm_b95 = {(w, 'v'): fb[f'{w}__0.95__0__count'] / (fb[f'{w}__n_frames'][:, None] / D.fps / 60.0)
                  for w in C.WINDOWS if f'{w}__0.95__0__count' in fb}
        aids = [a.id for a in D.analyses if (keep_aids is None or a.id in keep_aids)]
        dom_res = {}
        for rname, sm in (('mean', sm_mean), ('bouts95', sm_b95)):
            for px in (256, 4096):
                nes_tot, ness_tot = 0, 0
                nes_max, ness_max = 0, 0
                uniq_nes, uniq_ness = set(), set()
                per_a = {}
                for aid in aids:
                    an = D.analysis(aid)
                    wm = D.window_map(an)
                    wkey = 'full' if 'full' in wm else next(iter(wm))
                    w_spec = wm[wkey]
                    if an.family == 'A':
                        wa, wb = w_spec
                        _, Za, Zb = C.paired(sm, design, an.genotype, *an.stages, 'v', wa, wb, px)
                        r_nes = NES.paired_effect_search(Za, Zb, alpha=0.05, select='p')
                        n_nes = [int(x) for x in r_nes['selected']]
                        rows_ness, _ = V29.paired_ness_rows(Za, Zb)
                        n_ness = [r['neuron'] for r in rows_ness]
                    elif an.family == 'B':
                        w = w_spec if isinstance(w_spec, str) else w_spec[0]
                        d = an.select(design)
                        Z = sm[(w, 'v')][d.index.to_numpy(), :px]
                        T = d['T'].to_numpy()
                        r_nes = NES.neural_effect_search(Z, T, alpha=0.05, select='p')
                        n_nes = [int(x) for x in r_nes['selected']]
                        rows_ness, _ = unpaired_ness_rows(Z, T)
                        n_ness = [r['neuron'] for r in rows_ness]
                    else:
                        continue
                    nes_tot += len(n_nes); ness_tot += len(n_ness)
                    nes_max = max(nes_max, len(n_nes)); ness_max = max(ness_max, len(n_ness))
                    uniq_nes.update(n_nes); uniq_ness.update(n_ness)
                    per_a[aid] = {'nes': n_nes, 'ness': n_ness}
                key = f'{rname}_p{px}'
                dom_res[key] = {
                    'n_contrasts': len(per_a),
                    'nes_total': nes_tot, 'nes_max': nes_max, 'nes_unique': len(uniq_nes),
                    'ness_total': ness_tot, 'ness_max': ness_max, 'ness_unique': len(uniq_ness),
                    'ness_unique_ge256': len([x for x in uniq_ness if x >= 256]),
                    'per_contrast': per_a,
                }
                log(f'  {dom} {key}: NES tot={nes_tot} (max={nes_max}, uniq={len(uniq_nes)}) | '
                    f'NESS tot={ness_tot} (max={ness_max}, uniq={len(uniq_ness)}, new>=256={len([x for x in uniq_ness if x >= 256])})')
        out[dom] = dom_res
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    p1 = part1_mediation()
    p2 = part2_stability()
    p3 = part3_p4096_audit()
    summary = {'part1_mediation': p1, 'part2_stability': p2, 'part3_p4096': p3, 'elapsed_s': round(time.time() - t0, 1)}
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=1))

    # Build concise report
    L = ['# ECI v2.30 Audit: Sniffing Mediation, Cross-Seed Stability (6 seeds), and p4096 Discovery Audit', '']
    L += ['## 1. Sniffing mediation vs `#67` (odour corner)',
          f'Frame-level correlation (648k frames): `r(#67, #3461) = {p1["frame_corr"]["r_67_3461"]:+.3f}`, '
          f'`r(#67, #1780) = {p1["frame_corr"]["r_67_1780"]:+.3f}`, `r(#3461, #1780) = {p1["frame_corr"]["r_3461_1780"]:+.3f}`.', '',
          '| transition | frac pools #67 up | #3461 t (p) | r(d#3461, d#67) | #1780 t (p) | r(d#1780, d#67) |',
          '|---|---|---|---|---|---|']
    for aid, d in p1['mediation_A'].items():
        L.append(f'| {aid} | {d["frac_pools_67_up"]:.2f} | {d["nn_3461"]["t_raw"]:+.2f} ({d["nn_3461"]["p_raw"]:.1e}) | '
                 f'{d["nn_3461"]["r_with_d67"]:+.2f} (p={d["nn_3461"]["p_r"]:.2f}) | '
                 f'{d["nt_1780"]["t_raw"]:+.2f} ({d["nt_1780"]["p_raw"]:.1e}) | '
                 f'{d["nt_1780"]["r_with_d67"]:+.2f} (p={d["nt_1780"]["p_r"]:.2f}) |')

    L += ['', '## 2a. Cross-seed decoder stability (6 independent `PREDk16` seeds `s2901..s2906`)']
    for dom, d in p2['decoder_stability'].items():
        L.append(f'- **{dom}** (ref `s{d["ref_seed"]}`): `p256` median max-cos = **{d["p256_vs_4096_median_cos"]:.3f}** '
                 f'(same-prefix `{d["p256_same_prefix_median_cos"]:.3f}`, frac ≥ 0.85 = **{d["p256_vs_4096_frac_ge_085"]:.0%}**)')
        for k, v in d['key_neurons'].items():
            L.append(f'  - `#{k}`: mean max-cos vs 5 other seeds = **{v["mean_cos_p4096"]:.3f}** (min `{v["min_cos_p4096"]:.3f}`; within p256 `{v["mean_cos_p256"]:.3f}`)')

    L += ['', '## 2b. End-to-end NESS discovery stability across 6 mice seeds (`p256`, 24 pools)',
          '| transition | ref s2901 hits | mean best frame |r| in 5 other seeds | mean best dec cos in 5 other seeds |',
          '|---|---|---|---|']
    for tkey, d in p2['end_to_end_mice_p256'].items():
        L.append(f'| {tkey} | {d["hits_by_seed"]["2901"]} | '
                 f'{[round(h["mean_best_frame_r"], 2) for h in d["ref_match"]]} | '
                 f'{[round(h["mean_best_dec_cos"], 2) for h in d["ref_match"]]} |')

    L += ['', '## 3. `p256` vs `p4096` discovery counts across all 3 domains',
          '| domain | readout | NES tot (max, uniq) | NESS tot (max, uniq, new ≥256) |',
          '|---|---|---|---|']
    for dom, dr in p3.items():
        for k, d in dr.items():
            L.append(f'| {dom} | {k} | {d["nes_total"]} ({d["nes_max"]}, {d["nes_unique"]}) | '
                     f'{d["ness_total"]} ({d["ness_max"]}, {d["ness_unique"]}, **{d["ness_unique_ge256"]}**) |')

    (OUT / 'report.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))
    log(f'DONE in {time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()
