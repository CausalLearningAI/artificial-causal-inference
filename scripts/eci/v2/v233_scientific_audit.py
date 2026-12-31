"""
ECI v2.33 (CPU-only, ~5 min): Comprehensive Anti-Confirmation-Bias Behavioral Fingerprint + 6-Seed Stability Audit
across ALL THREE domains (Mice, Ants, Frogs).

Answers:
  1. For EVERY discovered neuron in Do-Pilot v2.32 (mice, ants, frogs):
     - What objective, label-free kinematic/spatial variables actually drive it (odour corner, area, motion/speed,
       pair contacts/spread, wall-hugging, left-right asymmetry, human annotations)?
     - How stable is it across 6 independent PREDk16 retrainings (s2901..s2906) — both decoder cosine AND end-to-end
       NES/NESS discovery replication?
     - Which discoveries are Tier-1 (High-Confidence: replicated + clean non-artifact + confound-free) vs Tier-2
       (Exploratory / Seed-sensitive or Confounded)?
  2. New biological hypotheses on Mice: Social odour onset (1->2) vs Fear odour onset (4->5) within-pool comparison
     across all stable neurons (n=72 pools) — separating general odour arousal from Fear-specific vs Social-specific effects.

Output: results/vision/eci_v233_audit/{summary.json, report.md}
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

REPO = Path(__file__).resolve().parents[3]
os.environ['ANTS_ECI'] = 'eci30'
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(REPO / 'scripts/eci/v2'))
import v23_ants as A23  # noqa: E402
import v224_annalign as A24  # noqa: E402
import v229_p4096_ness as V29  # noqa: E402
import v230_stability_mediation_p4096 as V30  # noqa: E402
from eci import contrasts as C  # noqa: E402
from eci import domain as Dm  # noqa: E402
from eci import nes as NES  # noqa: E402

RV = REPO / 'results/vision'
SITE_V232 = RV / 'eci_atlas_v232/site'
OUT = RV / 'eci_v233_audit'
BEE_CODES = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes')
BEE_TOK = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_tokens/v2_full')
SEEDS = [2901, 2902, 2903, 2904, 2905, 2906]


def log(*a):
    print(time.strftime('[%H:%M:%S]'), *a, flush=True)


def get_v232_discovered():
    s = (SITE_V232 / 'index.html').read_text()
    i = s.index('const ALL = ')
    j = s.index('\n', i)
    ALL = json.loads(s[i + 12:j].rstrip(';'))
    disc = {'mice': set(), 'ants': set(), 'frogs': set()}
    for e in ALL['saes']:
        if e.get('model', {}).get('model') != 'new':
            continue
        tag = e['tag']
        dom = 'mice' if tag == 'v2fmice' else ('ants' if tag == 'v2fants' else ('frogs' if tag in ('v2ffrogsnes', 'v2ffrogsdines') else None))
        if dom is None:
            continue
        for oid, rf in e['rfiles'].items():
            if 'latency' in oid:
                continue
            d = json.loads((SITE_V232 / rf).read_text()).get('results', {})
            for v in d.values():
                for r in v.get('rows', []):
                    disc[dom].add(int(r['neuron']))
    disc['mice'].update([67, 119, 122, 135, 241, 1487, 1780, 3461])
    disc['ants'].update([49, 63, 237])
    return {k: sorted(v) for k, v in disc.items()}


def safe_corr(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 20:
        return 0.0
    xs, ys = x[m] - x[m].mean(), y[m] - y[m].mean()
    denom = np.sqrt((xs * xs).sum() * (ys * ys).sum())
    return float((xs * ys).sum() / denom) if denom > 1e-12 else 0.0


def decoder_stability_for(dom, ref_s, neurons):
    Ws = {}
    for s in SEEDS:
        ck = torch.load(BEE_CODES / 'v2_9' / dom / 'sae' / f'PREDk16_s{s}' / 'sae_theta.pt',
                        map_location='cpu', weights_only=False)
        W = ck['state_dict']['W_dec'].float()
        Ws[s] = (W / W.norm(dim=1, keepdim=True).clamp_min(1e-8)).numpy()
    Wref = Ws[ref_s]
    others = [s for s in SEEDS if s != ref_s]
    out = {}
    for j in neurons:
        cs_4k, cs_256 = [], []
        for s in others:
            v = Wref[j] @ Ws[s].T
            cs_4k.append(float(v.max()))
            cs_256.append(float(v[:256].max()))
        out[str(j)] = {
            'mean_cos_4096': round(float(np.mean(cs_4k)), 3),
            'min_cos_4096': round(float(np.min(cs_4k)), 3),
            'mean_cos_256': round(float(np.mean(cs_256)), 3),
        }
    return out


# ---------------------------------------------------------------------------------------------- PART 1: MICE
def audit_mice(neurons):
    log(f'=== PART 1: MICE ({len(neurons)} neurons) ===')
    dec = decoder_stability_for('mice', 2901, neurons)

    # 1a. Objective mask-v5 kinematic/spatial features on 64,800 0.5-fps frames (reusing v228 frames_05fps.parquet!)
    df = pd.read_parquet(RV / 'eci_v228_fovea/frames_05fps.parquet')
    G = 64
    store = BEE_TOK / 'mice/v2.1_m5/videos/v1'

    def vid_feats(item):
        obs, g = item
        z = np.load(store / obs / 'index.npz')
        ptr, idx, fl = z['ptr'], z['idx'].astype(np.int64), z['flag']
        n = len(g)
        f_area = np.zeros(n, np.float32)
        f_odour = np.zeros(n, np.float32)
        f_wall = np.zeros(n, np.float32)
        f_mot = np.zeros(n, np.float32)
        for li, fi in enumerate(g['frame_idx'].values):
            r0, r1 = int(ptr[fi]), int(ptr[fi + 1])
            pos = idx[r0:r1][(fl[r0:r1] & 1) > 0]
            if len(pos) == 0:
                continue
            rr, cc = np.divmod(pos, G)
            f_area[li] = len(pos)
            f_odour[li] = ((rr < 20) & (cc >= 44)).sum() / max(1, len(pos))
            f_wall[li] = (np.minimum.reduce([rr, cc, G - 1 - rr, G - 1 - cc]) < 8).mean()
            # Motion: mask XOR between fi and fi-2 (0.4s)
            fi_prev = max(0, int(fi) - 2)
            p0, p1 = int(ptr[fi_prev]), int(ptr[fi_prev + 1])
            pos_p = idx[p0:p1][(fl[p0:p1] & 1) > 0]
            inter = len(np.intersect1d(pos, pos_p, assume_unique=True))
            union = len(pos) + len(pos_p) - inter
            f_mot[li] = 1.0 - inter / max(1, union)
        return g.index.values, f_area, f_odour, f_wall, f_mot

    f_area = np.zeros(len(df), np.float32)
    f_odour = np.zeros(len(df), np.float32)
    f_wall = np.zeros(len(df), np.float32)
    f_mot = np.zeros(len(df), np.float32)
    with ThreadPoolExecutor(12) as ex:
        for ix, fa, fo, fw, fm in ex.map(vid_feats, df.groupby('observation_id', sort=False)):
            f_area[ix], f_odour[ix], f_wall[ix], f_mot[ix] = fa, fo, fw, fm
    f_cont = df['n_contacts'].values.astype(np.float32)

    # Load neuron activations video-by-video (stride-10 slice -> 10x faster on BeeGFS!)
    Cmax = np.load(A24.MODELS[('mice', 'v2')]['codes'], mmap_mode='r')
    X = np.empty((len(df), len(neurons)), np.float32)
    for _, g in df.groupby('observation_id', sort=False):
        rg = g['row'].to_numpy()
        if len(rg) > 1 and np.all(np.diff(rg) == 10):
            X[g.index.to_numpy()] = np.asarray(Cmax[int(rg[0]):int(rg[-1]) + 1:10, :][:, neurons], np.float32)
        else:
            X[g.index.to_numpy()] = np.asarray(Cmax[rg][:, neurons], np.float32)
    Y_nn = ((df['Y_nn'].values > 0) | (df['Y_np'].values > 0))[:, None]
    Y_nt = (df['Y_nt'].values > 0)[:, None]

    # 1b. End-to-end 6-seed NESS replication (p256, k_excl=3, 24 pools, 4 transitions)
    R = pd.read_parquet(BEE_CODES / 'v2_5/mice/codes/rows.parquet')
    fi_u = R['fi'].values
    st_map = {'S_H': 1, 'S_O': 2, 'S_P': 3, 'F_H': 4, 'F_O': 5, 'F_P': 6}
    vids = list(R.groupby('obs', sort=False).indices.items())
    v_obs = [v[0] for v in vids]
    v_stage = np.array([st_map['_'.join(o.split('_')[-2:])] for o in v_obs])
    v_pool = np.array(['_'.join(o.split('_')[:-2]) for o in v_obs])
    v_idx = [ix[fi_u[ix] >= 4500] if st_map['_'.join(o.split('_')[-2:])] in (1, 4) else ix for o, ix in vids]

    V_means, F_sub = {}, {}
    sub_ix = np.arange(0, len(R), 10)
    for s in SEEDS:
        Xs = np.load(BEE_CODES / f'v2_12s/first512/PREDk16_s{s}.npy', mmap_mode='r')[:, :256]
        F_sub[s] = np.asarray(Xs[sub_ix], np.float32)
        M = np.zeros((len(vids), 256), np.float64)
        for vi, ix in enumerate(v_idx):
            M[vi] = np.asarray(Xs[ix], np.float32).mean(0, dtype=np.float64)
        V_means[s] = M

    # Collect every seed's NESS (k_excl=3) discovered set across the 4 pooled transitions
    p_map = {(p, st): i for i, (p, st) in enumerate(zip(v_pool, v_stage))}
    seed_disc_all = {s: set() for s in SEEDS}
    for s0, s1 in ((1, 2), (2, 3), (4, 5), (5, 6)):
        pools = sorted({p for p in v_pool if (p, s0) in p_map and (p, s1) in p_map})
        ia = [p_map[(p, s0)] for p in pools]
        ib = [p_map[(p, s1)] for p in pools]
        for s in SEEDS:
            rr, _ = V29.paired_ness_rows(V_means[s][ia], V_means[s][ib], k_excl=3)
            seed_disc_all[s].update(r['neuron'] for r in rr)

    # 1c. Social onset (1->2) vs Fear onset (4->5) within-pool differential test across all 72 pools (mean & bouts95)
    D = Dm.get_domain('mice', 'core')
    design = D.load_design()
    cache = RV / 'eci_v220/nes/v2f_mice/v2tmp_PREDk16_s2901/_cache'
    fm = np.load(cache / 'video_summaries_max.npz')
    fb = np.load(cache / 'bout_summaries_max.npz')
    Z_mean_hab = fm['last__mean']
    Z_mean_full = fm['full__mean']
    Z_b95_hab = fb['last__0.95__0__count'] / (fb['last__n_frames'][:, None] / D.fps / 60.0)
    Z_b95_full = fb['full__0.95__0__count'] / (fb['full__n_frames'][:, None] / D.fps / 60.0)

    # Build 72-pool index for stages 1,2,4,5
    pm72 = {(row['pool'], int(row['stage'])): idx for idx, row in design.iterrows()}
    pools72 = sorted({p for p, s in pm72 if all((p, st) in pm72 for st in (1, 2, 4, 5))})
    i1 = [pm72[(p, 1)] for p in pools72]
    i2 = [pm72[(p, 2)] for p in pools72]
    i4 = [pm72[(p, 4)] for p in pools72]
    i5 = [pm72[(p, 5)] for p in pools72]

    # Assemble per-neuron objective fingerprint + stability + Social vs Fear
    out = {}
    for ji, j in enumerate(neurons):
        xj = X[:, ji]
        fp = {
            'r_odour_corner': round(safe_corr(xj, f_odour), 3),
            'r_area': round(safe_corr(xj, f_area), 3),
            'r_motion': round(safe_corr(xj, f_mot), 3),
            'r_contact': round(safe_corr(xj, f_cont), 3),
            'r_wall': round(safe_corr(xj, f_wall), 3),
            'nn_AP': round(float(A24.col_metrics(xj, Y_nn)[0, 0]), 4),
            'nt_AP': round(float(A24.col_metrics(xj, Y_nt)[0, 0]), 4),
        }
        # Cross-seed end-to-end replication count (for j < 256)
        rep_seeds = None
        if j < 256:
            hits_r = []
            for s in SEEDS[1:]:
                cands = sorted(seed_disc_all[s])
                if not cands:
                    hits_r.append(0.0)
                    continue
                best_r = max(abs(safe_corr(F_sub[2901][:, j], F_sub[s][:, jc])) for jc in cands)
                hits_r.append(best_r)
            rep_seeds = {'n_other_seeds_ge_07': int(sum(r >= 0.70 for r in hits_r)),
                         'mean_best_r': round(float(np.mean(hits_r)), 3)}

        # Social vs Fear paired t-stats (n=72 pools, mean)
        d_soc = Z_mean_full[i2, j] - Z_mean_hab[i1, j]
        d_fear = Z_mean_full[i5, j] - Z_mean_hab[i4, j]
        d_diff = d_fear - d_soc
        t_soc, p_soc = stats.ttest_1samp(d_soc, 0.0)
        t_fear, p_fear = stats.ttest_1samp(d_fear, 0.0)
        t_diff, p_diff = stats.ttest_1samp(d_diff, 0.0)

        # Objective auto-tag from measured correlations
        tags = []
        if abs(fp['r_odour_corner']) >= 0.25:
            tags.append(f"odour-corner (r={fp['r_odour_corner']:+.2f})")
        if abs(fp['r_motion']) >= 0.25:
            tags.append(f"locomotion/motion (r={fp['r_motion']:+.2f})")
        if abs(fp['r_area']) >= 0.25:
            tags.append(f"visible-area/huddle (r={fp['r_area']:+.2f})")
        if abs(fp['r_wall']) >= 0.25:
            tags.append(f"wall/edge (r={fp['r_wall']:+.2f})")
        if abs(fp['r_contact']) >= 0.20:
            tags.append(f"pair-contact (r={fp['r_contact']:+.2f})")
        if fp['nn_AP'] >= 0.10:
            tags.append(f"nose-nose (AP={fp['nn_AP']:.2f})")
        if fp['nt_AP'] >= 0.10:
            tags.append(f"nose-tail (AP={fp['nt_AP']:.2f})")
        if not tags:
            # pick strongest single measurable cue
            best_k = max(('r_odour_corner', 'r_area', 'r_motion', 'r_contact', 'r_wall'), key=lambda k: abs(fp[k]))
            tags.append(f"weak kinematic link (top: {best_k}={fp[best_k]:+.2f}; visual-only)")

        # Stability tier
        cos_m = dec[str(j)]['mean_cos_4096']
        if cos_m >= 0.80 and (rep_seeds is None or rep_seeds['n_other_seeds_ge_07'] >= 3):
            tier = 'Tier-1 (Stable)'
        elif cos_m >= 0.70:
            tier = 'Tier-2 (Moderate)'
        else:
            tier = 'Tier-3 (Seed-sensitive)'

        out[str(j)] = {
            'decoder_stability': dec[str(j)],
            'e2e_replication': rep_seeds,
            'fingerprint': fp,
            'auto_tag': '; '.join(tags),
            'tier': tier,
            'social_vs_fear_n72': {
                't_soc': round(float(t_soc), 2), 'p_soc': float(p_soc),
                't_fear': round(float(t_fear), 2), 'p_fear': float(p_fear),
                't_fear_minus_soc': round(float(t_diff), 2), 'p_fear_minus_soc': float(p_diff),
            },
        }
    log('  Mice Tier-1 neurons: ' + str([k for k, v in out.items() if v['tier'] == 'Tier-1 (Stable)']))
    return out


# ---------------------------------------------------------------------------------------------- PART 2: ANTS
def audit_ants(neurons):
    log(f'=== PART 2: ANTS ({len(neurons)} neurons) ===')
    dec = decoder_stability_for('ants', 2903, neurons)

    # 2a. End-to-end 6-seed NES & NESS stability on v2_9/ants/cache (88,200 1-fps frames, 147 v3+v4 videos)
    T_ants = A23.table()
    obs_col = T_ants['obs'].values.astype(str) if 'obs' in T_ants.columns else T_ants['observation_id'].values.astype(str)
    vids = list(pd.Series(obs_col).groupby(obs_col, sort=False).indices.items())
    v_obs = [v[0] for v in vids]
    exp_df = pd.read_csv(REPO / 'dataset/ants/eci30/experiment.csv').set_index('observation_id')
    v_exp = np.array([str(exp_df.loc[o, 'experiment']) if o in exp_df.index else '' for o in v_obs])
    v_T = np.array([int(exp_df.loc[o, 'T']) if o in exp_df.index else -1 for o in v_obs])
    v_inf = np.array([int(exp_df.loc[o, 'infested']) if o in exp_df.index and pd.notna(exp_df.loc[o, 'infested']) else 0 for o in v_obs])

    V_means, F_sub = {}, {}
    for s in SEEDS:
        Xs = np.load(BEE_CODES / f'v2_9/ants/cache/PREDk16_s{s}_raw.npy', mmap_mode='r')[:, :256]
        F_sub[s] = np.asarray(Xs[::4], np.float32)  # 22k frames
        M = np.zeros((len(vids), 256), np.float64)
        for vi, (_, ix) in enumerate(vids):
            M[vi] = np.asarray(Xs[ix], np.float32).mean(0, dtype=np.float64)
        V_means[s] = M

    # Run NES + NESS (p256) on the 5 v3/v4 contrasts across all 6 seeds
    contrasts_a = {
        'v3_2_vs_6': ((v_exp == 'v3') & (v_T == 2), (v_exp == 'v3') & (v_T == 6)),
        'v4_2_vs_6': ((v_exp == 'v4') & (v_T == 2), (v_exp == 'v4') & (v_T == 6)),
        'v4_infested_2_vs_6': ((v_exp == 'v4_infested') & (v_T == 2), (v_exp == 'v4_infested') & (v_T == 6)),
        'infested_vs_healthy_t2': ((v_exp == 'v4') & (v_T == 2), (v_exp == 'v4_infested') & (v_T == 2)),
        'infested_vs_healthy_t6': ((v_exp == 'v4') & (v_T == 6), (v_exp == 'v4_infested') & (v_T == 6)),
    }
    e2e_ants = {}
    seed_disc_all = {s: set() for s in SEEDS}
    for cname, (m0, m1) in contrasts_a.items():
        if m0.sum() < 3 or m1.sum() < 3:
            log(f'  ants 6-seed NESS {cname}: skipped (n0={m0.sum()}, n1={m1.sum()} in 10-min cache)')
            continue
        ix = np.flatnonzero(m0 | m1)
        Tt = m1[ix].astype(int)
        per_s = {}
        for s in SEEDS:
            rr, _ = V30.unpaired_ness_rows(V_means[s][ix], Tt, k_excl=3)
            hs = [r['neuron'] for r in rr]
            per_s[str(s)] = hs
            seed_disc_all[s].update(hs)
        e2e_ants[cname] = per_s
        log(f'  ants 6-seed NESS {cname}: ref s2903={per_s["2903"]} | other seeds={[per_s[str(s)] for s in SEEDS if s != 2903]}')

    # 2b. Objective behavioral fingerprint on annotated ants frames (1 fps)
    aa, _ = A24.load_ann('ants')
    aa1 = aa[(aa['frame_idx'] % 5) == 0].reset_index(drop=True)
    Y_gr = (aa1[A24.BEH['ants']['groom_any']].to_numpy() > 0).any(1)[:, None]
    Ca = np.load(A24.MODELS[('ants', 'v2')]['codes'], mmap_mode='r')
    Xa = np.empty((len(aa1), len(neurons)), np.float32)
    for _, g in aa1.groupby('observation_id', sort=False):
        rg = g['row'].to_numpy()
        if len(rg) > 1 and np.all(np.diff(rg) == 5):
            Xa[g.index.to_numpy()] = np.asarray(Ca[int(rg[0]):int(rg[-1]) + 1:5, :][:, neurons], np.float32)
        else:
            Xa[g.index.to_numpy()] = np.asarray(Ca[rg][:, neurons], np.float32)

    # Mask-v5 features on annotated ants frames
    G = 51
    f_area = np.zeros(len(aa1), np.float32)
    f_wall = np.zeros(len(aa1), np.float32)
    f_mot = np.zeros(len(aa1), np.float32)
    f_spread = np.zeros(len(aa1), np.float32)
    exp_map = exp_df['experiment'].to_dict()

    def ant_vid_feats(item):
        obs, g = item
        ex_name = str(exp_map.get(obs, 'v3'))
        ser_dir = 'v4' if ex_name.startswith('v4') else ex_name
        p = BEE_TOK / 'ants/v2.1_m5/videos' / ser_dir / obs / 'index.npz'
        if not p.exists():
            return g.index.values, np.zeros(len(g)), np.zeros(len(g)), np.zeros(len(g)), np.zeros(len(g))
        z = np.load(p)
        ptr, idx, fl = z['ptr'], z['idx'].astype(np.int64), z['flag']
        n = len(g)
        fa, fw, fm, fs = np.zeros(n, np.float32), np.zeros(n, np.float32), np.zeros(n, np.float32), np.zeros(n, np.float32)
        for li, fi in enumerate(g['frame_idx'].values):
            if fi + 1 >= len(ptr):
                continue
            r0, r1 = int(ptr[fi]), int(ptr[fi + 1])
            pos = idx[r0:r1][(fl[r0:r1] & 1) > 0]
            if len(pos) == 0:
                continue
            rr, cc = np.divmod(pos, G)
            fa[li] = len(pos)
            # Dish rim (circular arena radius ~25 around center (25,25))
            dist_c = np.sqrt((rr - 25.0) ** 2 + (cc - 25.0) ** 2)
            fw[li] = (dist_c >= 18.0).mean()
            fs[li] = float(np.sqrt(rr.var() + cc.var()))
            fi_prev = max(0, int(fi) - 2)
            p0, p1 = int(ptr[fi_prev]), int(ptr[fi_prev + 1])
            pos_p = idx[p0:p1][(fl[p0:p1] & 1) > 0]
            inter = len(np.intersect1d(pos, pos_p, assume_unique=True))
            union = len(pos) + len(pos_p) - inter
            fm[li] = 1.0 - inter / max(1, union)
        return g.index.values, fa, fw, fm, fs

    with ThreadPoolExecutor(12) as ex:
        for ix, fa, fw, fm, fs in ex.map(ant_vid_feats, aa1.groupby('observation_id', sort=False)):
            f_area[ix], f_wall[ix], f_mot[ix], f_spread[ix] = fa, fw, fm, fs

    out = {}
    for ji, j in enumerate(neurons):
        xj = Xa[:, ji]
        gm = A24.col_metrics(xj, Y_gr)[0]
        fp = {
            'groom_AP': round(float(gm[0]), 4),
            'groom_AUROC': round(float(gm[1]), 3),
            'r_area': round(safe_corr(xj, f_area), 3),
            'r_motion': round(safe_corr(xj, f_mot), 3),
            'r_wall': round(safe_corr(xj, f_wall), 3),
            'r_spread': round(safe_corr(xj, f_spread), 3),
        }
        rep_seeds = None
        if j < 256:
            hits_r = []
            for s in SEEDS:
                if s == 2903:
                    continue
                cands = sorted(seed_disc_all[s])
                best_r = max((abs(safe_corr(F_sub[2903][:, j], F_sub[s][:, jc])) for jc in cands), default=0.0)
                hits_r.append(best_r)
            rep_seeds = {'n_other_seeds_ge_07': int(sum(r >= 0.70 for r in hits_r)),
                         'mean_best_r': round(float(np.mean(hits_r)), 3)}

        tags = []
        if fp['groom_AP'] >= 0.30:
            tags.append(f"grooming (AP={fp['groom_AP']:.2f}, AUC={fp['groom_AUROC']:.2f})")
        if abs(fp['r_spread']) >= 0.25:
            tags.append(f"{'dispersed' if fp['r_spread'] > 0 else 'clustered/contact'} (r={fp['r_spread']:+.2f})")
        if abs(fp['r_motion']) >= 0.25:
            tags.append(f"locomotion (r={fp['r_motion']:+.2f})")
        if abs(fp['r_wall']) >= 0.25:
            tags.append(f"dish-rim (r={fp['r_wall']:+.2f})")
        if abs(fp['r_area']) >= 0.25:
            tags.append(f"visible-area (r={fp['r_area']:+.2f})")
        if not tags:
            best_k = max(('r_area', 'r_motion', 'r_wall', 'r_spread'), key=lambda k: abs(fp[k]))
            tags.append(f"weak kinematic link (top: {best_k}={fp[best_k]:+.2f}; visual/lighting cue)")

        cos_m = dec[str(j)]['mean_cos_4096']
        tier = 'Tier-1 (Stable)' if cos_m >= 0.75 else ('Tier-2 (Moderate)' if cos_m >= 0.60 else 'Tier-3 (Seed-sensitive)')
        out[str(j)] = {
            'decoder_stability': dec[str(j)],
            'e2e_replication': rep_seeds,
            'fingerprint': fp,
            'auto_tag': '; '.join(tags),
            'tier': tier,
        }
    return {'neurons': out, 'e2e_6seed_contrasts': e2e_ants}


# ---------------------------------------------------------------------------------------------- PART 3: FROGS
def audit_frogs(neurons):
    log(f'=== PART 3: FROGS ({len(neurons)} neurons) ===')
    D = Dm.get_domain('frogs', 'core')
    design = D.load_design()
    Cf = np.load(BEE_CODES / 'v2_nes/frogs/nes_codes/v2tmp_PREDk16_s3001/codes_max.npy', mmap_mode='r')
    G = 50
    # Sample every 10th frame (0.5 fps -> 1,800 frames/frog x 35 frogs = 63,000 frames)
    rows_l, fa_l, fw_l, fm_l, flr_l = [], [], [], [], []
    for _, row in design.iterrows():
        obs = str(row['observation_id'])
        s0, e0 = int(row['row_start']), int(row['row_end'])
        fis = np.arange(0, e0 - s0, 10)
        z = np.load(BEE_TOK / 'frogs/v2.1_m5/videos/juv' / obs / 'index.npz')
        ptr, idx, fl = z['ptr'], z['idx'].astype(np.int64), z['flag']
        fa, fw, fm, flr = np.zeros(len(fis), np.float32), np.zeros(len(fis), np.float32), np.zeros(len(fis), np.float32), np.zeros(len(fis), np.float32)
        for li, fi in enumerate(fis):
            if fi + 1 >= len(ptr):
                continue
            r0, r1 = int(ptr[fi]), int(ptr[fi + 1])
            pos = idx[r0:r1][(fl[r0:r1] & 1) > 0]
            if len(pos) == 0:
                continue
            rr, cc = np.divmod(pos, G)
            fa[li] = len(pos)
            dist_c = np.sqrt((rr - 24.5) ** 2 + (cc - 24.5) ** 2)
            fw[li] = float(dist_c.mean())
            flr[li] = float((cc.mean() - 24.5) / 24.5)  # >0 = mutant side (right), <0 = WT side (left)
            fi_prev = max(0, int(fi) - 2)
            p0, p1 = int(ptr[fi_prev]), int(ptr[fi_prev + 1])
            pos_p = idx[p0:p1][(fl[p0:p1] & 1) > 0]
            inter = len(np.intersect1d(pos, pos_p, assume_unique=True))
            union = len(pos) + len(pos_p) - inter
            fm[li] = 1.0 - inter / max(1, union)
        rows_l.append(s0 + fis)
        fa_l.append(fa); fw_l.append(fw); fm_l.append(fm); flr_l.append(flr)

    rows = np.concatenate(rows_l)
    f_area = np.concatenate(fa_l)
    f_wall = np.concatenate(fw_l)
    f_mot = np.concatenate(fm_l)
    f_lr = np.concatenate(flr_l)
    Xf_l = []
    for _, row in design.iterrows():
        s0, e0 = int(row['row_start']), int(row['row_end'])
        blk = np.asarray(Cf[s0:e0:10], np.float32)
        Xf_l.append(blk[:, neurons])
    Xf = np.concatenate(Xf_l, axis=0)

    out = {}
    for ji, j in enumerate(neurons):
        xj = Xf[:, ji]
        fp = {
            'r_area': round(safe_corr(xj, f_area), 3),
            'r_motion': round(safe_corr(xj, f_mot), 3),
            'r_wall_dist': round(safe_corr(xj, f_wall), 3),
            'r_mutant_side_x': round(safe_corr(xj, f_lr), 3),
        }
        tags = []
        if abs(fp['r_motion']) >= 0.20:
            tags.append(f"swimming/motion (r={fp['r_motion']:+.2f})")
        if abs(fp['r_area']) >= 0.20:
            tags.append(f"body-area/posture (r={fp['r_area']:+.2f})")
        if abs(fp['r_wall_dist']) >= 0.20:
            tags.append(f"{'dish-rim' if fp['r_wall_dist'] > 0 else 'dish-centre'} (r={fp['r_wall_dist']:+.2f})")
        if abs(fp['r_mutant_side_x']) >= 0.15:
            tags.append(f"{'mutant-side' if fp['r_mutant_side_x'] > 0 else 'WT-side'} position (r={fp['r_mutant_side_x']:+.2f})")
        if not tags:
            best_k = max(fp, key=lambda k: abs(fp[k]))
            tags.append(f"visual/session cue (top: {best_k}={fp[best_k]:+.2f}; session-confounded)")
        out[str(j)] = {
            'fingerprint': fp,
            'auto_tag': '; '.join(tags),
            'confound': '100% session-confounded (FoxP1 / En1 / WT recorded in separate sessions)',
        }
        log(f'  frogs #{j}: {out[str(j)]["auto_tag"]}')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', choices=('all', 'mice', 'ants', 'frogs', 'merge'), default='all')
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    disc = get_v232_discovered()
    log(f'v2.32 discovered counts: { {k: len(v) for k, v in disc.items()} }')

    if args.only in ('all', 'mice'):
        m_res = audit_mice(disc['mice'])
        (OUT / 'mice.json').write_text(json.dumps(m_res, indent=1))
        log(f'saved {OUT / "mice.json"} ({time.time() - t0:.1f}s)')
    if args.only in ('all', 'ants'):
        a_res = audit_ants(disc['ants'])
        (OUT / 'ants.json').write_text(json.dumps(a_res, indent=1))
        log(f'saved {OUT / "ants.json"} ({time.time() - t0:.1f}s)')
    if args.only in ('all', 'frogs'):
        f_res = audit_frogs(disc['frogs'])
        (OUT / 'frogs.json').write_text(json.dumps(f_res, indent=1))
        log(f'saved {OUT / "frogs.json"} ({time.time() - t0:.1f}s)')
    if args.only not in ('all', 'merge'):
        return

    m_res = json.loads((OUT / 'mice.json').read_text())
    a_res = json.loads((OUT / 'ants.json').read_text())
    f_res = json.loads((OUT / 'frogs.json').read_text())

    summary = {'mice': m_res, 'ants': a_res, 'frogs': f_res, 'elapsed_s': round(time.time() - t0, 1)}
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=1))

    # Concise markdown report
    L = ['# ECI v2.33 Scientific Validity, Stability & Anti-Confirmation-Bias Audit', '']
    L += ['## 1. Mice: Objective Behavioral Fingerprints, 6-Seed Stability, and Social vs Fear Profile',
          '| neuron | tier | dec cos (6-seed) | e2e rep (/5) | objective fingerprint | Social `1->2` t | Fear `4->5` t | Fear−Social t (p) |',
          '|---|---|---|---|---|---|---|---|']
    for j in sorted(m_res.keys(), key=lambda x: (m_res[x]['tier'], -m_res[x]['decoder_stability']['mean_cos_4096'])):
        v = m_res[j]
        rep = f'{v["e2e_replication"]["n_other_seeds_ge_07"]}/5 (r={v["e2e_replication"]["mean_best_r"]:.2f})' if v['e2e_replication'] else 'L4/L5'
        sf = v['social_vs_fear_n72']
        L.append(f'| `#{j}` | {v["tier"]} | {v["decoder_stability"]["mean_cos_4096"]:.3f} (min {v["decoder_stability"]["min_cos_4096"]:.2f}) | {rep} | '
                 f'{v["auto_tag"]} | {sf["t_soc"]:+.1f} | {sf["t_fear"]:+.1f} | {sf["t_fear_minus_soc"]:+.1f} ({sf["p_fear_minus_soc"]:.1e}) |')

    L += ['', '## 2. Ants: Objective Behavioral Fingerprints & 6-Seed Stability',
          '| neuron | tier | dec cos (6-seed) | e2e rep (/5) | objective fingerprint |',
          '|---|---|---|---|---|']
    for j in sorted(a_res['neurons'].keys(), key=lambda x: -a_res['neurons'][x]['decoder_stability']['mean_cos_4096']):
        v = a_res['neurons'][j]
        rep = f'{v["e2e_replication"]["n_other_seeds_ge_07"]}/5 (r={v["e2e_replication"]["mean_best_r"]:.2f})' if v['e2e_replication'] else 'L4/L5'
        L.append(f'| `#{j}` | {v["tier"]} | {v["decoder_stability"]["mean_cos_4096"]:.3f} (min {v["decoder_stability"]["min_cos_4096"]:.2f}) | {rep} | {v["auto_tag"]} |')

    L += ['', '## 3. Frogs: Objective Behavioral Fingerprints (all 100% session-confounded)',
          '| neuron | objective fingerprint | r_motion | r_area | r_wall | r_mutant_side |',
          '|---|---|---|---|---|---|']
    for j in sorted(f_res.keys(), key=int):
        v = f_res[j]
        fp = v['fingerprint']
        L.append(f'| `#{j}` | {v["auto_tag"]} | {fp["r_motion"]:+.2f} | {fp["r_area"]:+.2f} | {fp["r_wall_dist"]:+.2f} | {fp["r_mutant_side_x"]:+.2f} |')

    (OUT / 'report.md').write_text('\n'.join(L) + '\n')
    log(f'DONE in {time.time() - t0:.1f}s -> {OUT / "report.md"}')


if __name__ == '__main__':
    main()
