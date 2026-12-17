"""
ECI v2.20 measurements (scripts/eci/v2/v220_prereg.md, sections 1, 3, 4 M1): redundancy (R1, R2), irrelevance (I1 off-animal,
I2 size proxy, I3 confounded contrasts), cross-contrast consistency (K1-K3), the bag question (B1, B2) and map shape (M1),
v1 vs frozen v2, pick sets: 'page' (published rows), 'tau' (current code, |tau| rule), 'p' (current code, p rule,
results/vision/eci_v220/nes). CPU only; stages the mice frame-code files to --work.
  python v220_measure.py --work /localhome/$USER/$SLURM_JOB_ID  -> results/vision/eci_v220/measure.json
Identity checks (fail loud): the p runs' round-1 tables equal the published runs' (same setting) to 1e-6 in t; the v2 maps'
max equals the stored frame code (fp16 tolerance 0.05); the I1 geometry gate (v1 #123 off-animal share < 0.3).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / 'scripts/eci'))
sys.path.insert(0, str(REPO))
RV = REPO / 'results/vision'
V220 = RV / 'eci_v220/nes'
OUT = RV / 'eci_v220'
BEE = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_nes')
STORE = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_tokens/v2_full/mice/v2.1_m5/videos')
SITE = RV / 'eci_atlas_v2f/site'  # the published page's data (live version 1797472976-e384)
V1S, V1A, V1F = 'matryoshka_btk_1024_k16_fg448al_s0', 'matryoshka_btk_1024_k16_antsfg_s0', 'matryoshka_btk_1024_k16_frogsfg_s0'
S = {  # (domain, model) -> p-rule set, |tau|-rule set (current code, published runs), page tag, codes file, SAE checkpoint
    ('mice', 'v1'): (V220 / 'v1_mice' / V1S, RV / 'mice/eci/nes' / V1S, 'fg448al',
                     REPO / 'dataset/mice/v1/eci/codes' / V1S / 'codes_max.npy', REPO / 'dataset/mice/v1/eci/sae' / V1S / 'sae.pt'),
    ('mice', 'v2'): (V220 / 'v2f_mice/v2tmp_PREDk16_s2901', RV / 'eci_v2_nes/mice/nes/v2tmp_PREDk16_s2901', 'v2fmice',
                     BEE / 'mice/nes_codes/v2tmp_PREDk16_s2901/codes_max.npy', BEE / 'mice/sae/PREDk16_s2901/sae_theta.pt'),
    ('ants', 'v1'): (V220 / 'v1_ants30' / V1A / 'pairs', RV / 'ants/eci30/nes' / V1A / 'pairs', 'antsfg',
                     REPO / 'dataset/ants/eci30/codes' / V1A / 'codes_max.npy', REPO / 'dataset/ants/eci/sae' / V1A / 'sae.pt'),
    ('ants', 'v2'): (V220 / 'v2f_ants/v2tmp_PREDk16_s2903', RV / 'eci_v212d/ants/nes/v2tmp_PREDk16_s2903', 'v2fants',
                     BEE / 'ants/nes_codes/v2tmp_PREDk16_s2903/codes_max.npy', BEE / 'ants/sae/PREDk16_s2903/sae_theta.pt'),
    ('frogs', 'v1'): (V220 / 'v1_frogs' / V1F, RV / 'frogs/eci/nes' / V1F, 'frogsfg',
                      REPO / 'dataset/frogs/eci/codes' / V1F / 'codes_max.npy', REPO / 'dataset/frogs/eci/sae' / V1F / 'sae.pt'),
    ('frogs', 'v2'): (V220 / 'v2f_frogs/v2tmp_PREDk16_s3001', RV / 'eci_v212d/frogs/nes/v2tmp_PREDk16_s3001', 'v2ffrogsnes',
                      BEE / 'frogs/nes_codes/v2tmp_PREDk16_s3001/codes_max.npy', Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_10/frogs/sae/PREDk16_s3001/sae_theta.pt')),
}
OUTS = {'mean': ('.', 'max_mean_t_bonferroni_full', 'meanactivationma'),
        'bouts': ('maxpool_bouts', 'bout_rate_q0.95_g0_t_bonferroni_full', 'boutratemaxpool'),
        'latency': ('maxpool_latency', 'latency_q0.95_t_bonferroni_common', 'xlatencymax')}
BUDGETS = (128, 256)
ANTS_PAGE = ['v2_1_vs_2', 'v3_2_vs_6', 'v3_2_vs_8', 'v4_2_vs_6', 'v4_infested_2_vs_6', 'infested_vs_healthy_t2',
             'infested_vs_healthy_t6', 'infested_vs_healthy_t2_6']
MICE_AB = [f'A_{g}_{t}' for g in ('het', 'wt') for t in ('1to2', '2to3', '4to5', '5to6')] + [f'B_stage{s}' for s in range(1, 7)]
AN = {'mice': MICE_AB, 'ants': ANTS_PAGE, 'frogs': ['FoxP1_vs_WT', 'En1_vs_WT']}
RDUP = 0.8
K = 16


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ------------------------------------------------------------------------------------------------- pick tables
def runner_picks(root, out, budget, aid):
    sub, suf, _ = OUTS[out]
    f = (root / sub / 'summary.csv') if sub != '.' else root / 'summary.csv'
    t = pd.read_csv(f)
    q = t[(t['analysis_id'].astype(str) == aid) & (t['setting'] == f'p{budget}_{suf}')]
    if 'neuron' not in q or q['neuron'].isna().all():
        return []
    q = q[q['round'] >= 1].sort_values('round')
    return [(int(a), int(b), float(c), float(d)) for a, b, c, d in zip(q['neuron'], q['round'], q['tau'], q['p'])]


def page_picks(tag):
    s = (SITE / 'index.html').read_text()
    i = s.find('const ALL = ')
    A = json.loads(s[i + len('const ALL = '):s.find('\n', i)].rstrip(';'))
    e = next(e for e in A['saes'] if e['tag'] == tag and e['model']['method'] == 'NES')
    out = {}
    for o, (_, _, oid) in OUTS.items():
        R = json.loads((SITE / e['rfiles'][oid]).read_text())['results']
        for k, v in R.items():
            if not k.startswith(oid + '|'):
                continue
            _, aid, b, w = k.split('|')
            out[(o, int(b), aid.replace('tad_', ''))] = [(int(r['neuron']), int(r['round']), float(r['tau']), float(r['p']))
                                                        for r in v['rows']]
    return out


def pick_tables():
    P = {}
    for (dom, m), (pr, tr, tag, _, _) in S.items():
        page = page_picks(tag)
        for o in OUTS:
            for b in BUDGETS:
                for aid in AN[dom]:
                    P[(dom, m, 'p', o, b, aid)] = runner_picks(pr, o, b, aid)
                    P[(dom, m, 'tau', o, b, aid)] = runner_picks(tr, o, b, aid)
                    P[(dom, m, 'page', o, b, aid)] = page.get((o, b, aid), [])
    return P


def identity_check():
    """round-1 tables of the p runs == the published runs (same setting), max |t diff|."""
    worst = {}
    for (dom, m), (pr, tr, *_r) in S.items():
        mx, n = 0.0, 0
        for o in OUTS:
            sub = OUTS[o][0]
            for aid in AN[dom]:
                fa = (pr / sub / aid / 'result.json') if sub != '.' else pr / aid / 'result.json'
                fb = (tr / sub / aid / 'result.json') if sub != '.' else tr / aid / 'result.json'
                if not (fa.exists() and fb.exists()):
                    continue
                ra, rb = json.loads(fa.read_text()), json.loads(fb.read_text())
                for k in ra:
                    if k not in rb or not k.startswith(tuple(f'p{b}_' for b in BUDGETS)):
                        continue
                    a, b_ = ra[k].get('first_round'), rb[k].get('first_round')
                    if not a or not b_:
                        continue
                    ta = dict(zip(a['neuron'], a['t']))
                    tb = dict(zip(b_['neuron'], b_['t']))
                    for j in ta:
                        if j in tb and ta[j] is not None and tb[j] is not None and np.isfinite(ta[j]) and np.isfinite(tb[j]):
                            mx = max(mx, abs(ta[j] - tb[j]))
                            n += 1
        worst[f'{dom}_{m}'] = {'max_abs_t_diff': mx, 'n_compared': n}
        log('identity', dom, m, worst[f'{dom}_{m}'])
        if n == 0 or mx > 1e-6:
            raise SystemExit(f'identity check failed {dom} {m}: {worst[f"{dom}_{m}"]}')
    return worst


# ------------------------------------------------------------------------------------------------- frame samples
def block_sample(path, cols, n_blocks=200, blen=500, seed=220):
    C = np.load(path, mmap_mode='r')
    N = C.shape[0]
    rng = np.random.default_rng(seed)
    st = np.sort(rng.choice(N - blen, n_blocks, replace=False))
    return np.concatenate([np.asarray(C[s:s + blen])[:, cols].astype(np.float32) for s in st])


def corr_matrix(X):
    Z = X - X.mean(0)
    Z = Z / (np.linalg.norm(Z, axis=0) + 1e-9)
    return Z.T @ Z


def decoder(path):
    import torch
    s = torch.load(path, map_location='cpu', weights_only=False)
    sd = s.get('state_dict', s)
    ks = [k for k in sd if k.endswith('W_dec') or k == 'W_dec' or 'dec' in k.lower() and 'weight' in k.lower()]
    k = sorted(ks, key=lambda x: (x != 'W_dec', len(x)))[0]
    W = sd[k].float().numpy()
    if W.shape[0] < W.shape[1]:
        W = W.T
    return W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-9), k


# ------------------------------------------------------------------------------------------------- R1 / R2 / K
def groups_of(neurons, bestp, R):
    """greedy concept groups: ascending best p; join the first group whose representative has r >= RDUP."""
    order = sorted(neurons, key=lambda j: bestp[j])
    reps, g = [], {}
    for j in order:
        for rp in reps:
            if R[(j, rp)] >= RDUP:
                g[j] = rp
                break
        else:
            reps.append(j)
            g[j] = j
    return g


def redundancy(P, dom, m, R, D):
    res = {}
    for var in ('page', 'tau', 'p'):
        lists = {k: v for k, v in P.items() if k[:3] == (dom, m, var)}
        n_lists = n_dup_lists = n_pairs = n_dup_pairs = 0
        dup_examples, cos_dup = [], []
        for k, v in lists.items():
            js = [x[0] for x in v]
            if len(js) < 2:
                continue
            n_lists += 1
            d = False
            for a in range(len(js)):
                for b in range(a + 1, len(js)):
                    n_pairs += 1
                    r = R[(js[a], js[b])]
                    if r >= RDUP:
                        n_dup_pairs += 1
                        d = True
                        cos_dup.append(float(D[(js[a], js[b])]))
                        dup_examples.append({'list': '|'.join(map(str, k[3:])), 'pair': [js[a], js[b]],
                                             'rounds': [v[a][1], v[b][1]], 'frame_r': round(r, 3),
                                             'decoder_cos': round(float(D[(js[a], js[b])]), 3)})
            n_dup_lists += d
        allj, bestp = set(), {}
        for k, v in lists.items():
            for j, rd, tau, p in v:
                allj.add(j)
                bestp[j] = min(bestp.get(j, 1.0), p)
        g = groups_of(allj, bestp, R)
        res[var] = {'R1_lists_ge2': n_lists, 'R1_lists_with_dup': n_dup_lists, 'R1_pairs': n_pairs,
                    'R1_dup_pairs': n_dup_pairs, 'R1_dup_examples': dup_examples[:20],
                    'R1_dup_decoder_cos_median': float(np.median(cos_dup)) if cos_dup else None,
                    'R2_listed': len(allj), 'R2_groups': len(set(g.values())),
                    'R2_dup_share': 1 - len(set(g.values())) / len(allj) if allj else None,
                    'R2_groups_members': {str(r): sorted(int(x) for x in allj if g[x] == r) for r in sorted(set(g.values()))
                                          if sum(1 for x in allj if g[x] == r) > 1},
                    'n_picks_total': int(sum(len(v) for v in lists.values()))}
    return res


def consistency(P, dom, m, R, var, out='mean', b=256):
    hits = {}
    for aid in AN[dom]:
        for j, rd, tau, p in P[(dom, m, var, out, b, aid)]:
            hits.setdefault(j, []).append((aid, rd, tau, p))
    n_picks = sum(len(v) for v in hits.values())
    rec = {j: len(v) for j, v in hits.items()}
    bestp = {j: min(x[3] for x in v) for j, v in hits.items()}
    g = groups_of(set(hits), bestp, R)
    grec = {}
    for j, v in hits.items():
        grec.setdefault(g[j], set()).update(x[0] for x in v)
    first = {aid: (P[(dom, m, var, out, b, aid)][0][0] if P[(dom, m, var, out, b, aid)] else None)
             for aid in AN[dom] if aid.startswith('A_')}
    fc = pd.Series([x for x in first.values() if x is not None]).value_counts()
    K2 = {}
    for j, v in hits.items():
        A = {x[0]: x[2] for x in v if x[0].startswith('A_')}
        if len(A) >= 3:
            on = [np.sign(A[a]) for a in A if a.endswith(('1to2', '4to5'))]
            off = [np.sign(A[a]) for a in A if a.endswith(('2to3', '5to6'))]
            K2[str(j)] = {'transitions': {a: round(t, 3) for a, t in A.items()},
                          'onset_signs_agree': len(set(on)) <= 1, 'removal_signs_agree': len(set(off)) <= 1,
                          'onset_opposite_removal': bool(on and off and len(set(on)) == 1 and len(set(off)) == 1 and on[0] == -off[0])}
    return {'n_picks': n_picks, 'n_neurons': len(hits), 'max_recurrence': max(rec.values()) if rec else 0,
            'neurons_ge3': sorted(int(j) for j, c in rec.items() if c >= 3),
            'share_picks_in_ge3_neurons': (sum(c for c in rec.values() if c >= 3) / n_picks) if n_picks else None,
            'concept_max_recurrence': max(len(v) for v in grec.values()) if grec else 0,
            'concepts_ge3': {str(k): sorted(v) for k, v in grec.items() if len(v) >= 3},
            'first_picks_A': {a: (int(x) if x is not None else None) for a, x in first.items()},
            'first_pick_mode': (int(fc.index[0]), int(fc.iloc[0])) if len(fc) else None,
            'recurrence': {str(j): [x[0] for x in v] for j, v in sorted(hits.items(), key=lambda kv: -len(kv[1]))},
            'K2': K2}


# ------------------------------------------------------------------------------------------------- mice maps
def mice_part(P, work, res):
    import v219_interp as I
    from v2f_heat import Enc
    vids, win, lab, annot = I.layout()
    lay = pd.read_parquet(BEE / 'mice/layout.parquet')
    lo = lay.ann_lo.values.astype(np.int64)
    rng = np.random.default_rng(220)
    samp = np.sort(rng.choice(np.where(win)[0], 200_000, replace=False))
    need = {}
    for k, v in P.items():
        if k[0] == 'mice':
            need.setdefault(k[1], set()).update(x[0] for x in v)
    need['v1'] |= {49, 169, 123, 35}
    need['v2'] |= {67, 66, 14}
    C = {}
    for m in ('v1', 'v2'):
        cols = sorted(need[m])
        p = I.stage(S[('mice', m)][3], work)
        X = I.codes_pass(m, p, cols, vids, win, annot, samp)
        X['cols'] = cols
        C[m] = X
        if p != S[('mice', m)][3]:
            p.unlink()
    # stored v2 tokens of a frame (mask v5 of frames t-2..t+2) from the store index
    idx_cache = {}

    def tokens(r):
        vi = int(np.searchsorted(lo, r, side='right') - 1)
        ser, obs, a0 = lay.iloc[vi][['series', 'obs', 'ann_lo']]
        if vi not in idx_cache:
            if len(idx_cache) > 64:
                idx_cache.clear()
            z = np.load(STORE / ser / obs / 'index.npz')
            idx_cache[vi] = (z['ptr'], z['idx'], int(z['G']))
        ptr, idx, G = idx_cache[vi]
        f = int(r - a0)
        return idx[ptr[f]:ptr[f + 1]].astype(np.int64), G, str(obs)

    # B2: odour corner occupancy on the frame sample (top-right 12 x 12 cells of the 64 grid)
    log('B2: corner occupancy of', len(samp), 'sample frames')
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
        o = str(obs)
        st = {'S_H': 1, 'S_O': 2, 'S_P': 3, 'F_H': 4, 'F_O': 5, 'F_P': 6}[o[-3:]]
        for i in ii:
            f = int(samp[i] - a0)
            t = idx[ptr[f]:ptr[f + 1]].astype(np.int64)
            corner[i] = bool(((t // G < 12) & (t % G >= G - 12)).any())
            stage_of[i] = st
    from sklearn.metrics import roc_auc_score
    B2 = {}
    for m, j in (('v1', 49), ('v1', 169), ('v2', 67), ('v1', 123)):
        x = C[m]['samp_codes'][:, j].astype(np.float32)
        d = {}
        for name, sel in (('odour stages 2,5', np.isin(stage_of, (2, 5))), ('other stages', ~np.isin(stage_of, (2, 5)))):
            c1, c0 = sel & corner, sel & ~corner
            d[name] = {'n_frames': int(sel.sum()), 'share_with_mouse_at_corner': float(corner[sel].mean()),
                       'P_code>0 | mouse at corner': float((x[c1] > 0).mean()) if c1.any() else None,
                       'P_code>0 | no mouse at corner': float((x[c0] > 0).mean()) if c0.any() else None,
                       'mean code | mouse at corner': float(x[c1].mean()) if c1.any() else None,
                       'mean code | no mouse at corner': float(x[c0].mean()) if c0.any() else None,
                       'AUROC code -> mouse at corner': float(roc_auc_score(corner[sel], x[sel])) if 0 < corner[sel].mean() < 1 else None}
        B2[f'{m}#{j}'] = d
        log('B2', m, j, json.dumps(d))
    res['B2'] = B2
    # frame-code correlations (sample) and v1 <-> v2 content match for the bag / corner neurons
    R = {}
    for m in ('v1', 'v2'):
        X = C[m]['samp_codes'][:, C[m]['cols']].astype(np.float32)
        M = corr_matrix(X)
        cols = C[m]['cols']
        R[m] = {(a, b): float(M[i, k]) for i, a in enumerate(cols) for k, b in enumerate(cols)}
    Z1 = C['v1']['samp_codes'].astype(np.float32)
    Z2 = C['v2']['samp_codes'].astype(np.float32)

    def z(A):
        A = A - A.mean(0)
        return A / (np.linalg.norm(A, axis=0) + 1e-9)
    Z1, Z2 = z(Z1), z(Z2)
    match = {}
    for j in (49, 169, 123):
        r = Z1[:, j] @ Z2
        match[f'v1#{j}'] = [[int(i), round(float(r[i]), 3)] for i in np.argsort(-r)[:5]]
    for j in (67,):
        r = Z2[:, j] @ Z1
        match[f'v2#{j}'] = [[int(i), round(float(r[i]), 3)] for i in np.argsort(-r)[:5]]
    res['content_match'] = match
    del Z1, Z2
    # maps: v1 = the published explorer's per-patch maps of its 16 top frames; v2 = recomputed (v2f_heat Enc)
    v1picks = json.loads((RV / 'mice/eci/nes' / V1S / '_cache/explorer/picks.json').read_text())['by_key']['max']
    E = Enc('mice', 'PREDk16_s2901')
    maxdiff = 0.0
    maps = {}
    for m in ('v1', 'v2'):
        X = C[m]
        for ci, j in enumerate(X['cols']):
            d = {}
            if m == 'v1':
                f = RV / 'mice/eci/nes' / V1S / f'_cache/explorer/patch/n{j:04d}.npz'
                if str(j) not in v1picks or not f.exists():
                    maps[(m, j)] = {'map_missing': True}
                    continue
                rows = [int(c['start']) for c in v1picks[str(j)]['clips']['all']['frame']['top']]
                M = np.load(f)['all__frame__top'].astype(np.float32)
                off = []
                for r, mm in zip(rows, M):
                    t, G, _ = tokens(r)
                    a = np.zeros(G * G, bool)
                    a[t] = True
                    a32 = a.reshape(32, G // 32, 32, G // 32).any((1, 3))
                    mm = np.clip(mm, 0, None)
                    off.append(float(mm[~a32].sum() / mm.sum()) if mm.sum() > 0 else np.nan)
                d['I1_off_animal_share'] = float(np.nanmean(off))
                d['M1'] = m1(M)
                d['grid'] = 32
            else:
                rows, _ = I.tops(X['vmax'], X['vrow'], ci)
                M = []
                for r in rows:
                    vi = E.video_of(r)
                    ser, obs, lo_, T = E.lay.iloc[vi][['series', 'obs', 'ann_lo', 'T']]
                    fr = min(max(r - int(lo_), E.L), int(T) - 1 - E.L)
                    cc, fi, pos = E.encode(ser, obs, fr, fr + 1, int(T))
                    k = fi == fr
                    G = E.grid(ser, obs)[0]
                    mm = np.zeros(G * G, np.float32)
                    mm[pos[k]] = cc[k, j]
                    maxdiff = max(maxdiff, abs(float(np.float16(mm.max())) - float(E.codes[r, j])))
                    M.append(mm.reshape(G, G))
                M = np.stack(M)
                d['I1_off_animal_share'] = 0.0  # by construction: codes exist only on stored (animal) tokens
                d['M1'] = m1(M)
                d['grid'] = int(M.shape[1])
            d['S'] = I.s_metrics(M if M.shape[1] == 32 else np.stack([I.pool2(x) for x in M]))
            maps[(m, j)] = d
            log('maps', m, j, {k: v for k, v in d.items() if k != 'S'})
    res['v2_map_identity_max_abs_diff'] = maxdiff
    if maxdiff > 0.05:
        raise SystemExit(f'v2 map identity failed {maxdiff}')
    g = maps.get(('v1', 123), {})
    res['I1_gate_v1_123'] = g.get('I1_off_animal_share')
    if g.get('I1_off_animal_share') is None or g['I1_off_animal_share'] >= 0.3:
        res['I1_gate'] = 'FAILED: I1 not reported'
    else:
        res['I1_gate'] = 'passed'
    res['maps'] = {f'{m}#{j}': v for (m, j), v in maps.items()}
    return R


def m1(M):
    """single-small-patch maps: threshold 0.2 x max, one 8-connected component of <= 2 cells."""
    flags = []
    for mm in np.asarray(M, np.float32):
        mm = np.clip(mm, 0, None)
        if mm.max() <= 0:
            continue
        lab, n = ndimage.label(mm >= 0.2 * mm.max(), structure=np.ones((3, 3)))
        flags.append(bool(n == 1 and (lab == 1).sum() <= 2))
    return {'share_single_small_patch': float(np.mean(flags)) if flags else None, 'n_maps': len(flags)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', required=True)
    a = ap.parse_args()
    work = Path(a.work)
    res = {'prereg': 'scripts/eci/v2/v220_prereg.md'}
    res['identity'] = identity_check()
    P = pick_tables()
    res['picks'] = {'|'.join(map(str, k)): v for k, v in P.items() if v}
    Rm = mice_part(P, work, res)
    for dom in ('mice', 'ants', 'frogs'):
        for m in ('v1', 'v2'):
            cols = sorted({x[0] for k, v in P.items() if k[:2] == (dom, m) for x in v})
            if not cols:
                continue
            if dom == 'mice':
                R = Rm[m]
            else:
                X = block_sample(S[(dom, m)][3], cols)
                M = corr_matrix(X)
                R = {(a_, b_): float(M[i, k]) for i, a_ in enumerate(cols) for k, b_ in enumerate(cols)}
            if S[(dom, m)][4].exists():
                Wd, key = decoder(S[(dom, m)][4])
                D = {(a_, b_): float(Wd[a_] @ Wd[b_]) for a_ in cols for b_ in cols}
            else:
                key, D = 'checkpoint missing', {(a_, b_): float('nan') for a_ in cols for b_ in cols}
            res.setdefault('redundancy', {})[f'{dom}_{m}'] = {'decoder_key': key, **redundancy(P, dom, m, R, D)}
            log('redundancy', dom, m, {v: {k: x for k, x in d.items() if k.startswith('R') and 'examples' not in k
                                            and 'members' not in k} for v, d in res['redundancy'][f'{dom}_{m}'].items()
                                       if isinstance(d, dict)})
            if dom == 'mice':
                for var in ('page', 'tau', 'p'):
                    for out in ('mean', 'bouts'):
                        res.setdefault('consistency', {})[f'{m}_{var}_{out}'] = consistency(P, dom, m, R, var, out)
    # I2 size proxy (p runs, mean, budget 256, round-1 picks)
    for (dom, m), (pr, *_r) in S.items():
        f = pr / 'size_adjusted.csv'
        if f.exists():
            t = pd.read_csv(f)
            t = t[(t['prefix'] == 256) & (t['window'] == 'full')]
            t = t[t['analysis_id'].isin(AN[dom])]
            res.setdefault('I2', {})[f'{dom}_{m}'] = {'n_round1': int(len(t)), 'n_survive': int(t['survives'].sum()),
                                                      'not_surviving': sorted(set(zip(t[~t['survives']]['analysis_id'],
                                                                                      t[~t['survives']]['neuron'].astype(int))))}
    # I3 confounded ants contrasts
    an = json.loads((S[('ants', 'v1')][0] / 'analyses.json').read_text())
    conf = {r['analysis_id']: bool(r['confounded']) for r in an}
    res['I3_confound_flags'] = {k: v for k, v in conf.items() if k in ANTS_PAGE}
    for m in ('v1', 'v2'):
        for var in ('page', 'p'):
            n = sum(len(P[('ants', m, var, o, 256, aid)]) for o in OUTS for aid in ANTS_PAGE if conf.get(aid))
            tot = sum(len(P[('ants', m, var, o, 256, aid)]) for o in OUTS for aid in ANTS_PAGE)
            res.setdefault('I3', {})[f'ants_{m}_{var}'] = {'hits_budget256_all_outcomes': tot, 'in_confounded': n}
    (OUT / 'measure.json').write_text(json.dumps(res, indent=1, default=lambda x: x.item() if hasattr(x, 'item') else str(x)))
    log('wrote', OUT / 'measure.json')


if __name__ == '__main__':
    main()
