"""
ECI v2.11 seed-stability measurements (pre-registration scripts/eci/v2/v211_prereg.md). CPU only, no training.

Metrics for a PAIR of dictionaries A, B (decoder rows = atoms, 4096 x 1024, unit norm):
  common      for every atom of A: max cosine to any atom of B. Reported with the signed cosine (natural for the non-negative
              baseline codes) and with |cosine| (the sign-symmetric convention of the iSAE paper; the only sensible one for
              signed AbsTopK codes). Mean, median, fraction > 0.7 and > 0.9; overall and per Matryoshka level of A
              (levels 1-5 = latents 1-128, 129-256, 257-512, 513-2048, 2049-4096).
  paper DCS   Nelson, Karaletsos, Locatello (arXiv 2605.31245) "dictionary cosine similarity": one-to-one matching of the
              atoms by the Hungarian algorithm on |cosine| (their code: rsae/metrics/metrics.compute_dictionary_alignment),
              DCS = mean |cosine| of the matched pairs. Also per level of A (mean over A's atoms of that level).
  paper codes the same matching (with the signs of the matched cosines) aligns the sparse codes of the two SAEs on a common
              token sample: code IoU = mean over tokens of |supp(z_A) & supp(Pi z_B)| / |supp(z_A) | supp(Pi z_B)|;
              normalised l2 = mean ||z_A - Pi z_B|| / mean ||z_A - Pi z_B[random token]|| (their
              _compute_normalized_l2_metric; the paper text says "normalized by the mean norm of the codes", the code
              normalises by random-pair distance: we follow the code). Codes = the deployed inference codes (threshold mode).
  aRIP R_S    per dictionary: for each sample token, S = the 2k latents with the largest pre-activation (|pre| for signed
              SAEs, relu(pre) for the non-negative baseline, as their code), R_S = tr(G_S^2) / |S| - 1 with G_S = D_S D_S^T
              (exact value of their Gaussian estimator for unit-norm atoms), mean over tokens.
Token sample: 50,000 x_t tokens, 500 random tokens from each of 100 random training windows (rng 211), each SAE applies
its own TokenNorm.

Steps:
  stab --dom D --keys K1,K2,...  --tag T     pairwise metrics over all pairs -> results/vision/eci_v2_11/stab/<dom>_<tag>.json
  match --key K                              (mice) per-neuron SG / held-out statistics of the decoder matches of the accepted
                                             v2.9-scored behaviour neurons in dictionary K -> stab/match_mice_<K>.json
  combine                                    baseline tables (stab/baseline.md, stab/baseline.json), incl. the ants matching
"""
import argparse
import json
import os
import pickle
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
REPO = Path(__file__).resolve().parents[3]
OUT = REPO / 'results/vision/eci_v2_11'
STAB = OUT / 'stab'
BEE = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes')
OUT29 = REPO / 'results/vision/eci_v2_9'
PREF = (128, 256, 512, 2048, 4096)
BASE = [f'PREDk16_s{s}' for s in range(2901, 2907)] + [f'PREDk_s{s}' for s in (2701, 2702, 2703)]
NTOK, TOK_RNG = 50_000, 211
THR = (0.7, 0.9)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def levels_of(n):
    return 1 + np.searchsorted(np.asarray(PREF), np.arange(n), side='right')


# ---------------------------------------------------------------------------------------------- dictionaries
def ckpt_path(dom, key):
    if key.startswith(('PREDk16_', 'PREDk_', 'PREDk8_', 'PREDk32_')):
        return BEE / 'v2_9' / dom / 'sae' / key / 'sae_theta.pt'
    return BEE / 'v2_11' / dom / 'sae' / key / 'isae_native.pt'


class Dict:
    """uniform access: W (m, d) atoms, signed flag, k, encode(x_raw) -> codes (n, m) (signed for iSAE), pre(x_raw) -> the
    pre-activation used for the aRIP support (last encoder step for iSAE-ME)."""

    def __init__(self, dom, key):
        import torch
        self.key = key
        p = ckpt_path(dom, key)
        if p.name == 'sae_theta.pt':
            from src.eci.sae import load_sae
            sae, norm, _ = load_sae(p, 'cpu')
            self.sae, self.norm, self.signed, self.k = sae, norm, False, int(sae.k)
            self.W = sae.W_dec.detach().float()
        else:
            import v211_model as MD
            sae, norm = MD.load_native(p)
            self.sae, self.norm, self.signed, self.k = sae, norm, True, int(sae.k)
            self.W = sae.W_dec.detach().float()
        self.W = self.W / self.W.norm(dim=1, keepdim=True)
        self.torch = torch

    def encode(self, x):
        with self.torch.no_grad():
            xn = self.norm(x)
            return self.sae.encode_signed(xn) if self.signed else self.sae.encode(xn, mode='threshold')

    def pre(self, x):
        with self.torch.no_grad():
            xn = self.norm(x)
            return self.sae.pre_final(xn) if self.signed else self.sae.pre_acts(xn)


def sample_tokens(dom, n=NTOK, seed=TOK_RNG, n_win=100):
    """n tokens = n / n_win random x_t tokens from each of n_win random training windows (100 frames each), rng seed."""
    import torch
    import v26_train as T6
    import v25_train as TR
    st, ws = T6.Store(dom), TR.windows(dom)
    rng = np.random.default_rng(seed)
    per, xs = n // n_win, []
    for i in rng.permutation(len(ws)):
        x, _, _, _ = st.load_xp(ws[i])
        if len(x) >= per:
            xs.append(x[np.sort(rng.choice(len(x), per, replace=False))])
        if len(xs) == n_win:
            break
    return torch.from_numpy(np.ascontiguousarray(np.concatenate(xs)))


def arip(d, x, batch=2000):
    import torch
    k2 = 2 * d.k
    vals = []
    for b0 in range(0, len(x), batch):
        p = d.pre(x[b0:b0 + batch])
        s = p.abs() if d.signed else torch.relu(p)
        idx = s.topk(k2, dim=1).indices
        Ds = d.W[idx]                                   # (n, 2k, d)
        G = Ds @ Ds.transpose(1, 2)
        vals.append(((G ** 2).sum((1, 2)) / k2 - 1).double())
    v = torch.cat(vals)
    return float(v.mean()), float(v.std() / np.sqrt(len(v)))


def summ(v):
    v = np.asarray(v, np.float64)
    return {'mean': float(v.mean()), 'median': float(np.median(v)), **{f'frac>{t}': float((v > t).mean()) for t in THR}, 'n': int(len(v))}


def pair_metrics(A, B, ZA, ZB, rng):
    from scipy.optimize import linear_sum_assignment
    import torch
    Cs = (A.W @ B.W.T).numpy()
    Ca = np.abs(Cs)
    lv = levels_of(len(Cs))
    out = {'common_signed': {}, 'common_abs': {}, 'dcs': {}}
    ms, ma = Cs.max(1), Ca.max(1)
    best = Cs.argmax(1)
    out['common_signed']['all'] = summ(ms)
    out['common_abs']['all'] = summ(ma)
    for L in range(1, len(PREF) + 1):
        m = lv == L
        out['common_signed'][f'L{L}'] = summ(ms[m])
        out['common_abs'][f'L{L}'] = summ(ma[m])
        out['common_signed'][f'L{L}']['best_match_same_level'] = float((lv[best[m]] == L).mean())
    t0 = time.time()
    r, c = linear_sum_assignment(-Ca)
    assert (r == np.arange(len(Ca))).all()
    mc = Ca[r, c]
    out['dcs']['all'] = float(mc.mean())
    out['dcs']['frac_matched>0.7'] = float((mc > 0.7).mean())
    for L in range(1, len(PREF) + 1):
        out['dcs'][f'L{L}'] = float(mc[lv == L].mean())
    out['hungarian_s'] = round(time.time() - t0, 1)
    sg = torch.from_numpy(np.sign(Cs[r, c]).astype(np.float32))
    sg[sg == 0] = 1
    ZBa = ZB[:, torch.from_numpy(c)] * sg
    sa, sb = ZA != 0, ZBa != 0
    inter = (sa & sb).sum(1).double()
    uni = (sa | sb).sum(1).double()
    iou = torch.where(uni > 0, inter / uni.clamp_min(1), torch.ones_like(uni))
    perm = torch.from_numpy(rng.permutation(len(ZA)))
    l2 = (ZA - ZBa).norm(dim=1).double().mean() / (ZA - ZBa[perm]).norm(dim=1).double().mean()
    out['code_iou'] = float(iou.mean())
    out['code_l2_norm'] = float(l2)
    out['l0_A'] = float(sa.sum(1).float().mean())
    out['l0_B'] = float(sb.sum(1).float().mean())
    return out


def cmd_stab(a):
    import torch
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', 8)))
    t0 = time.time()
    keys = a.keys.split(',')
    x = sample_tokens(a.dom)
    log(f'{a.dom}: {len(x):,} sample tokens ({time.time() - t0:.0f}s)')
    D = {k: Dict(a.dom, k) for k in keys}
    Z, rip = {}, {}
    for k, d in D.items():
        Z[k] = torch.cat([d.encode(x[b0:b0 + 8192]) for b0 in range(0, len(x), 8192)])
        rip[k] = arip(d, x[:20_000])
        log(f'{k}: L0 {float((Z[k] != 0).sum(1).float().mean()):.2f}, aRIP R_S {rip[k][0]:.4f} ({time.time() - t0:.0f}s)')
    rng = np.random.default_rng(TOK_RNG)
    pairs = {}
    for ka, kb in combinations(keys, 2):
        pairs[f'{ka}|{kb}'] = pair_metrics(D[ka], D[kb], Z[ka], Z[kb], rng)
        p = pairs[f'{ka}|{kb}']
        log(f'{ka} vs {kb}: DCS {p["dcs"]["all"]:.4f}, max-cos signed median {p["common_signed"]["all"]["median"]:.4f}, '
            f'code IoU {p["code_iou"]:.4f} ({time.time() - t0:.0f}s)')
    res = {'dom': a.dom, 'keys': keys, 'tokens': len(x), 'token_rng': TOK_RNG, 'arip': {k: {'mean': v[0], 'se': v[1]} for k, v in rip.items()},
           'l0_sample': {k: float((Z[k] != 0).sum(1).float().mean()) for k in keys}, 'pairs': pairs}
    STAB.mkdir(parents=True, exist_ok=True)
    (STAB / f'{a.dom}_{a.tag}.json').write_text(json.dumps(res, indent=1))
    log(f'stab {a.dom} {a.tag} done ({time.time() - t0:.0f}s)')


# ---------------------------------------------------------------------------------------------- behaviour-neuron matching
def mice_refs():
    """accepted v2.9-scored k = 16 PREDk dictionaries and their sgap picks."""
    S = json.loads((OUT29 / 'summary.json').read_text())
    refs = []
    for k in BASE:
        if S['criteria'][k]['accepted']:
            pk = json.loads((OUT29 / 'mice' / 'dicts' / f'{k}.json').read_text())['picks']['sgap']
            refs += [(k, int(pk['nose_nose']), 'nose_nose'), (k, int(pk['nt']), 'nt')]
    return refs


def decoders(dom, keys):
    import torch
    out = {}
    for k in keys:
        ck = torch.load(ckpt_path(dom, k), map_location='cpu', weights_only=False)
        W = ck['state_dict']['W_dec'].float()
        out[k] = W / W.norm(dim=1, keepdim=True)
    return out


def cmd_match(a):
    """mice: statistics of the needed neurons of dictionary K (decoder matches of every reference neuron + K's own sgap picks)
    with the v2.9 kernels (P(on) readout, raw tie-break; SG = annotator SG pools, held-out = the 12 other pools)."""
    import v28_audit_neurons as A
    import pandas as pd
    C = A.C
    t0 = time.time()
    key = a.key
    refs = mice_refs()
    W = decoders('mice', sorted(set(BASE)))
    own = json.loads((OUT29 / 'mice' / 'dicts' / f'{key}.json').read_text())['picks']['sgap']
    need = {}
    for (ka, j, b) in refs:
        c = (W[ka][j:j + 1] @ W[key].T).numpy()[0]
        jb = int(c.argmax())
        need.setdefault(jb, []).append({'ref': f'{ka}#{j}|{b}', 'cos': float(c[jb]), 'abs_best': int(np.abs(c).argmax()),
                                        'abs_cos': float(np.abs(c).max()), 'second_cos': float(np.sort(c)[-2])})
    if own:
        for b in ('nose_nose', 'nt'):
            need.setdefault(int(own[b]), []).append({'own_pick': b})
    cols = sorted(need)
    F, _ = C.mice_table()
    n = len(F)
    pr, pp = BEE / 'v2_9' / 'mice' / 'cache' / f'{key}_raw.npy', BEE / 'v2_9' / 'mice' / 'cache' / f'{key}_pon.npy'
    Rm, Xm = np.load(pr, mmap_mode='r'), np.load(pp, mmap_mode='r')
    assert len(Rm) == n == len(Xm)
    R = np.empty((n, len(cols)), np.float16)
    X = np.empty((n, len(cols)), np.float32)
    for c0 in range(0, n, 50_000):
        R[c0:c0 + 50_000] = Rm[c0:c0 + 50_000][:, cols]
        X[c0:c0 + 50_000] = Xm[c0:c0 + 50_000][:, cols]
    log(f'{key}: {len(cols)} columns read ({time.time() - t0:.0f}s)')
    sg, non = F.sg.values, F.nonsg.values
    cls = F.cls.values
    Y = {b: F[f'y_{b}'].values for b in C.BEH}
    cats, names = [], []
    for nm, m in (('sg', sg), ('non', non)):
        for b in C.BEH:
            cats.append(np.where(m, np.where(Y[b], 2, 1), 0)); names.append(f'{nm}|{b}')
        ex = m & ((cls == 1) | (cls == 2))
        cats.append(np.where(ex, np.where(cls == 1, 2, 1), 0)); names.append(f'{nm}|disc')
    cats = np.ascontiguousarray(np.stack(cats, 1).astype(np.int8))
    Aa, P = A.block_stats(X, R, cats)
    rr = np.flatnonzero(non)
    out = {}
    for i, j in enumerate(cols):
        raw = np.asarray(R[:, i], np.float32)
        d = {'neuron': j, 'level': int(levels_of(4096)[j]), 'fire_raw_all': float((raw > 0).mean()), 'eligible': bool((X[:, i] > 0).mean() >= C.ELIG),
             'why': need[j]}
        for q, nm in enumerate(names):
            d[f'auc|{nm}'] = float(Aa[q, i])
            if not nm.endswith('disc'):
                d[f'ap|{nm}'] = float(P[q, i])
        for b in C.BEH:
            _, h, p = A.topk_video(F.obs.values[rr], Y[b][rr], F[f'v_{b}'].values[rr], raw[rr], 3)
            d[f'top3|non|{b}'] = A.topk_point(h, p, 3)
        out[str(j)] = d
    res = {'key': key, 'own_sgap': own, 'refs': [f'{ka}#{j}|{b}' for ka, j, b in refs], 'neurons': out}
    STAB.mkdir(parents=True, exist_ok=True)
    (STAB / f'match_mice_{key}.json').write_text(json.dumps(res, indent=1))
    log(f'{key}: done ({time.time() - t0:.0f}s)')


# ---------------------------------------------------------------------------------------------- combine
def ants_refs():
    S = json.loads((OUT29 / 'summary.json').read_text())
    refs = []
    for k in BASE:
        if S['ants_accepted'][k]:
            d = json.loads((OUT29 / 'ants' / 'dicts' / f'{k}.json').read_text())['dirs']
            for dn in ('A2B', 'B2A'):
                refs.append((k, int(d[dn]['pick']), dn))
    return refs


def stab_table(st, keys, lab):
    P = st['pairs']
    pk = [f'{a}|{b}' for a, b in combinations(keys, 2) if f'{a}|{b}' in P]
    rows = []

    def agg(f):
        v = np.array([f(P[p]) for p in pk])
        return f'{np.median(v):.3f} [{v.min():.3f}, {v.max():.3f}]'
    rows.append(f'| {lab} | {len(pk)} | {agg(lambda p: p["dcs"]["all"])} | {agg(lambda p: p["code_iou"])} | {agg(lambda p: p["code_l2_norm"])} | '
                f'{agg(lambda p: p["common_signed"]["all"]["mean"])} | {agg(lambda p: p["common_signed"]["all"]["median"])} | '
                f'{agg(lambda p: p["common_signed"]["all"]["frac>0.7"])} | {agg(lambda p: p["common_signed"]["all"]["frac>0.9"])} | '
                f'{agg(lambda p: p["common_abs"]["all"]["median"])} |')
    lv = []
    for L in range(1, len(PREF) + 1):
        lv.append(f'| {lab} | L{L} | {agg(lambda p: p["dcs"][f"L{L}"])} | {agg(lambda p: p["common_signed"][f"L{L}"]["mean"])} | '
                  f'{agg(lambda p: p["common_signed"][f"L{L}"]["median"])} | {agg(lambda p: p["common_signed"][f"L{L}"]["frac>0.7"])} | '
                  f'{agg(lambda p: p["common_signed"][f"L{L}"]["frac>0.9"])} | {agg(lambda p: p["common_signed"][f"L{L}"]["best_match_same_level"])} |')
    return rows, lv


def cmd_combine(a):
    md = ['# ECI v2.11 baseline: seed stability of the existing k = 16 PRED-contact dictionaries (no training)', '',
          'Pairs: all seed pairs within the set named in the first column. Cells: median [min, max] over pairs.',
          'DCS = Hungarian-matched mean |cosine| (iSAE paper); code IoU / normalised l2 = paper code metrics after that matching, '
          f'{NTOK:,} sample tokens, deployed threshold codes; max-cos = per atom of A the best signed cosine to any atom of B.', '']
    res = {}
    hdr = ('| set | pairs | DCS | code IoU | code l2 (norm.) | max-cos mean | max-cos median | frac max-cos > 0.7 | frac > 0.9 | max-abs-cos median |\n'
           '|---|---|---|---|---|---|---|---|---|---|')
    lhdr = ('| set | level | DCS | max-cos mean | max-cos median | frac > 0.7 | frac > 0.9 | best match in same level |\n|---|---|---|---|---|---|---|---|')
    for dom in ('mice', 'ants'):
        st = json.loads((STAB / f'{dom}_baseline.json').read_text())
        res[dom] = st
        md += [f'## {dom}', '', hdr]
        lvs = []
        for keys, lab in ((BASE[:6], 'v2.9 s2901-2906 (15 pairs)'), (BASE, 'all 9 (v2.9 + v2.7)')):
            r, l = stab_table(st, keys, lab)
            md += r
            lvs += l
        md += ['', lhdr] + lvs + ['', 'aRIP R_S (mean over 20,000 tokens; lower = better conditioned): ' +
                                   ', '.join(f'{k} {v["mean"]:.4f}' for k, v in st['arip'].items()), '']
    # mice behaviour-neuron matching
    refs = mice_refs()
    M = {k: json.loads((STAB / f'match_mice_{k}.json').read_text()) for k in BASE}
    S9 = json.loads((OUT29 / 'summary.json').read_text())
    rows = []
    md += ['## mice: decoder matches of the accepted behaviour neurons', '',
           'For each accepted neuron (row group) and every other k = 16 dictionary: best signed-cosine decoder match, its '
           'statistics in that dictionary (SG = selection pools, AP on the P(on) readout; held-out = the 12 other pools, '
           'precision@top3/video on the raw code), and that dictionary\'s own sgap pick for the same behaviour. '
           'Chance AP held-out: nose-nose 0.0157, nose-tail 0.0085 (prevalence).', '',
           '| reference | dictionary (accepted?) | match # (level) | cos | 2nd best cos | fires on | eligible | SG disc AUROC | SG AP | held-out AUROC | held-out AP | held-out precision@top3/video | own sgap pick # | own pick SG AP | own pick held-out AP |',
           '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for (ka, j, b) in refs:
        bn = 'nose-nose' if b == 'nose_nose' else 'nose-tail'
        for kb in BASE:
            mm = M[kb]['neurons']
            hit = [(jj, w) for jj, d in mm.items() for w in d['why'] if w.get('ref') == f'{ka}#{j}|{b}']
            assert len(hit) == 1, (ka, j, b, kb, hit)
            jj, w = hit[0]
            d = mm[jj]
            own = M[kb]['own_sgap']
            op = mm[str(own[b])] if own else None
            row = {'ref': f'{ka}#{j}', 'beh': b, 'dict': kb, 'accepted': S9['criteria'][kb]['accepted'], 'match': int(jj), 'level': d['level'],
                   'cos': w['cos'], 'second_cos': w['second_cos'], 'fire': d['fire_raw_all'], 'eligible': d['eligible'],
                   'sg_disc': d['auc|sg|disc'], 'sg_ap': d[f'ap|sg|{b}'], 'ho_auc': d[f'auc|non|{b}'], 'ho_ap': d[f'ap|non|{b}'],
                   'ho_top3': d[f'top3|non|{b}'], 'own_pick': int(own[b]) if own else None,
                   'own_sg_ap': op[f'ap|sg|{b}'] if op else None, 'own_ho_ap': op[f'ap|non|{b}'] if op else None,
                   'match_is_own_pick': bool(own) and int(own[b]) == int(jj)}
            rows.append(row)
            f = lambda v: '-' if v is None else f'{v:.3f}'  # noqa: E731
            md.append(f"| {bn} {ka} #{j} | {kb} ({'yes' if row['accepted'] else 'no'}) | #{jj} (L{d['level']}) | {w['cos']:.3f} | {w['second_cos']:.3f} | "
                      f"{100 * d['fire_raw_all']:.2f}% | {'yes' if d['eligible'] else 'no'} | {d['auc|sg|disc']:.3f} | {row['sg_ap']:.3f} | "
                      f"{row['ho_auc']:.3f} | {row['ho_ap']:.3f} | {row['ho_top3']:.3f} | {'#' + str(row['own_pick']) if own else 'no pair'}"
                      f"{' (= match)' if row['match_is_own_pick'] else ''} | {f(row['own_sg_ap'])} | {f(row['own_ho_ap'])} |")
    # identity: the reference neuron in its own dictionary reproduces the stored v2.9 numbers
    ident = []
    for (ka, j, b) in refs:
        d = M[ka]['neurons'][str(j)]
        st9 = json.loads((OUT29 / 'mice' / 'dicts' / f'{ka}.json').read_text())['neurons'][f'{j}|{b}']
        ident.append({'ref': f'{ka}#{j}|{b}', 'd_sg_ap': abs(d[f'ap|sg|{b}'] - st9['sg|ap']), 'd_ho_ap': abs(d[f'ap|non|{b}'] - st9['non|ap']),
                      'd_ho_auc': abs(d[f'auc|non|{b}'] - st9['non|auc']), 'd_top3': abs(d[f'top3|non|{b}'] - st9['non|top3'])})
    md += ['', 'Identity check (reference neuron in its own dictionary vs the stored v2.9 dict json): max abs differences ' +
           json.dumps({k: max(r[k] for r in ident) for k in ('d_sg_ap', 'd_ho_ap', 'd_ho_auc', 'd_top3')}), '']
    # ants
    import v28_audit_neurons as A
    AD = A.AN.DIRS
    W = decoders('ants', BASE)
    Sa = {k: pickle.load(open(OUT29 / 'ants' / 'work' / f'ants_{k}.pkl', 'rb')) for k in BASE}
    arows = []
    md += ['## ants: decoder matches of the grooming-to-focal (any) picks of the accepted dictionaries', '',
           '| reference (direction) | dictionary (ants-accepted?) | match # (level) | cos | eligible | selection-half AUROC | held-out-half AUROC | own pick # | own pick held-out AUROC |',
           '|---|---|---|---|---|---|---|---|---|']
    for (ka, j, dn) in ants_refs():
        s_, e_ = AD[dn]
        for kb in BASE:
            c = (W[ka][j:j + 1] @ W[kb].T).numpy()[0]
            jb = int(c.argmax())
            S = Sa[kb]['stats']
            own = Sa[kb]['dirs'][dn]['pick']
            r = {'ref': f'{ka}#{j}', 'dir': dn, 'dict': kb, 'accepted': S9['ants_accepted'][kb], 'match': jb, 'cos': float(c[jb]),
                 'eligible': bool(Sa[kb]['eligible'][jb]), 'sel_auc': float(S[f'auc|{s_}|groom_any'][jb]), 'ho_auc': float(S[f'auc|{e_}|groom_any'][jb]),
                 'own_pick': int(own), 'own_ho_auc': float(S[f'auc|{e_}|groom_any'][own])}
            arows.append(r)
            md.append(f"| {ka} #{j} ({dn}) | {kb} ({'yes' if r['accepted'] else 'no'}) | #{jb} (L{int(levels_of(4096)[jb])}) | {r['cos']:.3f} | "
                      f"{'yes' if r['eligible'] else 'no'} | {r['sel_auc']:.3f} | {r['ho_auc']:.3f} | #{own}{' (= match)' if own == jb else ''} | {r['own_ho_auc']:.3f} |")
    (STAB / 'baseline.md').write_text('\n'.join(md) + '\n')
    (STAB / 'baseline.json').write_text(json.dumps({'mice_rows': rows, 'ants_rows': arows, 'identity': ident,
                                                     'stab': {d: {k: v for k, v in res[d].items() if k != 'pairs'} for d in res}}, indent=1))
    log('combine done')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('step', choices=('stab', 'match', 'combine'))
    p.add_argument('--dom', default='mice')
    p.add_argument('--keys', default=','.join(BASE))
    p.add_argument('--key', default='')
    p.add_argument('--tag', default='baseline')
    a = p.parse_args()
    {'stab': cmd_stab, 'match': cmd_match, 'combine': cmd_combine}[a.step](a)
