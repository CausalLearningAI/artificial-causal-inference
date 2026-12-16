"""
ECI v2.17 scoring (pre-registration scripts/eci/v2/v217_prereg.md): Task 1 precision at the top-K events on ALL held-out
frames, Task 3 nose-tail readout fix (contact-local / conjunction, SG selection, held-out test vs v1 #414), event lists
for the Task-2 failure sheets. Inputs: eci_codes/v2_17/videos/<obs>.npz (v217_encode.py), eci_codes/v2_12s/first512.
-> results/vision/eci_v217/{report.json, tables.md, events.json}
usage (Slurm): scripts/eci/v2/v217_score.sh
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
import v217_encode as E  # noqa: E402

OUT = VC.REPO / 'results/vision/eci_v217'
SG_A = ['het_ash1l_f_3', 'het_ash1l_m_2', 'het_kdm6b_f_1', 'het_kdm6b_m_3', 'het_kmt5b_f_2', 'wt_kmt5b_f_1']
SG_B = ['het_ash1l_m_1', 'het_ash1l_m_3', 'het_kdm6b_m_2', 'het_kmt5b_f_1', 'wt_ash1l_f_1']
BEH = ('nose_nose', 'nt')
NAME = {'nose_nose': 'nose-nose', 'nt': 'nose-tail'}
KS = (8, 24, 50, 100, 200)
NMS = 10
TAU = 5
GATE = 0.55
ELIG = 0.002
NCAND = 16
NBOOT, RNG = 2000, 20261217
NNFIX = {'V_s1001': 222}
log = VC.log


# ---------------------------------------------------------------------------------------------- data
class Data:
    def __init__(self, local):
        F = VC.eval_table()
        self.n = len(F)
        obs = F.obs.values.astype(str)
        self.obs, self.k = obs, F.k.values.astype(np.int64)
        self.fi = F.fi.values.astype(np.int64)
        self.sg, self.ho = F.sg.values.astype(bool), F.nonsg.values.astype(bool)
        self.pool = np.array([o.rsplit('_', 2)[0] for o in obs])
        self.Y = {b: F[f'y_{b}'].values.astype(bool) & F[f'v_{b}'].values.astype(bool) for b in BEH}
        self.st = np.r_[np.flatnonzero(np.r_[True, obs[1:] != obs[:-1]]), self.n].astype(np.int64)
        self.vobs = obs[self.st[:-1]]
        self.vpool = self.pool[self.st[:-1]]
        self.vsg, self.vho = self.sg[self.st[:-1]], self.ho[self.st[:-1]]
        self.fv = np.repeat(np.arange(len(self.vobs)), np.diff(self.st))
        pv = {p: self.Y['nt'][self.pool == p].mean() for p in set(self.pool)}
        self.vntok = np.array([pv[p] >= VC.NT_MIN for p in self.vpool])
        # +-TAU dilated labels (within video)
        self.Hd = {}
        for b in BEH:
            c = np.r_[0, np.cumsum(self.Y[b])]
            i = np.arange(self.n)
            lo = np.maximum(self.st[self.fv], i - TAU)
            hi = np.minimum(self.st[self.fv + 1] - 1, i + TAU)
            self.Hd[b] = (c[hi + 1] - c[lo]) > 0
        self.one = self.Y['nose_nose'] ^ self.Y['nt']
        self.vids = list(self.vobs[self.vsg | self.vho])
        self.stage(local)

    def stage(self, local):
        src = E.B17 / 'videos'
        dst = Path(local) / 'videos'
        dst.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        miss = [o for o in self.vids if not (src / f'{o}.npz').exists()]
        assert not miss, f'missing encoded videos: {miss}'
        with ThreadPoolExecutor(16) as ex:
            list(ex.map(lambda o: shutil.copy(src / f'{o}.npz', dst / f'{o}.npz'), self.vids))
        log(f'staged {len(self.vids)} video npz ({time.time() - t0:.0f}s)')
        self.vdir = dst
        geo = {c: np.zeros(self.n, np.int32) for c in ('n_fg', 'nc_C12', 'nc_C13', 'npair')}
        ident = {}
        for o in self.vids:
            z = np.load(dst / f'{o}.npz')
            r = z['rows']
            for c in geo:
                geo[c][r] = z[c]
            ident[o] = json.loads(str(z['identity']))
        self.geo, self.identity = geo, ident

    def readout(self, key, r):
        """(n, P) float32; rows outside the 138 videos = 0. r in WC / C12 / C13."""
        if r == 'WC' and (VC.FIRST512 / f'{key}.npy').exists():
            return np.asarray(np.load(VC.FIRST512 / f'{key}.npy', mmap_mode='r')[:, :VC.P], np.float32)
        X = np.zeros((self.n, VC.P), np.float32)
        for o in self.vids:
            z = np.load(self.vdir / f'{o}.npz')
            X[z['rows']] = z[f'{key}|{r}']
        return X

    def pairs(self, key, cols):
        """-> global row per pair, A (np, len(cols)), B."""
        fr, A, B = [], [], []
        for o in self.vids:
            z = np.load(self.vdir / f'{o}.npz')
            fr.append(z['rows'][z['pair_frame']])
            A.append(z[f'{key}|PA'][:, cols].astype(np.float32))
            B.append(z[f'{key}|PB'][:, cols].astype(np.float32))
        fr = np.concatenate(fr)
        o_ = np.argsort(fr, kind='stable')
        return fr[o_], np.concatenate(A)[o_], np.concatenate(B)[o_]


def r1(D, X):
    return VC.r1(X, D.st)


# ---------------------------------------------------------------------------------------------- fold statistics
def folds(D):
    isA, isB = np.isin(D.vpool, SG_A), np.isin(D.vpool, SG_B)
    return {'A2B': (isA, isB), 'B2A': (isB, isA), 'SG2HO': (D.vsg, D.vho)}


def stats(D, X, fsel_v, beh=BEH, rc=None):
    """X (n, w) float32; selection videos fsel_v -> per behaviour: thr, sel rate, sel F1, sel disc, per-video counts."""
    rows = np.flatnonzero(fsel_v[D.fv])
    o = {'elig': (X[rows] > 0).mean(0) >= ELIG}
    one = rows[D.one[rows]]
    d = VC.auroc_cols(X[one], D.Y['nose_nose'][one])
    o['disc_nose_nose'], o['disc_nt'] = d, 1 - d
    for b in beh:
        prev = float(D.Y[b][rows].mean())
        thr = VC.rate_thr(X[rows], prev)
        Bm = np.ascontiguousarray((X >= thr[None]).T)
        o[f'thr_{b}'] = thr
        o[f'rate_{b}'] = Bm[:, rows].mean(1)
        o[f'prev_{b}'] = prev
        cnt = rc(Bm, D.Y[b], D.st, TAU)                      # (w, nv, 4)
        o[f'cnt_{b}'] = cnt
        sm = fsel_v & (D.vntok if b == 'nt' else True)
        o[f'self1_{b}'] = VC.f1_of(cnt[:, sm].sum(1))[0]
        del Bm
    return o


def admissible(o, b, gate=GATE):
    pv = o[f'prev_{b}']
    r = o[f'rate_{b}']
    return o['elig'] & (r >= VC.RATE_LO * pv) & (r <= VC.RATE_HI * pv) & (o[f'disc_{b}'] > gate)


def pool_counts(D, cnt_v, test_v, pools):
    """per-video counts (nv, 4) -> (len(pools), 4) on the test videos."""
    return np.stack([cnt_v[test_v & (D.vpool == p)].sum(0) for p in pools])


# ---------------------------------------------------------------------------------------------- Task 1
def top_events(D, s, cand, K=max(KS)):
    rows = np.flatnonzero(cand & (s > 0))
    order = rows[np.lexsort((rows, -s[rows].astype(np.float64)))]
    taken = {}
    ev = []
    for r in order:
        v = D.fv[r]
        lst = taken.setdefault(v, [])
        if any(abs(r - q) <= NMS for q in lst):
            continue
        lst.append(r)
        ev.append(int(r))
        if len(ev) == K:
            break
    return np.array(ev, np.int64)


def precision_table(D, s, b, rng_idx, pools):
    cand = D.ho
    ev = top_events(D, s, cand)
    base = float(D.Hd[b][cand].mean())
    out = {'base_rate': base, 'n_frames': int(cand.sum()), 'K': {}}
    for K in KS:
        e = ev[:K]
        hit = D.Hd[b][e]
        ep = np.array([pools.index(p) for p in D.pool[e]])
        H = np.bincount(ep, hit, len(pools))
        N = np.bincount(ep, None, len(pools))
        hb, nb = H[rng_idx].sum(1), N[rng_idx].sum(1)
        draws = np.divide(hb, nb, out=np.full(len(hb), np.nan), where=nb > 0)
        nn_, nt_ = D.Hd['nose_nose'][e], D.Hd['nt'][e]
        con = D.geo['nc_C12'][e] > 0
        out['K'][K] = {'n': int(len(e)), 'precision': float(hit.mean()) if len(e) else float('nan'),
                       'ci': [float(np.nanquantile(draws, 0.025)), float(np.nanquantile(draws, 0.975))],
                       'share_nose_nose': float(nn_.mean()), 'share_nt_only': float((nt_ & ~nn_).mean()),
                       'share_other_contact': float((~nn_ & ~nt_ & con).mean()),
                       'share_no_contact': float((~nn_ & ~nt_ & ~con).mean()),
                       'n_videos': int(len(set(D.fv[e])))}
    return out, ev


# ---------------------------------------------------------------------------------------------- main
def main():
    local = Path(os.environ['LOCAL_DIR'])
    t0 = time.time()
    D = Data(local)
    rc = VC._numba()
    FO = folds(D)
    pools_ho = sorted(set(D.vpool[D.vho]))
    rng = np.random.default_rng(RNG)
    bidx_ho = rng.integers(0, len(pools_ho), (NBOOT, len(pools_ho)))
    half = {f: sorted(set(D.vpool[FO[f][1]])) for f in ('A2B', 'B2A')}
    bidx_half = {f: rng.integers(0, len(half[f]), (NBOOT, len(half[f]))) for f in half}
    rep = {'frames': {'eval_table': D.n, 'held_out_frames': int(D.ho.sum()), 'held_out_videos': int(D.vho.sum()),
                      'sg_frames': int(D.sg.sum()), 'sg_videos': int(D.vsg.sum()),
                      'excluded_frames_unknown_annotator': int((~D.sg & ~D.ho).sum())},
           'identity': D.identity}
    bad = {o: v for o, v in D.identity.items() for k, x in v.items() if isinstance(x, dict) and x['n_diff_gt_1e-2'] > 0}
    rep['identity_videos_with_diff'] = len(bad)
    log(f'frames {rep["frames"]}; identity videos with any diff > 1e-2: {len(bad)}')

    def heldout_f1(cnt_v, test_v, pools, bidx):
        pc = pool_counts(D, cnt_v, test_v, pools)
        return VC.f1_of(pc.sum(0)), VC.f1_of(pc[bidx].sum(1))[0]

    # ---- v1 #414 / #164 comparators (WC raw), per fold
    X1 = D.readout('v1_s0', 'WC')
    v1 = {}
    for f, (sv, tv) in FO.items():
        o = stats(D, X1[:, [164, 414]], sv, rc=rc)
        v1[f] = {'nose_nose': o['cnt_nose_nose'][0], 'nt': o['cnt_nt'][1]}
    # ---- Task 3 per dictionary
    T3 = {}
    picks_scores = {}
    for key in E.KEYS:
        tk = time.time()
        RO = {}
        for r in ('WC', 'C12', 'C13'):
            Xr = D.readout(key, r)
            RO[(r, 'raw')] = Xr
            RO[(r, 'R1')] = r1(D, Xr)
        q = np.quantile(RO[('WC', 'raw')][D.sg], 0.999, axis=0).astype(np.float32)
        q = np.where(q > 0, q, 1.0).astype(np.float32)
        T3[key] = {}
        for f, (sv, tv) in FO.items():
            ST = {s: stats(D, RO[s], sv, rc=rc) for s in RO}
            # nose-nose neuron of the dictionary (distinctness)
            if key in NNFIX:
                jnn, nn_set = NNFIX[key], ('WC', 'raw')
            else:
                best = None
                for s in (('WC', 'raw'), ('C12', 'raw'), ('C13', 'raw')):
                    o = ST[s]
                    pv = o['prev_nose_nose']
                    ok = o['elig'] & (o['rate_nose_nose'] >= VC.RATE_LO * pv) & (o['rate_nose_nose'] <= VC.RATE_HI * pv)
                    if ok.any():
                        j = int(np.flatnonzero(ok)[np.argmax(o['self1_nose_nose'][ok])])
                        if best is None or o['self1_nose_nose'][j] > best[0]:
                            best = (float(o['self1_nose_nose'][j]), j, s)
                jnn, nn_set = best[1], best[2]
            # conjunction candidates
            o13 = ST[('C13', 'raw')]
            el = o13['elig'].copy()
            el[jnn] = False
            Tc = np.flatnonzero(el)[np.argsort(-o13['self1_nt'][el], kind='stable')][:NCAND]
            el2 = o13['elig']
            Hc = np.flatnonzero(el2)[np.argsort(-o13['self1_nose_nose'][el2], kind='stable')][:NCAND]
            cols = np.unique(np.r_[Tc, Hc])
            fr, PA, PB = D.pairs(key, cols)
            ci = {c: i for i, c in enumerate(cols)}
            PA /= q[cols][None]
            PB /= q[cols][None]
            prs = [(t, h) for t in Tc for h in Hc if t != h]
            ust, inv = np.unique(fr, return_index=True)
            CJ = np.zeros((D.n, len(prs)), np.float32)
            for i, (t, h) in enumerate(prs):
                v = np.maximum(np.minimum(PA[:, ci[t]], PB[:, ci[h]]), np.minimum(PB[:, ci[t]], PA[:, ci[h]]))
                CJ[ust, i] = np.maximum.reduceat(v, inv)
            RC = {('CJ', 'raw'): CJ, ('CJ', 'R1'): r1(D, CJ)}
            for s in RC:
                ST[s] = stats(D, RC[s], sv, beh=('nt',), rc=rc)
            # nose-tail pick
            best = None
            for s, o in ST.items():
                adm = admissible(o, 'nt')
                if s[0] == 'CJ':
                    names = [f'CJ({t},{h})' for t, h in prs]
                    uses_nn = np.array([t == jnn for t, h in prs])
                else:
                    names = [f'#{j}' for j in range(VC.P)]
                    uses_nn = np.arange(VC.P) == jnn
                adm = adm & ~uses_nn
                if adm.any():
                    j = int(np.flatnonzero(adm)[np.argmax(o['self1_nt'][adm])])
                    if best is None or o['self1_nt'][j] > best['sel_f1']:
                        best = {'setting': s, 'j': j, 'name': names[j], 'sel_f1': float(o['self1_nt'][j]),
                                'sel_disc': float(o['disc_nt'][j]),
                                'pair': [int(prs[j][0]), int(prs[j][1])] if s[0] == 'CJ' else None}
            ent = {'nn_neuron': int(jnn), 'nn_setting': '/'.join(nn_set), 'nt_pick': None}
            onn = ST[nn_set]
            ent['nn_sel_f1'] = float(onn['self1_nose_nose'][jnn])
            if f == 'SG2HO':
                (f1n, rn, pn), dn = heldout_f1(onn['cnt_nose_nose'][jnn], tv, pools_ho, bidx_ho)
                ent['nn_ho'] = {'f1': float(f1n), 'rec': float(rn), 'pre': float(pn), 'draws': dn}
            if best:
                o = ST[best['setting']]
                cnt = o['cnt_nt'][best['j']]
                if f == 'SG2HO':
                    (f1, rcl, pre), dr = heldout_f1(cnt, tv, pools_ho, bidx_ho)
                    (g1, _, _), dv = heldout_f1(v1[f]['nt'], tv, pools_ho, bidx_ho)
                    best.update({'ho_f1': float(f1), 'ho_rec': float(rcl), 'ho_pre': float(pre), 'v1_f1': float(g1),
                                 'diff': float(f1 - g1), 'diff_ci': [float(np.quantile(dr - dv, 0.025)),
                                                                    float(np.quantile(dr - dv, 0.975))],
                                 'ho_disc': float(VC.auroc_cols((RC if best['setting'][0] == 'CJ' else RO)[best['setting']]
                                                                [np.flatnonzero(D.one & D.ho)][:, [best['j']]],
                                                                D.Y['nt'][D.one & D.ho])[0])})
                    # score column for Task 1
                    src = RC if best['setting'][0] == 'CJ' else RO
                    picks_scores[f'{key}|nt'] = (src[best['setting']][:, best['j']].copy(), best)
                else:
                    pc = pool_counts(D, cnt, tv, half[f])
                    pv1 = pool_counts(D, v1[f]['nt'], tv, half[f])
                    best.update({'test_f1': float(VC.f1_of(pc.sum(0))[0]), 'v1_f1': float(VC.f1_of(pv1.sum(0))[0]),
                                 'pc': pc, 'pv1': pv1})
                best['setting'] = '/'.join(best['setting'])
                ent['nt_pick'] = best
            T3[key][f] = ent
            log(f'{key} {f}: nn #{jnn} ({"/".join(nn_set)}), nt pick {best and (best["setting"], best["name"], round(best["sel_f1"], 3))}')
            del CJ, RC, PA, PB
        if 'V_s1001' == key:
            picks_scores['V_s1001|nn222'] = (RO[('WC', 'raw')][:, 222].copy(), None)
            picks_scores['V_s1001|nt453'] = (RO[('WC', 'raw')][:, 453].copy(), None)
        if key == 'PREDk32_s2903':
            picks_scores['PREDk32_s2903|nn387'] = (RO[('C13', 'R1')][:, 387].copy(), None)
            picks_scores['PREDk32_s2903|nt405'] = (RO[('C13', 'R1')][:, 405].copy(), None)
        del RO
        log(f'  {key} done ({time.time() - tk:.0f}s)')
    # cross-fit means vs v1
    cf = {}
    for key in E.KEYS:
        ents = [T3[key][f]['nt_pick'] for f in ('A2B', 'B2A')]
        if any(e is None for e in ents):
            cf[key] = None
            continue
        pt = np.mean([e['test_f1'] for e in ents])
        pv = np.mean([e['v1_f1'] for e in ents])
        dr = np.mean([VC.f1_of(e['pc'][bidx_half[f]].sum(1))[0] - VC.f1_of(e['pv1'][bidx_half[f]].sum(1))[0]
                      for e, f in zip(ents, ('A2B', 'B2A'))], 0)
        cf[key] = {'test_f1': float(pt), 'v1_f1': float(pv), 'diff': float(pt - pv),
                   'diff_ci': [float(np.quantile(dr, 0.025)), float(np.quantile(dr, 0.975))],
                   'picks': [f'{e["setting"]} {e["name"]}' for e in ents]}
        for e in ents:
            e.pop('pc'), e.pop('pv1')
    # nose-nose non-inferiority vs #222 per dictionary (held-out)
    d222 = T3['V_s1001']['SG2HO']['nn_ho']
    for key in E.KEYS:
        e = T3[key]['SG2HO']
        dd = e['nn_ho']['draws'] - d222['draws']
        e['nn_vs_222'] = {'diff': e['nn_ho']['f1'] - d222['f1'], 'ci': [float(np.quantile(dd, 0.025)), float(np.quantile(dd, 0.975))]}
    for key in E.KEYS:
        e = T3[key]['SG2HO']
        e['nn_ho'] = {k: v for k, v in e['nn_ho'].items() if k != 'draws'}
    # ---- Task 1
    v1s = {'v1_s0|nn164': X1[:, 164].copy(), 'v1_s0|nt414': X1[:, 414].copy()}
    del X1
    T1, EV = {}, {}
    specs = [('V_s1001|nn222', 'nose_nose'), ('V_s1001|nt453', 'nt'), ('v1_s0|nn164', 'nose_nose'), ('v1_s0|nt414', 'nt'),
             ('PREDk32_s2903|nn387', 'nose_nose'), ('PREDk32_s2903|nt405', 'nt')] + \
        [(f'{k}|nt', 'nt') for k in E.KEYS if f'{k}|nt' in picks_scores]
    for nm, b in specs:
        s = v1s[nm] if nm in v1s else picks_scores[nm][0]
        tab, ev = precision_table(D, s, b, bidx_ho, pools_ho)
        tab['behaviour'] = b
        if nm in picks_scores and picks_scores[nm][1]:
            p = picks_scores[nm][1]
            tab['readout'] = f'{p["setting"]} {p["name"]}'
        T1[nm] = tab
        EV[nm] = [{'rank': i + 1, 'row': int(r), 'obs': str(D.obs[r]), 'fi': int(D.fi[r]), 'k': int(D.k[r]),
                   'score': float(s[r]), 'hit': bool(D.Hd[b][r]), 'nn_1s': bool(D.Hd['nose_nose'][r]),
                   'nt_1s': bool(D.Hd['nt'][r]), 'contact_C12': bool(D.geo['nc_C12'][r] > 0),
                   'near_3s': bool(near(D, r, b, 15))} for i, r in enumerate(ev[:50])]
        log(f'Task 1 {nm}: ' + ', '.join(f'P@{K} {tab["K"][K]["precision"]:.2f}' for K in KS) + f' (base {tab["base_rate"]:.3f})')
    rep.update({'task1': T1, 'task3': T3, 'task3_crossfit': cf})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'report.json').write_text(json.dumps(rep, indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)))
    (OUT / 'events.json').write_text(json.dumps(EV, indent=1))
    tables(rep)
    log(f'done ({time.time() - t0:.0f}s)')


def near(D, r, b, w):
    v = D.fv[r]
    a0, a1 = max(D.st[v], r - w), min(D.st[v + 1], r + w + 1)
    return D.Y[b][a0:a1].any()


def fmt_ci(c):
    return f'[{c[0]:+.3f}, {c[1]:+.3f}]'


def tables(rep):
    L = ['# v2.17 mice: all-frame alignment and nose-tail readout fix', '',
         'Pre-declared: scripts/eci/v2/v217_prereg.md. Generated by scripts/eci/v2/v217_score.py.', '']
    fr = rep['frames']
    L += [f'Frames: eval table {fr["eval_table"]:,} (all annotated frames of the 144 annotated videos, edge-excluded); '
          f'held-out = {fr["held_out_frames"]:,} frames of {fr["held_out_videos"]} non-SG videos (ALL their frames); '
          f'SG selection = {fr["sg_frames"]:,} frames of {fr["sg_videos"]} videos; excluded (annotator unknown) '
          f'{fr["excluded_frames_unknown_annotator"]:,}. Identity (WC recomputed from patch codes == stored codes): videos with '
          f'any entry differing by > 1e-2: {rep["identity_videos_with_diff"]}.', '',
          '## Task 1: precision at the top-K held-out events (event = local max, +-2 s suppression; hit = label within +-1 s)', '',
          '95% CI: 2,000 pool-bootstrap draws (12 held-out pools). Composition of the top 50: nose-nose / nose-tail only / other '
          'contact (C12) / no contact.', '',
          '| neuron | behaviour | base rate | P@8 | P@24 | P@50 [CI] | P@100 [CI] | P@200 [CI] | top-50: nn / nt / other contact / none | videos in top 50 |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for nm, t in rep['task1'].items():
        K = t['K']
        c = K[50]
        L.append(f'| {nm}{" " + t["readout"] if "readout" in t else ""} | {NAME[t["behaviour"]]} | {t["base_rate"]:.3f} | '
                 f'{K[8]["precision"]:.2f} | {K[24]["precision"]:.2f} | {K[50]["precision"]:.2f} [{K[50]["ci"][0]:.2f}, {K[50]["ci"][1]:.2f}] | '
                 f'{K[100]["precision"]:.2f} [{K[100]["ci"][0]:.2f}, {K[100]["ci"][1]:.2f}] | '
                 f'{K[200]["precision"]:.2f} [{K[200]["ci"][0]:.2f}, {K[200]["ci"][1]:.2f}] | '
                 f'{c["share_nose_nose"]:.2f} / {c["share_nt_only"]:.2f} / {c["share_other_contact"]:.2f} / {c["share_no_contact"]:.2f} | {c["n_videos"]} |')
    L += ['', '## Task 3: nose-tail readout fix (event F1 at +-1 s; v1 = #414 WC raw, threshold rate-matched on the same selection set)', '',
          '| dictionary | nose-nose neuron (setting) | SG2HO nose-tail pick | SG sel F1 | held-out F1 (R / P) | v1 F1 | diff [pool CI] | held-out disc | '
          'cross-fit test F1 / v1, diff [CI] (picks A2B ; B2A) | nose-nose held-out F1, vs #222 [CI] |', '|---|---|---|---|---|---|---|---|---|---|']
    for key, ff in rep['task3'].items():
        e = ff['SG2HO']
        p = e['nt_pick']
        cf = rep['task3_crossfit'].get(key)
        cfs = (f'{cf["test_f1"]:.3f} / {cf["v1_f1"]:.3f}, {cf["diff"]:+.3f} {fmt_ci(cf["diff_ci"])} ({" ; ".join(cf["picks"])})'
               if cf else 'no valid pick in a direction')
        nn = f'{e["nn_ho"]["f1"]:.3f}, {e["nn_vs_222"]["diff"]:+.3f} {fmt_ci(e["nn_vs_222"]["ci"])}'
        if p:
            L.append(f'| {key} | #{e["nn_neuron"]} ({e["nn_setting"]}) | {p["setting"]} {p["name"]} | {p["sel_f1"]:.3f} | '
                     f'{p["ho_f1"]:.3f} ({p["ho_rec"]:.2f} / {p["ho_pre"]:.2f}) | {p["v1_f1"]:.3f} | {p["diff"]:+.3f} {fmt_ci(p["diff_ci"])} | '
                     f'{p["ho_disc"]:.3f} | {cfs} | {nn} |')
        else:
            L.append(f'| {key} | #{e["nn_neuron"]} | no admissible pick | | | | | | {cfs} | {nn} |')
    (OUT / 'tables.md').write_text('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
