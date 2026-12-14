"""
v2.12a lab check v2 (pre-declared in results/vision/eci_v212a/lab_check_v2.md, commit 0b8202c, BEFORE any number of it
was computed). POST HOC with respect to the v2.12a audit. One dictionary per call; needs its part-A outputs
(v212a_align.py: picks, shift-null guard, thresholds, held-out VA of every neuron).

Per budget (first 512 latents; full dictionary): pick = max SG AP among eligible neurons (part A rule ap). Readouts per
video in the decided window (habituation = last 4,500 rows of the video; odour / post = all rows): mean activation,
rate-matched total time (%), rate-matched events/min. Human cells = the 6 with p < 0.05 in both windows. PRIMARY:
PC = mean over the 6 cells of Pearson r across the 12 non-SG pools of the per-pool phase difference (neuron vs human,
same summary; mean activation is compared with human events/min). Also: PC of every eligible neuron (percentile of the
pick), pool bootstrap (2,000; rng 20261214; draws saved for paired differences), signs on the 6 cells (non-SG pools),
the same on all 24 annotated pools (+ Spearman over all 8 cells = cheap part B), null-subtracted held-out VA, and
pseudo-neurons n_fg (mask tokens per frame) and code L2 norm.
-> results/vision/eci_v212a/labcheck/<key>.json, <key>_boot.npz
usage: v212a_labcheck.py --key K --raw RAW.npy [--nfg NFG_EVAL.npy]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v28_audit_neurons as A  # noqa: E402
from v212a_align import video_sums  # noqa: E402

C = A.C
REPO = C.REPO
AL = REPO / 'results/vision/eci_v212a/align'
OUT = REPO / 'results/vision/eci_v212a/labcheck'
BEH = ('nose_nose', 'nt')
NM = 4500
NB = 2000
# (behaviour, odour, phase a, phase b): the 6 human cells with p < 0.05 in both windows (tables.md, events/min)
SIG = [('nose_nose', 'S', 'H', 'O'), ('nose_nose', 'S', 'O', 'P'), ('nose_nose', 'F', 'H', 'O'), ('nose_nose', 'F', 'O', 'P'),
       ('nt', 'S', 'O', 'P'), ('nt', 'F', 'H', 'O')]
ALL8 = [(b, o, x, y) for b in BEH for o in ('S', 'F') for x, y in (('H', 'O'), ('O', 'P'))]
RD = ('mean', 'time', 'events')


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def rcols(D, h):
    """Pearson r of every column of D (n, w) with h (n,)."""
    X = D - D.mean(0)
    y = h - h.mean()
    den = np.sqrt((X ** 2).sum(0) * (y ** 2).sum())
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, (X * y[:, None]).sum(0) / den, np.nan)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--key', required=True)
    p.add_argument('--raw', required=True)
    p.add_argument('--nfg', default='')
    a = p.parse_args()
    t0 = time.time()
    F, _ = C.mice_table()
    n = len(F)
    X = np.load(a.raw)
    assert X.shape[0] == n
    W = X.shape[1]
    Z = np.load(AL / f'{a.key}_neurons.npz')
    J = json.loads((AL / f'{a.key}.json').read_text())
    assert len(Z['fire']) == W
    el = Z['eligible']
    thr = {b: Z[f'thr_{b}'] for b in BEH}
    obs = F.obs.values
    st = np.r_[np.flatnonzero(np.r_[True, obs[1:] != obs[:-1]]), n]
    nv = len(st) - 1
    vobs = obs[st[:-1]]
    assert (vobs == Z['video_obs']).all()
    pool = np.array([o.rsplit('_', 2)[0] for o in vobs])
    odour = np.array([o.split('_')[-2] for o in vobs])
    phase = np.array([o[-1] for o in vobs])
    vsg, vnon = F.sg.values[st[:-1]], F.nonsg.values[st[:-1]]
    # decided-window rows
    rows = np.concatenate([np.arange(st[i + 1] - NM, st[i + 1]) if phase[i] == 'H' else np.arange(st[i], st[i + 1])
                           for i in range(nv)])
    lens = np.array([NM if phase[i] == 'H' else st[i + 1] - st[i] for i in range(nv)])
    sw = np.r_[0, np.cumsum(lens)]
    Y = {b: F[f'y_{b}'].values[rows].astype(bool) for b in BEH}
    H = {b: video_sums(Y[b][:, None], sw) for b in BEH}
    Hv = {b: {'mean': H[b]['events'][:, 0], 'events': H[b]['events'][:, 0], 'time': H[b]['time'][:, 0]} for b in BEH}
    # neuron readouts (decided window), all neurons
    R = {('mean', None): np.zeros((nv, W))}
    for b in BEH:
        for s in ('time', 'events'):
            R[(s, b)] = np.zeros((nv, W))
    for c0 in range(0, W, 512):
        c1 = min(W, c0 + 512)
        Xb = np.asarray(X[rows, c0:c1], np.float32)
        R[('mean', None)][:, c0:c1] = np.add.reduceat(Xb, sw[:-1], axis=0) / lens[:, None]
        for b in BEH:
            o = video_sums(Xb >= thr[b][None, c0:c1], sw)
            R[('time', b)][:, c0:c1] = o['time']
            R[('events', b)][:, c0:c1] = o['events']
        del Xb
    log(f'{a.key}: readouts ({time.time() - t0:.0f}s)')
    # pseudo-neurons: code L2 norm (+ n_fg), rate-matched on SG frames like a neuron
    ps = {}
    l2 = np.zeros(n, np.float32)
    for c0 in range(0, n, 100000):
        l2[c0:c0 + 100000] = np.linalg.norm(np.asarray(X[c0:c0 + 100000], np.float32), axis=1)
    ps['code_L2'] = l2
    if a.nfg:
        ps['n_fg'] = np.load(a.nfg).astype(np.float32)
        assert len(ps['n_fg']) == n
    sgr = F.sg.values
    PR = {}
    for nm, v in ps.items():
        PR[(nm, 'mean', None)] = np.add.reduceat(v[rows], sw[:-1]) / lens
        for b in BEH:
            k = int(round(Y[b][sgr[rows]].mean() * sgr.sum()))
            tv = np.sort(v[sgr])[::-1][k]
            o = video_sums((v[rows] > tv)[:, None], sw)
            PR[(nm, 'time', b)] = o['time'][:, 0]
            PR[(nm, 'events', b)] = o['events'][:, 0]
    # cell differences
    pools = sorted(set(pool))
    assert len(pools) == 24
    psg = np.array([vsg[pool == q][0] for q in pools])
    pnon = np.array([vnon[pool == q][0] for q in pools])
    assert psg.sum() == 11 and pnon.sum() == 12
    vi = {(q, o, ph): i for i, (q, o, ph) in enumerate(zip(pool, odour, phase))}

    def diff(V, cell):
        b, o, x, y = cell
        ia = np.array([vi[(q, o, x)] for q in pools])
        ib = np.array([vi[(q, o, y)] for q in pools])
        return V[ib] - V[ia]

    def nval(s, b):
        return R[('mean', None)] if s == 'mean' else R[(s, b)]

    hs = {cell: {s: diff(Hv[cell[0]][s], cell) for s in RD} for cell in ALL8}
    heff = {cell: {s: float(hs[cell][s].mean()) for s in RD} for cell in ALL8}  # human effect, 24 pools
    # PC of every neuron (non-SG and 24 pools) per readout, per behaviour (mean over that behaviour's sig cells)
    PCn = {}
    for s in RD:
        for b in BEH:
            cells = [c for c in SIG if c[0] == b]
            for nm, m in (('non', pnon), ('all24', np.ones(24, bool))):
                PCn[(s, b, nm)] = np.nanmean([rcols(diff(nval(s, b), c)[m], hs[c][s][m]) for c in cells], 0)
    rng = np.random.default_rng(20261214)
    inon = np.flatnonzero(pnon)
    bidx = rng.integers(0, 12, (NB, 12))

    def metrics(get, b_of):
        """get(s, b) -> (24,) per-video vector ... returns metrics of one (pseudo-)neuron pair."""
        out = {}
        for s in RD:
            rs, rs24, sg6, sg6_24, boot = [], [], 0, 0, np.zeros(NB)
            for c in SIG:
                d = diff(get(s, c[0]), c)
                h = hs[c][s]
                rs.append(np.corrcoef(d[pnon], h[pnon])[0, 1] if np.ptp(d[pnon]) > 0 else np.nan)
                rs24.append(np.corrcoef(d, h)[0, 1] if np.ptp(d) > 0 else np.nan)
                sg6 += int(np.sign(d[pnon].mean()) == np.sign(heff[c][s]))
                sg6_24 += int(np.sign(d.mean()) == np.sign(heff[c][s]))
                dn, hn = d[inon][bidx], h[inon][bidx]
                dn = dn - dn.mean(1, keepdims=True)
                hn = hn - hn.mean(1, keepdims=True)
                with np.errstate(invalid='ignore', divide='ignore'):
                    boot += np.nan_to_num((dn * hn).sum(1) / np.sqrt((dn ** 2).sum(1) * (hn ** 2).sum(1)))
            ne8 = [float(diff(get(s, c[0]), c).mean()) for c in ALL8]
            he8 = [heff[c][s] for c in ALL8]
            out[s] = {'PC_non': float(np.nanmean(rs)), 'PC_non_cells': [float(x) for x in rs],
                      'PC_non_ci': np.percentile(boot / len(SIG), [2.5, 97.5]).tolist(),
                      'PC_24': float(np.nanmean(rs24)), 'signs6_non': sg6, 'signs6_24': sg6_24,
                      'signs8_24': int(sum(np.sign(x) == np.sign(y) for x, y in zip(ne8, he8))),
                      'spearman8_24': float(stats.spearmanr(ne8, he8)[0]), 'eff8_24': ne8}
            out[s]['_boot'] = boot / len(SIG)
        return out

    res = {'key': a.key, 'W': int(W), 'n_eligible': int(el.sum()), 'budgets': {},
           'human_eff8_24': {f'{c[0]}|{c[1]}|{c[2]}->{c[3]}': heff[c] for c in ALL8}}
    boots = {}
    rng0 = np.random.default_rng(0)
    for P in sorted({512, W}):
        if P > W:
            continue
        d = {}
        pk = {b: J['picks'][f'ap|{b}|{P}'] for b in BEH}
        d['picks'] = {b: pk[b]['neuron'] for b in BEH}
        d['guard_pass'] = {b: bool(pk[b]['ho_ap'] > pk[b]['null_shift']['ho_real_ap']['p95']) for b in BEH}
        d['ho_ap'] = {b: pk[b]['ho_ap'] for b in BEH}
        jn = d['picks']
        m = metrics(lambda s, b: nval(s, b)[:, jn[b]], None)
        for s in RD:
            boots[f'P{P}|{s}'] = m[s].pop('_boot')
            # percentile of each behaviour's pick among eligible neurons of the budget
            m[s]['pct'] = {}
            for b in BEH:
                e = el.copy()
                e[P:] = False
                v = PCn[(s, b, 'non')]
                ok = e & np.isfinite(v)
                m[s]['pct'][b] = float((v[ok] <= v[jn[b]]).mean() * 100)
                m[s].setdefault('PC_non_beh', {})[b] = float(v[jn[b]])
                m[s].setdefault('best_PC_non_beh', {})[b] = [int(np.flatnonzero(ok)[np.argmax(v[ok])]), float(v[ok].max())]
                m[s].setdefault('median_PC_non_beh', {})[b] = float(np.median(v[ok]))
        d['readouts'] = m
        # null-subtracted held-out VA
        d['va'] = {}
        for b in BEH:
            e = np.flatnonzero(el[:P])
            r50 = rng0.choice(e, min(50, len(e)), replace=False)
            d['va'][b] = {'pick': float(Z[f'ho_va_{b}'][jn[b]]), 'rand50': float(np.nanmean(Z[f'ho_va_{b}'][r50])),
                          'nullsub': float(Z[f'ho_va_{b}'][jn[b]] - np.nanmean(Z[f'ho_va_{b}'][r50]))}
        res['budgets'][str(P)] = d
        log(f'{a.key} P{P}: picks {jn} guard {d["guard_pass"]} PC_non events {m["events"]["PC_non"]:+.3f} '
            f'{m["events"]["PC_non_ci"]} mean {m["mean"]["PC_non"]:+.3f} time {m["time"]["PC_non"]:+.3f}')
    res['pseudo'] = {}
    for nm in ps:
        m = metrics(lambda s, b: PR[(nm, s, None if s == 'mean' else b)], None)
        for s in RD:
            boots[f'{nm}|{s}'] = m[s].pop('_boot')
        res['pseudo'][nm] = m
        log(f'{a.key} pseudo {nm}: PC_non events {m["events"]["PC_non"]:+.3f} mean {m["mean"]["PC_non"]:+.3f}')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'{a.key}.json').write_text(json.dumps(res, indent=1, default=float))
    np.savez(OUT / f'{a.key}_boot.npz', bidx=bidx, **boots)
    log(f'{a.key}: done ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
