"""
ECI v2.19 interpretability metrics (S1, S2, T1, P1, P2) and the v1 <-> v2 content match C5 (scripts/eci/v2/v219_prereg.md),
mice, v1 (fg448al) vs frozen v2 (PREDk16_s2901). CPU only.

Pick sets = NES-selected neurons of the 8 mice phase transitions (mean activation + bout rate), budget 256 (primary) and
full (v1 1024 / v2 4096), read from results/vision/eci_v219/budget.json.
Top frames = K 16 highest frame codes, at most one per video, analysed windows (habituation: its last 4500 frames).
Maps: v1 = the published explorer's cached per-patch maps of its 16 top frames (32 x 32; <v1 res>/_cache/explorer/patch);
v2 = recomputed from the stored DINOv3 tokens through the frozen SAE (scripts/eci/v2/v2f_heat.py Enc; identity: map max
== stored frame code), 64 x 64 max-pooled 2 x 2 to 32 x 32.
  python v219_interp.py --work /localhome/$USER/$SLURM_JOB_ID  -> results/vision/eci_v219/interp.json, interp.md
"""
import argparse
import json
import shutil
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
OUT = RV / 'eci_v219'
V1RES = RV / 'mice/eci/nes/matryoshka_btk_1024_k16_fg448al_s0'
CODES = {'v1': REPO / 'dataset/mice/v1/eci/codes/matryoshka_btk_1024_k16_fg448al_s0/codes_max.npy',
         'v2': Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_nes/mice/nes_codes/v2tmp_PREDk16_s2901/codes_max.npy')}
FULLB = {'v1': 1024, 'v2': 4096}
MLAB = {'v1': 'v1 (fg448al, 1024)', 'v2': 'v2 frozen PREDk16_s2901 (4096)'}
K = 16
FPS = 5.0
NSAMP = 200_000


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def pick_sets():
    B = json.loads((OUT / 'budget.json').read_text())
    S = {}
    for m in ('v1', 'v2'):
        for b in ('256', 'full'):
            P = 256 if b == '256' else FULLB[m]
            js = set()
            for r in B:
                if r['dom'] == 'mice' and r['model'] == MLAB[m] and not r.get('missing'):
                    js |= set(r['prefixes'][str(P)]['sel'])
            S[(m, b)] = sorted(js)
    return S


def layout():
    a = pd.read_csv(REPO / 'dataset/mice/v1/annotations.csv', usecols=['observation_id', 'Y_nn', 'Y_np', 'Y_nt'])
    obs = a.observation_id.values
    cut = np.r_[0, np.where(obs[1:] != obs[:-1])[0] + 1, len(obs)]
    vids = [(str(obs[cut[i]]), int(cut[i]), int(cut[i + 1])) for i in range(len(cut) - 1)]
    assert len(vids) == 432 and len({v[0] for v in vids}) == 432
    win = np.zeros(len(obs), bool)  # analysed rows
    for o, s, e in vids:
        win[(e - 4500 if o.endswith('_H') else s):e] = True
    lab = a[['Y_nn', 'Y_np', 'Y_nt']].values
    annot = ~np.isnan(lab).any(1)
    return vids, win, lab, annot


def stage(src, work):
    work.mkdir(parents=True, exist_ok=True)
    dst = work / (src.parent.name + '_' + src.name)
    free = shutil.disk_usage(work).free
    if free > src.stat().st_size * 1.3:
        t0 = time.time()
        shutil.copyfile(src, dst)
        log(f'staged {src} -> {dst}: {src.stat().st_size / 1e9:.1f} GB, {src.stat().st_size / 1e6 / (time.time() - t0):.0f} MB/s')
        return dst
    log(f'not enough local space ({free / 1e9:.0f} GB) for {src}; reading it in place, one sequential pass')
    return src


def codes_pass(m, path, cols, vids, win, annot, samp):
    C = np.load(path, mmap_mode='r')
    W = C.shape[1]
    nc = len(cols)
    act = np.zeros(nc)
    ons = np.zeros(nc)
    nfr = 0
    vmax = np.zeros((len(vids), nc), np.float32)
    vrow = np.zeros((len(vids), nc), np.int64)
    ann_codes, ann_rows = [], []
    S = np.zeros((len(samp), W), np.float16)
    si = 0
    t0 = time.time()
    for vi, (o, s, e) in enumerate(vids):
        X = np.asarray(C[s:e])
        w = win[s:e]
        Xc = X[:, cols].astype(np.float32)
        Xw = Xc[w]
        a = Xw > 0
        act += a.sum(0)
        ons += (a[1:] & ~a[:-1]).sum(0) + a[0]
        nfr += len(Xw)
        k = np.argmax(np.where(w[:, None], Xc, -np.inf), 0)
        vmax[vi] = Xc[k, np.arange(nc)]
        vrow[vi] = s + k
        am = annot[s:e] & w
        if am.any():
            ann_codes.append(Xc[am].astype(np.float16))
            ann_rows.append(np.arange(s, e)[am])
        sm = (samp >= s) & (samp < e)
        if sm.any():
            S[si:si + sm.sum()] = X[samp[sm] - s]
            si += sm.sum()
        if vi % 48 == 0:
            log(f'{m} codes: video {vi}/{len(vids)}, {(time.time() - t0):.0f}s')
    assert si == len(samp)
    return dict(duty=act / nfr, runlen_s=np.where(ons > 0, act / np.maximum(ons, 1) / FPS, np.nan), vmax=vmax, vrow=vrow,
                ann_codes=np.concatenate(ann_codes), ann_rows=np.concatenate(ann_rows), samp_codes=S)


def tops(vmax, vrow, j):
    o = np.argsort(-vmax[:, j])[:K]
    return [int(r) for r in vrow[o, j]], [float(x) for x in vmax[o, j]]


def s_metrics(M):
    """per-map S1 effective area (share of the 32 x 32 cells), S2 largest-blob share; maps (n, 32, 32)."""
    s1, s2 = [], []
    for m in np.asarray(M, np.float64):
        m = np.clip(m, 0, None)
        tot = m.sum()
        if tot <= 0:
            continue
        p = m.ravel() / tot
        p = p[p > 0]
        s1.append(float(np.exp(-(p * np.log(p)).sum()) / m.size))
        lab, n = ndimage.label(m >= 0.2 * m.max(), structure=np.ones((3, 3)))
        s2.append(float(max(m[lab == i].sum() for i in range(1, n + 1)) / tot) if n else 0.0)
    return {'S1_eff_area': float(np.mean(s1)) if s1 else float('nan'),
            'S2_blob_share': float(np.mean(s2)) if s2 else float('nan'), 'n_maps': len(s1)}


def pool2(m):
    G = m.shape[0]
    return m.reshape(G // 2, 2, G // 2, 2).max((1, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', required=True)
    a = ap.parse_args()
    work = Path(a.work)
    S = pick_sets()
    log('pick sets', {f'{m}_{b}': v for (m, b), v in S.items()})
    vids, win, lab, annot = layout()
    rng = np.random.default_rng(219)
    samp = np.sort(rng.choice(np.where(win)[0], NSAMP, replace=False))
    R = {}
    for m in ('v1', 'v2'):
        cols = sorted(set(S[(m, '256')]) | set(S[(m, 'full')]))
        p = stage(CODES[m], work)
        R[m] = codes_pass(m, p, cols, vids, win, annot, samp)
        R[m]['cols'] = cols
        if p != CODES[m]:
            p.unlink()
    # P2 behaviour purity + T1
    base = {'nose-nose': float(np.mean((lab[annot][:, 0] + lab[annot][:, 1]) > 0)), 'nose-tail': float(np.mean(lab[annot][:, 2] > 0))}
    out = {'base_rates_annotated': base, 'n_annotated_analysed_frames': int(len(R['v1']['ann_rows'])), 'models': {}}
    from v2f_heat import Enc
    E = Enc('mice', 'PREDk16_s2901')
    G2 = 64

    def frame_of(r):
        vi = E.video_of(r)
        ser, obs, lo, T = E.lay.iloc[vi][['series', 'obs', 'ann_lo', 'T']]
        return ser, obs, int(T), min(max(r - int(lo), E.L), int(T) - 1 - E.L)

    emb_cache = {}

    def emb(r):
        if r not in emb_cache:
            ser, obs, T, f = frame_of(r)
            x, d, nb, fi, _ = E.store.load_xd((ser, obs, f, f + 1, T), dev=None, keep=True)
            x = np.asarray(x, np.float32)[np.asarray(fi) == f]
            v = x.mean(0)
            emb_cache[r] = v / (np.linalg.norm(v) + 1e-9)
        return emb_cache[r]

    def purity(rows):
        V = np.stack([emb(r) for r in rows])
        C = V @ V.T
        return float(C[np.triu_indices(len(rows), 1)].mean())

    rand = [purity(list(rng.choice(np.where(win)[0], K, replace=False))) for _ in range(10)]
    out['P1_random_baseline_cosine'] = float(np.mean(rand))
    log('P1 random baseline', out['P1_random_baseline_cosine'])
    v1picks = json.loads((V1RES / '_cache/explorer/picks.json').read_text())['by_key']['max']
    maxdiff = 0.0
    for m in ('v1', 'v2'):
        X = R[m]
        cols = X['cols']
        per = {}
        for ci, j in enumerate(cols):
            ac = X['ann_codes'][:, ci].astype(np.float32)
            thr = np.quantile(ac, 0.99)
            top = ac >= thr if thr > 0 else ac > 0
            if top.sum() == 0:
                p2 = {'n_top': 0}
            else:
                L_ = lab[X['ann_rows'][top]]
                nn, nt = float(np.mean((L_[:, 0] + L_[:, 1]) > 0)), float(np.mean(L_[:, 2] > 0))
                p2 = {'n_top': int(top.sum()), 'share_nose_nose': nn, 'share_nose_tail': nt,
                      'lift_nose_nose': nn / base['nose-nose'], 'lift_nose_tail': nt / base['nose-tail']}
            rows, vals = tops(X['vmax'], X['vrow'], ci)
            d = {'duty': float(X['duty'][ci]), 'runlen_s': float(X['runlen_s'][ci]), 'P2': p2, 'top_rows': rows,
                 'top_vals': vals}
            # maps
            if m == 'v1':
                f = V1RES / f'_cache/explorer/patch/n{j:04d}.npz'
                if str(j) in v1picks and f.exists():
                    tr = [c['start'] for c in v1picks[str(j)]['clips']['all']['frame']['top']]
                    M = np.load(f)['all__frame__top'].astype(np.float32)
                    d['map_rows'] = [int(r) for r in tr]
                    d['map_rows_equal_top_rows'] = sorted(map(int, tr)) == sorted(rows)
                    d.update(s_metrics(M))
                    d['P1_cosine'] = purity(d['map_rows'])
                else:
                    d['map_missing'] = True
            else:
                M = []
                for r in rows:
                    ser, obs, T, f = frame_of(r)
                    cc, fi, pos = E.encode(ser, obs, f, f + 1, T)
                    k = fi == f
                    G = E.grid(ser, obs)[0]
                    mm = np.zeros(G * G, np.float32)
                    mm[pos[k]] = cc[k, j]
                    maxdiff = max(maxdiff, abs(float(np.float16(mm.max())) - float(E.codes[r, j])))
                    mm = mm.reshape(G, G)
                    if G != G2:
                        from v2f_heat import zoom_to
                        mm = zoom_to(mm, G2)
                    M.append(pool2(mm))
                d.update(s_metrics(np.stack(M)))
                d['P1_cosine'] = purity(rows)
                (OUT / 'maps').mkdir(exist_ok=True)
                np.save(OUT / 'maps' / f'v2_{j}.npy', np.stack(M).astype(np.float16))
            per[int(j)] = d
            log(m, j, {k: v for k, v in d.items() if k not in ('top_rows', 'top_vals', 'map_rows')})
        out['models'][m] = {'sets': {b: S[(m, b)] for b in ('256', 'full')}, 'neurons': per}
    out['v2_map_identity_max_abs_diff'] = maxdiff
    if maxdiff > 0.05:
        raise SystemExit(f'v2 map identity failed: {maxdiff}')
    # C5 content match on the 200k-frame sample (sample kept on BeeGFS for the diagnosis step)
    BEE = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v219')
    BEE.mkdir(parents=True, exist_ok=True)
    np.save(BEE / 'samp_rows.npy', samp)
    for m in ('v1', 'v2'):
        np.save(BEE / f'samp_codes_{m}.npy', R[m]['samp_codes'])
    A1 = R['v1']['samp_codes'].astype(np.float32)
    A2 = R['v2']['samp_codes'].astype(np.float32)

    def z(A):
        A = A - A.mean(0)
        return A / (np.linalg.norm(A, axis=0) + 1e-9)
    Z1, Z2 = z(A1), z(A2)
    c5 = {}
    for m, Za, Zb in (('v1', Z1, Z2), ('v2', Z2, Z1)):
        for j in sorted(set(S[(m, '256')]) | set(S[(m, 'full')])):
            r = Za[:, j] @ Zb
            k = int(np.argmax(r))
            c5[f'{m}#{j}'] = {'best_other': k, 'r': float(r[k]), 'top3': [[int(i), float(r[i])] for i in np.argsort(-r)[:3]]}
    out['C5'] = c5
    (OUT / 'interp.json').write_text(json.dumps(out, indent=1))
    log('wrote', OUT / 'interp.json')


if __name__ == '__main__':
    main()
