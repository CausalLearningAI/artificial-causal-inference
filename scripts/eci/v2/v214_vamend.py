"""
ECI v2.14 AMENDMENT V (scripts/eci/v2/v214_prereg.md, Amendment 1): the same contact / SOC / top-3 readouts, SG cross-fit
and pick rule for the v2.1 arm V dictionaries V_s1001-V_s1006 (input x_t + (x_{t+1} - x_{t-1}) / 2 at the same grid
position, v21_freeze.feats_np; first 512 latents).

Frames: the v2.14 pilot windows (same frame table), but the FIRST and LAST frame of every window are dropped for scoring
(their motion difference would be one-sided inside the staged window) -> 298 frames per window. v1_s0 (stored whole-cage
codes) is scored on the same interior frames.
Identity (first, the job stops if it fails): V whole-cage readout recomputed from per-patch codes == the stored V
first-512 frame codes (eci_codes/v2_12s/first512/V_s10xx.npy) on the interior frames of the SG windows.
usage (Slurm): scripts/eci/v2/v214_contact.sh vamend [--test]
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

import v214_contact as VC

KEYS_V = [f'V_s{s}' for s in range(1001, 1007)]
OUTV = VC.OUT / 'amendment_V'
log = VC.log
P = VC.P


def feats_fast(tok, fi, pos, sel_c):
    """= v21_freeze.feats_np (same float32 arithmetic and edge rule), neighbour lookup by searchsorted on the sorted
    (frame, position) keys instead of a pandas reindex (17 s -> < 1 s per 100 frames). Identity-checked against the stored
    V codes."""
    key = fi.astype(np.int64) * 65536 + pos
    assert (np.diff(key) > 0).all(), 'store rows not sorted by (frame, position)'
    c = np.flatnonzero(sel_c)
    nb = {}
    for d in (-1, 1):
        q = key[c] + d * 65536
        j = np.minimum(np.searchsorted(key, q), len(key) - 1)
        nb[d] = np.where(key[j] == q, j, -1).astype(np.int64)
    x = tok[c].astype(np.float32)
    xp, xm = tok[np.maximum(nb[1], 0)].astype(np.float32), tok[np.maximum(nb[-1], 0)].astype(np.float32)
    mp, mm = (nb[1] >= 0)[:, None], (nb[-1] >= 0)[:, None]
    cd = np.where(mp & mm, (xp - xm) / 2, np.where(mp, xp - x, np.where(mm, x - xm, 0.0)))
    return x, cd


def window_inputs(IDX, files, w, o, f0, f1):
    """V input (x + centred difference, float32) of the M_t tokens of frames f0..f1-1, from the staged window rows."""
    feats_np = feats_fast
    dst, r0, r1 = files[w]
    tok = np.fromfile(dst, np.float16).reshape(-1, 1024)
    I = IDX[o]
    assert len(tok) == r1 - r0
    fi = np.repeat(np.arange(f1 - f0), np.diff(I['ptr'][f0:f1 + 1]))
    pos = I['idx'][r0:r1]
    sel = (I['flag'][r0:r1] & 1) > 0
    x, cd = feats_np(tok, fi, pos, sel)
    return (x + cd).astype(np.float32), fi[sel], pos[sel], I['G']


def main():
    import torch
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument('--test', action='store_true')
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', 16)))
    local = Path(os.environ['LOCAL_DIR'])
    (local / 'win').mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    F = VC.eval_table()
    T = VC.frame_set(F)
    if not a.test:  # the main run's frame table (same rows + contact geometry columns for the baselines)
        Tm = pd.read_parquet(VC.OUT / 'frames.parquet')
        assert (Tm.frow.values == T.frow.values).all() and (Tm.win.values == T.win.values).all()
        T = Tm
    wins = VC.windows(T)
    if a.test:  # 2 SG windows + 1 non-SG window, identity only
        sgw = sorted(T.win[T.set == 1].unique())[:2] + sorted(T.win[T.set == 2].unique())[:1]
        wins = [w for w in wins if w[0] in sgw]
        T = T[T.win.isin(sgw)].reset_index(drop=True)
    log(f'AMENDMENT V: {len(T):,} frames in {len(wins)} windows ({time.time() - t0:.0f}s)')
    IDX, files, thr = VC.stage_windows(wins, local / 'win')
    S = VC.load_saes(KEYS_V)
    n = len(T)
    R = {k: {s: np.zeros((n, P), np.float16) for s in VC.SNAMES} for k in KEYS_V}
    wrow = {w: np.flatnonzero(T.win.values == w) for w, _, _, _ in wins}
    t1 = time.time()
    for q, (w, o, f0, f1) in enumerate(wins):
        x, fl, pos, G = window_inputs(IDX, files, w, o, f0, f1)
        nfr = f1 - f0
        rr = wrow[w]
        assert len(rr) == nfr and (T.fi.values[rr] == np.arange(f0, f1)).all()
        cm = {c: np.zeros(len(pos), bool) for c in VC.CNAMES}
        st = np.r_[0, np.cumsum(np.bincount(fl, minlength=nfr))]
        for f in range(nfr):
            sl = slice(st[f], st[f + 1])
            if st[f + 1] > st[f]:
                cs, _ = VC.contact_sets(pos[sl], G)
                for nm_, v in cs.items():
                    cm[nm_][sl] = v
                if 'nc_SOC' in T:  # same contact geometry as the main run
                    assert int(cs['SOC'].sum()) == int(T.nc_SOC.values[rr[f]])
        xt = torch.from_numpy(x)
        for k in KEYS_V:
            ro = VC.frame_readouts(VC.codes_first512(S[k], xt), fl, nfr, cm)
            for s in VC.SNAMES:
                R[k][s][rr] = ro[s].astype(np.float16)
        if q % 40 == 0 or q == len(wins) - 1:
            log(f'  window {q + 1}/{len(wins)} ({len(x):,} tokens) encoded ({time.time() - t1:.0f}s)')
        os.remove(files[w][0])
    # interior frames (drop first / last frame of each window)
    w_ = T.win.values
    first = np.r_[True, w_[1:] != w_[:-1]]
    last = np.r_[w_[1:] != w_[:-1], True]
    inner = ~first & ~last
    # ---- identity on SG interior frames (all latents), plus the window-edge frames for information
    rows = T.frow.values
    ident = {}
    for k in KEYS_V + ['v1_s0']:
        mm = np.load(VC.FIRST512 / f'{k}.npy', mmap_mode='r')
        X = np.empty((n, P), np.float16)
        for w in np.unique(w_):
            rr = np.flatnonzero(w_ == w)
            X[rr] = mm[rows[rr[0]]:rows[rr[-1]] + 1, :P]
        if k == 'v1_s0':
            R[k] = {'WC': X}
            continue
        ok = inner & (T.set.values == 1)
        d = np.abs(R[k]['WC'][ok].astype(np.float32) - X[ok].astype(np.float32))
        flip = (R[k]['WC'][ok] > 0) != (X[ok] > 0)
        de = np.abs(R[k]['WC'][~inner].astype(np.float32) - X[~inner].astype(np.float32))
        ident[k] = {'sg_interior': {'max_abs_diff': float(d.max()), 'n_diff_gt_1e-2': int((d > 1e-2).sum()),
                                    'n_entries': int(d.size), 'n_zero_nonzero_flips': int(flip.sum()),
                                    'exact_fp16_frac': float((d == 0).mean())},
                    'window_edge_frames_info': {'max_abs_diff': float(de.max()), 'frac_diff_gt_1e-2': float((de > 1e-2).mean())}}
        log(f'IDENTITY {k} (SG interior): max abs diff {d.max():.3g}, > 1e-2: {(d > 1e-2).sum()} of {d.size:,}, flips '
            f'{flip.sum()}, exact fp16 {ident[k]["sg_interior"]["exact_fp16_frac"]:.6f} | window-edge frames (dropped): '
            f'max {de.max():.3g}')
    outd = OUTV / ('test' if a.test else '')
    outd.mkdir(parents=True, exist_ok=True)
    (outd / 'identity.json').write_text(json.dumps({'identity': ident, 'staging': thr}, indent=1))
    bad = [k for k, v in ident.items() if v['sg_interior']['n_diff_gt_1e-2'] > 1e-5 * v['sg_interior']['n_entries']]
    if bad:
        raise SystemExit(f'IDENTITY FAILED for {bad}')
    log('identity PASS (V, SG interior frames)')
    if a.test:
        log(f'test done ({time.time() - t0:.0f}s)')
        return
    # ---- save V readouts (all frames) next to the main readouts, then score on the interior frames
    od = local / 'readouts'
    od.mkdir(exist_ok=True)
    for k in KEYS_V:
        for s, X in R[k].items():
            np.save(od / f'{k}_{s}.npy', X)
    dst = VC.BEE14 / 'readouts'
    dst.mkdir(parents=True, exist_ok=True)
    import shutil
    for p in sorted(od.iterdir()):
        shutil.copy(p, dst / p.name)
    log(f'V readouts copied to {dst}')
    ii = np.flatnonzero(inner)
    Ti = T.iloc[ii].reset_index(drop=True)
    Ri = {k: {s: X[ii] for s, X in d.items()} for k, d in R.items()}
    import v214_score as VS
    VS.score(Ti, Ri, KEYS_V, out=OUTV)
    log(f'AMENDMENT V done ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
