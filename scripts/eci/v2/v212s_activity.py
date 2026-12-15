"""
v2.12s activity proxies on the edge-excluded mice eval table (863,424 frames, 144 annotated videos), dictionary-independent.
  n_fg   = number of mask-v5 animal tokens in the frame (token store flag bit 1; identical to labcheck/nfg_eval.npy, asserted)
  motion = mask frame difference = number of grid tokens in the symmetric difference of the frame's animal mask and the
           mask 2 frames (0.4 s) earlier (first 2 frames of a video: 2 frames later)
Source: eci_tokens/v2_full/mice/v2.1_m5/videos/v1/<obs>/index.npz (ptr, idx, flag), frame k of the store = frame k of the
annotation index (= F.fi). Pre-declared in scripts/eci/v2/v212s_prereg.md.
-> results/vision/eci_v212s/activity_eval.npz (n_fg, motion; int32, eval-table order)
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v28_audit_neurons as A  # noqa: E402

C = A.C
REPO = C.REPO
STORE = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_tokens/v2_full/mice/v2.1_m5/videos/v1')
OUT = REPO / 'results/vision/eci_v212s'
LAG = 2


def main():
    t0 = time.time()
    F, _ = C.mice_table()
    n = len(F)
    assert n == 863_424
    obs = F.obs.values.astype(str)
    fi = F.fi.values.astype(np.int64)
    nfg = np.zeros(n, np.int32)
    mot = np.zeros(n, np.int32)
    vids = list(dict.fromkeys(obs))
    for i, o in enumerate(vids):
        z = np.load(STORE / o / 'index.npz')
        ptr, idx, flag = z['ptr'], z['idx'].astype(np.int64), z['flag']
        T = len(ptr) - 1
        fr = np.repeat(np.arange(T), np.diff(ptr))
        m = (flag & 1) > 0
        G = int(idx.max()) + 1
        M = np.zeros((T, G), bool)
        M[fr[m], idx[m]] = True
        d = np.zeros(T, np.int32)
        d[LAG:] = (M[LAG:] ^ M[:-LAG]).sum(1)
        d[:LAG] = (M[:LAG] ^ M[LAG:2 * LAG]).sum(1)
        r = np.flatnonzero(obs == o)
        assert fi[r].max() < T
        nfg[r] = M.sum(1)[fi[r]]
        mot[r] = d[fi[r]]
        if i % 24 == 0:
            print(f'{i}/{len(vids)} {o} T={T} G={G} ({time.time() - t0:.0f}s)', flush=True)
    ref = np.load(REPO / 'results/vision/eci_v212a/labcheck/nfg_eval.npy')
    assert (ref.astype(np.int64) == nfg).all(), 'n_fg from the token store != labcheck nfg_eval.npy (alignment)'
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / 'activity_eval.npz', n_fg=nfg, motion=mot)
    print(f'n_fg identical to nfg_eval.npy; motion mean {mot.mean():.1f} median {np.median(mot):.0f}; '
          f'corr(n_fg, motion) {np.corrcoef(nfg, mot)[0, 1]:+.3f} ({time.time() - t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
