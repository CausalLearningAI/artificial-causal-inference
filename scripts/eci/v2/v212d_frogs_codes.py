"""
ECI v2.12d (discoveries): frogs NES codes from the v2.10 frogs dictionaries (CPU only, no SAE pass).

The v2.10 codes job (scripts/eci/v2/v210_bench.py codes, job 3517121) already computed, for each frogs PREDk16 dictionary,
the per-frame max code over the frame's M_t tokens on EVERY 5 fps frame of the 153 frogs store videos
(<src>/<key>.npy, rows <src>/rows.parquet = series, obs, k). This step only re-orders those rows into the two frogs NES
layouts (the row order of the NES runners) and adds n_fg (number of M_t tokens per frame, from the token-store index,
v2nes_codes.n_fg_of):
  frogs     juveniles  dataset/frogs/eci/annotations.csv            (series 'juv', 35 videos)
  tadpoles  44-48      dataset/frogs/eci_tadpole_r4/annotations.csv (series 'tad', 118 videos)
Output: <BEE>/<dom>/nes_codes/v2tmp_<key>/{codes_max.npy (layout order, fp16), n_fg.npy, config.json, DONE}
with BEE = /mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_nes (same tree as the mice / ants v2nes codes).
Checks (fail loud): every layout video is in the codes rows with k = 0..T-1 contiguous; frame counts match.
  python v212d_frogs_codes.py --key PREDk16_s3001 [--src /mnt/.../eci_codes/v2_10/frogs/codes]
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2nes_codes as NC  # noqa: E402  (n_fg_of, BEEN, nes_name)

REPO = NC.REPO
SRC = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_10/frogs/codes')
LAYOUT = {'frogs': ('juv', REPO / 'dataset/frogs/eci/annotations.csv'),
          'tadpoles': ('tad', REPO / 'dataset/frogs/eci_tadpole_r4/annotations.csv')}


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--key', required=True)
    ap.add_argument('--src', default=str(SRC))
    ap.add_argument('--doms', default='frogs,tadpoles')
    ap.add_argument('--out-base', default='', help='write <out-base>/<dom>/nes_codes/... instead of the BeeGFS v2_nes tree '
                    '(staged jobs: /localhome)')
    a = ap.parse_args()
    if a.out_base:
        NC.BEEN = Path(a.out_base)
    src = Path(a.src)
    R = pd.read_parquet(src / 'rows.parquet')
    X = np.load(src / f'{a.key}.npy', mmap_mode='r')
    assert len(R) == X.shape[0], (len(R), X.shape)
    W = X.shape[1]
    starts = np.flatnonzero(np.r_[True, (R.obs.values[1:] != R.obs.values[:-1]) | (R.series.values[1:] != R.series.values[:-1])])
    ends = np.r_[starts[1:], len(R)]
    blk = {}
    for lo, hi in zip(starts, ends):
        key = (R.series.values[lo], R.obs.values[lo])
        assert key not in blk, f'{key}: rows not contiguous'
        assert (R.k.values[lo:hi] == np.arange(hi - lo)).all(), f'{key}: k is not 0..T-1'
        blk[key] = (int(lo), int(hi - lo))
    for dom in a.doms.split(','):
        ser, ann = LAYOUT[dom]
        A = pd.read_csv(ann, usecols=['observation_id', 'frame_idx'])
        o = A.observation_id.values
        st = np.flatnonzero(np.r_[True, o[1:] != o[:-1]])
        en = np.r_[st[1:], len(A)]
        N = len(A)
        out = NC.BEEN / dom / 'nes_codes' / NC.nes_name(a.key)
        tmp = out.with_name(out.name + '.tmp')
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        Y = np.lib.format.open_memmap(tmp / 'codes_max.npy', 'w+', np.float16, (N, W))
        nfg = np.zeros(N, np.int16)
        t0 = time.time()
        for lo, hi in zip(st, en):
            obs = o[lo]
            T = hi - lo
            assert (A.frame_idx.values[lo:hi] == np.arange(T)).all(), f'{obs}: frame_idx is not 0..T-1'
            c0, n = blk[(ser, obs)]
            assert n == T, f'{ser}/{obs}: codes frames {n} vs layout {T}'
            Y[lo:hi] = np.asarray(X[c0:c0 + n])
            nfg[lo:hi] = NC.n_fg_of('frogs', ser, obs, T)
        Y.flush()
        fz = float((np.asarray(Y[::97]).max(1) > 0).mean())
        del Y
        np.save(tmp / 'n_fg.npy', nfg)
        cfg = {'sae': NC.nes_name(a.key), 'key': a.key, 'domain': dom, 'series': ser, 'layout': str(ann), 'frames': int(N),
               'latents': int(W), 'videos': int(len(st)), 'codes_source': str(src / f'{a.key}.npy'),
               'sae_checkpoint': str(src.parent / 'sae' / a.key / 'sae_theta.pt'),
               'token_store': 'eci_tokens/v2_full/frogs/v2.1_m5',
               'pooling': {'codes_max': 'max over the M_t tokens of the frame of the threshold-mode SAE codes (v2.10 codes '
                                        'job, scripts/eci/v2/v210_bench.py codes); every frame computed, no edge copy',
                           'n_fg': 'number of M_t (mask) tokens of the frame'},
               'frames_with_any_code_gt0_every97th': fz, 'time': time.strftime('%Y-%m-%dT%H:%M:%S')}
        (tmp / 'config.json').write_text(json.dumps(cfg, indent=1))
        shutil.rmtree(out, ignore_errors=True)
        tmp.rename(out)
        (out / 'DONE').touch()
        log(f'{dom} {a.key}: {len(st)} videos, {N:,} x {W} in {time.time() - t0:.0f}s; frames with a code > 0 {fz:.4f}; '
            f'n_fg mean {nfg.mean():.1f}, frames with n_fg 0: {(nfg == 0).mean():.4f} -> {out}')


if __name__ == '__main__':
    main()
