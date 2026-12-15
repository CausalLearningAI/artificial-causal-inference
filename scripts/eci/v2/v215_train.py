"""
ECI v2.15 training: arm VPk16 = PREDk16 (v2.9 / v2.12 recipe: Matryoshka BatchTopK 4,096 latents, k 16, prefixes
128/256/512/2048/4096, decoder 1 predicts x_{t+2}, contact-proxy token weights) with ONE change: the encoder input (and the
decoder-0 target) is the V-arm input of v2.1, x_t + c_t, c_t = (x_{t+1} - x_{t-1}) / 2 at the same patch position, rounded to
fp16 as the v2.1 V training arrays were. The x_{t+2} target of decoder 1 stays the raw token. Pre-registration:
scripts/eci/v2/v215_prereg.md (section P2).

Everything else is scripts/eci/v2/v212e_train.py (stage / train from a staged subsample) and v212_train.cmd_train, imported
and called unchanged; patched from here: v212_train.load (input), v26_train.sample_x (threshold-calibration and FVE samples
get the same input), output roots (eci_codes/v2_15, results/vision/eci_v215), the recorded cfg['input'].
V215_PLAIN=1 turns the input change off (identity test: VPk16 must then reproduce PREDk16 bit for bit).

usage: v215_train.py stage|train <v212e_train arguments>   (--arm VPk16 for the new arm)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v212e_train as E  # noqa: E402

T12, TR = E.T12, E.TR
E.BEE = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_15')
E.OUT = E.REPO / 'results/vision/eci_v215'
PLAIN = os.environ.get('V215_PLAIN', '0') == '1'
INPUT = 'x_t' if PLAIN else 'x_t + c_t, c_t = (x_{t+1} - x_{t-1}) / 2 (v2.1 V input, fp16), decoder-1 target x_{t+2}'
T12.ARMS['VPk16'] = {}
_load0, _sample0 = T12.load, T12.T6.sample_x
STATS = []


def neighbours(W, c, lags):
    key = W['fi'].astype(np.int64) * 65536 + W['pos']
    out = {}
    for s in lags:
        q = key[c] + s * 65536
        j = np.minimum(np.searchsorted(key, q), len(key) - 1)
        if not (key[j] == q).all():
            raise SystemExit(f'MISSING NEIGHBOUR at lag {s}: {(key[j] != q).sum()} tokens')
        out[s] = j
    return out


def v_input(tok, c, nb):
    x = tok[c].astype(np.float32)
    cd = ((tok[nb[1]].astype(np.float32) - tok[nb[-1]].astype(np.float32)) / 2).astype(np.float16).astype(np.float32)
    if len(STATS) < 50:
        STATS.append(float(np.median(np.linalg.norm(cd, axis=1) / np.maximum(np.linalg.norm(x, axis=1), 1e-6))))
    return (x + cd).astype(np.float16)


def load_v(st, w, back):
    """= v212_train.load (same window, rows, target, contact proxy) with the centre token replaced by the V input."""
    if PLAIN:
        return _load0(st, w, back)
    ser, obs, i0, i1, nf = w
    W = st.video(ser, obs).window(i0, i1)
    I = TR.centre_index(W, nf)
    tok = W['tok']
    cp = T12.T7.proxy_of_window(W, I, T12.T7.grid_of(st.dom, ser, obs))
    return v_input(tok, I['c'], neighbours(W, I['c'], (-1, 1))), tok[I[TR.L]], (tok[I[-TR.L]] if back else None), cp


def sample_v(st, ws, n, seed):
    """= v26_train.sample_x (same windows, same order) with the V input."""
    xs, tot = [], 0
    for i in np.random.default_rng(seed).permutation(len(ws)):
        x = load_v(st, ws[i], False)[0]
        xs.append(x)
        tot += len(x)
        if tot >= n:
            break
    return np.concatenate(xs)[:n]


def main():
    arm = sys.argv[sys.argv.index('--arm') + 1] if '--arm' in sys.argv else ''
    if arm == 'VPk16':
        T12.load = load_v
        T12.T6.sample_x = sample_v
        import src.eci.sae as S
        _save0 = S.save_checkpoint

        def save(path, sae, norm, extra=None):
            if extra and 'cfg' in extra:
                extra['cfg']['input'] = INPUT
                extra['cfg']['c_over_x_median'] = float(np.median(STATS)) if STATS else None
            return _save0(path, sae, norm, extra=extra)
        S.save_checkpoint = save
        E.log(f'v2.15 VPk16: input = {INPUT} (V215_PLAIN={int(PLAIN)})')
    E.main()
    if STATS:
        E.log(f'median ||c_t|| / ||x_t|| over the first {len(STATS)} windows: {np.median(STATS):.4f}')


if __name__ == '__main__':
    main()
