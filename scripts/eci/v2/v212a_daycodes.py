"""
v2.12a day-stability codes: v212e_codes.py `encode` (imported, encode loop unchanged = the v2nes reference path) with ONE
change: instead of latents 0..cap-1 it keeps only the listed columns per dictionary (the part-A / lab-check behaviour
neurons at both budgets), so all needed neurons of several dictionaries come from one read of the store and the
output is a few MB. usage (inside v212a_daycodes.sh):
  v212a_daycodes.py --cols 'K1=c1,c2;K2=c3' encode-args...   (same args as v212e_codes.py encode)
Output: <work>/shards/<key>_t<i>.npy (T_total x len(cols)), n_fg_t<i>.npy, index_t<i>.json (+ 'cols').
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v212e_codes as E  # noqa: E402

COLS = {}
_orig = E.encode_video


def encode_cols(V, saes, T, dev, style, cap):
    out, n = _orig(V, saes, T, dev, style, max(s.n_latents for s, _ in saes.values()))
    return {k: np.ascontiguousarray(v[:, COLS[k]]) for k, v in out.items()}, n


E.encode_video = encode_cols

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--cols', required=True)
    p.add_argument('--dom', default='mice')
    p.add_argument('--plan', default='')
    p.add_argument('--task', type=int, default=0)
    p.add_argument('--only', default='')
    p.add_argument('--sae', required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--store_root', default='')
    p.add_argument('--wait', action='store_true')
    p.add_argument('--keep', action='store_true')
    p.add_argument('--wait_sae', action='store_true')
    p.add_argument('--work', required=True)
    a = p.parse_args()
    for item in a.cols.split(';'):
        k, c = item.split('=')
        COLS[k] = [int(x) for x in c.split(',')]
    a.cap = 0
    E.cmd_encode(a)
    ix = Path(a.work) / 'shards' / f'index_t{a.task}.json'
    r = json.loads(ix.read_text())
    r['cols'] = COLS
    ix.write_text(json.dumps(r, indent=1))
