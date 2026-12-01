"""
ECI v2.11 per-dictionary scoring = v29_sgap.py (rule sgap, frozen v2.9 code) with the v2.11 cache paths and outputs, the
Matryoshka level of split channel c = level of latent c // 2, and the official rules auc / dist / dist2 switched off (not part
of the v2.11 decisions). Candidates, eligibility, firing cap, held-out metrics and bootstrap are the v2.9 code unchanged.
Pre-registered secondary readout (mice): 'sgap_pos' = rule sgap with candidates restricted to the POSITIVE split channels
(even channel ids = relu(z_i), 4,096 candidates as in the baseline). Mechanism: the v2.9 code computes held-out metrics for
every entry of its picks dict; the slot of the (switched-off) official rule 'auc' carries the sgap_pos pick and is renamed
'sgap_pos' in the written json. 'dist' / 'dist2' stay None.
usage: v211_sgap.py mice|ants --key K  -> results/vision/eci_v2_11/<dom>/dicts/K.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v29_sgap as S9  # noqa: E402
import v211_model as MD  # noqa: E402

S9.OUT = S9.REPO / 'results/vision/eci_v2_11'
S9.paths = lambda dom, key: (S9.BEE / 'v2_11' / dom / 'cache' / f'{key}_raw.npy', S9.BEE / 'v2_11' / dom / 'cache' / f'{key}_pon.npy')
S9.level = lambda key, j: MD.level_of_channel(j)
_sgap0 = S9.sgap
_ARGS = {}


def _sgap(S, el, fire, cap=True):
    if cap:
        _ARGS['a'] = (S, el, fire)
    return _sgap0(S, el, fire, cap=cap)


def _select(st, r):
    if r != 'auc':
        return None
    S, el, fire = _ARGS['a']
    pos = (np.arange(len(el)) % 2) == 0
    pk, _ = _sgap0(S, el & pos, fire, cap=True)
    return pk


S9.sgap = _sgap
S9.EV.select = _select

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('dom', choices=('mice', 'ants'))
    p.add_argument('--key', required=True)
    a = p.parse_args()
    if a.dom == 'mice':
        S9.cmd_mice(a)
        f = S9.OUT / 'mice' / 'dicts' / f'{a.key}.json'
        d = json.loads(f.read_text())
        d['picks']['sgap_pos'] = d['picks'].pop('auc')
        if 'auc' in d['pairs']:
            d['pairs']['sgap_pos'] = d['pairs'].pop('auc')
        d['secondary_note'] = 'sgap_pos = rule sgap restricted to positive split channels (even ids); stored in the auc slot of the v2.9 code, renamed'
        f.write_text(json.dumps(d, indent=1, default=float))
        print('sgap_pos', d['picks']['sgap_pos'], flush=True)
    else:
        S9.cmd_ants(a)
