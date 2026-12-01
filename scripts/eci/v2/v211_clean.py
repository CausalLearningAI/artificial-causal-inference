"""
ECI v2.11 storage cleanup (coordinator decision): after a model's sgap json and its arm's stability json are written and
verified, delete its big beegfs caches (<dom>/cache/<key>_{raw,pon}.npy). Kept: sae checkpoints, frame-max codes
(<dom>/codes/<key>_max.npy). Verification: the dict json loads and names this key (mice: has 'picks' incl. 'sgap_pos';
ants: both directions), the stability json lists the key, the frame-max codes file exists. Fails loud otherwise.
usage: v211_clean.py --dom D --key K
"""
import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / 'results/vision/eci_v2_11'
BEE = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_11')

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dom', required=True)
    p.add_argument('--key', required=True)
    a = p.parse_args()
    d = json.loads((OUT / a.dom / 'dicts' / f'{a.key}.json').read_text())
    assert d['key'] == a.key
    if a.dom == 'mice':
        assert 'sgap' in d['picks'] and 'sgap_pos' in d['picks'], d['picks'].keys()
    else:
        assert set(d['dirs']) == {'A2B', 'B2A'}
    st = json.loads((OUT / 'stab' / f"{a.dom}_{a.key.rsplit('_s', 1)[0]}.json").read_text())
    assert a.key in st['keys']
    assert (BEE / a.dom / 'codes' / f'{a.key}_max.npy').exists()
    freed = 0
    for suf in ('_raw.npy', '_pon.npy'):
        f = BEE / a.dom / 'cache' / f'{a.key}{suf}'
        if f.exists():
            freed += f.stat().st_size
            f.unlink()
    print(f'clean {a.dom} {a.key}: verified, freed {freed / 1e9:.1f} GB', flush=True)
