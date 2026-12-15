"""v2.15: run the v2.13 clip-gallery tool (v213_clips.py, imported unchanged) with its output root redirected to
results/vision/eci_v215/clips (so the v2.13 worker's gallery index is not touched). Same arguments as v213_clips.py.
Ants V / VPk16 dictionaries: the 5 fps frame codes (rows = v2.5 ants rows.parquet) come from eci_codes/v2_15/ants/codes
(written by v215_codes.py build), because v2.1 stored ants V codes in another row layout."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v213_clips as M  # noqa: E402

M.OUT = M.REPO / 'results/vision/eci_v215/clips'
B15 = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_15')
_raw0 = M.raw_source


def raw_source(dom, key, js):
    if dom == 'ants' and key.split('_s')[0] in ('V', 'VPk16'):
        return B15 / 'ants' / 'codes' / f'{key}_max.npy'
    return _raw0(dom, key, js)


M.raw_source = raw_source
if __name__ == '__main__':
    M.main()
