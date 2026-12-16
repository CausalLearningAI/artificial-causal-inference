"""
ECI v2.18 ants (pre-registration scripts/eci/v2/v218_prereg.md): the v2.15 ants scorer (v215_ants.py, imported unchanged)
applied to the v2.9 rule pick of the PREDk16 arm (PREDk16_s2903, best selection-half AUROC in both directions, v2.9 table
section 5) with PREDk_s2703 and v1_s0 as references: per-direction held-out metrics and paired differences (2,000
stratified video bootstrap draws). Only additions: PREDk16 code caches (eci_codes/v2_9/ants/cache) and tags
(results/vision/eci_v2_9/ants/tags, pick identity asserted by v215_ants); outputs to results/vision/eci_v218.
usage (Slurm): sbatch -J v218_ants scripts/eci/v2/v215_cpu.sh v218_ants.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v215_ants as A  # noqa: E402

B9 = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_9/ants/cache')
A.TAGS['PREDk16'] = A.REPO / 'results/vision/eci_v2_9/ants/tags'
A.OUT = A.REPO / 'results/vision/eci_v218'
_readout = A.readout


def readout(key, F):
    if key.startswith('PREDk16_'):
        return np.load(B9 / f'{key}_pon.npy'), np.load(B9 / f'{key}_raw.npy').astype(np.float32)
    return _readout(key, F)


A.readout = readout
sys.argv = [sys.argv[0], '--keys', 'PREDk16_s2903,PREDk_s2703,v1_s0', '--tag', 'ants_predk16']
A.main()
