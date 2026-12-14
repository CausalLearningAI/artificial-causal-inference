"""
ECI v2.12d (discoveries): NESS (= DINES, src/eci/dines.py, driver scripts/eci/atlas_v37_methods.py, settings decided
2026-10-16: alpha 0.05, delta 0, Bonferroni gate, ridge learner, W = per-video mean n_fg) on ONE v2 NES result set that
lives outside the domain trees, e.g. results/vision/eci_v212d/<dom>/nes/<sae> or results/vision/eci_v2_nes/<dom>/nes/<sae>,
with its codes on BeeGFS (--codes-root, only n_fg.npy is read there).

The driver is run unchanged as a module; in-memory patches only (no file of the tree is edited):
  parse_res        -> (domain, ANTS_ECI, domain_key) from --dom instead of the path (mice, ants = eci30 layout, frogs =
                      juveniles, tadpoles = 44-48 r4 layout)
  Domain           codes_root -> --codes-root; nes_root -> the result set's parent (the driver's mice path check)
  tadpoles         TADPOLE_TAG=_r4, contrasts WT vs FoxP1 / WT vs En1 and the r4 QC exclusion, exactly as
                   scripts/eci/tadpole_r4_nes.py (that dispatcher runs its target at import, so it cannot be imported)
Usage (inside a job, from a git-archive code tree; NES_CODE_ROOT = that tree):
  python v212d_ness.py --dom mice --codes-root <BEE>/v2_nes/mice/nes_codes -- --res <res> --out-root <out> --workers 16
"""
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get('NES_CODE_ROOT') or Path(__file__).resolve().parents[3])
KEYS = {'mice': ('mice', None, 'mice'), 'ants': ('ants', 'eci30', 'ants_eci30'), 'frogs': ('frogs', None, 'frogs'),
        'tadpoles': ('tadpoles', None, 'frogs_tadpole')}
TAD_CONTRASTS = (('WT', 'FoxP1'), ('WT', 'En1'))
TAD_QC = Path('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_rollout_r4/frogs_tadpole/qc.json')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dom', required=True, choices=tuple(KEYS))
    ap.add_argument('--codes-root', required=True)
    a, rest = ap.parse_known_args()
    rest = [x for x in rest if x != '--']
    dom, ants_eci, dkey = KEYS[a.dom]
    if dom == 'tadpoles':
        os.environ['TADPOLE_TAG'] = '_r4'
    if ants_eci:
        os.environ['ANTS_ECI'] = ants_eci
    sys.path.insert(0, str(ROOT / 'src'))
    import eci.domain as Dm
    res = Path(rest[rest.index('--res') + 1]).resolve()
    _get = Dm.get_domain
    cr = Path(a.codes_root)

    def get_domain(name='mice', analysis_set='core'):
        D = _get(name, analysis_set)
        type(D).codes_root = property(lambda self: cr)
        type(D).nes_root = res.parent
        return D

    Dm.get_domain = get_domain
    if dom == 'tadpoles':
        Dm.TadpolesDomain.CONTRASTS = TAD_CONTRASTS
        excl = set(json.loads(TAD_QC.read_text())['excluded'])
        _load = Dm.TadpolesDomain.load_design

        def _load_qc(self):
            d = _load(self)
            d = d[~d['observation_id'].isin(excl)].reset_index(drop=True)
            d['obs_row'] = np.arange(len(d))
            return d

        Dm.TadpolesDomain.load_design = _load_qc
        assert str(Dm.TadpolesDomain.eci_dir).endswith('eci_tadpole_r4'), Dm.TadpolesDomain.eci_dir
    spec = importlib.util.spec_from_file_location('atlas_v37_methods', ROOT / 'scripts/eci/atlas_v37_methods.py')
    M = importlib.util.module_from_spec(spec)
    sys.modules['atlas_v37_methods'] = M  # the process pool pickles M.task by module name
    spec.loader.exec_module(M)
    M.parse_res = lambda r: (dom, ants_eci, dkey)
    print(f'[v212d_ness] code root {ROOT}; dom {dom} key {dkey}; codes_root {cr}; res {res}', flush=True)
    sys.argv = [str(ROOT / 'scripts/eci/atlas_v37_methods.py')] + rest
    M.main()


if __name__ == '__main__':
    main()
