"""
ECI v2.11 scoring = the v2.5 / v2.9 code with paths redirected to v2.11 (pre-registration scripts/eci/v2/v211_prereg.md).
Models: ISAE / ISAEME s2901-2906. The checkpoint loader of the v2.5 code (src.eci.v2.sae.load) is patched: when a model
folder holds isae_native.pt it returns v211_model.SplitView (8,192 non-negative channels: 2i = relu(z_i), 2i+1 = relu(-z_i)),
so codes / merge / cache / fwdcheck run unchanged. The official rules auc / dist / dist2 (tags, reports) are not run.
usage: v211_eval.py setup | codes / merge --dom D --keys ... | cache / fwdcheck --dom D --key K
"""
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v211_train as T11  # noqa: E402
import v211_model as MD  # noqa: E402

TR = T11.TR
TR.BEE25, TR.OUT25 = T11.BEE211, T11.OUT211
NEW = ('ISAE', 'ISAEME')
for _a in NEW:
    TR.ARMS[_a], TR.DIN[_a] = ('N', 0.0), 1024
TR.SEEDS, TR.MAIN_ARMS = T11.SEEDS, NEW
import v25_eval as EV  # noqa: E402
from src.eci.v2 import sae as SA  # noqa: E402

_load0 = SA.load


def _load(path, dev):
    nat = Path(path).parent / 'isae_native.pt'
    if nat.exists():
        return MD.load_split(nat, dev)
    return _load0(path, dev)


SA.load = _load
B5 = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_5')
REPO5 = T11.REPO / 'results/vision/eci_v2_5'


def setup():
    """frame rows and counts from v2.5 (as v2.7 / v2.9)."""
    for dom in ('mice', 'ants'):
        od = T11.BEE211 / dom / 'codes'
        od.mkdir(parents=True, exist_ok=True)
        for f in ('rows.parquet', 'rows_all.parquet'):
            shutil.copy(B5 / dom / 'codes' / f, od / f)
        T11.OUT211.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO5 / f'{dom}_count.json', T11.OUT211 / f'{dom}_count.json')
    print('setup done', flush=True)


if __name__ == '__main__':
    import argparse
    if sys.argv[1] == 'setup':
        setup()
    elif sys.argv[1] in ('codes', 'merge'):
        p = argparse.ArgumentParser()
        p.add_argument('step')
        p.add_argument('--dom')
        p.add_argument('--keys', default='')
        p.add_argument('--task', type=int, default=0)
        p.add_argument('--ntask', type=int, default=1)
        a = p.parse_args()
        if a.step == 'codes':
            TR.cmd_codes(a)
        else:
            TR.cmd_merge(a)
            od = T11.BEE211 / a.dom / 'codes' / 'parts'
            for k in a.keys.split(','):
                for t in range(a.ntask):
                    f = od / f'{k}_t{t}.npy'
                    if f.exists():
                        os.remove(f)
            print('parts removed', flush=True)
    else:
        p = argparse.ArgumentParser()
        p.add_argument('step', choices=('cache', 'fwdcheck'))
        p.add_argument('--dom', default='mice')
        p.add_argument('--key', default='')
        a = p.parse_args()
        {'cache': EV.cmd_cache, 'fwdcheck': EV.cmd_fwdcheck}[a.step](a)
