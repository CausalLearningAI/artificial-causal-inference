"""
ECI v2.12d: full-layout NES codes (mice / ants) for ANY v2 dictionary = scripts/eci/v2/v2nes_codes.py with the
dictionary source and the scoring module as parameters (v2nes_codes hard-codes the v2.9 mice / v2.7 ants checkpoints).
  --eval-module  the version's scoring module that registers the arm and patches the loader before codes run
                 (v29_eval = PREDk / PREDk16 [default]; v211_eval = ISAE / ISAEME with the 2x split view, ...)
  --sae-src      folder holding <key>/sae_theta.pt (linked as <BEE>/<dom>/sae/<key>)
  --ref          optional folder with the version's stored scoring codes <key>_max.npy + rows.parquet (identity check)
Steps and outputs exactly as v2nes_codes.py (rows, codes --task t --ntask n, layout --ntask n) under
/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_nes/<dom>/ (codes in nes_codes/v2tmp_<key>/).
  python v212d_codes.py codes --dom mice --key ISAE_s2901 --eval-module v211_eval \
      --sae-src /mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_11/mice/sae --task 0 --ntask 108
"""
import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2nes_codes as NC  # noqa: E402  (imports v29_eval first; a later --eval-module re-patches on top)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('step', choices=('rows', 'codes', 'layout'))
    p.add_argument('--dom', required=True, choices=('mice', 'ants'))
    p.add_argument('--key', required=True)
    p.add_argument('--eval-module', default='v29_eval')
    p.add_argument('--sae-src', default='')
    p.add_argument('--ref', default='')
    p.add_argument('--task', type=int, default=0)
    p.add_argument('--ntask', type=int, default=1)
    a = p.parse_args()
    if a.eval_module != 'v29_eval':
        importlib.import_module(a.eval_module)
    if a.sae_src:
        NC.SAE_SRC[a.dom] = Path(a.sae_src)
    if a.ref:
        NC.REF[a.dom] = Path(a.ref)
    elif a.sae_src:
        NC.REF[a.dom] = Path(a.sae_src).parent / 'codes'
    sd = NC.BEEN / a.dom / 'sae' / a.key
    if not sd.exists():
        sd.parent.mkdir(parents=True, exist_ok=True)
        sd.symlink_to((NC.SAE_SRC[a.dom] / a.key).resolve())
    {'rows': NC.cmd_rows, 'codes': NC.cmd_codes, 'layout': NC.cmd_layout}[a.step](a)


if __name__ == '__main__':
    main()
