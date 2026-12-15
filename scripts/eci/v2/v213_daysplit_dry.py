"""Dry test for v213_daysplit.py on 3 videos: label build by frame_idx, eval-table columns, v1 reference rows, V daycodes frames."""
import sys
from pathlib import Path
import numpy as np
R = Path('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference')
for p in (R / 'src', R, R / 'scripts/eci/v2'):
    sys.path.insert(0, str(p))
from eci.domain import get_domain
from src.mice_behavior.truth import read_truth
import v28_audit_neurons as A
des = get_domain('mice').load_design().set_index('observation_id')
H = read_truth()
print('truth cols', list(H.columns), len(H))
F, _ = A.C.mice_table()
print('table cols', [c for c in F.columns if c in ('obs', 'fi', 'sg', 'y_nose_nose', 'y_nt')], len(F), 'sg rows', int(F.sg.sum()))
ref1 = np.load('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_12s/first512/v1_s0.npy', mmap_mode='r')
print('ref1', ref1.shape, 'table rows', len(F), 'index max', F.index.max())
for o in sorted(F[F.sg.values].obs.unique())[:3]:
    n = int(des.n_frames[o]); f0 = n - 4500 if o.endswith('_H') else 0
    samp = np.arange(f0, n); samp = samp[samp % 5 == 0]
    g = H[H.observation_id == o]
    full = np.zeros(n, bool); full[g.frame_idx.values.astype(int)] = g.Y_nn.values > 0.5
    z = np.load(f'/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_13/daycodes/V_s1001/{o}.npz')
    ft = F[F.obs.values == o]
    keep = (ft.fi.values % 5 == 0) & (ft.fi.values >= f0)
    agree = (full[ft.fi.values[keep]] == ft.y_nose_nose.values[keep].astype(bool)).mean()
    print(o, 'n', n, 'samples', len(samp), 'daycodes frames ok', bool((z['frames'] == samp).all()),
          'id', int(z['id_n']), int(z['id_bad']), 'label coverage', np.isin(samp, g.frame_idx.values).mean().round(4),
          'truth vs table nose-nose agreement', round(float(agree), 4))
