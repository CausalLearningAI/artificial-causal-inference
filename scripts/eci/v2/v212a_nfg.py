"""v2.12a lab check: n_fg (number of mask-v5 animal tokens per frame, from the v2nes full-layout n_fg.npy) aligned to the
edge-excluded mice eval table -> results/vision/eci_v212a/labcheck/nfg_eval.npy (dictionary-independent pseudo-neuron)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v28_audit_neurons as A  # noqa: E402

B = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_nes/mice')
F, _ = A.C.mice_table()
lay = pd.read_parquet(B / 'layout.parquet')
lo = dict(zip(lay.obs, lay.ann_lo))
nfg = np.load(B / 'nes_codes/v2tmp_PREDk16_s2901/n_fg.npy')
idx = F.obs.map(lo).values.astype(np.int64) + F.fi.values
out = nfg[idx]
assert len(out) == len(F) == 863_424
np.save(A.C.REPO / 'results/vision/eci_v212a/labcheck/nfg_eval.npy', out)
print('n_fg eval', out.shape, float(out.mean()), float((out == 0).mean()))
