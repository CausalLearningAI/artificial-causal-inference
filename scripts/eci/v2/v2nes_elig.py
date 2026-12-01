"""
ECI v2-temporary NES, POST HOC eligibility filter (user request 2026-12-01): a neuron is eligible iff its frame code is
> 0 on >= 0.2% of ALL frames of the domain's NES layout (label-free; the 0.2% firing floor of the v2.5-v2.9 alignment
work). Writes a copy of a codes folder with the ineligible columns set to 0: NES drops zero-variance neurons before the
search (src/eci/nes.py active_neurons; n_tested = the survivors), so Bonferroni runs over the eligible neurons only and the
neuron ids / Matryoshka prefixes are unchanged.
  python v2nes_elig.py --src <codes dir> --dst <codes dir>     (CPU job; reads codes_max.npy twice)
"""
import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

MIN_FIRE = 0.002


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--dst', required=True)
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    assert (src / 'DONE').exists()
    X = np.load(src / 'codes_max.npy', mmap_mode='r')
    n, m = X.shape
    t0 = time.time()
    cnt = np.zeros(m, np.int64)
    for r0 in range(0, n, 100_000):
        cnt += (np.asarray(X[r0:r0 + 100_000]) > 0).sum(0)
    fire = cnt / n
    keep = fire >= MIN_FIRE
    tmp = dst.with_name(dst.name + '.tmp')
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    Y = np.lib.format.open_memmap(tmp / 'codes_max.npy', 'w+', X.dtype, (n, m))
    for r0 in range(0, n, 100_000):
        b = np.asarray(X[r0:r0 + 100_000]).copy()
        b[:, ~keep] = 0
        Y[r0:r0 + 100_000] = b
    Y.flush()
    del Y
    shutil.copy(src / 'n_fg.npy', tmp / 'n_fg.npy')
    prefixes = [p for p in (128, 256, 512, 1024, 2048, 4096) if p <= m]
    info = {'src': str(src), 'rule': f'frame code > 0 on >= {MIN_FIRE:.1%} of all {n:,} layout frames', 'latents': m,
            'eligible': int(keep.sum()), 'eligible_by_prefix': {str(p): int(keep[:p].sum()) for p in prefixes},
            'firing_fraction_quantiles': {str(q): float(np.quantile(fire, q)) for q in (0, .1, .5, .9, 1)},
            'never_fire': int((cnt == 0).sum()), 'ineligible': np.flatnonzero(~keep).tolist(),
            'firing_fraction': fire.round(6).tolist(), 'elapsed_s': time.time() - t0}
    cfg = json.loads((src / 'config.json').read_text()) if (src / 'config.json').exists() else {}
    cfg.update({'sae': dst.name, 'parent_codes': str(src), 'eligibility': {k: v for k, v in info.items()
                                                                           if k not in ('ineligible', 'firing_fraction')}})
    (tmp / 'config.json').write_text(json.dumps(cfg, indent=1))
    (tmp / 'eligibility.json').write_text(json.dumps(info))
    shutil.rmtree(dst, ignore_errors=True)
    tmp.rename(dst)
    (dst / 'DONE').touch()
    print(json.dumps({k: v for k, v in info.items() if k not in ('ineligible', 'firing_fraction')}), flush=True)


if __name__ == '__main__':
    main()
