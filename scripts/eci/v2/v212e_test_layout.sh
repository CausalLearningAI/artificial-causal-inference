#!/bin/bash
# v2.12e layout unit test (CPU, synthetic, no token reads): for mice, ants and frogs, fake shards in the encode output format
# (plan <dom>_n24, 4 columns, value of row f of video v = fp16(v_id + f / 2^16) pattern, n_fg = f mod 300) -> v212e_codes.py
# layout -> every layout row must hold the value of its own (video, frame) and n_fg; frogs -> both frogs and tadpoles layouts.
#   sbatch scripts/eci/v2/v212e_test_layout.sh
#SBATCH --job-name=v212e_test_layout
#SBATCH --partition=defaultp
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --exclude=eta295,eta310,eta380
#SBATCH --output=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference/results/vision/eci_v212e/logs/%x_%j.out
set -euo pipefail
module load conda
conda activate crl
export PYTHONUNBUFFERED=1
REPO=/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference
cd $REPO
ROOT=/localhome/$USER/${SLURM_JOB_ID}_lay
trap 'rm -rf $ROOT' EXIT
for DOM in mice ants frogs; do
  python - $DOM $ROOT <<'EOF'
import json, sys
import numpy as np
dom, root = sys.argv[1], sys.argv[2]
p = json.load(open(f'results/vision/eci_v212e/plan/{dom}_n24.json'))
sh = f'{root}/{dom}/shards'
import os; os.makedirs(sh, exist_ok=True)
vid = 0
for t, task in enumerate(p['tasks']):
    rows, X, N, r0 = [], [], [], 0
    for s, o, T, _ in task:
        f = np.arange(T)
        X.append(np.stack([(vid + (f % 1024) / 1024.0)] * 3 + [np.full(T, vid)], 1).astype(np.float16))
        N.append((f % 300).astype(np.int16))
        rows.append([s, o, T, r0]); r0 += T; vid += 1
    np.save(f'{sh}/FAKE_t{t}.npy', np.concatenate(X)); np.save(f'{sh}/n_fg_t{t}.npy', np.concatenate(N))
    json.dump({'videos': rows}, open(f'{sh}/index_t{t}.json', 'w'))
print(dom, 'fake shards:', vid, 'videos')
EOF
  python -u scripts/eci/v2/v212e_codes.py layout --dom $DOM --key FAKE --plan results/vision/eci_v212e/plan/${DOM}_n24.json \
    --shards $ROOT/$DOM/shards --out $ROOT/out --local $ROOT/loc
  python - $DOM $ROOT <<'EOF'
import json, sys
import numpy as np
import pandas as pd
sys.path.insert(0, 'scripts/eci/v2')
import v212e_codes as C
dom, root = sys.argv[1], sys.argv[2]
p = json.load(open(f'results/vision/eci_v212e/plan/{dom}_n24.json'))
vid_of = {}
for task in p['tasks']:
    for s, o, T, _ in task:
        vid_of[(s, o)] = len(vid_of)
if dom in ('mice', 'ants'):
    lay = pd.read_parquet(C.BEEN / dom / 'layout.parquet')
    targets = {dom: [(s, o, int(l), int(T)) for s, o, l, T in zip(lay.series, lay.obs, lay.ann_lo, lay['T'])]}
else:
    targets = {}
    for nd, (ser, ann) in C.FROG_LAYOUT.items():
        A = pd.read_csv(ann, usecols=['observation_id'])
        o = A.observation_id.values
        st = np.flatnonzero(np.r_[True, o[1:] != o[:-1]]); en = np.r_[st[1:], len(A)]
        targets[nd] = [(ser, o[lo], int(lo), int(hi - lo)) for lo, hi in zip(st, en)]
bad = 0
for nd, tl in targets.items():
    d = f'{root}/out/{nd}/nes_codes/v2tmp_FAKE'
    Y = np.load(f'{d}/codes_max.npy'); G = np.load(f'{d}/n_fg.npy')
    for s, o, lo, T in tl:
        f = np.arange(T); v = vid_of[(s, o)]
        want = np.stack([(v + (f % 1024) / 1024.0)] * 3 + [np.full(T, v)], 1).astype(np.float16)
        bad += int(not np.array_equal(Y[lo:lo + T], want)) + int(not np.array_equal(G[lo:lo + T], (f % 300).astype(np.int16)))
    assert len(Y) == tl[-1][2] + tl[-1][3] and Y.shape[1] == 4
    print(f'LAYOUT TEST {nd}: {len(tl)} videos, {len(Y):,} rows, mismatching videos {bad}', 'PASS' if bad == 0 else 'FAIL', flush=True)
    assert bad == 0
EOF
done
echo "layout test done $(date -Is)"
