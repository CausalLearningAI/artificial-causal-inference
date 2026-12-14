"""
v2.12a audit, PART B inputs: per-video summaries of EVERY neuron of one dictionary on all 432 mice v1 videos (the NES
layout, dataset/mice/v1/annotations.csv row order) and of the human labels on the 144 annotated videos. CPU job.

Per video and window ('full' = all frames of the video; 'last' = its last 4,500 frames = minutes 15-30 of a
habituation video, identical to 'full' for odour / post videos):
  mean activation of the per-frame max code (= the NES per-video mean activation);
  for each behaviour b (nose-nose, nose-tail), with the neuron thresholded at the rate-matched level thr_b fixed on
  SG's pools in part A (v212a_align.py; positive = code >= thr_b): TOTAL TIME (% of the window's frames), NUMBER OF EVENTS (events/min),
  LATENCY to the first event (s from the window start; censored at the window length), mean event DURATION (s; 0 when
  there is no event). Events = maximal runs of consecutive positive frames (min 1 frame, no merging) = the human
  bout rule of scripts/mice_behavior/build_estimates.py.
Humans: the same 4 summaries from src/mice_behavior/truth.read_truth (nose-nose = Y_nn | Y_np, nose-tail = Y_nt);
  duration NaN (not 0) when the human recorded no event.
-> results/vision/eci_v212a/phase/<name>.npz
usage: v212a_phase.py --name v1|s2901 --codes CODES_MAX.npy --align-npz results/.../<key>_neurons.npz
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference')
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(REPO))
from eci.domain import get_domain  # noqa: E402
from src.mice_behavior.truth import read_truth  # noqa: E402

sys.path.insert(0, str(REPO / 'scripts/eci/v2'))
from v212a_align import SUMS, video_sums  # noqa: E402

OUT = REPO / 'results/vision/eci_v212a/phase'
BEH = ('nose_nose', 'nt')
NM = 4500


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True)
    p.add_argument('--codes', required=True)
    p.add_argument('--align-npz', required=True)
    a = p.parse_args()
    t0 = time.time()
    D = get_domain('mice')
    des = D.load_design()
    assert len(des) == 432
    Z = np.load(a.codes, mmap_mode='r')
    W = Z.shape[1]
    assert Z.shape[0] == int(des.row_end.max()), (Z.shape, des.row_end.max())
    al = np.load(a.align_npz)
    thr = {b: al[f'thr_{b}'].astype(np.float32) for b in BEH}
    assert len(thr['nt']) == W
    nv = len(des)
    out = {'observation_id': des.observation_id.values.astype(str), 'pool': des.pool.values.astype(str),
           'genotype': des.genotype.values.astype(str), 'stage': des.stage.values.astype(int)}
    for w in ('full', 'last'):
        out[f'mean_{w}'] = np.zeros((nv, W), np.float32)
        for b in BEH:
            for s in SUMS:
                out[f'{s}_{b}_{w}'] = np.zeros((nv, W), np.float32)
    for i, (r0, r1) in enumerate(zip(des.row_start.values, des.row_end.values)):
        Xv = np.asarray(Z[r0:r1], np.float32)
        for w, Xw in (('full', Xv), ('last', Xv[-NM:])):
            out[f'mean_{w}'][i] = Xw.mean(0)
            for b in BEH:
                o = video_sums(Xw >= thr[b][None, :], np.array([0, len(Xw)]))
                for s in SUMS:
                    out[f'{s}_{b}_{w}'][i] = o[s][0]
        if i % 48 == 0:
            log(f'  video {i}/{nv} ({time.time() - t0:.0f}s)')
    # humans
    H = read_truth().sort_values(['observation_id', 'frame_idx'])
    lab = {'nose_nose': 'Y_nn', 'nt': 'Y_nt'}
    for w in ('full', 'last'):
        for b in BEH:
            for s in SUMS + ('frac',):
                out[f'h_{s}_{b}_{w}'] = np.full(nv, np.nan)
    idx = {o: i for i, o in enumerate(out['observation_id'])}
    n_ann = 0
    for oid, g in H.groupby('observation_id', sort=False):
        i = idx[oid]
        n_ann += 1
        assert (np.diff(g.frame_idx.values) == 1).all() and len(g) == des.n_frames.values[i], oid
        for w in ('full', 'last'):
            gw = g if w == 'full' else g.iloc[-NM:]
            for b in BEH:
                y = gw[lab[b]].values > 0.5
                o = video_sums(y[:, None], np.array([0, len(y)]))
                for s in SUMS:
                    out[f'h_{s}_{b}_{w}'][i] = o[s][0, 0]
                if o['events'][0, 0] == 0:
                    out[f'h_duration_{b}_{w}'][i] = np.nan
                out[f'h_frac_{b}_{w}'][i] = y.mean()
    assert n_ann == 144, n_ann
    # identity check: codes of this file vs the part-A cache. With the same codes, the rate-matched threshold gives a
    # positive fraction on SG's videos = the human SG prevalence (for neurons whose threshold is above 0)
    import json
    aj = json.loads(Path(a.align_npz.replace('_neurons.npz', '.json')).read_text())
    sgv = set(al['video_obs'][al['video_sg']])
    m = np.isin(out['observation_id'], list(sgv))
    assert m.sum() == len(sgv) == 66
    nf = des.n_frames.values[m].astype(float)
    chk = {}
    for b in BEH:
        frac = (out[f'time_{b}_full'][m] * nf[:, None]).sum(0) / 100 / nf.sum()
        ok = al['eligible'] & (al[f'thr_{b}'] > 0) & (frac > 0)
        kth_pos = ok & (np.abs(frac - aj['prev_sg'][b]) < 0.5 * aj['prev_sg'][b])
        chk[b] = {'prev_sg': aj['prev_sg'][b], 'median_frac': float(np.median(frac[ok])),
                  'share_within_10pct': float(np.mean(np.abs(frac[ok] / aj['prev_sg'][b] - 1) < 0.10)),
                  'n': int(ok.sum()), 'n_near': int(kth_pos.sum())}
    log('identity check (positive fraction on SG videos vs SG prevalence):', chk)
    out['identity_check'] = np.array(json.dumps(chk))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f'{a.name}.npz', **out)
    log(f'{a.name}: done, {nv} videos x {W} neurons, {n_ann} annotated ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
