"""
ECI v2.21 interpretability audit: token-level activity of the frozen-v2 discovery neurons (why the page's v2 heat maps look
"almost empty"). CPU only. Uses scripts/eci/v2/v2f_heat.py Enc (stored DINOv3 tokens -> frozen PREDk16 SAE, the same input
path as the NES frame codes; never re-extracts embeddings).

Sample: every video of the domain, NB blocks of BL consecutive frames at fixed relative positions (0.3 and 0.7 of the
video by default). Per sampled frame: n mask tokens; per discovery neuron j: frame max code (== the NES frame code),
number of tokens with code > 0, sum of codes over tokens.
  steps: run --dom mice --task t --ntask n  -> <BEE>/act_<dom>_t<t>.npz ;  merge --dom mice --ntask n -> results/vision/eci_v221/activity_<dom>.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
BEE = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_v221')
OUT = REPO / 'results/vision/eci_v221'
KEY = {'mice': 'PREDk16_s2901', 'ants': 'PREDk16_s2903'}
RES = {'mice': 'v2f_mice_raw/v2tmp_PREDk16_s2901', 'ants': 'v2f_ants_raw/v2tmp_PREDk16_s2903'}
K = 8  # top frames per neuron, as the page (one per video)


def neurons(dom):
    """frozen-v2 discoveries of the v2.20 page at budget <= 256: NES p rule (measure.json) U NESS (dines summary.csv)."""
    import pandas as pd
    M = json.loads((REPO / 'results/vision/eci_v220/measure.json').read_text())
    js = set()
    for k, v in M['picks'].items():
        d, m, r, ro, b, c = k.split('|')
        if d == dom and m == 'v2' and r == 'p' and int(b) <= 256:
            js |= {int(x[0]) for x in v}
    s = pd.read_csv(REPO / 'results/vision/eci_atlas_v220/res' / RES[dom] / 'dines/summary.csv')
    js |= {int(x) for x in s[s.neuron.notna() & (s.prefix <= 256)].neuron}
    return sorted(js)


def cmd_run(a):
    import v2f_heat as H
    E = H.Enc(a.dom, KEY[a.dom])
    js = np.array(neurons(a.dom))
    R, NM, MX, NA, SM = [], [], [], [], []
    t0 = time.time()
    for vi in range(a.task, len(E.lay), a.ntask):
        ser, obs, lo, T = E.lay.iloc[vi][['series', 'obs', 'ann_lo', 'T']]
        lo, T = int(lo), int(T)
        for q in a.pos:
            i0 = int(min(max(E.L, q * T), T - E.L - a.bl))
            cc, fi, pos = E.encode(ser, obs, i0, i0 + a.bl, T)
            cj = cc[:, js]
            for f in range(i0, i0 + a.bl):
                k = fi == f
                c = cj[k]
                R.append(lo + f)
                NM.append(int(k.sum()))
                MX.append(c.max(0) if len(c) else np.zeros(len(js), np.float32))
                NA.append((c > 0).sum(0))
                SM.append(c.sum(0))
        if vi % (8 * a.ntask) == a.task:
            print(time.strftime('%H:%M:%S'), f'video {vi}/{len(E.lay)} frames {len(R)} ({time.time() - t0:.0f}s, '
                  f'{E.ntok / max(time.time() - t0, 1e-9):.0f} tokens/s)', flush=True)
    BEE.mkdir(parents=True, exist_ok=True)
    np.savez(BEE / f'act_{a.dom}_t{a.task}.npz', js=js, rows=np.array(R), n_mask=np.array(NM, np.int32),
             fmax=np.stack(MX).astype(np.float32), n_act=np.stack(NA).astype(np.int32), fsum=np.stack(SM).astype(np.float32))
    # identity: frame max == stored NES frame code (fp16)
    st = np.asarray(E.codes[np.array(R)][:, js], np.float32)
    d = np.abs(np.stack(MX) - st)
    print(f'done task {a.task}: {len(R)} frames, identity max |fmax - stored code| {d.max():.4g} '
          f'(share > 0.05: {(d > 0.05).mean():.5f}) ({time.time() - t0:.0f}s)', flush=True)


def cmd_merge(a):
    Z = [np.load(BEE / f'act_{a.dom}_t{t}.npz') for t in range(a.ntask)]
    js = Z[0]['js']
    rows = np.concatenate([z['rows'] for z in Z])
    nm = np.concatenate([z['n_mask'] for z in Z])
    mx = np.concatenate([z['fmax'] for z in Z])
    na = np.concatenate([z['n_act'] for z in Z])
    sm = np.concatenate([z['fsum'] for z in Z])
    # video of each sampled frame (for one-per-video top-K)
    import pandas as pd
    lay = pd.read_parquet(Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_nes') / a.dom / 'layout.parquet')
    vid = np.searchsorted(lay.ann_lo.values, rows, side='right') - 1
    G = 64 if a.dom == 'mice' else 52
    out = {'dom': a.dom, 'frames': int(len(rows)), 'videos': int(len(np.unique(vid))), 'neurons': [int(x) for x in js],
           'mask_tokens_per_frame_median': float(np.median(nm)), 'per_neuron': {}}

    def topk(score, j):
        o = np.argsort(-score)
        seen, pick = set(), []
        for i in o:
            if score[i] <= 0:
                break
            if vid[i] in seen:
                continue
            seen.add(vid[i])
            pick.append(i)
            if len(pick) == K:
                break
        return np.array(pick, int)

    agg = {k: [] for k in ('fire', 'nact_when_active', 'share_mask_when_active', 'single_token_share',
                           'top_max_nact', 'top_sum_nact', 'top_max_fmax', 'top_sum_fmax')}
    for i, j in enumerate(js):
        act = mx[:, i] > 0
        a_ = na[act, i]
        sh = a_ / np.maximum(nm[act], 1)
        tmx, tsm = topk(mx[:, i], j), topk(sm[:, i], j)
        d = {'fire_frames': float(act.mean()), 'n_active_tokens_when_active_median': float(np.median(a_)) if len(a_) else 0,
             'share_of_mask_when_active_median': float(np.median(sh)) if len(sh) else 0,
             'single_token_frames_share_of_active': float((a_ == 1).mean()) if len(a_) else 0,
             'top8_by_max': {'n_active_tokens_median': float(np.median(na[tmx, i])), 'fmax_median': float(np.median(mx[tmx, i]))},
             'top8_by_sum': {'n_active_tokens_median': float(np.median(na[tsm, i])), 'fmax_median': float(np.median(mx[tsm, i]))},
             'top8_overlap_videos': int(len(set(vid[tmx]) & set(vid[tsm])))}
        out['per_neuron'][int(j)] = d
        agg['fire'].append(d['fire_frames'])
        agg['nact_when_active'].append(d['n_active_tokens_when_active_median'])
        agg['share_mask_when_active'].append(d['share_of_mask_when_active_median'])
        agg['single_token_share'].append(d['single_token_frames_share_of_active'])
        agg['top_max_nact'].append(d['top8_by_max']['n_active_tokens_median'])
        agg['top_sum_nact'].append(d['top8_by_sum']['n_active_tokens_median'])
        agg['top_max_fmax'].append(d['top8_by_max']['fmax_median'])
        agg['top_sum_fmax'].append(d['top8_by_sum']['fmax_median'])
    out['median_over_neurons'] = {k: float(np.median(v)) for k, v in agg.items()}
    out['grid'] = G
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'activity_{a.dom}.json').write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ('dom', 'frames', 'videos', 'mask_tokens_per_frame_median', 'median_over_neurons')}, indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('step', choices=('run', 'merge'))
    p.add_argument('--dom', required=True, choices=('mice', 'ants'))
    p.add_argument('--task', type=int, default=0)
    p.add_argument('--ntask', type=int, default=1)
    p.add_argument('--bl', type=int, default=50)
    p.add_argument('--pos', type=float, nargs='+', default=[0.3, 0.7])
    a = p.parse_args()
    {'run': cmd_run, 'merge': cmd_merge}[a.step](a)
