"""
ECI v2.24 annotation-recovery audit: tables for report.md from results/vision/eci_v224_annalign/{contrast.json,
align_<dom>_<model>.{json,npz}, pervideo_<dom>.csv} (scripts/eci/v2/v224_annalign.py) plus the per-video NES caches.
Light (login node OK). Writes tables.md and validity.json next to the inputs.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v224_annalign as V  # noqa: E402

OUT = V.OUT
C = json.loads((OUT / 'contrast.json').read_text())
STAGE = {1: 'social hab', 2: 'social odour', 3: 'social post', 4: 'fear hab', 5: 'fear odour', 6: 'fear post'}
LBL = {'mice': ['nn', 'np', 'nt'], 'ants': ['groom_any', 'Y2F', 'B2F']}
SHORT = {'nn': 'nose-nose mutual', 'np': 'nose-nose directional', 'nt': 'nose-tail', 'nn_or_np': 'nose-nose either',
         'groom_any': 'grooming either', 'Y2F': 'grooming by yellow', 'B2F': 'grooming by blue'}


def title(dom, aid):
    if dom == 'ants':
        return aid
    f = aid.split('_')
    if aid.startswith('A_'):
        s0, s1 = map(int, f[2].split('to'))
        return f'{f[1]} {STAGE[s0]} -> {STAGE[s1]}'
    if aid.startswith('B_'):
        return f'het vs wt, {STAGE[int(aid[-1])]}'
    s0, s1 = map(int, f[1].split('to'))
    return f'het-wt change {STAGE[s0]} -> {STAGE[s1]}'


def fmt(x):
    if x is None:
        return 'n/a'
    eff, t, p, nc, nt = x
    star = '**' if p < 0.05 else ''
    return f'{star}{eff:+.4f} (p {p:.3g}){star}'


def fmtb(x):
    if x is None:
        return 'n/a'
    eff, t, p, nc, nt = x
    star = '**' if p < 0.05 else ''
    return f'{star}{eff:+.2f} (p {p:.3g}){star}'


lines = []
w = lines.append
# ---------------------------------------------------------------- table 1: annotated effects
for dom in ('mice', 'ants'):
    labs = LBL[dom]
    w(f'\n### Annotated effects, {dom} (time fraction = page check; bouts per minute = the classical outcome)\n')
    w('| contrast | n ctrl / trt | ' + ' | '.join(f'{SHORT[b]}: time frac' for b in labs) + ' | '
      + ' | '.join(f'{SHORT[b]}: bouts/min' for b in labs) + ' |')
    w('|---|---|' + '---|' * (2 * len(labs)))
    for aid, r in C[dom]['v2'].items():
        a = r['annotated']
        n = a.get(f'{labs[0]}_frac')
        nn = f'{n[3]} / {n[4]}' if n else 'n/a'
        w(f'| {title(dom, aid)} | {nn} | ' + ' | '.join(fmt(a.get(f'{b}_frac')) for b in labs) + ' | '
          + ' | '.join(fmtb(a.get(f'{b}_bpm')) for b in labs) + ' |')

# ---------------------------------------------------------------- table 2: the pipeline on each contrast
for dom in ('mice', 'ants'):
    labs = LBL[dom]
    for model in ('v1', 'v2'):
        m_all = 4096 if model == 'v2' else 1024
        w(f'\n### Pipeline, {dom} {model}, mean activation (NES primary). Columns per behaviour: best-aligned neuron '
          f'inside the 256 budget / in the whole dictionary ({m_all}); t, p, rank by |t| (in 256 / in all {m_all}); '
          f'B = passes Bonferroni at its own budget (0.05/256 or 0.05/{m_all})\n')
        w('| contrast | NES pick (256) | neurons passing Bonf. (256 / all) | top t | '
          + ' | '.join(SHORT[b] for b in labs) + ' |')
        w('|---|---|---|---|' + '---|' * len(labs))
        for aid, r in C[dom][model].items():
            x = r['mean']
            cells = []
            for b in labs:
                c1, c2 = x['cand'][f'{b}|256'], x['cand'][f'{b}|{m_all}']
                cells.append(f"#{c1['neuron']} t {c1['t']:+.1f} r{c1['rank_in_256']}{' B' if c1['bonf256'] else ''}"
                             f" / #{c2['neuron']} t {c2['t']:+.1f} p {c2['p']:.2g} r{c2['rank_in_all']}"
                             f"{' B' if c2['bonf_all'] else ''}")
            sel = x['nes_selected_256']
            w(f"| {title(dom, aid)} | {sel if sel is not None else 'no run'} | {x['n_bonf_256']} / {x['n_bonf_all']} | "
              f"#{x['top256']} {x['top256_t']:+.1f} | " + ' | '.join(cells) + ' |')

# ---------------------------------------------------------------- readout validity
val = {}
w('\n### Readout validity: does the per-video NES readout (mean activation) of an aligned neuron track the annotated '
  'behaviour of the same video? Spearman r over annotated videos (levels) and over within-pool transition changes '
  '(mice: 4 transitions x 24 pools = 96 changes)\n')
w('| domain | model | neuron | behaviour | frame AP (half A / B) | base rate | r(video mean, time frac) | '
  'r(video mean, bouts/min) | r(change, change time frac) | r(change, change bouts/min) |')
w('|---|---|---|---|---|---|---|---|---|---|')
for dom in ('mice', 'ants'):
    PV = pd.read_csv(OUT / f'pervideo_{dom}.csv', dtype={'observation_id': str}).set_index('observation_id')
    for model in ('v1', 'v2'):
        mm = V.MODELS[(dom, model)]
        z = np.load(mm['cache'])
        obs = z['observation_id'].astype(str)
        H = np.char.endswith(obs, '_H')
        Z = np.where(H[:, None], z['last__mean'], z['full__mean']) if dom == 'mice' else z['full__mean']
        AJ = json.loads((OUT / f'align_{dom}_{model}.json').read_text())
        npz = np.load(OUT / f'align_{dom}_{model}.npz')
        M = npz['M']
        bl = AJ['behaviours']
        keep = np.isin(obs, PV.index.to_numpy())
        o = obs[keep]
        for b in bl if dom == 'mice' else ['groom_any']:
            bi = bl.index(b)
            apm = np.nanmean(M[:, :, bi, 0], 0)
            for lim in (256, M.shape[1]):
                j = int(np.nanargmax(apm[:lim]))
                v = Z[keep, j]
                fr, bp = PV.loc[o, f'{b}_frac'].to_numpy(), PV.loc[o, f'{b}_bpm'].to_numpy()
                r1, r2 = stats.spearmanr(v, fr)[0], stats.spearmanr(v, bp)[0]
                r3 = r4 = np.nan
                if dom == 'mice':
                    pool, gt, st = V.mice_meta(o)
                    idx = {(p, s): i for i, (p, s) in enumerate(zip(pool, st))}
                    dv, df_, db = [], [], []
                    for (p, s) in idx:
                        if s in (1, 2, 4, 5) and (p, s + 1) in idx:
                            i0, i1 = idx[(p, s)], idx[(p, s + 1)]
                            dv.append(v[i1] - v[i0])
                            df_.append(fr[i1] - fr[i0])
                            db.append(bp[i1] - bp[i0])
                    r3, r4 = stats.spearmanr(dv, df_)[0], stats.spearmanr(dv, db)[0]
                key = f'{dom}|{model}|{b}|#{j}'
                val[key] = {'r_frac': r1, 'r_bpm': r2, 'r_dfrac': r3, 'r_dbpm': r4,
                            'AP': [float(M[0, j, bi, 0]), float(M[1, j, bi, 0])], 'base': AJ['base_rate'][b],
                            'in_budget': j < 256}
                w(f"| {dom} | {model} | #{j} ({'in' if j < 256 else 'outside'} 256) | {SHORT[b]} | "
                  f"{M[0, j, bi, 0]:.3f} / {M[1, j, bi, 0]:.3f} | {np.mean(AJ['base_rate'][b]):.4f} | {r1:+.2f} | "
                  f"{r2:+.2f} | {r3:+.2f} | {r4:+.2f} |")
(OUT / 'validity.json').write_text(json.dumps(val, indent=1))
(OUT / 'tables.md').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
