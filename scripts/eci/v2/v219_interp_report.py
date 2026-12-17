"""ECI v2.19: interpretability table (S1, S2 primary; T1, P1, P2 descriptive; C5) from results/vision/eci_v219/interp.json."""
import json

import numpy as np

import v219_consistency as V

RNG = np.random.default_rng(2191)


def boot_unpaired(a, b, n=5000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    bs = [RNG.choice(b, len(b)).mean() - RNG.choice(a, len(a)).mean() for _ in range(n)]
    return float(b.mean() - a.mean()), [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]


def main():
    d = json.loads((V.OUT / 'interp.json').read_text())
    base = d['P1_random_baseline_cosine']
    L = ['# v2.19 interpretability of the NES picks (mice phase transitions), v1 vs frozen v2', '',
         f"Top frames: 16, one per video. Maps on a common 32 x 32 grid (v1: published explorer maps; v2: recomputed, "
         f"identity max |map max - stored code| = {d['v2_map_identity_max_abs_diff']:.4f}). P1 random-frame baseline "
         f"cosine {base:.3f}. Annotated base rates: nose-nose {d['base_rates_annotated']['nose-nose']:.4f}, nose-tail "
         f"{d['base_rates_annotated']['nose-tail']:.4f} ({d['n_annotated_analysed_frames']} annotated analysed frames).", '']
    summ = {}
    for b in ('256', 'full'):
        L += [f'## pick set at budget {b}', '', '| metric | v1 median (mean) | v2 median (mean) | v2 - v1 means [95% CI] |',
              '|---|---|---|---|']
        vals = {}
        for m in ('v1', 'v2'):
            N = d['models'][m]['neurons']
            js = [str(j) for j in d['models'][m]['sets'][b]]
            g = lambda k, f=lambda x: x: [f(N[j][k]) for j in js if k in N[j] and np.isfinite(N[j][k])]
            vals[m] = {'S1': g('S1_eff_area'), 'S2': g('S2_blob_share'), 'P1': [x - base for x in g('P1_cosine')],
                       'duty': g('duty'), 'run': g('runlen_s'),
                       'lnn': [N[j]['P2'].get('lift_nose_nose', np.nan) for j in js],
                       'lnt': [N[j]['P2'].get('lift_nose_tail', np.nan) for j in js],
                       'nmap': sum(1 for j in js if 'S1_eff_area' in N[j]), 'n': len(js)}
        for k, lab, prim in (('S1', 'S1 effective area (share of frame; lower = more localised) PRIMARY', 1),
                             ('S2', 'S2 single-blob share (higher = one place) PRIMARY', 1),
                             ('P1', 'P1 top-frame purity, cosine minus random (DINOv3; biased to v2)', 0),
                             ('duty', 'T1 duty cycle (share of frames with code > 0)', 0),
                             ('run', 'T1 mean active-run length (s)', 0),
                             ('lnn', 'P2 nose-nose lift in top 1% annotated frames', 0),
                             ('lnt', 'P2 nose-tail lift in top 1% annotated frames', 0)):
            a, c = vals['v1'][k], vals['v2'][k]
            dd = boot_unpaired(a, c) if prim else None
            if prim:
                summ[f'{b}_{k}'] = dd
            L.append(f"| {lab} | {np.median(a):.4g} ({np.mean(a):.4g}) | {np.median(c):.4g} ({np.mean(c):.4g}) | "
                     + (f"{dd[0]:+.4f} [{dd[1][0]:+.4f}, {dd[1][1]:+.4f}]" if dd else '') + ' |')
        L.append(f"| n picks (with maps) | {vals['v1']['n']} ({vals['v1']['nmap']}) | {vals['v2']['n']} ({vals['v2']['nmap']}) | |")
        L.append('')
    L += ['## per pick', '', '| model | neuron | in 256 set | S1 | S2 | P1 - base | duty | run (s) | lift nose-nose | lift nose-tail |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for m in ('v1', 'v2'):
        for j, x in sorted(d['models'][m]['neurons'].items(), key=lambda t: int(t[0])):
            f = lambda k: f"{x[k]:.3g}" if k in x else '-'
            L.append(f"| {m} | #{j} | {'Y' if int(j) in d['models'][m]['sets']['256'] else ''} | {f('S1_eff_area')} | "
                     f"{f('S2_blob_share')} | {(x['P1_cosine'] - base) if 'P1_cosine' in x else float('nan'):.3f} | "
                     f"{x['duty']:.2f} | {x['runlen_s']:.2f} | {x['P2'].get('lift_nose_nose', float('nan')):.2f} | "
                     f"{x['P2'].get('lift_nose_tail', float('nan')):.2f} |")
    L += ['', '## C5 content match (Pearson r over 200,000 analysed frames of the frame-max code)', '',
          '| pick | best match in other model | r | top 3 |', '|---|---|---|---|']
    for k, v in d['C5'].items():
        L.append(f"| {k} | #{v['best_other']} | {v['r']:.3f} | {v['top3']} |")
    (V.OUT / 'interp.md').write_text('\n'.join(L))
    (V.OUT / 'interp_summary.json').write_text(json.dumps(summ, indent=1))
    print('\n'.join(L))


if __name__ == '__main__':
    main()
