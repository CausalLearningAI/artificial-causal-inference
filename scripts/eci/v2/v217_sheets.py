"""
ECI v2.17 Task 2 (pre-registration scripts/eci/v2/v217_prereg.md): render the top-50 held-out events of a readout
(results/vision/eci_v217/events.json, from v217_score.py) for the failure taxonomy. POST HOC illustration, no selection.

Per event: the full frame cropped to a 512-px square (of the 1024-px store frame) centred on the neuron's maximal patch,
the per-patch code of the neuron as a heat map (conjunction readouts: T in red-yellow, H in blue), border green = a human
label of the behaviour within +-1 s, orange = labelled within +-3 s only, red = none. Title: rank, video, time, the other
behaviour and C12 contact flags.
Outputs (results/vision/eci_v217_failures/):
  <name>_p<i>.png   pages of 10 events at review resolution (for classification by eye)
  <name>_sheet.png  one small 50-event contact sheet
usage (Slurm): scripts/eci/v2/v217_sheets.sh --names 'V_s1001|nn222;V_s1001|nt453'
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v214_contact as VC  # noqa: E402
import v217_encode as E  # noqa: E402

OUT = VC.REPO / 'results/vision/eci_v217_failures'
REP = VC.REPO / 'results/vision/eci_v217'
NAME = {'nose_nose': 'nose-nose', 'nt': 'nose-tail'}


def token_codes(S, key, o, fi):
    """one store frame -> token codes (n, P), mask positions, G, S (E.VIN keys: V input)."""
    import torch
    z = np.load(VC.STORE / 'v1' / o / 'index.npz')
    ptr, idx, fl = z['ptr'], z['idx'].astype(np.int64), z['flag']
    G, Ss = int(z['G']), int(z['S'])
    tokm = np.memmap(VC.STORE / 'v1' / o / 'tok.f16', np.float16, 'r', shape=(int(ptr[-1]), 1024))
    if key.startswith(E.VIN):
        from v214_vamend import feats_fast
        a0, a1 = max(0, fi - 1), min(len(ptr) - 1, fi + 2)
        r0, r1 = int(ptr[a0]), int(ptr[a1])
        tok = np.asarray(tokm[r0:r1])
        fiw = np.repeat(np.arange(a0, a1), np.diff(ptr[a0:a1 + 1]))
        posw = idx[r0:r1]
        sel = ((fl[r0:r1] & 1) > 0) & (fiw == fi)
        x, cd = feats_fast(tok, fiw, posw, sel)
        inp, pos = (x + cd).astype(np.float32), posw[sel]
    else:
        r0, r1 = int(ptr[fi]), int(ptr[fi + 1])
        m = (fl[r0:r1] & 1) > 0
        inp, pos = np.asarray(tokm[r0:r1])[m].astype(np.float32), idx[r0:r1][m]
    return VC.codes_first512(S, torch.from_numpy(inp)).numpy(), pos, G, Ss, int(z['k'][fi])


def fname(name):
    return ''.join(c if c.isalnum() or c in '_-' else '_' for c in name.replace('|', '_')).strip('_')


def spec_of(name, rep):
    """events.json name -> (key, behaviour, latent j, H latent or None, readout text)."""
    key, tag = name.split('|')
    if 'primary' in rep:  # v2.18 report: the PREDk16 picks; comparators v1 / V_s1001 (WC raw)
        if key == rep['primary']['key']:
            r = rep['primary']['behaviours'][tag]
            return key, tag, int(r['neuron']), None, f'{r["setting"]} #{r["neuron"]}'
        j = {('v1', 'nose_nose'): 164, ('v1', 'nt'): 414, ('V_s1001', 'nose_nose'): 222, ('V_s1001', 'nt'): 453}[(key, tag)]
        return ('v1_s0' if key == 'v1' else key), tag, j, None, f'WC/raw #{j}'
    if tag.startswith('x:'):  # exploratory readouts (v217_explore.py): '#J SET/T' or 'CJ(T,H)/T'
        ro = tag[2:]
        if ro.startswith('CJ('):
            t, h = ro[3:ro.index(')')].split(',')
            return key, 'nt', int(t), int(h), ro
        return key, 'nt', int(ro.split()[0][1:]), None, ro
    if tag == 'nt':
        p = rep['task3'][key]['SG2HO']['nt_pick']
        if p['pair']:
            return key, 'nt', p['pair'][0], p['pair'][1], f'{p["setting"]} {p["name"]}'
        return key, 'nt', int(p['name'][1:]), None, f'{p["setting"]} {p["name"]}'
    b = 'nose_nose' if tag.startswith('nn') else 'nt'
    return key, b, int(tag[2:]), None, 'WC/raw' if key != 'PREDk32_s2903' else 'C13/R1'


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser()
    ap.add_argument('--names', required=True)
    ap.add_argument('--rep', default='', help='report dir (default results/vision/eci_v217); v2.18: results/vision/eci_v218')
    a = ap.parse_args()
    global REP
    if a.rep:
        REP = VC.REPO / a.rep
    EV = json.loads((REP / 'events.json').read_text()) if (REP / 'events.json').exists() else {}
    if (REP / 'events_explore.json').exists():
        EV.update(json.loads((REP / 'events_explore.json').read_text()))
    rep = json.loads((REP / 'report.json').read_text()) if (REP / 'report.json').exists() else {}
    pre = 'v218_' if 'primary' in rep else ''
    V13, plans, oc, ROT = VC.plans_rot()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in a.names.split(';'):
        key, b, j, h, ro = spec_of(name, rep)
        S = E.load_saes([key])[key]
        tiles = []
        for e in EV[name]:
            cc, pos, G, Ss, k = token_codes(S, key, e['obs'], e['fi'])
            img = V13.decode_clip('mice', 'v1', e['obs'], [k], Ss, plans, {e['obs']: int(ROT[oc[e['obs']]])})[0]
            mp = np.zeros(G * G, np.float32)
            mp[pos] = cc[:, j]
            mh = None
            if h is not None:
                mh = np.zeros(G * G, np.float32)
                mh[pos] = cc[:, h]
                mh = mh.reshape(G, G)
            tiles.append((e, img, mp.reshape(G, G), mh, G))
        oth = 'nt' if b == 'nose_nose' else 'nose_nose'

        def draw(ax, t, small):
            e, img, mp, mh, G = t
            H = img.shape[0]
            ps = H / G
            q = int(np.argmax(mp))
            cy, cx = (q // G + 0.5) * ps, (q % G + 0.5) * ps
            hw = H / 4
            y0, x0 = np.clip(cy - hw, 0, H - 2 * hw), np.clip(cx - hw, 0, H - 2 * hw)
            ax.imshow(img, extent=(0, H, H, 0))
            ax.imshow(np.ma.masked_less_equal(mp, 0), extent=(0, H, H, 0), cmap='autumn', alpha=0.45, interpolation='nearest')
            if mh is not None:
                ax.imshow(np.ma.masked_less_equal(mh, 0), extent=(0, H, H, 0), cmap='winter', alpha=0.45, interpolation='nearest')
            ax.set_xlim(x0, x0 + 2 * hw)
            ax.set_ylim(y0 + 2 * hw, y0)
            ax.set_xticks([])
            ax.set_yticks([])
            col = '#22b14c' if e['hit'] else ('#ff9900' if e['near_3s'] else '#d62728')
            for sp in ax.spines.values():
                sp.set_color(col)
                sp.set_linewidth(3 if small else 5)
            if small:
                ax.set_title(f'{e["rank"]}', fontsize=6, color=col, pad=1)
            else:
                ax.set_title(f'#{e["rank"]} {e["obs"]} {e["k"] / 5:.1f}s s={e["score"]:.2f}\n'
                             f'{NAME[b]} {"+-1s" if e["hit"] else ("+-3s" if e["near_3s"] else "none")} | '
                             f'{NAME[oth]} +-1s {"y" if e["nn_1s" if oth == "nose_nose" else "nt_1s"] else "n"} | contact {"y" if e["contact_C12"] else "n"}',
                             fontsize=7, color=col)
        for p0 in range(0, len(tiles), 10):
            fig, axs = plt.subplots(2, 5, figsize=(17, 7.6))
            for ax in axs.ravel():
                ax.axis('off')
            for i, t in enumerate(tiles[p0:p0 + 10]):
                ax = axs.ravel()[i]
                ax.axis('on')
                draw(ax, t, False)
            fig.suptitle(f'{name} ({ro}) top held-out events {p0 + 1}-{min(p0 + 10, len(tiles))}', fontsize=9)
            fig.tight_layout()
            fig.savefig(OUT / f'{pre}{fname(name)}_p{p0 // 10}.png', dpi=105)
            plt.close(fig)
        nh = sum(t[0]['hit'] for t in tiles)
        fig, axs = plt.subplots(5, 10, figsize=(15, 8.2))
        for ax in axs.ravel():
            ax.axis('off')
        for i, t in enumerate(tiles):
            ax = axs.ravel()[i]
            ax.axis('on')
            draw(ax, t, True)
        fig.suptitle(f'{NAME[b]} | {key} {ro} | top-50 held-out events (all 72 non-SG videos): {nh}/50 with a {NAME[b]} label '
                     f'within +-1 s (green); orange = within +-3 s only; red = none', fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(OUT / f'{pre}{fname(name)}_sheet.png', dpi=55)
        plt.close(fig)
        VC.log(f'{name}: {nh}/50 hits; sheets written')


if __name__ == '__main__':
    main()
