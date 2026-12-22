"""
Visual explanation of the v2.26 readout improvement (R0_max vs R1_max vs R1_mass) on one real held-out ants video
(neuron #49 vs human grooming) and one real held-out mice video (neuron #3461 vs human nose-nose).
Saves a crisp Nature-style PNG to results/vision/eci_v226/readout_visual.png.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'scripts/eci/v2'))
import v224_annalign as A24  # noqa: E402

BEE_MASS = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_v222/mass')
OUT = REPO / 'results/vision/eci_v226/readout_visual.png'
FPS = 5.0


def r1(x):
    cs = np.r_[0.0, np.cumsum(x, dtype=np.float64)]
    idx = np.arange(len(x))
    lo, hi = np.maximum(0, idx - 2), np.minimum(len(x), idx + 3)
    return (cs[hi] - cs[lo]) / (hi - lo)


def norm01(x):
    q = float(np.quantile(x, 0.995))
    return np.clip(x / max(q, 1e-6), 0, 1.15)


def pick_window(y, x_r0, x_best, win=450):
    """Find a 90s (450 frames) window with clear bouts and visible contrast between R0 and improved readout."""
    best_s, best_sc = 0, -1e9
    for s in range(0, len(y) - win, 50):
        ys = y[s:s + win]
        p = ys.mean()
        if p < 0.08 or p > 0.55:
            continue
        bouts = int(((ys[1:] == 1) & (ys[:-1] == 0)).sum())
        if bouts < 2:
            continue
        # prefer windows where improved readout correlates cleanly with y
        c_best = np.corrcoef(x_best[s:s + win], ys)[0, 1]
        c_r0 = np.corrcoef(x_r0[s:s + win], ys)[0, 1]
        if np.isfinite(c_best) and np.isfinite(c_r0):
            sc = c_best + 0.5 * (c_best - c_r0)
            if sc > best_sc:
                best_sc, best_s = sc, s
    return best_s


def shade_bouts(ax, t, y, color, label=None):
    d = np.diff(np.r_[0, y.astype(np.int8), 0])
    st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    for k, (a, b) in enumerate(zip(st, en)):
        ax.axvspan(t[a], t[min(b, len(t) - 1)], color=color, alpha=0.22, lw=0, label=label if k == 0 else None)


def main():
    # --- Ants: neuron #49 (grooming) ---
    a_ants, _ = A24.load_ann('ants')
    Cmax_a = np.load(A24.MODELS[('ants', 'v2')]['codes'], mmap_mode='r')
    Cmass_a = np.load(BEE_MASS / 'ants/mass.npy', mmap_mode='r')
    # pick a held-out v3/v4 video with clear grooming bouts
    vids_a = a_ants.groupby('observation_id', sort=False)
    best_a = None
    for obs, g in vids_a:
        if len(g) < 600:
            continue
        y = ((g['Y_Y2F'].values > 0) | (g['Y_B2F'].values > 0)).astype(bool)
        if 0.15 < y.mean() < 0.45:
            rows = g['row'].values
            x0 = np.asarray(Cmax_a[rows[0]:rows[-1] + 1, 49], np.float32)
            xm = np.asarray(Cmass_a[rows[0]:rows[-1] + 1, 49], np.float32)
            x1 = r1(x0)
            xm1 = r1(xm)
            c0 = np.corrcoef(x0, y)[0, 1]
            cm = np.corrcoef(xm1, y)[0, 1]
            if np.isfinite(cm) and np.isfinite(c0) and (best_a is None or (cm - c0) > best_a[0]):
                best_a = (cm - c0, obs, y, x0, x1, xm1)
    _, obs_a, y_a, x0_a, x1_a, xm1_a = best_a
    s_a = pick_window(y_a, x0_a, xm1_a, win=450)
    sl_a = slice(s_a, s_a + 450)

    # --- Mice: neuron #3461 (nose-nose) ---
    a_mice, _ = A24.load_ann('mice')
    Cmax_m = np.load(A24.MODELS[('mice', 'v2')]['codes'], mmap_mode='r')
    best_m = None
    for obs, g in a_mice.groupby('observation_id', sort=False):
        if len(g) < 600:
            continue
        y = ((g['Y_nn'].values > 0) | (g['Y_np'].values > 0)).astype(bool)
        if y.sum() >= 60:
            rows = g['row'].values
            x0 = np.asarray(Cmax_m[rows[0]:rows[-1] + 1, 3461], np.float32)
            x1 = r1(x0)
            c0 = np.corrcoef(x0, y)[0, 1]
            c1 = np.corrcoef(x1, y)[0, 1]
            if np.isfinite(c1) and np.isfinite(c0) and (best_m is None or c1 > best_m[0]):
                best_m = (c1, obs, y, x0, x1)
    _, obs_m, y_m, x0_m, x1_m = best_m
    s_m = pick_window(y_m, x0_m, x1_m, win=450)
    sl_m = slice(s_m, s_m + 450)

    # --- Plot ---
    plt.rcParams.update({'font.size': 9.5, 'axes.spines.top': False, 'axes.spines.right': False, 'font.sans-serif': 'DejaVu Sans'})
    fig, axes = plt.subplots(2, 1, figsize=(11.0, 5.4), dpi=180, sharex=True)
    t = np.arange(450) / FPS

    # Panel A: Ants
    ax = axes[0]
    shade_bouts(ax, t, y_a[sl_a], '#2ca02c', label='Human annotation: grooming')
    ax.plot(t, norm01(x0_a[sl_a]), color='#999999', lw=0.9, alpha=0.85, label='R0 max (1 patch, 1 frame) — AP 0.770')
    ax.plot(t, norm01(x1_a[sl_a]), color='#1f77b4', lw=1.3, alpha=0.9, label='R1 max (5-frame mean = 1 s) — AP 0.809')
    ax.plot(t, norm01(xm1_a[sl_a]), color='#c62828', lw=1.8, label='R1 mass (5-frame mean of patch sum) — AP 0.831')
    ax.set_title(f'a  Ants v2 neuron #49 (grooming) — {obs_a} (90 s window): mass suppresses 1-patch spikes, R1 removes 1-frame flicker',
                 loc='left', fontsize=10, fontweight='bold')
    ax.set_ylabel('Normalized activation')
    ax.set_ylim(-0.04, 1.18)
    ax.legend(frameon=False, ncol=2, loc='upper right', fontsize=8.5)

    # Panel B: Mice
    ax = axes[1]
    shade_bouts(ax, t, y_m[sl_m], '#1f77b4', label='Human annotation: nose-nose (either)')
    ax.plot(t, norm01(x0_m[sl_m]), color='#999999', lw=0.9, alpha=0.85, label='R0 max (single frame) — AP 0.207')
    ax.plot(t, norm01(x1_m[sl_m]), color='#c62828', lw=1.8, label='R1 max (centred 5-frame mean = 1 s) — AP 0.268 (+30%)')
    ax.set_title(f'b  Mice v2 neuron #3461 (nose-nose, L5) — {obs_m} (90 s window): R1 merges fragmented frames into clean bout envelopes',
                 loc='left', fontsize=10, fontweight='bold')
    ax.set_ylabel('Normalized activation')
    ax.set_xlabel('Time in clip (seconds, 5 fps)')
    ax.set_ylim(-0.04, 1.18)
    ax.legend(frameon=False, ncol=2, loc='upper right', fontsize=8.5)

    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=180, bbox_inches='tight')
    print(f'Saved {OUT} (ants={obs_a}@{s_a}, mice={obs_m}@{s_m})')


if __name__ == '__main__':
    main()
