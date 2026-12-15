"""
Mice behaviour-alignment AUDIT (2026-12-15). Read-only checks of the v2.13 clip-gallery assessment
(scripts/eci/v2/v213_clips.py, results/vision/eci_v213_clips/mice/); imports v213_clips without editing it.
Same frame table, held-out rows, R1 readout and labels as the galleries.

 1. label definition: y_nose_nose == Y_nn | Y_np, y_nt == Y_nt (annotations.csv columns), per-pool / per-annotator prevalence
    on the held-out rows; videos with zero labelled frames.
 2. timing: per held-out video, frame count / k range vs the annotation file (BORIS media duration, fps) and the source video
    (store plan probe); BORIS media file name == store source file name. Cross-correlation (Pearson) of the neuron trace
    (R1 and the raw frame code) with the binary label at lags -10 s .. +10 s (5 fps, shifts within contiguous runs only),
    pooled over the held-out rows and per video.
 3. gallery hits / base rate at +-0, +-1, +-2 s (same overlap rule and candidate rows as the galleries); peaks recomputed and
    compared with gallery.json; binomial tail P(X >= hits | K, base rate). Extra: precision of the top-72 one-per-video peaks.
 4. bout-length distribution (held-out rows, per contiguous run).
 5. peaks per pool.
usage: sbatch scripts/eci/v2/align_audit_mice.sh   -> results/vision/eci_align_audit/mice/audit.json (+ printed tables)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v213_clips as VC  # noqa: E402

REPO = HERE.parents[2]
OUT = REPO / 'results/vision/eci_align_audit/mice'
NEUR = [('nose_nose', 'PREDk16_s2903', 471), ('nose_nose', 'PREDk16_s2901', 241), ('nt', 'PREDk16_s2901', 135),
        ('nt', 'PREDk16_s2903', 463), ('nt', 'v1_s0', 414)]
FPS = 5
LAGS = np.arange(-10 * FPS, 10 * FPS + 1)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def runs_mask_shift(st, lag, n):
    """index pairs (i, i+lag) inside the same contiguous run."""
    idx = np.arange(n)
    run = np.repeat(np.arange(len(st) - 1), np.diff(st))
    j = idx + lag
    ok = (j >= 0) & (j < n)
    ok[ok] &= run[j[ok]] == run[ok]
    return idx[ok], j[ok]


def xcorr(x, y, st, lags):
    out = []
    n = len(x)
    for L in lags:
        i, j = runs_mask_shift(st, int(L), n)
        a, b = x[i], y[j].astype(np.float64)
        if b.std() == 0 or a.std() == 0:
            out.append(np.nan)
            continue
        out.append(float(np.corrcoef(a, b)[0, 1]))
    return np.array(out)


def bout_lengths(y, st):
    L = []
    for a, b in zip(st[:-1], st[1:]):
        v = np.r_[0, y[a:b].astype(np.int8), 0]
        d = np.diff(v)
        s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        L += list(e - s)
    return np.array(L)


def binom_tail(k, n, p):
    from math import comb
    return float(sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1)))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    VC.init(['PREDk16_s2903'])
    D, lab, cand, pos_k, F = VC.domain('mice')
    st_all = VC.starts_of(D.obs.values, D.k.values)
    res = {'n_rows': int(len(D)), 'n_candidate': int(cand.sum())}
    crow = np.flatnonzero(cand)
    log(f'{len(D):,} rows, {len(crow):,} held-out candidate rows, {len(set(D.obs.values[crow]))} videos')

    # ------------------------------------------------------------------ 1. label definition
    Ynn, Ynp, Ynt = (F[c].fillna(0).values > 0 for c in ('Y_nn', 'Y_np', 'Y_nt'))
    chk = {'nose_nose == nn|np (all rows)': bool((F.y_nose_nose.values == (Ynn | Ynp)).all()),
           'nt == Y_nt (all rows)': bool((F.y_nt.values == Ynt).all()),
           'label valid on all held-out rows': bool((lab['nose_nose'][crow] >= 0).all() and (lab['nt'][crow] >= 0).all()),
           'nn & np overlap frames (held-out)': int((Ynn & Ynp)[crow].sum()),
           'nose-nose & nose-tail overlap frames (held-out)': int((F.y_nose_nose.values & F.y_nt.values)[crow].sum())}
    res['label_checks'] = chk
    log('label checks', chk)
    H = F.iloc[crow].copy()
    H['nn'], H['np'], H['nt_'] = Ynn[crow], Ynp[crow], Ynt[crow]
    H['pool'] = H.unit.values
    agg = H.groupby(['pool', 'annot']).agg(frames=('k', 'size'), nose_nose=('y_nose_nose', 'mean'), nn=('nn', 'mean'),
                                           np=('np', 'mean'), nose_tail=('nt_', 'mean')).reset_index()
    res['prevalence_per_pool'] = agg.to_dict('records')
    res['prevalence_per_annotator'] = H.groupby('annot').agg(pools=('pool', 'nunique'), frames=('k', 'size'),
                                                             nose_nose=('y_nose_nose', 'mean'), nose_tail=('nt_', 'mean')).reset_index().to_dict('records')
    pv = H.groupby('obs').agg(nose_nose=('y_nose_nose', 'sum'), nose_tail=('nt_', 'sum'))
    res['videos_zero_nose_nose'] = sorted(pv.index[pv.nose_nose == 0])
    res['videos_zero_nose_tail'] = sorted(pv.index[pv.nose_tail == 0])
    print(agg.to_string(float_format=lambda v: f'{v:.4f}'))
    print(pd.DataFrame(res['prevalence_per_annotator']).to_string())
    log('videos with 0 nose-nose frames:', res['videos_zero_nose_nose'])
    log('videos with 0 nose-tail frames:', res['videos_zero_nose_tail'])

    # ------------------------------------------------------------------ 2a. frame counts / fps / file identity
    ex = pd.read_csv(REPO / 'data/mice/v1/experiment.csv').set_index('observation_id')
    plans = {v['obs']: v for _, v in VC.G['XS'].plans_of('mice').items()}
    rows = []
    for o in sorted(set(D.obs.values[crow])):
        af = REPO / 'data/mice/v1/annotations' / ex.loc[o, 'annotation_file']
        B = pd.read_csv(af)
        f1 = lambda c: float(str(B[c].iloc[0]).split(';')[0])  # some BORIS exports repeat the value as 'a;a'
        md, bf = f1('Media duration (s)'), f1('FPS (frame/s)')
        # image index vs start time consistency (fps 30)
        dfr = (B['Image index start'] - B['Start (s)'] * bf).abs().max()
        media = Path(str(B['Media file name'].iloc[0]).replace('\\', '/')).name
        v = plans[o]
        m = D.obs.values == o
        kk = D.k.values[m]
        last_stop = float(B['Stop (s)'].max())
        rows.append({'obs': o, 'boris_media_s': md, 'boris_fps': bf, 'source_probe_s': float(v['probe']['duration']),
                     'source_frames_30fps': int(v['src_frames']), 'store_n_5fps': int(v['n']), 'same_file': media == Path(v['path']).name,
                     'rows_k_min': int(kk.min()), 'rows_k_max': int(kk.max()), 'n_rows': int(m.sum()),
                     'last_label_stop_s': last_stop, 'max_abs(image_index - start_s*fps)': float(dfr)})
    R = pd.DataFrame(rows)
    R['dur_diff_s'] = R.boris_media_s - R.source_probe_s
    res['video_timing'] = R.to_dict('records')
    print(R.head(4).to_string())
    log(f'timing: same file {int(R.same_file.sum())}/{len(R)}, |BORIS media - source duration| max {R.dur_diff_s.abs().max():.3f} s, '
        f'BORIS fps {sorted(set(R.boris_fps))}, max |image index - start*fps| {R["max_abs(image_index - start_s*fps)"].max():.2f} frames, '
        f'store frames == source frames/6: {int(((R.source_frames_30fps // 6) - R.store_n_5fps).abs().max())} max diff, '
        f'k_max/5 <= duration: {bool((R.rows_k_max / FPS <= R.source_probe_s).all())}')

    # ------------------------------------------------------------------ neurons
    Dh = D.iloc[crow].reset_index(drop=True)
    st_h = VC.starts_of(Dh.obs.values, Dh.k.values)
    res['neurons'] = {}
    bl_all = {}
    for b in ('nose_nose', 'nt'):
        yb = (lab[b][crow] == 1)
        bl = bout_lengths(yb, st_h) / FPS
        bl_all[b] = bl
        res[f'bouts_{b}'] = {'n': int(len(bl)), 'mean_s': float(bl.mean()), 'pct_s': {p: float(np.percentile(bl, p)) for p in (10, 25, 50, 75, 90, 99)},
                             'share_single_frame': float((bl <= 0.2).mean()), 'share_le_1s': float((bl <= 1).mean())}
        log(f'bouts {b}: n {len(bl)}, median {np.median(bl):.1f} s, IQR {np.percentile(bl, 25):.1f}-{np.percentile(bl, 75):.1f} s, '
            f'p90 {np.percentile(bl, 90):.1f} s, single-frame {100 * (bl <= 0.2).mean():.0f}%')
    for nn_ in ('nn', 'np'):
        yb = (Ynn if nn_ == 'nn' else Ynp)[crow]
        bl = bout_lengths(yb, st_h) / FPS
        res[f'bouts_{nn_}'] = {'n': int(len(bl)), 'median_s': float(np.median(bl))}

    for b, key, j in NEUR:
        raw = np.load(VC.COLS / 'mice' / f'{key}_n{j}.npy').astype(np.float32)
        assert len(raw) == len(D)
        r1 = VC.r1_of(raw, st_all)
        g = json.loads((VC.OUT / 'mice' / VC.NAME[b] / f'{key}_n{j}' / 'gallery.json').read_text())
        peaks = VC.pick_peaks(r1, cand, D, 8, 30 * FPS)
        same = [int(c['row']) for c in g['clips']] == peaks
        out = {'gallery_peaks_reproduced': same}
        yb = lab[b][crow] == 1
        # 2b. cross-correlation
        for nm, x in (('R1', r1[crow]), ('raw', raw[crow])):
            cc = xcorr(x.astype(np.float64), yb, st_h, LAGS)
            out[f'xcorr_{nm}'] = {'lags_s': (LAGS / FPS).tolist(), 'r': cc.tolist(), 'peak_lag_s': float(LAGS[np.nanargmax(cc)] / FPS),
                                  'r_at_0': float(cc[LAGS == 0][0]), 'r_peak': float(np.nanmax(cc))}
        pvl = []
        for v in np.unique(Dh.obs.values):
            m = np.flatnonzero(Dh.obs.values == v)
            if yb[m].sum() < 10:
                continue
            stv = VC.starts_of(Dh.obs.values[m], Dh.k.values[m])
            cc = xcorr(r1[crow][m].astype(np.float64), yb[m], stv, LAGS)
            if np.isfinite(cc).any():
                pvl.append((v, float(LAGS[np.nanargmax(cc)] / FPS), float(np.nanmax(cc)), float(cc[LAGS == 0][0])))
        pl = np.array([p[1] for p in pvl])
        out['xcorr_per_video'] = {'n_videos': len(pvl), 'median_peak_lag_s': float(np.median(pl)),
                                  'share_within_1s': float((np.abs(pl) <= 1).mean()), 'videos': pvl}
        # frame-level reference
        from sklearn.metrics import average_precision_score, roc_auc_score
        out['frame_auroc_R1'] = float(roc_auc_score(yb, r1[crow]))
        out['frame_ap_R1'] = float(average_precision_score(yb, r1[crow]))
        out['prevalence'] = float(yb.mean())
        # 3. hits / base rates
        for tol_s in (0, 1, 2):
            tol = tol_s * FPS
            ov_pk = VC.overlap(D, np.array(peaks, np.int64), pos_k[b], tol)
            base = float(VC.overlap(D, crow, pos_k[b], tol).mean())
            out[f'pm{tol_s}s'] = {'hits': int(ov_pk.sum()), 'K': len(peaks), 'base_rate': base,
                                  'binom_p_ge': binom_tail(int(ov_pk.sum()), len(peaks), base), 'per_clip': ov_pk.astype(int).tolist()}
        # extra: top-72 (one per video, pass 1 only) precision at +-1 s
        p72 = VC.pick_peaks(r1, cand, D, 72, 30 * FPS)
        ov72 = VC.overlap(D, np.array(p72, np.int64), pos_k[b], FPS)
        out['top72_one_per_video_pm1s'] = {'hits': int(ov72.sum()), 'K': len(p72), 'precision': float(ov72.mean())}
        for KK in (8, 16, 24, 48):
            out[f'top{KK}_pm1s_precision'] = float(ov72[:KK].mean())
        # other behaviour at peaks
        ob = 'nt' if b == 'nose_nose' else 'nose_nose'
        out['other_behaviour_pm1s_hits'] = int(VC.overlap(D, np.array(peaks, np.int64), pos_k[ob], FPS).sum())
        out['other_behaviour_base_pm1s'] = float(VC.overlap(D, crow, pos_k[ob], FPS).mean())
        # 5. pools of the peaks
        pools = pd.Series([D.obs.values[r].rsplit('_', 2)[0] for r in peaks]).value_counts().to_dict()
        out['peak_pools'] = pools
        out['peak_videos'] = [D.obs.values[r] for r in peaks]
        res['neurons'][f'{VC.NAME[b]} {key} #{j}'] = out
        log(f'{VC.NAME[b]} {key} #{j}: peaks reproduced {same}; xcorr R1 peak lag {out["xcorr_R1"]["peak_lag_s"]:+.1f} s '
            f'(r {out["xcorr_R1"]["r_peak"]:.3f} vs r at 0 {out["xcorr_R1"]["r_at_0"]:.3f}); raw peak lag {out["xcorr_raw"]["peak_lag_s"]:+.1f} s; '
            f'per-video median peak lag {out["xcorr_per_video"]["median_peak_lag_s"]:+.1f} s over {len(pvl)} videos, '
            f'{100 * out["xcorr_per_video"]["share_within_1s"]:.0f}% within 1 s; frame AUROC {out["frame_auroc_R1"]:.3f}, AP {out["frame_ap_R1"]:.3f} '
            f'(prevalence {out["prevalence"]:.4f})')
        for tol_s in (0, 1, 2):
            q = out[f'pm{tol_s}s']
            log(f'    +-{tol_s} s: hits {q["hits"]}/{q["K"]}, base rate {q["base_rate"]:.4f}, binomial P(>=hits) {q["binom_p_ge"]:.2g}')
        log(f'    top-72 one-per-video precision (+-1 s) {out["top72_one_per_video_pm1s"]["precision"]:.3f}; top8/16/24/48 '
            f'{out["top8_pm1s_precision"]:.2f}/{out["top16_pm1s_precision"]:.2f}/{out["top24_pm1s_precision"]:.2f}/{out["top48_pm1s_precision"]:.2f}; '
            f'other behaviour hits {out["other_behaviour_pm1s_hits"]}/8 (base {out["other_behaviour_base_pm1s"]:.3f}); pools {pools}')
    (OUT / 'audit.json').write_text(json.dumps(res, indent=1, default=lambda v: v.item() if hasattr(v, 'item') else str(v)))
    log('->', OUT / 'audit.json')


if __name__ == '__main__':
    main()
