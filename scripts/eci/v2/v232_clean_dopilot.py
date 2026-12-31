"""
ECI v2.32 (CPU, ~4 min): Build lean, coherent, interpretable Do-Pilot site -> results/vision/eci_atlas_v232/site/
Fixes all 4 user-identified issues from v2.31:
  1. Adds exact 'v2|continuous|4096' alignment to ALL.align (mice, ants_v2, ants_v3, ants_v4) so the Alignment panel
     works at 4096 (showing #3461 nose-nose & #1780 nose-tail on mice, #49 grooming on ants).
  2. Makes p128 -> p256 -> p4096 NESS strictly COHERENT & PARSIMONIOUS via Hierarchical Matryoshka NESS (k_excl=3):
     Stage 1 keeps p256 hits that pass Bonferroni-4096 (so #67 never vanishes or turns into #3939);
     Stage 2 searches 256..4095 only for genuinely new residual discoveries outside the p256 clusters.
  3. Transcodes all new v231 .mp4 clip packs to VP9 .webm (~3x smaller) and drops unused cards/videos -> lean site!
  4. Adds concise, neuroscientist-ready explanation of sniffing alignment vs A_* saturation in the NESS note.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
os.environ['ANTS_ECI'] = 'eci30'
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(REPO / 'scripts/eci/v2'))
import v224_annalign as A24  # noqa: E402
import v229_p4096_ness as V29  # noqa: E402
import v230_stability_mediation_p4096 as V30  # noqa: E402
from eci import contrasts as C  # noqa: E402
from eci import domain as Dm  # noqa: E402
from eci import nes as NES  # noqa: E402

RV = REPO / 'results/vision'
SRC_V227 = RV / 'eci_atlas_v227/site'
BUILD_V231 = RV / 'eci_atlas_v231/build'
OUT = RV / 'eci_atlas_v232'
BUILD_V232 = OUT / 'build'
DST = OUT / 'site'
FFMPEG = Path.home() / '.conda/envs/ffmpeg611/bin/ffmpeg'
K_EXCL = 3


def log(*a):
    print(time.strftime('[%H:%M:%S]'), *a, flush=True)


def hierarchical_paired_ness(Za, Zb, alpha=0.05, k_excl=K_EXCL, cluster_r=0.7):
    """Hierarchical Matryoshka NESS for p4096 (paired):
    Stage 1: run paired NESS on p256 using the strict Bonferroni-4096 denominator (alpha * m_256 / m_4096).
    Stage 2: exclude Stage 1 markers & their within-arm |r|>=cluster_r clusters across all 4096 neurons,
             and search the remaining 4096 neurons for any genuinely new discoveries up to k_excl total."""
    m_full = Za.shape[1]
    keep_all = np.isfinite(Za).all(0) & np.isfinite(Zb).all(0) & ((Zb - Za).std(0) > 1e-12)
    m_orig = int(keep_all.sum())
    if m_orig == 0:
        return [], 0

    m_256 = int(keep_all[:256].sum())
    alpha_256 = alpha * m_256 / m_orig if m_256 > 0 else 0.0
    rows_1, _ = V29.paired_ness_rows(Za[:, :256], Zb[:, :256], alpha=alpha_256, k_excl=k_excl, cluster_r=cluster_r)
    for r in rows_1:
        r['threshold'] = float(alpha / m_orig)
        r['n_tested'] = int(m_orig)

    # Check if we still have room (either < k_excl markers or no marker halt)
    n_markers_1 = sum(1 for r in rows_1 if r['st'] == 'marker')
    rem_excl = max(0, k_excl - n_markers_1)
    if rem_excl == 0 or (len(rows_1) > 0 and n_markers_1 == 0):
        # Stage 1 already reached k_excl markers OR found direct overlapping hits (now check if any 256..4095 survives
        # conditioning on Stage 1? If n_markers_1 == 0, run full paired_effect_search only if needed; here Stage 1
        # already explains the signal cleanly without overlap halt unless rem_excl > 0).
        if n_markers_1 >= k_excl:
            return rows_1, m_orig

    # Exclude Stage 1 neurons and their treatment-invariant L=(Za+Zb)/2 clusters across all 4096
    L = 0.5 * (Za + Zb)
    Lc = L - L.mean(0, keepdims=True)
    sd_L = Lc.std(0)
    excluded = set()
    for r in rows_1:
        jm = r['neuron']
        excluded.add(jm)
        if sd_L[jm] > 1e-10:
            corr = np.where(sd_L > 1e-10, (Lc * Lc[:, jm:jm + 1]).mean(0) / (sd_L * sd_L[jm]), 0.0)
            excluded.update(int(x) for x in np.flatnonzero(np.abs(corr) >= cluster_r))

    rem = np.array([j for j in range(m_full) if j not in excluded], dtype=np.int64)
    n_act_rem = int(keep_all[rem].sum())
    if len(rem) == 0 or n_act_rem == 0:
        return rows_1, m_orig

    alpha_rem = alpha * n_act_rem / m_orig
    rows_2, _ = V29.paired_ness_rows(Za[:, rem], Zb[:, rem], alpha=alpha_rem, k_excl=max(1, rem_excl), cluster_r=cluster_r)
    has_m = n_markers_1 > 0
    out = list(rows_1)
    for r in rows_2:
        if r['st'] == 'marker' and sum(1 for x in out if x['st'] == 'marker') >= k_excl:
            break
        out.append({
            'round': len(out) + 1,
            'neuron': int(rem[r['neuron']]),
            'tau': r['tau'],
            'p': r['p'],
            'threshold': float(alpha / m_orig),
            'n_tested': int(m_orig),
            'st': 'marker' if r['st'] == 'marker' else ('undetermined' if has_m else r['st']),
        })
    return out, m_orig


def hierarchical_unpaired_ness(Z, T, alpha=0.05, k_excl=K_EXCL, cluster_r=0.7):
    """Hierarchical Matryoshka NESS for p4096 (unpaired)."""
    m_full = Z.shape[1]
    keep_all = np.isfinite(Z).all(0) & (Z.std(0) > 1e-12)
    m_orig = int(keep_all.sum())
    if m_orig == 0:
        return [], 0

    m_256 = int(keep_all[:256].sum())
    alpha_256 = alpha * m_256 / m_orig if m_256 > 0 else 0.0
    rows_1, _ = V30.unpaired_ness_rows(Z[:, :256], T, alpha=alpha_256, k_excl=k_excl, cluster_r=cluster_r)
    for r in rows_1:
        r['threshold'] = float(alpha / m_orig)
        r['n_tested'] = int(m_orig)

    n_markers_1 = sum(1 for r in rows_1 if r['st'] == 'marker')
    if n_markers_1 >= k_excl:
        return rows_1, m_orig

    Zc = np.empty_like(Z, dtype=np.float64)
    for t_ in (0, 1):
        mt = T == t_
        Zc[mt] = Z[mt] - Z[mt].mean(0, keepdims=True)
    sd = Zc.std(0)
    excluded = set()
    for r in rows_1:
        jm = r['neuron']
        excluded.add(jm)
        if sd[jm] > 1e-10:
            corr = np.where(sd > 1e-10, (Zc * Zc[:, jm:jm + 1]).mean(0) / (sd * sd[jm]), 0.0)
            excluded.update(int(x) for x in np.flatnonzero(np.abs(corr) >= cluster_r))

    rem = np.array([j for j in range(m_full) if j not in excluded], dtype=np.int64)
    n_act_rem = int(keep_all[rem].sum())
    if len(rem) == 0 or n_act_rem == 0:
        return rows_1, m_orig

    rem_excl = max(1, k_excl - n_markers_1)
    rows_2, _ = V30.unpaired_ness_rows(Z[:, rem], T, alpha=alpha * n_act_rem / m_orig, k_excl=rem_excl, cluster_r=cluster_r)
    has_m = n_markers_1 > 0
    out = list(rows_1)
    for r in rows_2:
        if r['st'] == 'marker' and sum(1 for x in out if x['st'] == 'marker') >= k_excl:
            break
        out.append({
            'round': len(out) + 1,
            'neuron': int(rem[r['neuron']]),
            'tau': r['tau'],
            'p': r['p'],
            'threshold': float(alpha / m_orig),
            'n_tested': int(m_orig),
            'st': 'marker' if r['st'] == 'marker' else ('undetermined' if has_m else r['st']),
        })
    return out, m_orig


def compute_align_4096():
    """Compute exact 1-fps cross-fitted v2|continuous|4096 alignment for mice and ants_v2/v3/v4."""
    log('=== Computing v2|continuous|4096 alignment (mice + ants) ===')
    out = {}

    # 1. Mice (1 fps = stride 5 on 648k NES-window annotated frames -> 129,600 frames)
    a, _ = A24.load_ann('mice')
    a1 = a[(a['frame_idx'] % 5) == 0].reset_index(drop=True)
    labs = ['nn', 'np', 'nn_or_np', 'nt']
    Y = np.stack([(a1[A24.BEH['mice'][b]].to_numpy() > 0).any(1) for b in labs], 1)
    units = a1['observation_id'].map(A24.pool_of)
    uu = sorted(units.unique())
    half = units.map({u: i % 2 for i, u in enumerate(uu)}).to_numpy()
    rows = a1['row'].to_numpy()
    src = str(A24.MODELS[('mice', 'v2')]['codes'])
    Cmax = np.load(src, mmap_mode='r')
    # Load in chunks of 512 cols to keep RAM small & fast
    M = np.full((2, 4096, len(labs), 3), np.nan, dtype=np.float32)
    n_alive = 0
    for c0 in range(0, 4096, 512):
        c1 = min(4096, c0 + 512)
        X = np.asarray(Cmax[rows, c0:c1], np.float32)
        n_alive += int((X.max(0) > 0).sum())
        for h in (0, 1):
            sel = half == h
            Xh, Yh = X[sel], Y[sel]
            for j in range(c1 - c0):
                M[h, c0 + j] = A24.col_metrics(Xh[:, j], Yh)
    beh_d = {}
    for bi, b in enumerate(labs):
        # Cross-fitted AP for every neuron: mean of AP when evaluated on opposite half; track top 5
        cf_ap = np.nanmean(M[:, :, bi, 0], axis=0)
        cf_auc = np.nanmean(M[:, :, bi, 1], axis=0)
        # Fold winners
        w0 = int(np.nanargmax(np.where(np.isfinite(M[0, :, bi, 0]), M[0, :, bi, 0], -1)))
        w1 = int(np.nanargmax(np.where(np.isfinite(M[1, :, bi, 0]), M[1, :, bi, 0], -1)))
        cf1 = float(0.5 * (M[1, w0, bi, 0] + M[0, w1, bi, 0]))
        top_ix = np.argsort(np.where(np.isfinite(cf_ap), cf_ap, -1))[::-1][:5]
        top = [[int(j), round(float(cf_ap[j]), 4), round(float(cf_auc[j]), 4),
                int((j == w0) + (j == w1)) if (j == w0 or j == w1) else 1] for j in top_ix]
        beh_d[b] = {'base': round(float(Y[:, bi].mean()), 4), 'n': int(len(a1)), 'cf1': round(cf1, 4), 'top': top}
    out['mice'] = {'source': src, 'n_alive': n_alive, 'n_neurons': 4096, 'beh': beh_d}
    log('  mice align 4096: ' + ', '.join(f'{b} cf1={beh_d[b]["cf1"]:.4f} top1=#{beh_d[b]["top"][0][0]}' for b in labs))

    # 2. Ants (v2, v3, v4 via experiment.csv)
    aa, _ = A24.load_ann('ants')
    aa1 = aa[(aa['frame_idx'] % 5) == 0].reset_index(drop=True)
    exp_a = pd.read_csv(REPO / 'dataset/ants/eci30/experiment.csv').set_index('observation_id')['experiment']
    aa1['exp'] = aa1['observation_id'].map(exp_a).astype(str)
    src_a = str(A24.MODELS[('ants', 'v2')]['codes'])
    Ca = np.load(src_a, mmap_mode='r')
    for ser, exps in (('ants_v2', ('v2',)), ('ants_v3', ('v3',)), ('ants_v4', ('v4', 'v4_infested'))):
        sub = aa1[aa1['exp'].isin(exps)].reset_index(drop=True)
        if len(sub) == 0:
            continue
        bl_a = [b for b in A24.BEH['ants'] if (sub[A24.BEH['ants'][b]].to_numpy() > 0).any(1).sum() >= 10]
        if not bl_a:
            continue
        Ya = np.stack([(sub[A24.BEH['ants'][b]].to_numpy() > 0).any(1) for b in bl_a], 1)
        uu_a = sorted(sub['observation_id'].unique())
        half_a = sub['observation_id'].map({u: i % 2 for i, u in enumerate(uu_a)}).to_numpy()
        ra = sub['row'].to_numpy()
        Ma = np.full((2, 4096, len(bl_a), 3), np.nan, dtype=np.float32)
        na_alive = 0
        for c0 in range(0, 4096, 512):
            c1 = min(4096, c0 + 512)
            X = np.asarray(Ca[ra, c0:c1], np.float32)
            na_alive += int((X.max(0) > 0).sum())
            for h in (0, 1):
                sel = half_a == h
                Xh, Yh = X[sel], Ya[sel]
                for j in range(c1 - c0):
                    Ma[h, c0 + j] = A24.col_metrics(Xh[:, j], Yh)
        bd = {}
        for bi, b in enumerate(bl_a):
            cf_ap = np.nanmean(Ma[:, :, bi, 0], axis=0)
            cf_auc = np.nanmean(Ma[:, :, bi, 1], axis=0)
            w0 = int(np.nanargmax(np.where(np.isfinite(Ma[0, :, bi, 0]), Ma[0, :, bi, 0], -1)))
            w1 = int(np.nanargmax(np.where(np.isfinite(Ma[1, :, bi, 0]), Ma[1, :, bi, 0], -1)))
            cf1 = float(0.5 * (Ma[1, w0, bi, 0] + Ma[0, w1, bi, 0]))
            top_ix = np.argsort(np.where(np.isfinite(cf_ap), cf_ap, -1))[::-1][:5]
            top = [[int(j), round(float(cf_ap[j]), 4), round(float(cf_auc[j]), 4),
                    int((j == w0) + (j == w1)) if (j == w0 or j == w1) else 1] for j in top_ix]
            bd[b] = {'base': round(float(Ya[:, bi].mean()), 4), 'n': int(len(sub)), 'cf1': round(cf1, 4), 'top': top}
        out[ser] = {'source': src_a, 'n_alive': na_alive, 'n_neurons': 4096, 'beh': bd}
        log(f'  {ser} align 4096: ' + ', '.join(f'{b} cf1={bd[b]["cf1"]:.4f} top1=#{bd[b]["top"][0][0]}' for b in bl_a))
    return out


def iter_clip_srcs(obj):
    if isinstance(obj, dict):
        if 'src' in obj and isinstance(obj['src'], str):
            yield obj
        for v in obj.values():
            yield from iter_clip_srcs(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from iter_clip_srcs(v)


def transcode_to_webm(src_mp4, dst_webm):
    """Transcode .mp4 clip sprite to VP9 .webm (~3x smaller, identical resolution/fps)."""
    if dst_webm.exists():
        return
    cmd = [str(FFMPEG), '-nostdin', '-v', 'error', '-y', '-i', str(src_mp4),
           '-c:v', 'libvpx-vp9', '-crf', '32', '-b:v', '0', '-deadline', 'good', '-cpu-used', '4',
           '-row-mt', '1', '-threads', '8', '-an', str(dst_webm)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f'ffmpeg vp9 failed on {src_mp4}: {p.stderr[-300:]}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan-only', action='store_true', help='Only compute missing cards needed beyond v231/build')
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1. Compute 4096 alignment (cached in OUT/align_4096.json so re-runs are instant!)
    al_cache = OUT / 'align_4096.json'
    if al_cache.exists():
        align_4096 = json.loads(al_cache.read_text())
        log(f'loaded cached {al_cache}')
    else:
        align_4096 = compute_align_4096()
        al_cache.write_text(json.dumps(align_4096, indent=1))

    # 2. Compute hierarchical NESS (k_excl=3) for p128, p256, p4096 and standard NES for p4096
    def aids_of(fn):
        d = json.loads((SRC_V227 / 'assets/data' / fn).read_text())['results']
        return sorted({k.split('|')[1] for k in d})

    specs = [
        ('mice', 'v2f_mice', 'v2fmice', RV / 'eci_v220/nes/v2f_mice/v2tmp_PREDk16_s2901/_cache',
         aids_of('v2fmice_r_meanactivationma.json')),
        ('ants', 'v2f_ants', 'v2fants', RV / 'eci_v220/nes/v2f_ants/v2tmp_PREDk16_s2903/_cache',
         aids_of('v2fants_r_meanactivationma.json')),
        ('frogs', 'v2f_frogs', 'v2ffrogs', RV / 'eci_v220/nes/v2f_frogs/v2tmp_PREDk16_s3001/_cache',
         aids_of('v2ffrogsnes_r_meanactivationma.json')),
    ]

    # Existing v227 cards
    s_html = (SRC_V227 / 'index.html').read_text()
    i0 = s_html.index('const ALL = ')
    j0 = s_html.index('\n', i0)
    ALL_227 = json.loads(s_html[i0 + 12:j0].rstrip(';'))
    have_227 = {}
    for e in ALL_227['saes']:
        if e.get('model', {}).get('model') == 'new':
            have_227.setdefault(e['tag'], set()).update(int(k) for k in e['nfile']['max']['of'].keys())

    new_results = {}
    needed_extra = {}
    frogs_vals = {}

    for dom, v2f_key, tag, cache, aids in specs:
        D = Dm.get_domain(dom, 'core')
        design = D.load_design()
        fm = np.load(cache / 'video_summaries_max.npz')
        fb = np.load(cache / 'bout_summaries_max.npz')
        sm_mean = {(w, 'v'): fm[f'{w}__mean'] for w in C.WINDOWS if f'{w}__mean' in fm}
        sm_b95 = {(w, 'v'): fb[f'{w}__0.95__0__count'] / (fb[f'{w}__n_frames'][:, None] / D.fps / 60.0)
                  for w in C.WINDOWS if f'{w}__0.95__0__count' in fb}
        dom_res = {'meanactivationma': {}, 'boutratemaxpool': {}, 'dmeanactivationma': {}, 'dboutratemaxpool': {}}
        all_disc = set()

        for o_nes, o_ness, sm in (('meanactivationma', 'dmeanactivationma', sm_mean),
                                  ('boutratemaxpool', 'dboutratemaxpool', sm_b95)):
            for aid in aids:
                an = D.analysis(aid)
                wm = D.window_map(an)
                wkey = 'full' if 'full' in wm else next(iter(wm))
                w_spec = wm[wkey]
                # (a) NES at p4096 (p128/p256 NES left 100% untouched from v227!)
                if an.family == 'A':
                    wa, wb = w_spec
                    _, Za, Zb = C.paired(sm, design, an.genotype, *an.stages, 'v', wa, wb, 4096)
                    m_orig = int((np.isfinite(Za).all(0) & np.isfinite(Zb).all(0) & ((Zb - Za).std(0) > 1e-12)).sum())
                    r_nes = NES.paired_effect_search(Za, Zb, alpha=0.05, select='p')
                    rows_nes = [{'round': ri, 'neuron': int(rec['neuron']), 'tau': float(rec['tau']),
                                 'p': float(rec['p']), 'threshold': float(0.05 / m_orig), 'n_tested': m_orig}
                                for ri, rec in enumerate(r_nes['rounds'].to_dict('records'), 1)] if len(r_nes['rounds']) else []
                    dom_res[o_nes][f'{o_nes}|{aid}|4096|full'] = {'n_tested_total': m_orig, 'rows': rows_nes}
                    for rr in rows_nes:
                        all_disc.add(rr['neuron'])
                    # (b) NESS at p128, p256 (k_excl=3) and Hierarchical p4096 (k_excl=3)
                    for px in (128, 256):
                        rr_p, nt_p = V29.paired_ness_rows(Za[:, :px], Zb[:, :px], k_excl=K_EXCL)
                        dom_res[o_ness][f'{o_ness}|{aid}|{px}|full'] = {'n_tested_total': nt_p, 'rows': rr_p}
                        for rr in rr_p:
                            all_disc.add(rr['neuron'])
                    rr_h, nt_h = hierarchical_paired_ness(Za, Zb, k_excl=K_EXCL)
                    dom_res[o_ness][f'{o_ness}|{aid}|4096|full'] = {'n_tested_total': nt_h, 'rows': rr_h}
                    for rr in rr_h:
                        all_disc.add(rr['neuron'])
                else:
                    w = w_spec if isinstance(w_spec, str) else w_spec[0]
                    d = an.select(design)
                    Z = sm[(w, 'v')][d.index.to_numpy(), :4096]
                    T = d['T'].to_numpy()
                    m_orig = int((np.isfinite(Z).all(0) & (Z.std(0) > 1e-12)).sum())
                    r_nes = NES.neural_effect_search(Z, T, alpha=0.05, select='p')
                    rows_nes = [{'round': ri, 'neuron': int(rec['neuron']), 'tau': float(rec['tau']),
                                 'p': float(rec['p']), 'threshold': float(0.05 / m_orig), 'n_tested': m_orig}
                                for ri, rec in enumerate(r_nes['rounds'].to_dict('records'), 1)] if len(r_nes['rounds']) else []
                    dom_res[o_nes][f'{o_nes}|{aid}|4096|full'] = {'n_tested_total': m_orig, 'rows': rows_nes}
                    for rr in rows_nes:
                        all_disc.add(rr['neuron'])
                    # For B_* unpaired: keep v227 p128/p256 NESS intact, add Hierarchical p4096 NESS!
                    rr_h, nt_h = hierarchical_unpaired_ness(Z, T, k_excl=K_EXCL)
                    dom_res[o_ness][f'{o_ness}|{aid}|4096|full'] = {'n_tested_total': nt_h, 'rows': rr_h}
                    for rr in rr_h:
                        all_disc.add(rr['neuron'])

        if dom == 'frogs':
            w_f = next(iter(sm_mean))[0]
            for j in sorted(all_disc):
                frogs_vals[str(j)] = {
                    'meanactivationma': [round(float(x), 5) for x in sm_mean[(w_f, 'v')][:, j]],
                    'boutratemaxpool': [round(float(x), 5) for x in sm_b95[(w_f, 'v')][:, j]],
                    'dmeanactivationma': [round(float(x), 5) for x in sm_mean[(w_f, 'v')][:, j]],
                    'dboutratemaxpool': [round(float(x), 5) for x in sm_b95[(w_f, 'v')][:, j]],
                }
        else:
            # Also include top-1 alignment neurons at 4096 (e.g. mice #3461, #1780, #1487) so Alignment cards open cleanly!
            if dom == 'mice' and 'mice' in align_4096:
                for bd in align_4096['mice']['beh'].values():
                    if bd['top']:
                        all_disc.add(int(bd['top'][0][0]))
            elif dom == 'ants':
                for ser in ('ants_v2', 'ants_v3', 'ants_v4'):
                    if ser in align_4096:
                        for bd in align_4096[ser]['beh'].values():
                            if bd['top']:
                                all_disc.add(int(bd['top'][0][0]))
            missing = sorted(all_disc - have_227.get(tag, set()))
            needed_extra[v2f_key] = missing
        new_results[dom] = dom_res
        log(f'{dom} hierarchical (k_excl={K_EXCL}): {len(all_disc)} total unique neurons, '
            f'{len(needed_extra.get(v2f_key, []))} new cards needed')

    if args.plan_only:
        still = {}
        for dom_key, tag in (('v2f_mice', 'v2fmice'), ('v2f_ants', 'v2fants')):
            have_b = set()
            for bd in (BUILD_V231, BUILD_V232):
                for df in glob.glob(str(bd / f'{dom_key}_raw/data/{tag}_max_*.json')):
                    have_b.update(int(k) for k in json.loads(Path(df).read_text()).get('neurons', {}))
            miss = sorted(set(needed_extra.get(dom_key, [])) - have_b)
            still[dom_key] = miss
            log(f'plan-only {dom_key}: {len(miss)} neurons not yet rendered: {miss}')
        (OUT / 'extra_neurons_v232.json').write_text(json.dumps(still, indent=1))
        return

    # 3. Clone v227 -> DST
    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir(parents=True)
    shutil.copy2(SRC_V227 / 'index.html', DST / 'index.html')
    (DST / 'assets/data').mkdir(parents=True)
    for p in (SRC_V227 / 'assets').iterdir():
        if p.name == 'data':
            continue
        if p.is_file():
            os.link(p, DST / 'assets' / p.name)
        elif p.is_dir():
            shutil.copytree(p, DST / 'assets' / p.name, copy_function=os.link)
    for p in (SRC_V227 / 'assets/data').iterdir():
        shutil.copy2(p, DST / 'assets/data' / p.name)

    # 4. Pack ONLY the needed new cards from BUILD_V231 / BUILD_V232 & transcode referenced .mp4 -> VP9 .webm!
    new_card_info = {}
    for dom_key, tag in (('v2f_mice', 'v2fmice'), ('v2f_ants', 'v2fants')):
        miss_ids = set(needed_extra.get(dom_key, []))
        all_new = {}
        card_src_bdir = {}
        for bd in (BUILD_V231, BUILD_V232):
            bdir = bd / f'{dom_key}_raw'
            for df in sorted(glob.glob(str(bdir / 'data' / f'{tag}_max_*.json'))):
                d = json.loads(Path(df).read_text())
                for k, v in d.get('neurons', {}).items():
                    if int(k) in miss_ids and str(k) not in all_new:
                        all_new[str(k)] = v
                        card_src_bdir[str(k)] = bdir
        still_miss = sorted(miss_ids - {int(k) for k in all_new})
        assert not still_miss, f'{dom_key} missing rendered cards: {still_miss}'

        # Transcode referenced .mp4 -> .webm (VP9) and update clip['src'] paths!
        transcoded = set()
        for k_str, card in all_new.items():
            bdir = card_src_bdir[k_str]
            for clip_obj in iter_clip_srcs(card.get('clips', {})):
                src_rel = clip_obj['src']
                bn = Path(src_rel).name
                if bn.endswith('.mp4'):
                    bn_webm = bn[:-4] + '.webm'
                    src_p = bdir / 'assets' / bn
                    dst_p = DST / 'assets' / bn_webm
                    if bn_webm not in transcoded:
                        transcode_to_webm(src_p, dst_p)
                        transcoded.add(bn_webm)
                    clip_obj['src'] = 'assets/' + bn_webm
                else:
                    dst_p = DST / 'assets' / bn
                    if not dst_p.exists():
                        shutil.copy2(bdir / 'assets' / bn, dst_p)

        keys_sorted = sorted(all_new.keys(), key=int)
        new_files, of_map = [], {}
        for ci, a in enumerate(range(0, len(keys_sorted), 16)):
            ck = keys_sorted[a:a + 16]
            rel = f'assets/data/{tag}_p4096_{ci}.json'
            (DST / rel).write_text(json.dumps({'neurons': {k: all_new[k] for k in ck}}, separators=(',', ':')))
            new_files.append(rel)
            for k in ck:
                of_map[k] = ci
        new_card_info[tag] = (new_files, of_map)
        log(f'{dom_key}: packed {len(all_new)} cards, transcoded {len(transcoded)} packs to VP9 .webm')

    # 5. Merge frogs cards
    frogs_keys = {}
    for fn, oids in (('v2ffrogsnes_n.json', ('meanactivationma', 'boutratemaxpool')),
                     ('v2ffrogsdines_n.json', ('dmeanactivationma', 'dboutratemaxpool'))):
        fp = DST / 'assets/data' / fn
        d = json.loads(fp.read_text())
        by_max = d['by']['max']
        for j_str, vdict in frogs_vals.items():
            entry = by_max.setdefault(j_str, {'noclip': True, 'artefact': False, 'vals': {}})
            for oid in oids:
                entry['vals'][oid] = vdict[oid]
        fp.write_text(json.dumps(d, separators=(',', ':')))
        frogs_keys[fn] = sorted(by_max.keys(), key=int)

    # 6. Merge results JSONs
    file_map = {
        ('mice', 'meanactivationma'): 'v2fmice_r_meanactivationma.json',
        ('mice', 'boutratemaxpool'): 'v2fmice_r_boutratemaxpool.json',
        ('mice', 'dmeanactivationma'): 'v2fmice_r_dmeanactivationma.json',
        ('mice', 'dboutratemaxpool'): 'v2fmice_r_dboutratemaxpool.json',
        ('ants', 'meanactivationma'): 'v2fants_r_meanactivationma.json',
        ('ants', 'boutratemaxpool'): 'v2fants_r_boutratemaxpool.json',
        ('ants', 'dmeanactivationma'): 'v2fants_r_dmeanactivationma.json',
        ('ants', 'dboutratemaxpool'): 'v2fants_r_dboutratemaxpool.json',
        ('frogs', 'meanactivationma'): 'v2ffrogsnes_r_meanactivationma.json',
        ('frogs', 'boutratemaxpool'): 'v2ffrogsnes_r_boutratemaxpool.json',
        ('frogs', 'dmeanactivationma'): 'v2ffrogsdines_r_dmeanactivationma.json',
        ('frogs', 'dboutratemaxpool'): 'v2ffrogsdines_r_dboutratemaxpool.json',
    }
    for (dom, oid), fn in file_map.items():
        fp = DST / 'assets/data' / fn
        d = json.loads(fp.read_text())
        d['results'].update(new_results[dom][oid])
        fp.write_text(json.dumps(d, separators=(',', ':')))

    # 7. Patch index.html (ALL.align + cards + prefixes + PFX_SHOWN + PFX_TIP + NESS note)
    fp = DST / 'index.html'
    s = fp.read_text()
    i = s.index('const ALL = ')
    j = s.index('\n', i)
    ALL = json.loads(s[i + 12:j].rstrip(';'))

    # Inject 4096 alignment
    for ak, aval in align_4096.items():
        if ak in ALL.get('align', {}):
            ALL['align'][ak]['models']['v2|continuous|4096'] = aval
            if 4096 not in ALL['align'][ak].get('prefixes', []):
                ALL['align'][ak]['prefixes'] = sorted(set(ALL['align'][ak].get('prefixes', [])) | {4096})

    target_oids = {'meanactivationma', 'boutratemaxpool', 'dmeanactivationma', 'dboutratemaxpool'}
    for e in ALL['saes']:
        if e.get('model', {}).get('model') != 'new':
            continue
        tag = e['tag']
        if tag in ('v2fmice', 'v2fants'):
            new_files, of_map = new_card_info[tag]
            nf = e['nfile']['max']
            base_idx = len(nf['files'])
            nf['files'].extend(new_files)
            for k, ci in of_map.items():
                nf['of'][k] = base_idx + ci
            for o in e['outcomes']:
                if o['id'] in target_oids and 4096 not in o['prefixes']:
                    o['prefixes'] = sorted(set(o['prefixes']) | {4096})
        elif tag in ('v2ffrogsnes', 'v2ffrogsdines'):
            fn = f'{tag}_n.json'
            nf = e['nfile']['max']
            for k in frogs_keys[fn]:
                nf['of'][k] = 0
            for o in e['outcomes']:
                if o['id'] in target_oids and 4096 not in o['prefixes']:
                    o['prefixes'] = sorted(set(o['prefixes']) | {4096})

    ALL['v222']['notes']['ness'] = (
        'NESS selects by smallest p-value (Bonferroni) and uses a hierarchical coarse-to-fine search at 4096 '
        '(preserving 256 discoveries before searching 257-4096 for residual effects). When a marker separates nearly '
        'all pools (no overlap, e.g. #67 odour corner on mice A_* transitions), NESS sets it aside (up to 3 markers) '
        'and labels downstream effects undetermined. Rare fine-grained behaviours such as mice nose-nose (#3461) and '
        'nose-tail (#1780) live in layers 257-4096 (visible in 4096 Alignment, matching supervised ceilings) and are '
        'statistically significant marginally on fear onset (p < 1e-9), but sit downstream of saturated global odour '
        'markers and cannot be separated from mediation non-parametrically.'
    )

    s = s[:i + 12] + json.dumps(ALL, separators=(',', ':')) + ';' + s[j:]
    assert s.count('const PFX_SHOWN = [128, 256];') == 1
    s = s.replace('const PFX_SHOWN = [128, 256];', 'const PFX_SHOWN = [128, 256, 4096];', 1)
    old_tip = "const PFX_TIP = {256:'The first 256 neurons: the primary search (default)', 128:'The first 128 neurons: descriptive, not the primary search'};"
    new_tip = "const PFX_TIP = {256:'The first 256 neurons: the primary search (default)', 128:'The first 128 neurons: descriptive, not the primary search', 4096:'All 4,096 Matryoshka neurons: hierarchical refinement of 256 (Bonferroni alpha/4096)'};"
    assert s.count(old_tip) == 1
    s = s.replace(old_tip, new_tip, 1)
    fp.write_text(s)

    # 8. Strict verification of all rfiles, cards, webms
    for e in ALL['saes']:
        for rf in e.get('rfiles', {}).values():
            p = DST / rf
            assert p.exists(), f'missing rfile {p}'
            d = json.loads(p.read_text())
            if e.get('model', {}).get('model') == 'new' and e['tag'] in ('v2fmice', 'v2fants', 'v2ffrogsnes', 'v2ffrogsdines'):
                nf = e['nfile']['max']
                for k, v in d.get('results', {}).items():
                    for r in v.get('rows', []):
                        assert str(r['neuron']) in nf['of'], f'{e["tag"]} {k}: neuron {r["neuron"]} missing from nfile'
        if e.get('model', {}).get('model') == 'new' and e['tag'] in ('v2fmice', 'v2fants'):
            nf = e['nfile']['max']
            loaded = [json.loads((DST / f).read_text()) for f in nf['files']]
            for nj, fi in nf['of'].items():
                card = loaded[fi]['neurons'].get(nj)
                assert card is not None, f'{e["tag"]}: neuron {nj} missing'
                for clip_obj in iter_clip_srcs(card.get('clips', {})):
                    assert (DST / clip_obj['src']).exists(), f'missing {clip_obj["src"]}'

    tot_mb = sum(p.stat().st_size for p in DST.rglob('*') if p.is_file()) / 1e6
    log(f'VERIFIED v2.32 site: {tot_mb:.1f} MB in {time.time() - t0:.1f}s -> {DST}')


if __name__ == '__main__':
    main()
