"""
ECI v2.11 summary: applies the pre-registered decisions (scripts/eci/v2/v211_prereg.md) literally.
Inputs: v2.11 per-dictionary results (results/vision/eci_v2_11/<dom>/dicts/<ARM>_s<seed>.json, v211_sgap.py), stability
files (results/vision/eci_v2_11/stab/<dom>_{baseline,ISAE,ISAEME}.json, v211_stab.py), training records; the baseline arm =
the stored v2.9 PREDk16 s2901-2906 results (results/vision/eci_v2_9). -> results/vision/eci_v2_11/{summary.json, tables.md}.
Login-node safe (small JSON files only).
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v29_summary as S9  # noqa: E402  (criteria / ants_ok / sg_sum: the frozen v2.9 rules)

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / 'results/vision/eci_v2_11'
OUT29 = REPO / 'results/vision/eci_v2_9'
SEEDS = list(range(2901, 2907))
ARMS = {'BASE': 'PREDk16', 'ISAE': 'ISAE', 'ISAEME': 'ISAEME', 'BASE3': 'PREDk16'}
ARM_SEEDS = {'BASE': SEEDS, 'ISAE': SEEDS, 'ISAEME': SEEDS[:3], 'BASE3': SEEDS[:3]}  # ISAE-ME: 3 seeds (prereg), compared with BASE3
VS = {'ISAE': 'BASE', 'ISAEME': 'BASE3'}
CHANCE_AP = {'nose_nose': None, 'nt': None}  # filled from the dict files (held-out prevalence)
# frozen thresholds (prereg)
D1_DCS, D1_IOU = 0.005, 0.03
D2 = {('mice', 'ISAE'): 3, ('ants', 'ISAE'): 5, ('mice', 'ISAEME'): 2}
D3_AP, D3_TOP3, D3_FVE = 0.03, 0.05, 0.01
D3_ANTS_AUC, D3_ANTS_TOP3 = 0.02, 0.05
BN = {'nose_nose': 'nose-nose', 'nt': 'nose-tail'}


def keys(arm):
    return [f'{ARMS[arm]}_s{s}' for s in ARM_SEEDS[arm]]


def dict_dir(arm, dom):
    return (OUT29 if arm.startswith('BASE') else OUT) / dom / 'dicts'


def load_dicts(arm, dom):
    D = {}
    for k in keys(arm):
        p = dict_dir(arm, dom) / f'{k}.json'
        if p.exists():
            D[k] = json.loads(p.read_text())
    return D


def mice_metrics(d, chance):
    """held-out metrics of the sgap pair; no pair -> chance values (AUROC 0.5, AP = prevalence, precision@top3 = chance)."""
    pk = d['picks'].get('sgap')
    out = {}
    for b in ('nose_nose', 'nt'):
        if pk is None:
            out[b] = {'auc': 0.5, 'ap': chance[b]['ap'], 'top3': chance[b]['top3'], 'neuron': None, 'ap_ci': None, 'fire': None, 'level': None}
        else:
            n = d['neurons'][f'{pk[b]}|{b}']
            out[b] = {'auc': n['ho']['auc'], 'ap': n['ho']['ap'], 'top3': n['ho']['top3'], 'neuron': pk[b], 'ap_ci': n['ho_ci']['ap'],
                      'fire': n['fire_raw_all'], 'level': n['level'], 'chance_top3': n['ho_chance_topk']}
    return out


def chance_of(Ds):
    for D in Ds:
        for d in D.values():
            pk = d['picks'].get('sgap')
            if pk:
                return {b: {'ap': d['ground_truth'][b]['prevalence'], 'top3': d['neurons'][f'{pk[b]}|{b}']['ho_chance_topk']} for b in ('nose_nose', 'nt')}
    return None


def train_rec(arm, dom, k):
    p = (OUT29 if arm.startswith('BASE') else OUT) / 'train' / f'{dom}_{k}.json'
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    return {'eval_fve': r['eval_fve'], 'eval_l0': r['eval_l0'], 'dead_train': r['dead_at_end_train'], 'never_fire_eval_frac': r['never_fire_on_eval_frac'],
            'split_never_fire_eval_frac': r.get('split_channels_never_fire_on_eval_frac'), 'gpu_hours_job': r.get('gpu_hours', r['train_time_s'] / 3600),
            'steps_per_s_job': r['steps_per_s'], 'n_saes_in_job': r['n_saes_in_job'], 'gpu_util_median': r['gpu_util_median']}


def stab_of(arm, dom):
    tag = 'baseline' if arm.startswith('BASE') else arm
    p = OUT / 'stab' / f'{dom}_{tag}.json'
    if not p.exists():
        return None
    st = json.loads(p.read_text())
    ks = keys(arm)
    P = [st['pairs'][f'{a}|{b}'] for a, b in combinations(ks, 2) if f'{a}|{b}' in st['pairs']]
    npair = len(ks) * (len(ks) - 1) // 2
    if len(P) != npair:
        return {'pairs': len(P), 'complete': False}
    med = lambda f: float(np.median([f(p) for p in P]))  # noqa: E731
    rng = lambda f: [float(min(f(p) for p in P)), float(max(f(p) for p in P))]  # noqa: E731
    out = {'pairs': npair, 'complete': True}
    for nm, f in (('dcs', lambda p: p['dcs']['all']), ('code_iou', lambda p: p['code_iou']), ('code_l2_norm', lambda p: p['code_l2_norm']),
                  ('maxabscos_median', lambda p: p['common_abs']['all']['median']), ('maxabscos_frac>0.7', lambda p: p['common_abs']['all']['frac>0.7']),
                  ('maxabscos_frac>0.9', lambda p: p['common_abs']['all']['frac>0.9']), ('maxcos_signed_median', lambda p: p['common_signed']['all']['median'])):
        out[nm] = {'median': med(f), 'range': rng(f)}
    for L in range(1, 6):
        out[f'dcs_L{L}'] = med(lambda p: p['dcs'][f'L{L}'])
        out[f'maxabscos_median_L{L}'] = med(lambda p: p['common_abs'][f'L{L}']['median'])
    out['arip_mean'] = float(np.mean([st['arip'][k]['mean'] for k in ks]))
    return out


def atom_of(arm, j):
    """(latent, sign) of a readout neuron: split channel c -> latent c // 2, sign + for even, - for odd."""
    return (int(j), 1.0) if arm.startswith('BASE') else (int(j) // 2, 1.0 if int(j) % 2 == 0 else -1.0)


def neuron_cos(arm, dom, Dm, b):
    """decoder cosine (signed by the channel sign) between the sgap picks for behaviour b of every pair of dictionaries with a pair."""
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import v211_stab as ST
    have = [k for k, d in Dm.items() if d['picks'].get('sgap')]
    W = {}
    for k in have:
        p = ST.ckpt_path(dom, k)
        ck = torch.load(p, map_location='cpu', weights_only=False)
        Wd = ck['state_dict']['W_dec'].float()
        lat, sg = atom_of(arm, Dm[k]['picks']['sgap'][b])
        W[k] = sg * Wd[lat] / Wd[lat].norm()
    return {f'{a}|{c}': float(W[a] @ W[c]) for a, c in combinations(have, 2)}


def pos_view(d):
    """the dict json with the secondary positive-channel picks (sgap_pos) in place of sgap."""
    e = dict(d)
    e['picks'] = {**d['picks'], 'sgap': d['picks'].get('sgap_pos')}
    e['pairs'] = {**d['pairs'], 'sgap': d['pairs'].get('sgap_pos')}
    return e


def main():
    res = {'thresholds': {'D1': {'dcs_gain': D1_DCS, 'iou_gain': D1_IOU}, 'D2': {f'{d}|{a}': v for (d, a), v in D2.items()},
                          'D3': {'ap_drop': D3_AP, 'top3_drop': D3_TOP3, 'fve_drop': D3_FVE, 'ants_auc_drop': D3_ANTS_AUC, 'ants_top3_drop': D3_ANTS_TOP3}}}
    md = ['# ECI v2.11: iSAE switches on PRED-contact k = 16 (pre-registered decisions applied literally)', '']
    for dom in ('mice', 'ants'):
        R = {}
        Ds = {arm: load_dicts(arm, dom) for arm in ARMS}
        ch = chance_of(Ds.values()) if dom == 'mice' else None
        for arm in ARMS:
            if dom == 'ants' and arm in ('ISAEME', 'BASE3'):
                continue
            D = Ds[arm]
            r = {'scored': sorted(D), 'complete': len(D) == len(keys(arm)), 'stab': stab_of(arm, dom),
                 'train': {k: train_rec(arm, dom, k) for k in keys(arm)}}
            if dom == 'mice':
                crit = {k: S9.criteria(d) for k, d in D.items()}
                r['criteria'] = crit
                r['accepted'] = [k for k in keys(arm) if k in crit and crit[k]['accepted']]
                r['has_pair'] = [k for k in keys(arm) if k in crit and crit[k]['has_pair']]
                if arm in ('ISAE', 'ISAEME'):  # secondary readout: sgap restricted to the positive split channels (4,096 candidates)
                    cp = {k: S9.criteria(pos_view(d)) for k, d in D.items()}
                    r['criteria_pos'] = cp
                    r['accepted_pos'] = [k for k in keys(arm) if k in cp and cp[k]['accepted']]
                r['sg_ap_sum'] = {k: S9.sg_sum(d) for k, d in D.items()}
                mm = {k: mice_metrics(d, ch) for k, d in D.items()}
                r['metrics'] = mm
                for b in ('nose_nose', 'nt'):
                    for m in ('auc', 'ap', 'top3'):
                        r[f'median_{b}_{m}'] = float(np.median([mm[k][b][m] for k in mm])) if mm else None
                try:
                    r['pick_cos'] = {b: neuron_cos(arm, dom, D, b) for b in ('nose_nose', 'nt')}
                except Exception as e:  # noqa: BLE001  (reported, not fatal)
                    r['pick_cos'] = {'error': repr(e)}
            else:
                r['accepted'] = [k for k in keys(arm) if k in D and S9.ants_ok(D[k])]
                r['metrics'] = {k: {dn: {m: D[k]['dirs'][dn][f'groom_any|{m}'] for m in ('auc', 'ap', 'top3')} | {'pick': D[k]['dirs'][dn]['pick']}
                                    for dn in ('A2B', 'B2A')} for k in D}
                for m in ('auc', 'ap', 'top3'):
                    v = [D[k]['dirs'][dn][f'groom_any|{m}'] for k in D for dn in ('A2B', 'B2A')]
                    r[f'median_groom_{m}'] = float(np.median(v)) if v else None
            tr = [t for t in r['train'].values() if t]
            r['median_eval_fve'] = float(np.median([t['eval_fve'] for t in tr])) if tr else None
            R[arm] = r
        # decisions
        dec = {}
        for arm in ('ISAE', 'ISAEME'):
            if arm not in R:
                continue
            A, B = R[arm], R[VS[arm]]
            d0 = {'compared_with': VS[arm], 'seeds': ARM_SEEDS[arm]}
            d = {**d0, 'complete': A['complete'] and B['complete'] and bool(A['stab'] and A['stab'].get('complete'))}
            if A['stab'] and A['stab'].get('complete') and B['stab'] and B['stab'].get('complete'):
                g_dcs = A['stab']['dcs']['median'] - B['stab']['dcs']['median']
                g_iou = A['stab']['code_iou']['median'] - B['stab']['code_iou']['median']
                d['D1_dictionary_stabilises'] = bool(g_dcs >= D1_DCS and g_iou >= D1_IOU)
                d['D1_gains'] = {'dcs': g_dcs, 'code_iou': g_iou}
            na = len(A['accepted'])
            nk = len(keys(arm))
            d['D2_accepted'] = f'{na}/{nk} vs baseline {len(B["accepted"])}/{nk}'
            d['D2_behaviour_stabilises'] = bool(na >= D2[(dom, arm)])
            if 'accepted_pos' in A:
                d['D2_secondary_positive_channels_accepted'] = f"{len(A['accepted_pos'])}/{nk}"
            cost = {}
            if dom == 'mice':
                for b in ('nose_nose', 'nt'):
                    cost[f'{b}_ap_drop'] = B[f'median_{b}_ap'] - A[f'median_{b}_ap'] if A[f'median_{b}_ap'] is not None else None
                    cost[f'{b}_top3_drop'] = B[f'median_{b}_top3'] - A[f'median_{b}_top3'] if A[f'median_{b}_top3'] is not None else None
                hit = [v is not None and v > (D3_AP if 'ap' in nm else D3_TOP3) for nm, v in cost.items()]
            else:
                cost['groom_auc_drop'] = B['median_groom_auc'] - A['median_groom_auc'] if A['median_groom_auc'] is not None else None
                cost['groom_top3_drop'] = B['median_groom_top3'] - A['median_groom_top3'] if A['median_groom_top3'] is not None else None
                hit = [cost['groom_auc_drop'] is not None and cost['groom_auc_drop'] > D3_ANTS_AUC,
                       cost['groom_top3_drop'] is not None and cost['groom_top3_drop'] > D3_ANTS_TOP3]
            cost['fve_drop'] = B['median_eval_fve'] - A['median_eval_fve'] if A['median_eval_fve'] is not None else None
            hit.append(cost['fve_drop'] is not None and cost['fve_drop'] > D3_FVE)
            d['D3_drops'] = cost
            d['D3_costs_quality'] = bool(any(hit))
            dec[arm] = d
        res[dom] = {'arms': R, 'decisions': dec}
        # tables
        md += [f'## {dom}', '', '| arm | dictionaries | accepted | DCS (median [range] over seed pairs) | code IoU | max-|cos| median | frac max-|cos| > 0.7 | aRIP R_S | median eval FVE |',
               '|---|---|---|---|---|---|---|---|---|']
        for arm, r in R.items():
            s = r['stab'] or {}
            f = lambda nm: f"{s[nm]['median']:.3f} [{s[nm]['range'][0]:.3f}, {s[nm]['range'][1]:.3f}]" if s.get('complete') else 'n/a'  # noqa: E731
            md.append(f"| {arm} | {len(r['scored'])} | {len(r['accepted'])}/{len(keys(arm))} {r['accepted']} | {f('dcs')} | {f('code_iou')} | {f('maxabscos_median')} | "
                      f"{f('maxabscos_frac>0.7')} | {s.get('arip_mean', float('nan')):.4f} | {S9.f3(r['median_eval_fve'])} |")
        md.append('')
        if dom == 'mice':
            md += ['| arm | dictionary | accepted | nose-nose # (level) | AUROC | AP [95% video CI] | precision@top3/video | nose-tail # (level) | AUROC | AP [CI] | precision@top3/video |',
                   '|---|---|---|---|---|---|---|---|---|---|---|']
            for arm, r in R.items():
                for k, m in r['metrics'].items():
                    cell = []
                    for b in ('nose_nose', 'nt'):
                        x = m[b]
                        if x['neuron'] is None:
                            cell.append('no pair | - | - | -')
                        else:
                            cell.append(f"#{x['neuron']} (L{x['level']}) | {x['auc']:.3f} | {x['ap']:.3f} [{x['ap_ci'][0]:.3f}, {x['ap_ci'][1]:.3f}] | {x['top3']:.3f}")
                    md.append(f"| {arm} | {k} | {'yes' if k in r['accepted'] else 'no'} | {cell[0]} | {cell[1]} |")
            md += ['', f"Chance (held-out): AP nose-nose {ch['nose_nose']['ap']:.4f}, nose-tail {ch['nt']['ap']:.4f}; precision@top3/video nose-nose "
                       f"{ch['nose_nose']['top3']:.4f}, nose-tail {ch['nt']['top3']:.4f}." if ch else '', '']
        else:
            md += ['| arm | dictionary | accepted | A->B pick | AUROC | precision@top3/video | AP | B->A pick | AUROC | precision@top3/video | AP |', '|---|---|---|---|---|---|---|---|---|---|---|']
            for arm, r in R.items():
                for k, m in r['metrics'].items():
                    md.append(f"| {arm} | {k} | {'yes' if k in r['accepted'] else 'no'} | " + ' | '.join(
                        f"#{m[dn]['pick']} | {m[dn]['auc']:.3f} | {m[dn]['top3']:.3f} | {m[dn]['ap']:.3f}" for dn in ('A2B', 'B2A')) + ' |')
            md.append('')
        md += ['Decisions: ' + json.dumps(dec, default=float), '']
    (OUT / 'summary.json').write_text(json.dumps(res, indent=1, default=float))
    (OUT / 'tables.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
