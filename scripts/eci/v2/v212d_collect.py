"""
ECI v2.12d (discoveries): collect every candidate discovery of one set of v2 dictionaries into one JSON + tables.

Reads only result files (no compute on codes):
  NES      <nes root>/<sae>/{., maxpool_bouts, maxpool_latency}/<aid>/result.json   (v1 settings; primary setting of each
           runner = codes_max, t-test, Bonferroni 0.05, full window; latency: common window)
  NES-f    the POST HOC eligibility-filtered NES (scripts/eci/v2/v2nes_elig.py), when it exists
  NESS     results/vision/eci_v212d/ness/<domain key>/<sae>/dines/**/summary.csv (scripts/eci/v2/v212d_ness.py)
Targets (user, 2026-12-14):
  ants   v2 (ISTAnt) 1 vs 2 = proof of concept; v3 t=2 vs 6; v3 t=2 vs 8 (fully confounded with recording day);
         v4 t=2 vs 6; v4_infested t=2 vs 6. Never the pooled 6 + 8.
  mice   within-pool phase transitions, wt and het x social (1->2, 2->3) and fear (4->5, 5->6); habituation = its last
         15 min (the runners' primary 'full' window).
  frogs  juveniles (unilateral CRISPR, mutant side mirrored to the frog's right) FoxP1 vs WT, En1 vs WT; tadpoles 44-48
         (bilateral) FoxP1 vs WT, En1 vs WT; one primary frogs dictionary + the other seeds as replication.
Per selected neuron: tau, 95% CI = tau +- t(df, 0.975) se, p, t, n units, paired standardized effect dz = t / sqrt(n)
(mice family A only, exact for the one-sample t), direction, by-eye name (names json), sheet path when one exists.
Positive controls: the behaviour neurons' FIRST-ROUND statistics on every target contrast (selected or not), with their
rank by |tau| and by p.
Writes <out>/discoveries.json and <out>/tables.md.
  python v212d_collect.py [--mice-key PREDk16_s2901 --ants-key PREDk_s2703 --frogs-keys PREDk16_s3001,PREDk16_s3002,...]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference')
RV = REPO / 'results/vision'
OUT = RV / 'eci_v212d'
TARGETS = {
    'mice': [f'A_{g}_{t}' for g in ('wt', 'het') for t in ('1to2', '2to3', '4to5', '5to6')],
    'ants': ['v2_1_vs_2', 'v3_2_vs_6', 'v3_2_vs_8', 'v4_2_vs_6', 'v4_infested_2_vs_6',
             'infested_vs_healthy_t2', 'infested_vs_healthy_t6', 'infested_vs_healthy_t2_6'],
    'frogs': ['FoxP1_vs_WT', 'En1_vs_WT'],
    'tadpoles': ['FoxP1_vs_WT', 'En1_vs_WT']}
LABEL = {'A_wt_1to2': 'mice wt, social odour: habituation -> odour', 'A_wt_2to3': 'mice wt, social odour: odour -> post',
         'A_wt_4to5': 'mice wt, fear odour: habituation -> odour', 'A_wt_5to6': 'mice wt, fear odour: odour -> post',
         'A_het_1to2': 'mice het, social odour: habituation -> odour', 'A_het_2to3': 'mice het, social odour: odour -> post',
         'A_het_4to5': 'mice het, fear odour: habituation -> odour', 'A_het_5to6': 'mice het, fear odour: odour -> post',
         'v2_1_vs_2': 'ants v2 (ISTAnt) treatment 1 vs 2 (proof of concept)', 'v3_2_vs_6': 'ants v3 t=2 vs t=6',
         'v3_2_vs_8': 'ants v3 t=2 vs t=8 (FULLY confounded with recording day)', 'v4_2_vs_6': 'ants v4 t=2 vs t=6',
         'v4_infested_2_vs_6': 'ants v4_infested t=2 vs t=6',
         'infested_vs_healthy_t2': 'ants infested vs healthy colony, t=2 videos (colony and recording day confounded)',
         'infested_vs_healthy_t6': 'ants infested vs healthy colony, t=6 videos (colony and recording day confounded)',
         'infested_vs_healthy_t2_6': 'ants infested vs healthy colony, t=2 and t=6 videos (colony and recording day confounded)'}
OUTCOMES = {'mean': ('.', 'p{P}_max_mean_t_bonferroni_full', 'per-video mean activation (code units)'),
            'bouts': ('maxpool_bouts', 'p{P}_bout_rate_q0.95_g0_t_bonferroni_full', 'bout rate (bouts/min)'),
            'latency': ('maxpool_latency', 'p{P}_latency_q0.95_t_bonferroni_common', 'latency to first bout (s)')}
NESS_SUB = {'mean': '', 'bouts': 'maxpool_bouts', 'latency': 'maxpool_latency'}
BEH = {'mice': {3461: 'nose-nose', 1780: 'nose-tail'}, 'ants': {33: 'grooming-to-focal'}, 'frogs': {}, 'tadpoles': {}}
ANTS_BEH = {'PREDk_s2703': 33, 'PREDk16_s2903': 49}  # grooming-to-focal pick of each ants dictionary (v2.7 / v2.9 rule)
DKEY = {'mice': 'mice', 'ants': 'ants_eci30', 'frogs': 'frogs', 'tadpoles': 'frogs_tadpole'}


def ci(tau, se, df):
    if not np.isfinite(df) or not np.isfinite(se):
        return [float('nan'), float('nan')]
    h = float(stats.t.ppf(0.975, df)) * se
    return [tau - h, tau + h]


def nes_one(R, paired):
    r = R['rounds']
    n = R.get('n_units')
    sel = []
    for i in range(len(r.get('neuron', []))):
        s = {'round': int(r['round'][i]), 'neuron': int(r['neuron'][i]), 'tau': r['tau'][i], 'se': r['se'][i],
             'ci': ci(r['tau'][i], r['se'][i], r['df'][i]), 'p': r['p'][i], 't': r['t'][i], 'df': r['df'][i],
             'threshold': r['threshold'][i], 'n_tested': r['n_tested'][i]}
        if paired and n:
            s['dz'] = r['t'][i] / np.sqrt(n)
        sel.append(s)
    return {'n_units': n, 'n_tested': R['n_tested'], 'stopped': R.get('stopped', ''),
            'n_sig_round1': int(np.sum(R['first_round'].get('significant', []))) if R.get('first_round') else 0,
            'selected': sel}


def first_round(R, js, paired):
    fr = R.get('first_round') or {}
    idx = {int(j): i for i, j in enumerate(fr.get('neuron', []))}
    tau = np.abs(np.array(fr.get('tau', []), float))
    p = np.array(fr.get('p', []), float)
    out = {}
    for j in js:
        if j not in idx:
            out[str(j)] = {'neuron': j, 'tested': False}
            continue
        i = idx[j]
        n = R.get('n_units')
        out[str(j)] = {'neuron': j, 'tested': True, 'tau': fr['tau'][i], 'se': fr['se'][i], 'p': fr['p'][i], 't': fr['t'][i],
                       'ci': ci(fr['tau'][i], fr['se'][i], fr['df'][i]), 'bonferroni_round1': 0.05 / R['n_tested'],
                       'significant_bonferroni': bool(fr['p'][i] < 0.05 / R['n_tested']),
                       'rank_abs_tau': int(1 + np.sum(tau > abs(fr['tau'][i]))), 'rank_p': int(1 + np.sum(p < fr['p'][i])),
                       'n_tested': R['n_tested'], **({'dz': fr['t'][i] / np.sqrt(n)} if paired and n else {})}
    return out


def ness_rows(root, oc, aid, P):
    f = root / NESS_SUB[oc] / 'summary.csv' if NESS_SUB[oc] else root / 'summary.csv'
    if not f.exists():
        return None
    d = pd.read_csv(f)
    d = d[(d.analysis_id == aid) & (d.prefix == P)]
    if not len(d):
        return None
    d = d[d['round'] > 0]
    out = []
    for r in d.itertuples():
        out.append({'round': int(r.round), 'neuron': int(r.neuron), 'tau': float(r.tau), 'se': float(r.se), 'p': float(r.p),
                    'ci_plain': ci(float(r.tau), float(r.se), float(r.df)), 'status': getattr(r, 'status', ''),
                    'rho': float(getattr(r, 'rho', np.nan)), 'level': float(r.threshold)})
    return out


def collect(cfg, names, sheets):
    C = {}
    for dom, runs in cfg.items():
        for tag, (nes_root, elig_root, ness_root, P) in runs.items():
            paired = dom == 'mice'
            for aid in TARGETS[dom]:
                for oc, (sub, pat, oname) in OUTCOMES.items():
                    rec = {'dom': dom, 'dict': tag, 'analysis': aid, 'label': LABEL.get(aid, f'{dom} {aid}'), 'outcome': oc,
                           'outcome_name': oname, 'prefix': P}
                    f = nes_root / sub / aid / 'result.json'
                    if not f.exists():
                        continue
                    R = json.loads(f.read_text())
                    k = pat.format(P=P)
                    if k not in R:
                        continue
                    rec['nes'] = nes_one(R[k], paired)
                    rec['nes_smaller_prefixes'] = {str(q): [s['neuron'] for s in nes_one(R[pat.format(P=q)], paired)['selected']]
                                                   for q in (128, 256, 512, 2048) if q < P and pat.format(P=q) in R}
                    js = set(BEH[dom]) | {s['neuron'] for s in rec['nes']['selected']}
                    if elig_root is not None and (elig_root / sub / aid / 'result.json').exists():
                        Rf = json.loads((elig_root / sub / aid / 'result.json').read_text())
                        if k in Rf:
                            rec['nes_elig'] = nes_one(Rf[k], paired)
                            js |= {s['neuron'] for s in rec['nes_elig']['selected']}
                    if ness_root is not None:
                        rec['ness'] = ness_rows(ness_root, oc, aid, P)
                        js |= {s['neuron'] for s in (rec['ness'] or [])}
                    rec['first_round'] = first_round(R[k], sorted(js), paired)
                    rec['behaviour'] = {nm: rec['first_round'][str(j)] for j, nm in BEH[dom].items()}
                    rec['names'] = {str(j): names.get(dom, {}).get(str(j), '') for j in js}
                    rec['sheets'] = {str(j): sheets.get((dom, tag, j), '') for j in js}
                    C.setdefault(dom, []).append(rec)
    # cross-contrast panel: every neuron selected anywhere in the domain (any method, any outcome) -> its FIRST-ROUND
    # statistics on every target contrast and outcome of the same dictionary (consistency / odour or arm specificity)
    for dom, recs in C.items():
        for tag in cfg[dom]:
            rt = [r for r in recs if r['dict'] == tag]
            js = set(BEH[dom])
            for r in rt:
                js |= {s['neuron'] for s in r['nes']['selected']} | {s['neuron'] for s in r.get('nes_elig', {}).get('selected', [])}
                js |= {s['neuron'] for s in (r.get('ness') or []) if s['status'] == 'kept'}
            nes_root = cfg[dom][tag][0]
            for r in rt:
                sub, pat, _ = OUTCOMES[r['outcome']]
                R = json.loads((nes_root / sub / r['analysis'] / 'result.json').read_text())[pat.format(P=r['prefix'])]
                r['panel'] = first_round(R, sorted(js), dom == 'mice')
    return C


def find_sheets(cfg):
    """(dom, dict tag, neuron) -> sheet png (v2nes / v212d sheet folders)."""
    out = {}
    pats = {'mice': [RV / 'eci_v2_9/sheets/mice', RV / 'eci_v212d/sheets/mice'],
            'ants': [RV / 'eci_v2_8/sheets/ants', RV / 'eci_v2_9/sheets/ants', RV / 'eci_v212d/sheets/ants'],
            'frogs': [RV / 'eci_v212d/sheets/frogs'], 'tadpoles': [RV / 'eci_v212d/sheets/tadpoles']}
    for dom, runs in cfg.items():
        for tag in runs:
            key = tag.replace('v2tmp_', '')
            for base in pats[dom]:
                if not base.exists():
                    continue
                for d in sorted(base.glob(f'*{key}*')):
                    for png in d.glob('n*.png'):
                        try:
                            j = int(png.stem[1:])
                        except ValueError:
                            continue
                        out.setdefault((dom, tag, j), str(png.relative_to(REPO)))
    return out


def fmt(s, unit=''):
    return f"#{s['neuron']} {s['tau']:+.3g} [{s['ci'][0]:+.3g}, {s['ci'][1]:+.3g}] p={s['p']:.1e}" + \
        (f" dz={s['dz']:+.2f}" if 'dz' in s else '')


def tables(C):
    L = ['# ECI v2.12d discoveries: every target contrast, v2 dictionaries', '',
         'NES = v1 settings (codes_max, t-test, Bonferroni 0.05, selection by |tau|), full dictionary. NES-f = POST HOC '
         'eligibility filter (code > 0 on >= 0.2% of frames). NESS = DINES (alpha 0.05, delta 0, ridge, W = n_fg); '
         'its p = max p over the non-skipped conditioning sets. tau [95% CI] p; dz = paired standardized effect '
         '(t / sqrt(n), mice only). Behaviour neurons: FIRST-ROUND statistics, rank by |tau| and by p.', '']
    for dom, recs in C.items():
        L += [f'## {dom}', '']
        for oc in OUTCOMES:
            rr = [r for r in recs if r['outcome'] == oc]
            if not rr:
                continue
            L += [f'### {OUTCOMES[oc][2]}', '', '| dictionary | contrast | n | NES | NES-f | NESS | behaviour neurons |',
                  '|---|---|---|---|---|---|---|']
            for r in rr:
                nes = '; '.join(fmt(s) + (f" ({r['names'].get(str(s['neuron']))})" if r['names'].get(str(s['neuron'])) else '')
                                for s in r['nes']['selected']) or 'none'
                nf = '; '.join(f"#{s['neuron']}" for s in r['nes_elig']['selected']) or 'none' if 'nes_elig' in r else '-'
                ns = r.get('ness')
                if ns is None:
                    ness = '-'
                else:
                    kept = [s for s in ns if s['status'] == 'kept']
                    nu = len(ns) - len(kept)
                    ness = ('; '.join(f"#{s['neuron']} {s['tau']:+.3g} p={s['p']:.1e}" for s in kept) or 'none kept') + \
                        (f' (+{nu} undetermined)' if nu else '')
                beh = '; '.join(f"{nm} #{b['neuron']}: {b['tau']:+.3g} [{b['ci'][0]:+.3g}, {b['ci'][1]:+.3g}] p={b['p']:.1e} "
                                f"(rank {b['rank_abs_tau']} by |tau|, {b['rank_p']} by p)" if b.get('tested') else
                                f'{nm}: not tested' for nm, b in r['behaviour'].items()) or '-'
                L.append(f"| {r['dict']} | {r['label']} | {r['nes']['n_units']} | {nes} | {nf} | {ness} | {beh} |")
            L.append('')
    return '\n'.join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mice-key', default='PREDk16_s2901')
    ap.add_argument('--ants-key', default='PREDk_s2703')
    ap.add_argument('--frogs-keys', default='PREDk16_s3001,PREDk16_s3002,PREDk16_s3003')
    ap.add_argument('--names', default=str(OUT / 'neuron_names.json'))
    ap.add_argument('--out', default=str(OUT))
    a = ap.parse_args()
    cfg = {}
    for dom, key in (('mice', a.mice_key), ('ants', a.ants_key)):
        sae = f'v2tmp_{key}'
        nr = OUT / dom / 'nes' / sae if (OUT / dom / 'nes' / sae / 'sanity.json').exists() else RV / 'eci_v2_nes' / dom / 'nes' / sae
        er = RV / 'eci_v2_nes' / dom / 'nes_elig' / sae
        cfg[dom] = {sae: (nr, er if er.exists() else None, OUT / 'ness' / DKEY[dom] / sae / 'dines', 4096)}
    for dom in ('frogs', 'tadpoles'):
        for key in a.frogs_keys.split(','):
            sae = f'v2tmp_{key}'
            if (OUT / dom / 'nes' / sae).exists():
                cfg.setdefault(dom, {})[sae] = (OUT / dom / 'nes' / sae, None, OUT / 'ness' / DKEY[dom] / sae / 'dines', 4096)
    names = {}
    for f in (RV / 'eci_v2_nes/neuron_names.json', Path(a.names)):
        if f.exists():
            for dom, d in json.loads(f.read_text()).items():
                if not dom.startswith('_'):
                    names.setdefault(dom, {}).update({k: (v['name'] if isinstance(v, dict) else v) for k, v in d.items()})
    for dom, key in (('mice', a.mice_key), ('ants', a.ants_key)):  # names are per dictionary: never reuse another's
        if f'{dom}:{key}' in names:
            names[dom] = names[f'{dom}:{key}']
    if a.ants_key in ANTS_BEH:
        BEH['ants'] = {ANTS_BEH[a.ants_key]: 'grooming-to-focal'}
    C = collect(cfg, names, find_sheets(cfg))
    od = Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    (od / 'discoveries.json').write_text(json.dumps({'config': {d: {k: [str(x) if x is not None else None for x in v]
                                                                     for k, v in r.items()} for d, r in cfg.items()},
                                                     'results': C}, indent=1, default=float))
    (od / 'tables.md').write_text(tables(C))
    print(f'{sum(len(v) for v in C.values())} records -> {od}/discoveries.json, tables.md')


if __name__ == '__main__':
    main()
