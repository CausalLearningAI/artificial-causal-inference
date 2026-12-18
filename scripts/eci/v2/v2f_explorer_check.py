"""
Budget check of the frozen-v2 explorer (task: no budget-handling bug): for every v2 (frozen) entry of the assembled page,
outcome, comparison and neuron budget (prefix 128 / 256), the number of discoveries the page lists (full cohort) must
equal the number of selected neurons in the NES / NESS output files (summary.csv rows of the runner's primary setting
with a neuron, round >= 1). Also the selected neuron ids must match. Writes <site>/../budget_check.json, fails loud.
  python scripts/eci/v2/v2f_explorer_check.py [--site results/vision/eci_atlas_v2f/site]
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference')
PRIMARY = {'boutratemaxpool': 'bout_rate_q0.95_g0_t_bonferroni_full', 'meanactivationma': 'max_mean_t_bonferroni_full',
           'xlatencymax': 'latency_q0.95_t_bonferroni_common'}
SUB = {'boutratemaxpool': 'maxpool_bouts', 'meanactivationma': '.', 'xlatencymax': 'maxpool_latency'}
NES = {'v2fmice': 'results/vision/eci_v2_nes/mice/nes/v2tmp_PREDk16_s2901',
       'v2fants': 'results/vision/eci_v212d/ants/nes/v2tmp_PREDk16_s2903',
       'v2ffrogs': 'results/vision/eci_v212d/frogs/nes/v2tmp_PREDk16_s3001',
       'v2ftad': 'results/vision/eci_v212d/tadpoles/nes/v2tmp_PREDk16_s3001'}
# v2.20 (p rule): ATLAS_V2F_NES=<root> -> <root>/<spec>/<sae> for the frozen-v2 NES entries (as build_atlas_v37.py)
_P = os.environ.get('ATLAS_V2F_NES')
if _P:
    NES = {k: f'{_P}/{sp}/{v.rsplit("/", 1)[1]}' for (k, v), sp in
           zip(NES.items(), ('v2f_mice', 'v2f_ants', 'v2f_frogs', 'v2f_tad'))}
# v2.20: ATLAS_V1_RES=<build res dir> -> the v1 (model 'online') NES entries are checked too, against the p-rule files
# the build mirrored into <res>/online_<dom>/<sae>/nesP (hwhole rows relabelled to the page window, v1_page_window);
# family C rows (nesC) on the page are skipped (their analyses are not in nesP)
V1RES = os.environ.get('ATLAS_V1_RES')
V1DOM = {'fg448al': 'online_mice', 'antsfg': 'online_ants', 'frogsfg': 'online_frogs'}
NESS = {'v2fmice': 'results/vision/eci_v212d/ness/mice/v2tmp_PREDk16_s2901/dines',
        'v2fants': 'results/vision/eci_v212d/ness/ants_eci30/v2tmp_PREDk16_s2903/dines',
        'v2ffrogs': 'results/vision/eci_v212d/ness/frogs/v2tmp_PREDk16_s3001/dines',
        'v2ftad': 'results/vision/eci_v212d/ness/frogs_tadpole/v2tmp_PREDk16_s3001/dines'}


# ECI v2.22: ATLAS_V222_RULES=<dir> -> the expected rows are the RAW search outputs minus the rows the declared rules hide
# (scripts/eci/v2/v222_rules.py; v1 compared against the raw v2.20 p-rule files under ATLAS_V1_NES, 'full' window)
V222 = os.environ.get('ATLAS_V222_RULES')
DROP, NESS_ROOT = set(), dict(NESS)
if V222:
    for f in sorted((REPO / V222).glob('*.json')):
        d = json.loads(f.read_text())
        for r in d['rows']:
            if r.get('drop') and r['drop'] != 'not_page':
                DROP.add((d['sae'], r['meth'], r['readout'], r['analysis'], r['setting'], int(r['round']), int(r['neuron'])))
V1RAW = {'fg448al': 'v1_mice', 'antsfg': 'v1_ants30', 'frogsfg': 'v1_frogs'}
RO = {'.': 'mean', 'maxpool_bouts': 'bouts', 'maxpool_latency': 'latency'}


def page_data(site):
    s = (site / 'index.html').read_text()
    i = s.find('const ALL = ')
    return json.loads(s[i + len('const ALL = '):s.find('\n', i)].rstrip(';'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--site', default=str(REPO / 'results/vision/eci_atlas_v2f/site'))
    site = Path(ap.parse_args().site)
    D = page_data(site)
    rows, bad = [], []
    for e in D['saes']:
        v1 = False
        if e['model']['model'] == 'online' and e['model']['method'] == 'NES' and V1RES and e['tag'] in V1DOM:
            v1 = True
            root = REPO / V1RES / V1DOM[e['tag']] / e['sae'] / 'nesP'
            if V222:
                root = REPO / os.environ['ATLAS_V1_NES'] / V1RAW[e['tag']] / e['sae']
                root = root / 'pairs' if (root / 'pairs' / 'summary.csv').exists() else root
            meth = 'NES'
        elif e['model']['model'] != 'new':
            continue
        else:
            base = next(t for t in NES if e['tag'].startswith(t))
            meth = e['model']['method']
            root = REPO / (NES if meth == 'NES' else NESS)[base]
        for o in e['outcomes']:
            oid = o['id']
            sub = SUB[oid[1:] if meth != 'NES' and oid.startswith('d') else oid]
            R = json.loads((site / e['rfiles'][oid]).read_text())['results']
            t = pd.read_csv(root / sub / 'summary.csv') if sub != '.' else pd.read_csv(root / 'summary.csv')
            k0 = oid[1:] if meth != 'NES' and oid.startswith('d') else oid
            suf = PRIMARY[k0]  # the runners' primary setting (scripts/eci/v2/v212d_collect.py OUTCOMES)
            if not (t['setting'].astype(str).str.split('_', n=1).str[1] == suf).any() and t['setting'].nunique() <= 5:
                raise SystemExit(f'{root}/{sub}: no rows of the primary setting {suf}')
            have = set(t['analysis_id'].astype(str))
            for aid in sorted({k.split('|')[1] for k in R if k.startswith(oid + '|')}):
                a0 = aid[4:] if aid.startswith('tad_') else aid
                if v1 and a0 not in have:
                    continue
                for p in (128, 256):
                    k = f'{oid}|{aid}|{p}|full'
                    if k not in R:
                        continue
                    if R[k].get('blocked'):
                        continue
                    pg = sorted(int(r['neuron']) for r in R[k]['rows'])
                    sp = f'p{p}_{suf}'
                    q = t[(t['analysis_id'].astype(str) == a0) & (t['setting'] == sp) & t['neuron'].notna()]
                    if 'round' in q.columns:
                        q = q[q['round'] >= 1]
                    if V222 and len(q):  # (an empty boolean list would select no COLUMNS)
                        sae0 = e['sae'].split('@')[0]
                        mk = 'nes' if meth == 'NES' else 'ness'
                        q = q[np.array([(sae0, mk, RO[sub], a0, sp, int(rr.get('round', 1)), int(rr['neuron'])) not in DROP
                               for _, rr in q.iterrows()], bool)]
                    fs = sorted(int(x) for x in q['neuron'])
                    ok = pg == fs
                    rows.append({'entry': e['sae'] + ('#v1' if v1 else ''), 'method': meth, 'outcome': oid, 'analysis': aid, 'prefix': p,
                                 'setting': sp, 'page': len(pg), 'files': len(fs), 'ok': ok})
                    if not ok:
                        bad.append({**rows[-1], 'page_neurons': pg, 'file_neurons': fs})
    # budget buttons: the page enables a budget for an outcome when it is in outcome.prefixes; each enabled budget must
    # have been searched (n_tested_total > 0) for EVERY comparison of that outcome (families A and B included), else the
    # page shows empty lists that are not NES results (the superseded v2.0 bug at 256, results/vision/eci_v219/budget.md)
    btn = []
    for e in D['saes']:
        for o in e['outcomes']:
            if not e['rfiles'].get(o['id']) or e['rfiles'][o['id']].startswith('pre:'):
                continue
            R = json.loads((site / e['rfiles'][o['id']]).read_text())['results']
            aids = sorted({k.split('|')[1] for k in R if k.startswith(o['id'] + '|')})
            for p in o.get('prefixes', []):
                miss = [a for a in aids if not R.get(f'{o["id"]}|{a}|{p}|full', {}).get('blocked') and
                        not (R.get(f'{o["id"]}|{a}|{p}|full', {}).get('n_tested_total') or 0) > 0]
                btn.append({'entry': e['sae'], 'model': e['model']['model'], 'outcome': o['id'], 'prefix': p,
                            'comparisons': len(aids), 'not_searched': miss})
    bad_btn = [b for b in btn if b['not_searched'] and b['model'] == 'new']
    info_btn = [b for b in btn if b['not_searched'] and b['model'] != 'new']
    tot = {}
    for r in rows:
        x = tot.setdefault(f'{r["entry"].split("@")[0].split("#")[-1]} {r["method"]} p{r["prefix"]}', [0, 0])
        x[0] += r['page']
        x[1] += r['files']
    out = {'n_checked': len(rows), 'n_mismatch': len(bad), 'mismatches': bad,
           'budget_buttons_checked': len(btn), 'v2_enabled_budgets_not_searched': bad_btn,
           'other_models_enabled_budgets_not_searched (info, as published)': info_btn,
           'totals_page_vs_files': tot, 'rows': rows}
    (site.parent / 'budget_check.json').write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != 'rows'}, indent=1))
    if bad or bad_btn or not rows:
        raise SystemExit('budget check FAILED')


if __name__ == '__main__':
    main()
