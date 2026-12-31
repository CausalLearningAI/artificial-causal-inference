"""
ECI v2.31 Step 1 (CPU, ~20s): Compute p4096 NES & NESS results (mean & bouts95) across mice, ants, and frogs,
matching the exact Do-Pilot v2.27 contrast lists and schema.

Outputs:
  results/vision/eci_atlas_v231/p4096_results.json  -> all p4096 NES/NESS result dicts + frogs vals for new neurons
  results/vision/eci_atlas_v231/extra_neurons.json  -> {"v2f_mice": [...], "v2f_ants": [...]} neurons needing cards
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
os.environ['ANTS_ECI'] = 'eci30'
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(REPO / 'scripts/eci/v2'))
import v229_p4096_ness as V29  # noqa: E402
import v230_stability_mediation_p4096 as V30  # noqa: E402
from eci import contrasts as C  # noqa: E402
from eci import domain as Dm  # noqa: E402
from eci import nes as NES  # noqa: E402

RV = REPO / 'results/vision'
SITE_V227 = RV / 'eci_atlas_v227/site'
OUT = RV / 'eci_atlas_v231'
PX = 4096


def log(*a):
    print(time.strftime('[%H:%M:%S]'), *a, flush=True)


def nes_rows_from_result(r, m_orig, alpha=0.05):
    if len(r['rounds']) == 0:
        return []
    out = []
    for i, rec in enumerate(r['rounds'].to_dict('records'), 1):
        out.append({
            'round': i,
            'neuron': int(rec['neuron']),
            'tau': float(rec['tau']),
            'p': float(rec['p']),
            'threshold': float(alpha / m_orig),
            'n_tested': int(m_orig),
        })
    return out


def existing_neurons_in_v227():
    s = (SITE_V227 / 'index.html').read_text()
    i = s.index('const ALL = ')
    j = s.index('\n', i)
    ALL = json.loads(s[i + 12:j].rstrip(';'))
    have = {}
    for e in ALL['saes']:
        if e.get('model', {}).get('model') == 'new':
            tag = e['tag']
            have.setdefault(tag, set()).update(int(k) for k in e['nfile']['max']['of'].keys())
    return have


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    have = existing_neurons_in_v227()

    # Exact contrast lists from v2.27 Do-Pilot JSONs
    def aids_of(fn):
        d = json.loads((SITE_V227 / 'assets/data' / fn).read_text())['results']
        return sorted({k.split('|')[1] for k in d})

    specs = [
        ('mice', 'v2f_mice', 'v2fmice', RV / 'eci_v220/nes/v2f_mice/v2tmp_PREDk16_s2901/_cache',
         aids_of('v2fmice_r_meanactivationma.json')),
        ('ants', 'v2f_ants', 'v2fants', RV / 'eci_v220/nes/v2f_ants/v2tmp_PREDk16_s2903/_cache',
         aids_of('v2fants_r_meanactivationma.json')),
        ('frogs', 'v2f_frogs', 'v2ffrogs', RV / 'eci_v220/nes/v2f_frogs/v2tmp_PREDk16_s3001/_cache',
         aids_of('v2ffrogsnes_r_meanactivationma.json')),
    ]

    results = {}
    extra_neurons = {}
    frogs_vals = {}

    for dom, v2f_key, tag, cache, aids in specs:
        D = Dm.get_domain(dom, 'core')
        design = D.load_design()
        fm = np.load(cache / 'video_summaries_max.npz')
        fb = np.load(cache / 'bout_summaries_max.npz')
        sm_mean = {(w, 'v'): fm[f'{w}__mean'] for w in C.WINDOWS if f'{w}__mean' in fm}
        sm_b95 = {(w, 'v'): fb[f'{w}__0.95__0__count'] / (fb[f'{w}__n_frames'][:, None] / D.fps / 60.0)
                  for w in C.WINDOWS if f'{w}__0.95__0__count' in fb}

        dom_out = {
            'meanactivationma': {}, 'boutratemaxpool': {},
            'dmeanactivationma': {}, 'dboutratemaxpool': {},
        }
        all_disc = set()

        for o_nes, o_ness, sm in (
            ('meanactivationma', 'dmeanactivationma', sm_mean),
            ('boutratemaxpool', 'dboutratemaxpool', sm_b95),
        ):
            for aid in aids:
                an = D.analysis(aid)
                wm = D.window_map(an)
                wkey = 'full' if 'full' in wm else next(iter(wm))
                w_spec = wm[wkey]
                if an.family == 'A':
                    wa, wb = w_spec
                    _, Za, Zb = C.paired(sm, design, an.genotype, *an.stages, 'v', wa, wb, PX)
                    m_orig = int((np.isfinite(Za).all(0) & np.isfinite(Zb).all(0) & ((Zb - Za).std(0) > 1e-12)).sum())
                    r_nes = NES.paired_effect_search(Za, Zb, alpha=0.05, select='p')
                    rows_nes = nes_rows_from_result(r_nes, m_orig)
                    rows_ness, nt_ness = V29.paired_ness_rows(Za, Zb)
                else:
                    w = w_spec if isinstance(w_spec, str) else w_spec[0]
                    d = an.select(design)
                    Z = sm[(w, 'v')][d.index.to_numpy(), :PX]
                    T = d['T'].to_numpy()
                    m_orig = int((np.isfinite(Z).all(0) & (Z.std(0) > 1e-12)).sum())
                    r_nes = NES.neural_effect_search(Z, T, alpha=0.05, select='p')
                    rows_nes = nes_rows_from_result(r_nes, m_orig)
                    rows_ness, nt_ness = V30.unpaired_ness_rows(Z, T)
                    # Add threshold & n_tested to unpaired NESS rows to match Do-Pilot schema
                    for rr in rows_ness:
                        rr['threshold'] = float(0.05 / nt_ness) if nt_ness else 0.05
                        rr['n_tested'] = int(nt_ness)

                dom_out[o_nes][f'{o_nes}|{aid}|{PX}|full'] = {'n_tested_total': m_orig, 'rows': rows_nes}
                dom_out[o_ness][f'{o_ness}|{aid}|{PX}|full'] = {'n_tested_total': nt_ness, 'rows': rows_ness}
                for rr in rows_nes + rows_ness:
                    all_disc.add(int(rr['neuron']))

        # Determine which discovered neurons are missing from v2.27 cards
        if dom == 'frogs':
            have_f = have.get('v2ffrogsnes', set()) | have.get('v2ffrogsdines', set())
            missing = sorted(all_disc - have_f)
            # Frogs cards are pure JSON vals aligned to v2ffrogsnes_n.json video order (design order)
            # Save per-video vals for ALL discovered frog neurons (mean & bouts95)
            w_f = next(iter(sm_mean))[0]
            for j in sorted(all_disc):
                frogs_vals[str(j)] = {
                    'meanactivationma': [round(float(x), 5) for x in sm_mean[(w_f, 'v')][:, j]],
                    'boutratemaxpool': [round(float(x), 5) for x in sm_b95[(w_f, 'v')][:, j]],
                    'dmeanactivationma': [round(float(x), 5) for x in sm_mean[(w_f, 'v')][:, j]],
                    'dboutratemaxpool': [round(float(x), 5) for x in sm_b95[(w_f, 'v')][:, j]],
                }
        else:
            missing = sorted(all_disc - have.get(tag, set()))
            extra_neurons[v2f_key] = missing

        results[dom] = dom_out
        log(f'{dom}: {len(aids)} contrasts, {len(all_disc)} unique p4096 neurons, {len(missing)} missing cards: {missing[:15]}{"..." if len(missing) > 15 else ""}')

    (OUT / 'p4096_results.json').write_text(json.dumps({'results': results, 'frogs_vals': frogs_vals}, indent=1))
    (OUT / 'extra_neurons.json').write_text(json.dumps(extra_neurons, indent=1))
    log(f'DONE in {time.time() - t0:.1f}s -> {OUT}')


if __name__ == '__main__':
    main()
