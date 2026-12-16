"""
ECI v2.12d: build the DISCOVERIES PROPOSAL (results/vision/eci_v212d/proposal.md + proposal.json) from
  - the authored candidate list  results/vision/eci_v212d/proposal_spec.json  (text: title, interpretation, confounds,
    validation, confidence; and the EVIDENCE as references: kind nes | did | panel, analysis / setting, outcome, neuron)
  - the measured numbers         results/vision/eci_v212d/discoveries.json (scripts/eci/v2/v212d_collect.py),
                                 odour_did/<sae>.json (v212d_odour_did.py), ants_human_controls.json (v212d_ants_human.py)
Every number in the proposal is filled in here from those files (never typed by hand). When the representation changes,
re-run the chain (scripts/eci/v2/v212d_submit.sh) and this script: a reference whose neuron is no longer selected is
printed as 'NOT SELECTED on this dictionary' so stale text is visible.
  python v212d_proposal.py [--spec ...] [--out results/vision/eci_v212d]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

REPO = Path('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference')
OUT = REPO / 'results/vision/eci_v212d'
ONAME = {'mean': 'per-video mean activation (code units)', 'bouts': 'bout rate (bouts/min)', 'latency': 'latency (s)'}


def ci(tau, se, df):
    h = float(stats.t.ppf(0.975, df)) * se
    return tau - h, tau + h


def fmt_stat(tau, lo, hi, p, dz=None):
    return f"{tau:+.3g} [{lo:+.3g}, {hi:+.3g}], p = {p:.1e}" + (f", dz = {dz:+.2f}" if dz is not None else '')


def evidence(e, D, did, names):
    dom = e.get('dom')
    j = int(e.get('neuron', -1))
    nm = names.get(dom, {}).get(str(j), '')
    if e['kind'] in ('nes', 'panel'):
        rec = next((r for r in D[dom] if r['analysis'] == e['analysis'] and r['outcome'] == e['outcome']
                    and (e.get('dict') is None or r['dict'] == e['dict'])), None)
        if rec is None:
            return {'text': f"{e['analysis']} / {e['outcome']}: NO RESULT on this dictionary", 'ok': False}
        f = rec['panel'].get(str(j)) or rec['first_round'].get(str(j))
        if not f or not f.get('tested'):
            return {'text': f"{rec['label']}, {ONAME[e['outcome']]}: neuron #{j} not tested", 'ok': False}
        sel = [s['neuron'] for s in rec['nes']['selected']]
        self_ = [s['neuron'] for s in rec.get('nes_elig', {}).get('selected', [])]
        ness = rec.get('ness')
        kept = [s['neuron'] for s in (ness or []) if s['status'] == 'kept']
        und = [s['neuron'] for s in (ness or []) if s['status'] != 'kept']
        flags = [f"NES round {sel.index(j) + 1}" if j in sel else 'NES: not selected',
                 ('NES-f: selected' if j in self_ else 'NES-f: not selected') if 'nes_elig' in rec else None,
                 ('NESS: kept' if j in kept else 'NESS: undetermined' if j in und else 'NESS: not reported')
                 if ness is not None else 'NESS: pending']
        txt = (f"{rec['label']} (n = {rec['nes']['n_units']}), {ONAME[e['outcome']]}: #{j}"
               f"{' (' + nm + ')' if nm else ''} {fmt_stat(f['tau'], f['ci'][0], f['ci'][1], f['p'], f.get('dz'))}; "
               f"round-1 rank {f['rank_p']} by p of {f['n_tested']} (Bonferroni {'passed' if f['significant_bonferroni'] else 'NOT passed'}); "
               + '; '.join(x for x in flags if x))
        return {'text': txt, 'ok': True, 'tau': f['tau'], 'p': f['p'], 'selected_nes': j in sel, 'png': rec['sheets'].get(str(j), '')}
    if e['kind'] == 'did':
        s = did['settings'].get(e['setting'])
        if s is None:
            return {'text': f"{e['setting']}: NO RESULT", 'ok': False}
        fr = s['first_round']
        if j not in fr['neuron']:
            return {'text': f"{e['setting']}: neuron #{j} not tested", 'ok': False}
        i = fr['neuron'].index(j)
        lo, hi = ci(fr['tau'][i], fr['se'][i], fr['df'][i])
        sel = [x['neuron'] for x in s['selected']]
        rank = int(1 + np.sum(np.array(fr['p']) < fr['p'][i]))
        oc, P, when, g = e['setting'].split('|')
        txt = (f"fear-minus-social change at odour {when} ({'all 72' if g == 'all' else g + ' 36'} pools), {ONAME[oc]}: "
               f"#{j}{' (' + nm + ')' if nm else ''} {fmt_stat(fr['tau'][i], lo, hi, fr['p'][i], fr['tau'][i] / fr['se'][i] / np.sqrt(s['n_pools']))}; "
               f"rank {rank} by p of {s['n_tested']}; {'NES round ' + str(sel.index(j) + 1) if j in sel else 'NES: not selected'}")
        return {'text': txt, 'ok': True, 'tau': fr['tau'][i], 'p': fr['p'][i], 'selected_nes': j in sel}
    if e['kind'] == 'did_count':
        s = did['settings'].get(e['setting'])
        if s is None:
            return {'text': f"{e['setting']}: NO RESULT", 'ok': False}
        fr = s['first_round']
        p, t = np.array(fr['p']), np.array(fr['tau'])
        sig = p < 0.05 / s['n_tested']
        oc, P, when, g = e['setting'].split('|')
        return {'text': f"fear-minus-social change at odour {when} ({'all 72' if g == 'all' else g + ' 36'} pools), {ONAME[oc]}: "
                        f"{int(sig.sum())} of {s['n_tested']} neurons pass Bonferroni at round 1 ({int((sig & (t > 0)).sum())} larger "
                        f"under fear, {int((sig & (t < 0)).sum())} smaller)", 'ok': True}
    if e['kind'] == 'ants_human':
        H = json.loads((OUT / 'ants_human_controls.json').read_text())['contrasts'].get(e['analysis'], {})
        if 'rate_or' not in H:
            return {'text': f"{e['analysis']}: human labels {H.get('skipped', 'missing')}", 'ok': False}
        parts = []
        for k, nm in (('rate_or', 'or'), ('rate_single', 'single'), ('rate_double', 'double')):
            x = H[k]
            parts.append(f"{nm} {x['mean_control']:.2f} -> {x['mean_treatment']:.2f} bouts/min, diff {fmt_stat(x['diff'], x['ci'][0], x['ci'][1], x['p'])}")
        x = H['rate_or']
        return {'text': f"HUMAN labels, {e['analysis']} (annotated videos {x['n_control']} control / {x['n_treatment']} treated), "
                        f"grooming-to-focal: " + '; '.join(parts), 'ok': True}
    if e['kind'] == 'readout':  # mice: mean / rate-matched time / rate-matched events + day split (v212d_readouts.py)
        rp = OUT / f"readouts_{e.get('key', 's2901')}.json"
        R = json.loads(rp.read_text()).get(str(j)) if rp.exists() else None
        if R is None:
            return {'text': f"#{j}: no rate-matched readouts (run v212d_readouts.py)", 'ok': False}
        cell = e['cell']
        thr = 'nose-tail' if R['threshold_behaviour'] == 'nt' else 'nose-nose'

        def s3(v):
            return '; '.join(f"{lab} {v[r]['mean']:+.3g} [{v[r]['lo']:+.3g}, {v[r]['hi']:+.3g}], p = {v[r]['p']:.1e}"
                             for r, lab in (('mean', 'mean activation'), ('time', 'rate-matched total time (%)'),
                                            ('events', 'rate-matched events/min')))
        if cell == 'fear-minus-social onset':
            dd, head = R['did_day'], f"fear-minus-social change at odour onset (all 72 pools)"
            body = s3({r: dd[r]['all'] for r in ('mean', 'time', 'events')})
        elif cell in R['day']:
            dd, head, body = R['day'][cell], f"{cell} (both genotypes, 72 pools)", None
        else:
            dd, head = R['day'][cell.split(' ', 1)[1]], f"{cell} (36 pools)"
            body = s3(R['cells'][cell])
        day = '; '.join(f"{lab} {dd[r]['annotated_days']['mean']:+.3g} (p = {dd[r]['annotated_days']['p']:.1g}) / "
                        f"{dd[r]['other_days']['mean']:+.3g} (p = {dd[r]['other_days']['p']:.1g})"
                        + (' FLIP' if dd[r]['flip'] else ' (sign differs)' if dd[r]['sign_differs'] else '')
                        for r, lab in (('mean', 'mean'), ('time', 'time'), ('events', 'events/min')))
        txt = (f"{head}: #{j}{' (' + nm + ')' if nm else ''}" + (f" {body}" if body else '') +
               f" [threshold rate-matched to human {thr}]. Day split, annotated-day (24) / other-day (48) pools"
               + (' (both genotypes)' if body else '') + f": {day}")
        flip = any(dd[r]['flip'] for r in ('mean', 'time', 'events'))
        return {'text': txt, 'ok': True, 'flip': flip}
    if e['kind'] == 'human_mice':  # human labels on the 24 annotated pools, same windows (v212d_readouts.py)
        H = json.loads((OUT / f"readouts_{e.get('key', 's2901')}.json").read_text())['_human'][e['behaviour']]
        bl = 'nose-nose' if e['behaviour'] == 'nose_nose' else 'nose-tail'
        return {'text': f"HUMAN labels, {bl} (24 annotated pools, both genotypes), events/min: " + '; '.join(
            f"{lab} {v['events']['mean']:+.3g} [{v['events']['lo']:+.3g}, {v['events']['hi']:+.3g}], p = {v['events']['p']:.1g}"
            for lab, v in H.items()), 'ok': True}
    if e['kind'] == 'ants_dayF':  # day-matched colony check (scripts/eci/v2/v212d_ants_dayF.py)
        R = json.loads((OUT / f"ants_dayF_{e['key']}.json").read_text())['rows']
        r = next((x for x in R if (x['analysis'], x['outcome'], x['neuron']) == (e['analysis'], e['outcome'], e['neuron'])), None)
        if r is None:
            return {'text': f"day-F check {e['analysis']} / {e['outcome']} #{e['neuron']}: NO RESULT", 'ok': False}
        f, al = r['day_F'], r['all']
        nm = names.get('ants', {}).get(str(e['neuron']), '')
        return {'text': f"infested minus healthy colony, t=2 and t=6 videos, {ONAME[e['outcome']]}: #{e['neuron']}"
                        f"{f' ({nm})' if nm else ''} day F only ({f['n_infested']} infested / {f['n_healthy']} healthy videos) "
                        f"{f['diff']:+.3g}, Welch p = {f['p']:.1e}; all days ({al['n_infested']} / {al['n_healthy']}) {al['diff']:+.3g}, "
                        f"p = {al['p']:.1e}", 'ok': True}
    if e['kind'] == 'text':
        return {'text': e['text'], 'ok': True}
    raise ValueError(e['kind'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--spec', default=str(OUT / 'proposal_spec.json'))
    ap.add_argument('--out', default=str(OUT))
    a = ap.parse_args()
    spec = json.loads(Path(a.spec).read_text())
    D = json.loads((OUT / 'discoveries.json').read_text())['results']
    dp = OUT / 'odour_did' / f"{spec['mice_sae']}.json"
    did = json.loads(dp.read_text()) if dp.exists() else {'settings': {}}
    names = {}
    for f in (REPO / 'results/vision/eci_v2_nes/neuron_names.json', OUT / 'neuron_names.json'):
        if f.exists():
            for dom, d in json.loads(f.read_text()).items():
                if not dom.startswith('_'):
                    names.setdefault(dom, {}).update({k: (v['name'] if isinstance(v, dict) else v) for k, v in d.items()})
    for dom, runs in json.loads((OUT / 'discoveries.json').read_text())['config'].items():  # names are per dictionary
        for tag in runs:
            if f"{dom}:{tag.replace('v2tmp_', '')}" in names:
                names[dom] = names[f"{dom}:{tag.replace('v2tmp_', '')}"]
    L = [f"# {spec['title']}", '', *spec.get('preamble', []), '']
    out = {'title': spec['title'], 'candidates': []}
    L += ['## Ranked candidates', '', '| rank | id | contrast | neuron | headline effect | confidence |', '|---|---|---|---|---|---|']
    built = []
    for c in sorted(spec['candidates'], key=lambda c: c['rank']):
        ev = [evidence({**e, 'dom': e.get('dom', c['dom'])}, D, did, names) for e in c['evidence']]
        built.append((c, ev))
        h = ev[0]['text'].split(': #', 1)[-1] if ev else ''
        L.append(f"| {c['rank']} | {c['id']} | {c['contrast']} | {c.get('neuron', '')} | {h[:160]} | {c['confidence']} |")
    L.append('')
    for c, ev in built:
        L += [f"## {c['rank']}. {c['id']}: {c['title']}", '', f"**Contrast:** {c['contrast']}", '',
              '**Measured effects:**', ''] + [f"- {x['text']}" for x in ev] + \
             ['', f"**Interpretation:** {c['interpretation']}", '', '**Confounds and caveats:**', ''] + \
             [f'- {x}' for x in c['confounds']] + ['', '**What would confirm it:**', ''] + \
             [f'- {x}' for x in c['validation']] + ['', f"**Confidence:** {c['confidence']}" +
                                                   (f"; artefact check: {c['artefact']}" if c.get('artefact') else ''), '']
        pngs = [x.get('png') for x in ev if x.get('png')]
        if pngs:
            L += ['**Top-frame sheets:** ' + ', '.join(f'`{p}`' for p in dict.fromkeys(pngs)), '']
        out['candidates'].append({**c, 'evidence_built': ev})
    secs = []
    for sec in spec.get('sections', []):
        L += [f"## {sec['title']}", '']
        lines = [evidence({**e, 'dom': e.get('dom', sec.get('dom'))}, D, did, names)['text'] for e in sec.get('evidence', [])]
        L += [f'- {x}' for x in lines] + [''] + [*sec.get('text', []), '']
        secs.append({'title': sec['title'], 'lines': lines + sec.get('text', [])})
    Path(a.out, 'proposal_sections.json').write_text(json.dumps(secs, indent=1))
    Path(a.out, 'proposal.md').write_text('\n'.join(L))
    Path(a.out, 'proposal.json').write_text(json.dumps(out, indent=1, default=float))
    bad = [(c['id'], x['text']) for c, ev in built for x in ev if not x['ok']]
    print(f"{len(built)} candidates -> {a.out}/proposal.md; references without a result: {len(bad)}")
    for b in bad:
        print('  MISSING', b)


if __name__ == '__main__':
    main()
