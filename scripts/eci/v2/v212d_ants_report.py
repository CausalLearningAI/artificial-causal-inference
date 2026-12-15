"""
ECI v2.12d ants audit: render results/vision/eci_v212d/ants_audit/report.md from part1.json, part2.json, meta.json
(scripts/eci/v2/v212d_ants_audit.py) and, when present, posthoc.json (v212d_ants_posthoc.py, POST HOC). Every number is
read from those files; neuron names from results/vision/eci_v2_nes/neuron_names.json + results/vision/eci_v212d/neuron_names.json.
  python v212d_ants_report.py
"""
import json
from pathlib import Path

REPO = Path('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference')
D = REPO / 'results/vision/eci_v212d/ants_audit'
SH = REPO / 'results/vision/eci_v2_8/sheets/ants'
UNIT = {'mean': 'mean activation (code units)', 'bouts': 'bout rate (bouts/min, 0.95-quantile threshold)', 'latency': 'latency (s)'}
SUMU = {'bouts_per_min': 'bouts/min', 'time_pct': 'total time (%)', 'bout_dur_s': 'mean bout duration (s)', 'latency_s': 'latency (s)',
        'events_per_min': 'rate-matched events/min', 'mean': 'mean activation (code units)'}
LAB = {'C1_colony_t2': 'C1 infested vs normal colony, t=2', 'C2_colony_t6': 'C2 infested vs normal colony, t=6',
       'C3_colony_pooled_armcov': 'C3 infested vs normal, t=2+6 pooled, arm covariate',
       'C4_colony_did': 'C4 DiD: (infested t6-t2) - (normal t6-t2)', 'C5_colony_dayF_armcov': 'C5 infested vs normal, day F only, arm covariate',
       'v2_1_vs_2': 'v2 (ISTAnt) 1 vs 2', 'v3_2_vs_6': 'v3 t=2 vs 6', 'v3_2_vs_8': 'v3 t=2 vs 8 (day-confounded)',
       'v4_2_vs_6': 'v4 t=2 vs 6', 'v4_infested_2_vs_6': 'v4_infested t=2 vs 6'}


def names():
    n = {}
    for f in (REPO / 'results/vision/eci_v2_nes/neuron_names.json', REPO / 'results/vision/eci_v212d/neuron_names.json'):
        for k, v in json.loads(f.read_text()).get('ants', {}).items():
            n[int(k)] = v['name'] if isinstance(v, dict) else v
    return n


def sheet(j):
    for d in sorted(SH.iterdir()):
        if (d / f'n{j}.png').exists():
            return str((d / f'n{j}.png').relative_to(REPO))
    return 'no sheet'


def ci(x, k='diff'):
    return f"{x[k]:+.3g} [{x['ci'][0]:+.3g}, {x['ci'][1]:+.3g}]"


def fm(m):
    return (f"FE {m['fe']:+.3g} [{m['fe_ci'][0]:+.3g}, {m['fe_ci'][1]:+.3g}] p = {m['fe_p']:.2g}; DL {m['re']:+.3g} "
            f"[{m['re_ci'][0]:+.3g}, {m['re_ci'][1]:+.3g}] p = {m['re_p']:.2g}; Q = {m['Q']:.2f} (p = {m['Q_p']:.2g}), I2 = {100 * m['I2']:.0f}%; "
            f"per study {', '.join(f'{x:+.3g}' for x in m['studies'])}")


def main():
    P1, P2, M = (json.loads((D / f).read_text()) for f in ('part1.json', 'part2.json', 'meta.json'))
    N = names()
    L = ['# v2.12d ants audit: infested vs normal colony, human grooming audit, meta-analysis', '',
         'Plan written and committed before computing: scripts/eci/v2/v212d_ants_audit_plan.md (commit 0817577). Representation: '
         'ants v2.7 PREDk_s2703 (grooming-to-focal neuron #33). Names: by eye, ONE observer (Claude), from 12-frame held-out sheets '
         '(v3 / v4 half-B frames; no v4_infested frames in the sheets).', '']
    d = P1['design']
    L += ['## Confound statement', '',
          '- Colony = infestation: one colony per arm (nest box C = normal, v4; INFESTED = v4_infested). Anything specific to the colony '
          '(genetics, size, age, history, box) is inseparable from the parasite. n = 1 colony per arm.',
          f"- Recording days (videos): {json.dumps(d['days'])}. Only day F is shared; C5 is the day-matched check.",
          f"- Batches: v4 {d['batches_v4']}; v4_infested {d['batches_v4_infested']}; shared {d['shared_batches'] or 'none'}.",
          f"- Human labels: annotated window = the first {P2['window']['v4']['minutes_max']:.0f} min of every annotated video "
          f"(measured: {json.dumps({k: v['videos_annotated'] for k, v in P2['window'].items()})} annotated videos, each exactly 3,000 frames at 5 fps); "
          'no longer human annotation exists in the dataset.',
          '- Grooming columns: Y2F, B2F only (nestmate grooms the focal ant). FOL / YOL / BOL = on the lid (not grooming). No self-grooming, '
          'no nestmate-nestmate grooming column.', '']
    # hits
    L += ['## Part 1: colony contrasts, NES hits (full dictionary, Bonferroni over tested neurons)', '',
          '| analysis | search | outcome | round | neuron | name | tau [95% CI] | p | rank by p (round 1) | round-1 Bonferroni count | sheet |',
          '|---|---|---|---|---|---|---|---|---|---|---|']
    for aid, A in P1['analyses'].items():
        for k, s in A['searches'].items():
            src, o = k.split('|')
            if not s['rounds']:
                L.append(f"| {LAB[aid]} | {src} | {UNIT[o]} | - | none | | | | | {s['n_significant_round1']} of {s['n_tested']} | |")
            for r in s['rounds']:
                L.append(f"| {LAB[aid]} | {src} | {UNIT[o]} | {r['round']} | #{r['neuron']} | {N.get(r['neuron'], '(unnamed: latency only, no sheet)' if o == 'latency' else '?')} "
                         f"| {r['tau']:+.3g} [{r['ci'][0]:+.3g}, {r['ci'][1]:+.3g}] | {r['p']:.2g} | {r['rank_p_round1']} | "
                         f"{s['n_significant_round1']} of {s['n_tested']} | {sheet(r['neuron']) if o != 'latency' else '-'} |")
    L += ['', 'n videos per analysis: ' + '; '.join(f"{LAB[a]}: {json.dumps(A['n'])}" for a, A in P1['analyses'].items()), '',
          'NESS (existing DINES runs, no covariate): ' + '; '.join(
              k + ': ' + (', '.join('#%d %+.3g (p %.2g)' % (x['neuron'], x['tau'], x['p']) for x in v) or 'none kept')
              for k, v in P1['ness'].items() if not k.endswith('undetermined')) + '. ' + P1['ness_note'], '']
    L += ['### #33 (grooming-to-focal) in every readout, colony contrasts', '',
          '| analysis | full window: mean activation | full window: bout rate (bouts/min) | full window: latency (s) | first 10 min: mean activation | first 10 min: rate-matched time (%) | first 10 min: rate-matched events/min | first 10 min: mean event duration (s) | first 10 min: latency (s) |',
          '|---|---|---|---|---|---|---|---|---|']
    for aid, A in P1['analyses'].items():
        row = [f"{ci(A['searches'][f'NES|{o}']['g33'], 'tau')} p={A['searches'][f'NES|{o}']['g33']['p']:.2g} (rank {A['searches'][f'NES|{o}']['g33']['rank_p']})"
               for o in ('mean', 'bouts', 'latency')]
        row += [f"{ci(A['g33_window'][r]['param'])} p={A['g33_window'][r]['param']['p']:.2g} / {A['g33_window'][r]['rank']['p']:.2g}"
                for r in ('mean', 'time_pct', 'events_per_min', 'bout_dur_s', 'latency_s')]
        L.append(f"| {LAB[aid]} | " + ' | '.join(row) + ' |')
    L += ['', 'First-10-min cells: parametric p / rank-or-permutation p. Rate-matched threshold: '
          f"{P2['thr33']['threshold']:.3f} (human or-fraction {P2['thr33']['human_or_fraction']:.4f}, #33 achieved {P2['thr33']['achieved_fraction']:.4f}, "
          f"{P2['thr33']['n_frames']} annotated frames).", '']
    # human audit
    L += ['## Part 2: human grooming audit (every test with uncorrected p < 0.1; Holm within contrast over 20 tests)', '',
          'Parametric = Welch (two-arm) or OLS (C3 arm covariate, C4 interaction, C5); rank = Mann-Whitney with Hodges-Lehmann shift '
          '(two-arm) or within-arm permutation of colony (C3-C5, 20,000). Difference = treated (or infested) minus control (or normal). '
          '#33 matched = #33 rate-matched readout (same window, videos, summary, test); rho = per-video Spearman #33 vs human.', '',
          '| contrast | n annotated (ctrl / trt) | behaviour | summary | means ctrl -> trt | diff [95% CI], p, Holm | rank diff [95% CI], p, Holm | #33 matched diff [95% CI], p | rho #33 vs human (p, n) |',
          '|---|---|---|---|---|---|---|---|---|']
    for cid, C in P2['contrasts'].items():
        rows = [r for r in C['tests'] if min(r['param']['p'], r['rank']['p']) < 0.1]
        if not rows:
            L.append(f"| {LAB[cid]} | {C['n_annotated']} | none with p < 0.1 (of {len(C['tests'])}) | | | | | | |")
        for r in rows:
            g, rho = r.get('g33'), r.get('spearman_33_human')
            hol = ' **Holm < 0.05**' if min(r['holm_param'], r['holm_rank']) < 0.05 else ''
            L.append(f"| {LAB[cid]} | {r['n']} | {r['behaviour']} | {SUMU[r['summary']]} | {r['mean'][0]:.3g} -> {r['mean'][1]:.3g} | "
                     f"{ci(r['param'])}, p = {r['param']['p']:.2g}, Holm {r['holm_param']:.2g}{hol} | "
                     f"{ci(r['rank'])}, p = {r['rank']['p']:.2g}, Holm {r['holm_rank']:.2g} | "
                     + (f"{ci(g['param'])}, p = {g['param']['p']:.2g}" if g else '-') + ' | '
                     + (f"{rho['rho']:+.2f} ({rho['p']:.2g}, {rho['n']})" if rho else '-') + ' |')
    L += ['', 'Per-video Spearman #33 (rate-matched) vs human grooming-to-focal (or), all 212 annotated videos: ' + '; '.join(
        f"{SUMU.get(k, k)} rho {v['rho']:+.2f} (p {v['p']:.2g})" for k, v in P2['spearman_all'].items()), '']
    # meta
    L += ['## Meta-analysis (pre-declared): v2 1v2 + v3 2v6 + v4 2v6 (main), and with v4_infested 2v6 (separate infested colony)', '',
          '### Human labels', '']
    L += [f"- {k.replace('|', ', ')}: {fm(m)}" for k, m in M['human'].items()]
    L += ['', '### #33', '']
    L += [f"- #33 rate-matched events/min, first 10 min, {k}: {fm(m)}" for k, m in M['g33_window_events'].items()]
    L += [f"- #{k.split('|')[2]} ({N.get(int(k.split('|')[2]), '')}), {k.split('|')[0]}, {k.split('|')[1].replace('_', ' ')}: {fm(m)}; "
          f"rank {m['rank_fe_p']} by pooled p" for k, m in M['named'].items() if k.endswith('|33')]
    L += ['', '### All neurons ranked by the fixed-effect pooled p (Bonferroni over tested neurons)', '',
          '| pool | window | n tested | Bonferroni threshold | passing | top 3 (FE effect, p, I2) |', '|---|---|---|---|---|---|']
    for k, v in M['neurons'].items():
        pn, wn = k.split('|')
        top = '; '.join(f"#{t['neuron']} {t['fe']:+.3g} p={t['fe_p']:.2g} I2={100 * t['I2']:.0f}%" for t in v['top10'][:3])
        L.append(f"| {pn} | {wn.replace('_', ' ')} | {v['n_tested']} | {v['bonferroni_threshold']:.2g} | "
                 + (', '.join('#%d (%s)' % (j, N.get(j, '?')) for j in v['passed']) or 'none') + f" | {top} |")
    L += ['', 'Named NES hits pooled over the treatment contrasts: ' + '; '.join(
        f"#{k.split('|')[2]} {k.split('|')[0]} {k.split('|')[1].split('_')[0]}: FE {m['fe']:+.3g} p {m['fe_p']:.2g} I2 {100 * m['I2']:.0f}%"
        for k, m in M['named'].items() if not k.endswith('|33')), '']
    ph = D / 'posthoc.json'
    if ph.exists():
        X = json.loads(ph.read_text())
        L += ['## POST HOC / EXPLORATORY (not pre-declared; suggested by the clip gallery after the plan): #33 and DOUBLE grooming', '',
              f"- Frame AUROC of #33 raw code (annotated frames, n = {X['auroc_frames']['n_frames']}): any grooming {X['auroc_frames']['or']:.3f}; "
              f"double {X['auroc_frames']['double']:.3f}; single {X['auroc_frames']['single']:.3f}; double vs single among grooming frames "
              f"{X['auroc_frames']['double_vs_single_among_grooming']:.3f}.",
              f"- Double-matched threshold {X['thresholds']['double']['threshold']:.3f} (human double fraction {X['thresholds']['double']['human_fraction']:.4f}, "
              f"#33 achieved {X['thresholds']['double']['achieved']:.4f}).",
              '- Spearman #33 (double-matched) vs human double, all annotated videos: ' + '; '.join(
                  f"{SUMU[k]} {v['rho']:+.2f} (p {v['p']:.2g})" for k, v in X['spearman_all_double'].items()), '',
              '| contrast | summary | human double diff [95% CI], p | #33 double-matched diff [95% CI], p | rho (p, n) |', '|---|---|---|---|---|']
        for cid, C in X['double'].items():
            for sm in ('bouts_per_min', 'time_pct'):
                c = C[sm]
                r = c['spearman']
                L.append(f"| {LAB[cid]} | {SUMU[sm]} | {ci(c['human_double']['param'])}, p = {c['human_double']['param']['p']:.2g} | "
                         f"{ci(c['g33_double_matched']['param'])}, p = {c['g33_double_matched']['param']['p']:.2g} | "
                         + (f"{r['rho']:+.2f} ({r['p']:.2g}, {r['n']})" if r else '-') + ' |')
        L += ['', 'Post hoc meta (same pools):', ''] + [f"- {k.replace('|', ', ')}: {fm(m)}" for k, m in X['meta'].items()] + ['']
    (D / 'report.md').write_text('\n'.join(L) + '\n')
    print(f'-> {D}/report.md ({len(L)} lines)')


if __name__ == '__main__':
    main()
