"""
ECI v2.23 consistency report (scripts/eci/v2/v223_cons_prereg.md): consistency profiles of every shown do-pilot
discovery, mechanisms of each inconsistency type, candidate rules on the real page and on exchangeable null pages.
Reads the compute outputs of v223_cons.py (--raw) and the v2.22 rule decisions; writes report.json + tables.md.

  python v223_cons_report.py --raw /mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v223 --out results/vision/eci_v223_consistency
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference')
RV = REPO / 'results/vision'
SPECS = ['v2f_mice', 'v2f_ants', 'v2f_frogs', 'v2f_tad', 'v1_mice', 'v1_ants30', 'v1_frogs']
R_CUT, PI_SUB, PI_BOOT = 0.5, 0.6, 0.5
PREF = (128, 256)
RULES = ['K0', 'C1_budget', 'C2_readout', 'C3_sibling', 'C4_stab', 'C4c_stab_partner', 'C5_stab_and_rep', 'C6_boot']
ANTS_SIB = [{'v3_2_vs_6', 'v4_2_vs_6', 'v4_infested_2_vs_6', 'v3_2_vs_8'},
            {'infested_vs_healthy_t2', 'infested_vs_healthy_t6'}]
HAB_ONLY_WHOLE = ('B_stage1', 'B_stage4')


def siblings(spec, aid):
    """-> list of (spec, aid) sibling cells (declared groups, prereg D3)."""
    if 'mice' in spec:
        if aid.startswith('A_'):
            _, g, tr = aid.split('_')
            ev = {'1to2': 'on', '4to5': 'on', '2to3': 'off', '5to6': 'off'}[tr]
            return [(spec, f'A_{g2}_{t2}') for g2 in ('wt', 'het') for t2, e2 in
                    (('1to2', 'on'), ('4to5', 'on'), ('2to3', 'off'), ('5to6', 'off')) if e2 == ev and (g2, t2) != (g, tr)]
        if aid.startswith('B_stage'):
            return [(spec, f'B_stage{s}') for s in range(1, 7) if f'B_stage{s}' != aid]
        return []
    if 'ants' in spec:
        for grp in ANTS_SIB:
            if aid in grp:
                return [(spec, x) for x in sorted(grp - {aid})]
        return []
    if spec == 'v2f_frogs':
        return [('v2f_tad', aid)]
    if spec == 'v2f_tad':
        return [('v2f_frogs', aid)]
    return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    RAW, R, REAL, SHOWN, NULLC = {}, {}, {}, defaultdict(list), {}
    v221 = pd.read_csv(RV / 'eci_v221/null/rows_all.csv')
    rows_all = []
    for spec in SPECS:
        f = raw / f'{spec}.json'
        if not f.exists():
            print('missing', spec)
            continue
        d = json.loads(f.read_text())
        assert not d['validation_mismatch'], spec
        RAW[spec] = d
        R[spec] = np.load(raw / f'{spec}_R256.npy').astype(np.float32)
        for r in d['real']:
            REAL[(spec, r['aid'], r['readout'], r['prefix'])] = r
        for nl in d['null']:
            for c in nl['cells']:
                NULLC[(spec, nl['rep'], nl['aid'], c['readout'], c['prefix'])] = c
        rules = json.loads((RV / 'eci_v222/rules' / f'{spec}.json').read_text())
        for r in rules['rows']:
            if r['drop'] is None and r.get('subset') is None and r['analysis'] in d['contrasts']:
                r = dict(r, spec=spec)
                rows_all.append(r)
                SHOWN[(spec, r['meth'], r['analysis'], r['readout'], r['prefix'])].append(r['neuron'])

    def partner(spec, i, j):
        return i == j or (i < 256 and j < 256 and R[spec][i, j] >= R_CUT)

    def sig_same(cell, j, sign):
        r = REAL.get(cell)
        if r is None or j >= r['prefix']:
            return None
        p, t = r['p'][j], r['t'][j]
        if p is None or not np.isfinite(p):
            return False
        return bool(p <= r['level'] and np.sign(t) == sign)

    def ness_avail(spec, aid):
        if aid.startswith('A_'):
            return False
        if spec == 'v1_mice' and aid in HAB_ONLY_WHOLE:
            return False
        return True

    prof = []
    for r in rows_all:
        spec, meth, aid, rd, pr, j = r['spec'], r['meth'], r['analysis'], r['readout'], r['prefix'], r['neuron']
        own = REAL[(spec, aid, rd, pr)]
        sign = np.sign(own['t'][j]) if own['t'][j] is not None and np.isfinite(own['t'][j]) else 0
        o = dict(spec=spec, meth=meth, aid=aid, readout=rd, prefix=pr, neuron=j, round=r['round'], p=r['p'],
                 maxT=r.get('maxT'), tau=r['tau'], act_median=r['act_median'], t_own=own['t'][j])
        ax = {}
        # budget
        op = 256 if pr == 128 else 128
        cell = SHOWN.get((spec, meth, aid, rd, op), [])
        ax['budget'] = dict(avail=True, pick=any(partner(spec, j, k) for k in cell),
                            exact=j in cell, sig=sig_same((spec, aid, rd, op), j, sign))
        # method
        om = 'ness' if meth == 'nes' else 'nes'
        if ness_avail(spec, aid):
            cell = SHOWN.get((spec, om, aid, rd, pr), [])
            ax['method'] = dict(avail=True, pick=any(partner(spec, j, k) for k in cell), exact=j in cell)
        else:
            ax['method'] = dict(avail=False)
        # siblings
        sibs = siblings(spec, aid)
        if sibs:
            pk, ex, sg = [], [], []
            for (s2, a2) in sibs:
                cell = SHOWN.get((s2, meth, a2, rd, pr), [])
                pk.append(any(partner(spec, j, k) for k in cell))
                ex.append(j in cell)
                sg.append(sig_same((s2, a2, rd, pr), j, sign))
            ax['sibling'] = dict(avail=True, pick=any(pk), exact=any(ex), n_sib=len(sibs),
                                 n_sig=int(sum(bool(x) for x in sg)), sig=any(bool(x) for x in sg),
                                 t_sib=[REAL[(s2, a2, rd, pr)]['t'][j] if (s2, a2, rd, pr) in REAL else None for s2, a2 in sibs])
        else:
            ax['sibling'] = dict(avail=False)
        # readouts
        pk, ex, sg = [], [], []
        for r2 in ('mean', 'bouts', 'latency'):
            if r2 == rd:
                continue
            cell = SHOWN.get((spec, meth, aid, r2, pr), [])
            pk.append(any(partner(spec, j, k) for k in cell))
            ex.append(j in cell)
            sg.append(sig_same((spec, aid, r2, pr), j, sign))
        ax['readout'] = dict(avail=True, pick=any(pk), exact=any(ex), sig=any(bool(x) for x in sg))
        o2 = 'bouts' if rd == 'mean' else 'mean'
        cell = SHOWN.get((spec, meth, aid, o2, pr), []) if rd in ('mean', 'bouts') else []
        o['mb_pick'] = any(partner(spec, j, k) for k in cell)
        o['axes'] = ax
        o['n_axes_match'] = sum(bool(v.get('pick')) for v in ax.values() if v['avail'])
        o['isolated'] = o['n_axes_match'] == 0
        o['isolated_sig'] = o['isolated'] and not any(bool(v.get('sig')) for v in ax.values() if v['avail'])
        # stability (NES selection frequencies of the neuron in its own cell)
        o['f_sub'] = own['f_sub'][j]
        o['f_boot'] = own['f_boot'][j]
        o['f_sub_partner'] = float(np.mean([any(partner(spec, j, k) for k in ps) for ps in own['sub_picks']]))
        q = np.mean([len(ps) for ps in own['sub_picks']])
        o['mb_bound'] = float(q ** 2 / ((2 * PI_SUB - 1) * max(own['n_tested'], 1)))
        # v2.21 row checks (when this exact row was checked)
        m = v221[(v221['spec'] == spec) & (v221['method'] == meth) & (v221['analysis'] == aid) & (v221['readout'] == rd)
                 & (v221['prefix'] == pr) & (v221['neuron'] == j)]
        if len(m):
            m = m.iloc[0]
            o.update(v221_p_perm=float(m['p_perm']), v221_maxT=float(m['p_maxT']), v221_rep_half=float(m['rep_half']),
                     v221_median_frame_active=float(m['median_frame_active']))
        prof.append(o)

    # ---------------- rules on the real page
    def rule_keep(o, rule, nes_kept=None):
        if o['readout'] not in ('mean', 'bouts'):
            return None
        if o['meth'] == 'ness' and rule != 'K0':
            ks = nes_kept.get((o['spec'], o['aid'], o['readout'], o['prefix']), [])
            return any(partner(o['spec'], o['neuron'], k) for k in ks)
        if rule == 'K0':
            return True
        if rule == 'C1_budget':
            return o['axes']['budget']['pick']
        if rule == 'C2_readout':
            return o['mb_pick']
        if rule == 'C3_sibling':
            return bool(o['axes']['sibling'].get('sig'))
        if rule == 'C4_stab':
            return o['f_sub'] >= PI_SUB
        if rule == 'C4c_stab_partner':
            return o['f_sub_partner'] >= PI_SUB
        if rule == 'C5_stab_and_rep':
            return o['f_sub'] >= PI_SUB and (o['mb_pick'] or bool(o['axes']['sibling'].get('sig')))
        if rule == 'C6_boot':
            return o['f_boot'] >= PI_BOOT
        raise ValueError(rule)

    kept = {}
    for rule in RULES:
        nk = defaultdict(list)
        for o in prof:
            if o['meth'] == 'nes' and rule_keep(o, rule):
                nk[(o['spec'], o['aid'], o['readout'], o['prefix'])].append(o['neuron'])
        for o in prof:
            o.setdefault('keep', {})[rule] = rule_keep(o, rule, nk)
        kept[rule] = nk

    # ---------------- rules on null pages
    def eval_null(spec, NC, n_rep, contrasts, with_boot=True):
        per = {rule: [] for rule in RULES}
        for rep in range(n_rep):
            cnt = Counter()
            for aid in contrasts:
                for rd in ('mean', 'bouts'):
                    for pr in PREF:
                        c = NC.get((spec, rep, aid, rd, pr))
                        if c is None:
                            continue
                        for j in c['picks']:
                            sign = np.sign(c['t'][j])
                            cnt['K0'] += 1
                            oc = NC[(spec, rep, aid, rd, 256 if pr == 128 else 128)]
                            cnt['C1_budget'] += any(partner(spec, j, k) for k in oc['picks'])
                            orc = NC[(spec, rep, aid, 'bouts' if rd == 'mean' else 'mean', pr)]
                            rr = any(partner(spec, j, k) for k in orc['picks'])
                            cnt['C2_readout'] += rr
                            sg = False
                            for s2, a2 in siblings(spec, aid):
                                sc = NC.get((s2, rep, a2, rd, pr))
                                if sc is not None and np.isfinite(sc['p'][j]) and sc['p'][j] <= sc['level'] \
                                        and np.sign(sc['t'][j]) == sign:
                                    sg = True
                            cnt['C3_sibling'] += sg
                            st = c['f_sub'][j] >= PI_SUB
                            cnt['C4_stab'] += st
                            cnt['C4c_stab_partner'] += np.mean([any(partner(spec, j, k) for k in ps)
                                                                for ps in c['sub_picks']]) >= PI_SUB
                            cnt['C5_stab_and_rep'] += st and (rr or sg)
                            if with_boot:
                                cnt['C6_boot'] += c['f_boot'][j] >= PI_BOOT
            for rule in RULES:
                per[rule].append(cnt[rule])
        if not with_boot:
            per.pop('C6_boot')
        return {rule: dict(mean_kept=float(np.mean(v)), share_pages_any=float(np.mean(np.array(v) > 0)), n_pages=len(v))
                for rule, v in per.items()}

    null_res, null_shared = {}, {}
    for spec in RAW:
        null_res[spec] = eval_null(spec, NULLC, RAW[spec]['n_null'], RAW[spec]['contrasts'])
        f = raw / f'{spec}_shared.json'
        if f.exists():
            sh = json.loads(f.read_text())
            NS = {}
            for x in sh['null']:
                for c0 in x['contrasts']:
                    for c in c0['cells']:
                        NS[(spec, x['rep'], c0['aid'], c['readout'], c['prefix'])] = c
            null_shared[spec] = eval_null(spec, NS, sh['n_null'], RAW[spec]['contrasts'], with_boot=False)

    # NESS expected false picks (v2.21 null, selected atoms before the kept-only rule), mean + bouts, shown searches
    nc = pd.read_csv(RV / 'eci_v221/null/null_counts.csv')
    ness_exp = {}
    for spec in RAW:
        q = nc[(nc['spec'] == spec) & (nc['method'] == 'ness') & (nc['readout'].isin(['mean', 'bouts']))
               & (nc['null'].isin(['free', 'signflip']))]
        ness_exp[spec] = float(q['expected'].sum()) if len(q) else None

    # ---------------- summaries
    summ = {}
    for spec in RAW:
        P = [o for o in prof if o['spec'] == spec]
        Pm = [o for o in P if o['readout'] in ('mean', 'bouts')]
        S = dict(n_shown=len(P), n_shown_mean_bouts=len(Pm), n_isolated=sum(o['isolated'] for o in P),
                 n_isolated_mean_bouts=sum(o['isolated'] for o in Pm),
                 n_isolated_even_sig=sum(o['isolated_sig'] for o in P),
                 by_meth=dict(Counter(o['meth'] for o in P)),
                 isolated_by_meth=dict(Counter(o['meth'] for o in P if o['isolated'])),
                 axis_match={ax: [sum(bool(o['axes'][ax].get('pick')) for o in P), sum(o['axes'][ax]['avail'] for o in P)]
                             for ax in ('budget', 'method', 'sibling', 'readout')},
                 axis_sig={ax: [sum(bool(o['axes'][ax].get('sig')) for o in P), sum(o['axes'][ax]['avail'] for o in P)]
                           for ax in ('budget', 'sibling', 'readout')},
                 expected_false_nes_mean_bouts=null_res[spec]['K0']['mean_kept'],
                 expected_false_ness_selected_mean_bouts=ness_exp[spec],
                 rules_real={rule: sum(bool(o['keep'][rule]) for o in Pm) for rule in RULES},
                 rules_real_nes={rule: sum(bool(o['keep'][rule]) for o in Pm if o['meth'] == 'nes') for rule in RULES},
                 rules_null=null_res[spec], rules_null_shared=null_shared.get(spec))
        summ[spec] = S

    # positive control: v2 mice #67 NES mean 256 transitions kept per rule
    pc = {}
    for rule in RULES:
        pc[rule] = sum(1 for o in prof if o['spec'] == 'v2f_mice' and o['meth'] == 'nes' and o['readout'] == 'mean'
                       and o['prefix'] == 256 and o['aid'].startswith('A_') and o['neuron'] == 67 and o['keep'][rule])

    # ---------------- mechanisms
    mech_budget = []
    for (spec, aid, rd, pr), r in REAL.items():
        if pr != 128:
            continue
        r2 = REAL[(spec, aid, rd, 256)]
        a, b = (r['picks_all'][:1] or [None])[0], (r2['picks_all'][:1] or [None])[0]
        p256 = np.array([x if x is not None and np.isfinite(x) else 1.0 for x in r2['p']])
        t256 = np.array([abs(x) if x is not None and np.isfinite(x) else 0.0 for x in r2['t']])
        order = np.argsort(p256, kind='stable')
        top2 = np.sort(t256)[::-1][:2]
        rec = dict(spec=spec, aid=aid, readout=rd, pick128=a, pick256=b, same=a == b,
                   partner=(a is not None and b is not None and partner(spec, a, b)),
                   pick256_ge128=(b is not None and b >= 128),
                   rank128pick_in256=(int(np.flatnonzero(order == a)[0]) + 1 if a is not None else None),
                   t_pick128=(float(r['t'][a]) if a is not None else None),
                   t_pick256=(float(r2['t'][b]) if b is not None else None),
                   t_gap_top2_256=float(top2[0] - top2[1]) if len(top2) == 2 else None,
                   rel_gap_top2_256=float((top2[0] - top2[1]) / top2[0]) if len(top2) == 2 and top2[0] > 0 else None,
                   n_within10pct_256=int((t256 >= 0.9 * top2[0]).sum()) if top2[0] > 0 else 0,
                   n_sig128=int(np.nansum(np.array(r['p'], float) <= r['level'])),
                   n_sig256=int(np.nansum(np.array(r2['p'], float) <= r2['level'])),
                   bonf_only_128=(a is not None and r['p'][a] > r2['level']),
                   picks128=r['picks_all'], picks256=r2['picks_all'])
        mech_budget.append(rec)
    mech_readout = []
    for (spec, aid, rd, pr), r in REAL.items():
        if rd != 'mean':
            continue
        r2 = REAL[(spec, aid, 'bouts', pr)]
        t1, t2 = np.array(r['t'], float), np.array(r2['t'], float)
        ok = np.isfinite(t1) & np.isfinite(t2)
        if ok.sum() < 5:
            continue
        a, b = (r['picks_all'][:1] or [None])[0], (r2['picks_all'][:1] or [None])[0]
        mech_readout.append(dict(spec=spec, aid=aid, prefix=pr, r_t=float(np.corrcoef(t1[ok], t2[ok])[0, 1]),
                                 rho_t=float(pd.Series(t1[ok]).corr(pd.Series(t2[ok]), method='spearman')),
                                 pick_mean=a, pick_bouts=b, same=a == b,
                                 partner=(a is not None and b is not None and partner(spec, a, b)),
                                 rank_meanpick_in_bouts=(int((np.abs(t2[ok]) > abs(t2[a])).sum()) + 1
                                                         if a is not None and np.isfinite(t2[a]) else None)))
    r_mb = {spec: dict(median_all256=float(np.nanmedian(RAW[spec]['r_mean_bouts'])),
                       shown=sorted({(o['neuron'], round(RAW[spec]['r_mean_bouts'][o['neuron']], 3)) for o in prof
                                     if o['spec'] == spec and o['neuron'] < 256}))
            for spec in RAW}
    # stability per search (first-pick frequency of the modal first pick)
    stab = []
    for (spec, aid, rd, pr), r in REAL.items():
        fp = Counter((ps[0] if ps else None) for ps in r['sub_picks'])
        top, c = fp.most_common(1)[0]
        stab.append(dict(spec=spec, aid=aid, readout=rd, prefix=pr, pick=(r['picks'][:1] or [None])[0], modal_first=top,
                         modal_first_freq=c / len(r['sub_picks']), share_sub_empty=fp.get(None, 0) / len(r['sub_picks'])))

    rep = dict(prereg='scripts/eci/v2/v223_cons_prereg.md', R_CUT=R_CUT, PI_SUB=PI_SUB, PI_BOOT=PI_BOOT,
               summary=summ, positive_control_v2_mice_67_mean256_A=pc, profiles=prof, mech_budget=mech_budget,
               mech_readout=mech_readout, r_mean_bouts=r_mb, stability=stab,
               compute={s: dict(elapsed_s=RAW[s]['elapsed_s'], commit=RAW[s]['commit'], R_src=RAW[s]['R_src'],
                                B_sub=RAW[s]['B_sub'], B_boot=RAW[s]['B_boot'], B_sub_null=RAW[s]['B_sub_null'],
                                n_null=RAW[s]['n_null']) for s in RAW})
    (out / 'report.json').write_text(json.dumps(rep, indent=1, default=lambda x: x.item() if hasattr(x, 'item') else str(x)))
    # compact tables for the write-up
    L = ['# v2.23 tables (generated)', '']
    L.append('| spec | shown | isolated (all readouts) | isolated, not even significant elsewhere | expected false NES picks per page (mean+bouts) | NESS expected (selected, pre-R3) | match budget | method | sibling | readout |')
    L.append('|---|---|---|---|---|---|---|---|---|---|')
    for s, S in summ.items():
        am = S['axis_match']
        L.append(f"| {s} | {S['n_shown']} | {S['n_isolated']} ({S['isolated_by_meth']}) | {S['n_isolated_even_sig']} | "
                 f"{S['expected_false_nes_mean_bouts']:.2f} | {S['expected_false_ness_selected_mean_bouts']} | "
                 + ' | '.join(f'{am[x][0]}/{am[x][1]}' for x in ('budget', 'method', 'sibling', 'readout')) + ' |')
    L += ['', '| spec | ' + ' | '.join(RULES) + ' |', '|---|' + '---|' * len(RULES)]
    for s, S in summ.items():
        L.append(f'| {s} real kept (mean+bouts) | ' + ' | '.join(str(S['rules_real'][r]) for r in RULES) + ' |')
        L.append(f'| {s} null mean kept / page | ' + ' | '.join(f"{S['rules_null'][r]['mean_kept']:.2f}" for r in RULES) + ' |')
        L.append(f'| {s} null share pages >=1 | ' + ' | '.join(f"{S['rules_null'][r]['share_pages_any']:.2f}" for r in RULES) + ' |')
        if S.get('rules_null_shared'):
            L.append(f'| {s} pool-shared null mean kept / page | ' + ' | '.join(
                f"{S['rules_null_shared'][r]['mean_kept']:.2f}" if r in S['rules_null_shared'] else 'n/a' for r in RULES) + ' |')
            L.append(f'| {s} pool-shared null share pages >=1 | ' + ' | '.join(
                f"{S['rules_null_shared'][r]['share_pages_any']:.2f}" if r in S['rules_null_shared'] else 'n/a' for r in RULES) + ' |')
    L += ['', 'positive control v2 mice #67 NES mean 256 (of 8 transitions): ' + json.dumps(pc), '']
    L += ['## shown discoveries (v2)', '',
          '| spec | meth | contrast | readout | budget | neuron | round | p | maxT | act | f_sub | f_sub_partner | f_boot | budget | method | sibling (sig n) | readout | isolated | v221 rep_half |',
          '|---|' * 1 + '---|' * 19]
    for o in prof:
        ax = o['axes']

        def f(x):
            return '-' if not x['avail'] else ('P' if x.get('exact') else ('c' if x.get('pick') else ('s' if x.get('sig') else '.')))
        sib = ax['sibling']
        L.append(f"| {o['spec']} | {o['meth']} | {o['aid']} | {o['readout']} | {o['prefix']} | {o['neuron']} | {o['round']} | "
                 f"{o['p']:.1e} | {o['maxT'] if o['maxT'] is None else format(o['maxT'], '.1e')} | {o['act_median']:.3f} | "
                 f"{o['f_sub']:.2f} | {o['f_sub_partner']:.2f} | {o['f_boot']:.2f} | {f(ax['budget'])} | {f(ax['method'])} | "
                 f"{f(sib)}{'' if not sib['avail'] else ' (' + str(sib['n_sig']) + '/' + str(sib['n_sib']) + ')'} | {f(ax['readout'])} | "
                 f"{'ISO' if o['isolated'] else ''} | {o.get('v221_rep_half', '')} |")
    L += ['', 'legend: P = same neuron picked there, c = partner (r >= 0.5) picked, s = not picked but same neuron passes '
          'round-1 Bonferroni with the same sign, . = nothing, - = axis not available', '']
    L += ['## 128 vs 256 (NES first picks)', '', '| spec | contrast | readout | pick128 | pick256 | same | partner | 256 pick >= 128 | rank of 128 pick at 256 | t128pick | t256pick | rel gap top2 | n within 10% | n sig 128/256 |', '|---|' * 14]
    for m in mech_budget:
        L.append(f"| {m['spec']} | {m['aid']} | {m['readout']} | {m['pick128']} | {m['pick256']} | {m['same']} | {m['partner']} | "
                 f"{m['pick256_ge128']} | {m['rank128pick_in256']} | {m['t_pick128']} | {m['t_pick256']} | "
                 f"{m['rel_gap_top2_256']} | {m['n_within10pct_256']} | {m['n_sig128']}/{m['n_sig256']} |")
    L += ['', '## mean vs bout rate', '', '| spec | contrast | budget | r(t) over neurons | spearman | pick mean | pick bouts | same | partner | rank of mean pick in bouts |', '|---|' * 10]
    for m in mech_readout:
        L.append(f"| {m['spec']} | {m['aid']} | {m['prefix']} | {m['r_t']:.2f} | {m['rho_t']:.2f} | {m['pick_mean']} | {m['pick_bouts']} | {m['same']} | {m['partner']} | {m['rank_meanpick_in_bouts']} |")
    (out / 'tables.md').write_text('\n'.join(L) + '\n')
    print(json.dumps({s: {k: v for k, v in S.items() if k != 'rules_null'} for s, S in summ.items()}, indent=1, default=str))
    print('null', json.dumps({s: {r: (round(v['mean_kept'], 2), round(v['share_pages_any'], 2)) for r, v in S['rules_null'].items()}
                              for s, S in summ.items()}))
    print('positive control', pc)
    print('shared null', json.dumps({s: {r: (round(v['mean_kept'], 2), round(v['share_pages_any'], 2)) for r, v in S.items()}
                                     for s, S in null_shared.items()}))


if __name__ == '__main__':
    main()
