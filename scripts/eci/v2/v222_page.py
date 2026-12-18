"""
ECI v2.22 page layer (scripts/eci/v2/v222_prereg.md R5-R10, R14-R16) on an assembled explorer site, in place. The search
rules (R1-R4, R7) are applied by the build itself (build_atlas_v37.py ATLAS_V222_RULES); this script adds what the page
shows on top of them, with exact, count-checked edits of the page script:
  data   ALL.v222 = {names, tok, pooled, notes, boxsum}; default view v2 (frozen) / NES / mean activation / 256; aggregation
         and 'NESS coming' leftovers removed; the pooled ants contrast v3_2_vs_6_8 removed from every data file; the
         NESS paired-transition block text replaced (R16)
  page   row chips (maxT p, k/m changed + drift ratio on transitions, 'unconfirmed' + camera-period maxT on mice het vs wt),
         confound banner, mice het vs wt note, NESS note, pooled onset / removal headline rows (R14), 'unreviewed label',
         token coverage instead of the active share, latency behind an 'exploratory readouts' toggle, no line / sex chips
         on models without subgroup runs
  boxsum the auto summary above the superseded frozen-v2 box (written to <site>/v222_box.json for v2f_explorer_page.py)
  python scripts/eci/v2/v222_page.py --site results/vision/eci_atlas_v222/site
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
CONS = REPO / 'results/vision/eci_v221/consistency_ness.json'
TOK = REPO / 'results/vision/eci_v222/tokcov.json'
LIVE = REPO / 'atlas/index.html'
V220 = REPO / 'results/vision/eci_v220/summary.md'
R16 = ('NESS not shown for paired phase transitions: its animal-size covariate is itself changed by the phase (it separates '
       'the two phases with AUROC up to 0.997), leaving almost no information; see NES and the pooled rows.')
MICE_B = ('Het vs wt within one phase: <b>unconfirmed</b>. No neuron recurs across the 6 phases; none of the frozen-v2 picks '
          'reaches Bonferroni after stratifying by recording month (descriptive, v2.21 consistency review); many shrink '
          'once animal size is adjusted for. Camera period is unbalanced by genotype: with genotype labels permuted within '
          'camera period, the frozen-v2 searches expect 1.3 picks by chance (v2.20 page: 19), and 16 of the 19 v2.20 NES '
          'rows kept a maxT p &lt; 0.05 (v2.21 false-positive audit); each row shows its own period-permuted maxT p.')
SUPERSEDED = ('<p class="meta"><b>Superseded:</b> the list below comes from an older search over all 4,096 neurons with '
              'the largest-|tau| rule; it does not match the explorer, which searches the first 128 / 256 neurons with the '
              'smallest-p rule and the v2.22 page rules. Kept for its by-eye notes only.</p>')

# ------------------------------------------------------------------------------------------------------------------ JS
JS_FUNCS = r"""
/* ECI v2.22 page layer (scripts/eci/v2/v222_page.py) */
const V222 = () => ALL.v222 || null;
const v222Name = j => { const V = V222(); return V && (DATA.model||{}).model==='new' && !DATA.tadpole ? ((V.names[DATA.domain||'mice']||{})[String(j)] || null) : null; };
const v222Tok = j => { const V = V222(); return V && (DATA.model||{}).model==='new' ? ((V.tok[DATA.domain||'mice']||{})[String(j)] || null) : null; };
function v222Chips(r, a){
  if(!V222() || !r) return '';
  let h = '';
  const A = a && a.family==='A';
  if(r.maxT!=null) h += `<span class="chip na" title="Westfall-Young maxT p (multiple-testing corrected): this neuron's round-1 statistic against the largest |t| over all ${r.nr1||''} neurons tested in round 1, under 10,000 ${A ? 'sign flips of the per-pool changes' : 'permutations of the labels'}">maxT p ${fmtP(r.maxT)}</span>`;
  if(A && r.nsig!=null) h += `<span class="chip na" title="Neurons of this search whose round-1 p passes Bonferroni. A phase transition moves many neurons at once; the listed pick is the one with the smallest p among them.">${r.nsig}/${r.nr1} changed</span>`;
  if(A && r.drift!=null) h += `<span class="chip ${r.drift < 2 ? 'warn' : 'Y'}" title="Drift ratio: |t| of this transition / |t| of the same neuron's change from the first to the last 15 min of the habituation of this odour block (stage ${r.plst}), where no odour changes. Below 2: the effect is of the size of the drift seen without any stimulus.">drift ×${fmt3(r.drift)}</span>`;
  if(a && a.family==='B' && !GEN()){
    h += `<span class="chip warn" title="Het vs wt within one phase: unconfirmed (no recurrence across phases, none survives recording-month stratification, many shrink with the size adjustment)">unconfirmed</span>`;
    if(r.maxTs!=null) h += `<span class="chip na" title="maxT p with the genotype labels permuted only within camera period (keeps the period imbalance)">period maxT p ${fmtP(r.maxTs)}</span>`;
  }
  return h;
}
function v222Pooled(){
  const V = V222(), m = (DATA.model||{}).model, P = V && V.pooled[m];
  if(!P) return '';
  const px = state.prefix, S = [['onset_both','odour onset (1→2, 4→5)'],['removal_both','odour removal (2→3, 5→6)'],['onset_social','onset, social odour (1→2)'],['onset_fear','onset, fear odour (4→5)'],['removal_social','removal, social odour (2→3)'],['removal_fear','removal, fear odour (5→6)']];
  let h = `<div class="v222pool"><p class="note"><b>Pooled across transitions (headline)</b> · mean activation · all 72 pools (wt and het), one paired change per pool and transition · NES p rule, first ${px} neurons. Replicated = p &lt; 0.05 with the same sign in each of the 4 single transitions (checked for the both-odour searches only). Null = searches with any pick out of 20 random sign flips. Source: v2.21 consistency review.</p><table class="v222t"><thead><tr><th>search</th><th>picks (τ, p)</th><th>replicated</th><th>null</th></tr></thead><tbody>`;
  for(const [k, lab] of S){
    const x = P[`${k}|${px}`];
    if(!x) continue;
    const pk = x.picks.map(([j, t, p]) => `<span class="${t>0?'up':'down'}">#${j} ${t>0?'▲':'▼'} ${fmtTau(t)}</span> (p ${fmtP(p)})`).join(', ') || 'none';
    const rp = x.rep ? x.rep.map(r => `#${r.neuron}: ${r.replicated_4of4 ? '4/4 ✓' : `${r.n_ok}/4`}`).join(', ') : 'not evaluated';
    const nl = x.null ? `${x.null.neuron_NES_any}/${x.null.n}` : '—';
    h += `<tr><td>${esc(lab)}</td><td>${pk}</td><td>${rp}</td><td>${nl}</td></tr>`;
  }
  return h + '</tbody></table><p class="note">Per-transition searches below.</p></div>';
}
function v222Notes(a){
  const V = V222();
  if(!V || !a) return '';
  let h = '';
  if(a.confound) h += `<div class="warnbox one"><b>Confounded: not interpretable as a treatment effect.</b> ${esc(a.confound)}</div>`;
  if(!GEN() && a.family==='B') h += `<p class="note">${V.notes.mice_b}</p>`;
  if(!GEN() && METH()==='NESS') h += `<p class="note"><b>${esc(V.notes.ness)}</b></p>`;
  if(!GEN() && a.family==='A' && METH()==='NES') h += v222Pooled();
  return h;
}
"""
CSS = """
/* ECI v2.22 */
.v222t{border-collapse:collapse;font-size:12px;margin:4px 0 6px 0;width:100%}
.v222t th,.v222t td{border-bottom:1px solid var(--line);padding:2px 4px;text-align:left;vertical-align:top}
.v222pool{border:1px solid var(--line);border-radius:6px;padding:6px 8px;margin:6px 0;background:var(--soft)}
#exploBtn[aria-pressed="true"]{font-weight:600}
"""

EDITS = [
    # default view (R7): v2 (frozen), NES, mean activation, budget 256, latency off
    ("try{ Object.assign(state, JSON.parse(localStorage.getItem('nes-atlas')||'{}')); }catch(e){}",
     "try{ Object.assign(state, JSON.parse(localStorage.getItem('nes-atlas')||'{}')); }catch(e){}\n"
     "if(ALL.v222 && state.v222!==1) Object.assign(state, {v222:1, sae:ALL.default, outcome:'meanactivationma', prefix:256, explo:false, view:'cmp'});"),
    # latency behind the exploratory toggle
    ("KS.innerHTML = ALL.kinds.map(k=>{",
     "if(ALL.v222 && !state.explo && cur.kind==='latency'){ state.outcome = pickOutcome('time', cur.agg); return render(); }\n"
     "  KS.innerHTML = ALL.kinds.filter(k => !ALL.v222 || k.id!=='latency' || state.explo).map(k=>{"),
    ("for(const b of KS.querySelectorAll('button')) b.onclick=()=>{ state.outcome=pickOutcome(b.dataset.kind, outcome().agg); render(); };",
     "for(const b of KS.querySelectorAll('button')) b.onclick=()=>{ state.outcome=pickOutcome(b.dataset.kind, outcome().agg); render(); };\n"
     "  if(ALL.v222){ if(!$('#exploWrap')) KS.insertAdjacentHTML('afterend', ' <span id=\"exploWrap\"></span>');\n"
     "    $('#exploWrap').innerHTML = `<button type=\"button\" id=\"exploBtn\" aria-pressed=\"${!!state.explo}\" "
     "title=\"Exploratory readouts: latency to the first bout (censoring-driven; rows with more than half of one arm censored are hidden)\">"
     "${state.explo ? '− exploratory' : '+ exploratory'}</button>`;\n"
     "    $('#exploBtn').onclick = () => { state.explo = !state.explo; render(); }; }"),
    # rows: v2.22 chips
    ("${chipsHTML(r)}${censChip(r.cens)}${stChip(r)}${v0Chips(r)}</span></button>",
     "${chipsHTML(r)}${censChip(r.cens)}${stChip(r)}${v0Chips(r)}${v222Chips(r, a)}</span></button>"),
    # list notes: confound banner, mice het vs wt note, NESS note, pooled rows
    ("  h+=annCheck(a, R);\n", "  h+=annCheck(a, R);\n  h+=v222Notes(a);\n"),
    # names
    (': `<p class="interp tip" title="No human-reviewed interpretation of this neuron yet (machine-written hypotheses are not shown)."><i>interpretation:</i> tbd</p>`;',
     ': v222Name(j) ? `<p class="interp tip" title="A by-eye name from the frozen-v2 notes or a measured test, not reviewed: a hypothesis, not an interpretation."><i>unreviewed label:</i> ${esc(v222Name(j))}</p>`\n'
     '                                     : `<p class="interp tip" title="No human-reviewed interpretation of this neuron yet (machine-written hypotheses are not shown)."><i>interpretation:</i> tbd</p>`;'),
    # token coverage instead of the active share
    ("  const pc = x => `${(x*100).toFixed(1)}%`, kind = (outcome()||{}).kind, ro = (DATA.model||{}).readout;\n",
     "  const pc = x => `${(x*100).toFixed(1)}%`, kind = (outcome()||{}).kind, ro = (DATA.model||{}).readout;\n"
     "  if(ALL.v222 && !isV0()){ const tc = v222Tok(state.neuron);\n"
     "    return (n.firing_rate!=null ? `<span class=\"tip\" title=\"Share of the analysed frames where the neuron's frame code is &gt; 0 (any one token)\">fires in ${pc(n.firing_rate)} of frames</span>` : '')\n"
     "      + (tc ? ` · <span class=\"tip\" title=\"Token coverage: median number of image tokens with code &gt; 0 in a frame where the neuron fires, over every frame of every video (v2.22 activation pass); ${pc(tc.single_token_share_of_active)} of its active frames have a single active token\">on a median of ${fmt3(tc.median_tokens_when_active)} tokens when it fires</span>` : ''); }\n"),
    # no line / sex chips on models without subgroup runs
    ("  h += chipGroup('Line', 'Gene line:",
     "  if(!ALL.v222 || Object.keys(DATA.subsets||{}).length) h += chipGroup('Line', 'Gene line:"),
    ("  if(f!=='S') h += chipGroup('Sex',", "  if(f!=='S' && (!ALL.v222 || Object.keys(DATA.subsets||{}).length)) h += chipGroup('Sex',"),
]


def names_from_box():
    """by-eye names in the frozen-v2 box (#j ('name') / #j (name; ...)) per domain, + measured labels."""
    s = LIVE.read_text()
    k = 'window.V2F = '
    V, _ = json.JSONDecoder().raw_decode(s[s.rfind(k) + len(k):])
    out = {'mice': {}, 'ants': {}, 'frogs': {}}
    pat = re.compile(r"#(\d+) \((?:'|‘)?([a-z][^;()']*(?:\([^)]*\)[^;()']*)?)(?:'|’)?[;)]")
    for c in V['disc']['candidates']:
        dom = c['contrast'].split()[0]
        if dom not in out:
            continue
        txt = json.dumps({k: c.get(k) for k in ('interpretation', 'evidence', 'artefact', 'title')})
        txt = txt.encode().decode('unicode_escape')
        for j, nm in pat.findall(txt):
            nm = nm.strip().rstrip("'")
            if 3 <= len(nm) <= 120 and j not in out[dom]:
                out[dom][j] = nm + ' (frozen-v2 box, by eye)'
    out['mice'].setdefault('127', 'frozen nose-nose behaviour neuron (alignment, frozen-v2 box)')
    out['mice'].setdefault('287', 'frozen nose-tail behaviour neuron (alignment, frozen-v2 box)')
    out['ants'].setdefault('49', 'frozen grooming behaviour neuron (alignment, frozen-v2 box)')
    out['mice']['67'] = ('odour-corner neuron: fires in 82% of odour-phase frames with a mouse at the odour corner vs 50% '
                         'without (AUROC 0.725; v2.20 corner test)')
    return out


def pooled():
    d = json.loads(CONS.read_text())
    out = {}
    for m, k in (('online', 'v1'), ('new', 'v2')):
        P = {}
        for key, v in d[k]['F2_pooled'].items():
            P[key] = {'picks': v['neuron_picks'], 'rep': v.get('replication'), 'null': v.get('null_signflip')}
        out[m] = P
    return out


def first_picks(site, e, oid, px=256):
    R = json.loads((site / e['rfiles'][oid]).read_text())['results']
    fp = {}
    for k, v in R.items():
        o, aid, p, _ = k.split('|')
        if o == oid and int(p) == px and aid.startswith('A_') and v.get('rows'):
            fp[aid] = min(v['rows'], key=lambda r: r['round'])['neuron']
    return fp


def box_summary(site, ALL):
    lines = []
    for e in ALL['saes']:
        if e['model'] != {'model': 'new', 'method': 'NES', 'readout': 'continuous'} or e.get('tadpole'):
            continue
        n = 0
        for oid, rel in e['rfiles'].items():
            if oid == 'xlatencymax' or rel.startswith('pre:'):
                continue
            R = json.loads((site / rel).read_text())['results']
            n += sum(len(v.get('rows', [])) for k, v in R.items() if k.split('|')[2] == '256')
        lines.append(f'{e["domain"]}: {n} NES rows at the first 256 neurons (mean activation + event rate, every contrast)')
        if e['domain'] == 'mice':
            for oid, lab in (('meanactivationma', 'mean activation'), ('boutratemaxpool', 'event rate')):
                fp = first_picks(site, e, oid)
                c = Counter(fp.values()).most_common()
                lines.append(f'mice transitions, {lab}: first pick ' + ', '.join(f'#{j} in {k}/{len(fp)}' for j, k in c))
    return ('<div class="cand"><h4>Summary of the explorer (generated from its own lists, v2.22 rules)</h4>' +
            ''.join(f'<p class="meta">{x}</p>' for x in lines) + '</div>')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--site', required=True)
    site = Path(ap.parse_args().site)
    f = site / 'index.html'
    s = f.read_text()
    i = s.find('const ALL = ')
    j = s.find('\n', i)
    ALL = json.loads(s[i + len('const ALL = '):j].rstrip(';'))
    log = []
    # defaults: v2 (frozen) NES per domain
    for d in ALL['domains']:
        e = next((x for x in ALL['saes'] if x['domain'] == d['id'] and x['model']['model'] == 'new' and
                  x['model']['method'] == 'NES' and not x.get('tadpole')), None)
        if e:
            d['default'] = e['sae']
    ALL['default'] = ALL['domains'][0]['default']
    ALL['aggs'] = [g for g in ALL['aggs'] if g['id'] == 'max']
    for ax in ALL['axes']:
        if ax['key'] == 'method':
            ax['missing'] = {}
    tok = json.loads(TOK.read_text()) if TOK.exists() else {}
    ALL['v222'] = {'names': names_from_box(), 'pooled': pooled(),
                   'tok': {d: v for d, v in tok.items()},
                   'notes': {'ness': R16, 'mice_b': MICE_B}}
    # data files: drop v3_2_vs_6_8, NESS transition block text
    nd, nb = 0, 0
    for p in sorted((site / 'assets' / 'data').glob('*.json')):
        t = p.read_text()
        t2, k = re.subn(r'Not shown for NESS: in the paired design(?:[^"\\]|\\.)*', R16, t)
        nb += k
        if 'v3_2_vs_6_8' in t2:
            D = json.loads(t2)
            if isinstance(D, dict) and isinstance(D.get('results'), dict):
                keys = [x for x in D['results'] if '|v3_2_vs_6_8|' in x]
                for x in keys:
                    del D['results'][x]
                nd += len(keys)
            t2 = json.dumps(D, separators=(',', ':'))
        if t2 != t:
            p.write_text(t2)
    left = [p.name for p in (site / 'assets' / 'data').glob('*.json') if '|v3_2_vs_6_8|' in p.read_text()]
    log.append(f'data: {nd} v3_2_vs_6_8 result keys removed (left in: {left}), {nb} NESS block texts replaced')
    # page script edits
    for a, b in EDITS:
        assert s.count(a) == 1, (a[:90], s.count(a))
        s = s.replace(a, b)
    anchor = 'function renderCmpList(){'
    assert s.count(anchor) == 1
    s = s.replace(anchor, JS_FUNCS + anchor)
    s = s.replace('</style>', CSS + '</style>', 1)
    i = s.find('const ALL = ')
    j = s.find('\n', i)
    s = s[:i] + 'const ALL = ' + json.dumps(ALL, separators=(',', ':')) + ';' + s[j:]
    f.write_text(s)
    box = {'summary_html': box_summary(site, ALL), 'superseded_html': SUPERSEDED}
    (site / 'v222_box.json').write_text(json.dumps(box, indent=1))
    log.append(f'names: ' + ', '.join(f'{d} {len(v)}' for d, v in ALL['v222']['names'].items()))
    log.append('box summary: ' + re.sub('<[^>]+>', ' | ', box['summary_html']))
    print('\n'.join(log))


if __name__ == '__main__':
    main()
