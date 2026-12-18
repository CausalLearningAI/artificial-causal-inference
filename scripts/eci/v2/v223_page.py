"""
ECI v2.23 page layer, applied after scripts/eci/v2/v222_page.py on a freshly assembled site (in place, count-checked):
  pooled  the headline box of the mice transitions view (v2.22 R14) becomes one sentence + a hover tooltip and a 2-row
          table (odour onset / removal x both odours / social only / fear only); same values (v2.21 consistency review),
          no 'Per-transition searches below' line
  #67     its unreviewed label says what its maps show: the rear body of mice at the top (odour-side) wall of the turned
          frame, not the corner itself (v2.23 check, results/vision/eci_v223_page/n67_check.json)
  python scripts/eci/v2/v223_page.py --site results/vision/eci_atlas_v223/site
"""
import argparse
import json
from pathlib import Path

N67 = ('mice at the top (odour-side) wall, mostly facing it: fires on the rear half of each mouse there, '
       '68% of its mean activation in the top-right quarter of the frame (v2.23 token check; v2.20 corner test AUROC 0.725)')

OLD_HEAD = 'function v222Pooled(){'
OLD_END = "return h + '</tbody></table><p class=\"note\">Per-transition searches below.</p></div>';\n}\n"
NEW = r"""function v222Pooled(){
  const V = V222(), m = (DATA.model||{}).model, P = V && V.pooled[m];
  if(!P) return '';
  const px = state.prefix;
  const tip = `Onset pools the 1→2 and 4→5 transitions, removal pools 2→3 and 5→6: each of the 72 pools (wt and het together) gives one paired change of the neuron's mean activation per transition; NES with the smallest-p rule on the first ${px} neurons. ✓ 4/4: the pick also has p < 0.05 with the same sign in each of the 4 single transitions (checked for the both-odour searches only). Null: how many of 20 runs with randomly flipped signs of the changes picked any neuron. Hover a pick for its τ and p. Values from the v2.21 consistency review (not recomputed here).`;
  const cell = x => !x ? '—' : (x.picks.map(([j, t, p]) => `<span class="${t>0?'up':'down'}" title="τ ${fmtTau(t)}, p ${fmtP(p)}">#${j} ${t>0?'▲':'▼'}</span>`).join(' ') || 'none');
  let h = `<div class="v222pool"><p class="note"><b class="tip" title="${esc(tip)}">Headline, pooled over odour blocks ⓘ</b> · the neuron whose mean activation changes most consistently at odour onset and at odour removal (all 72 pools, first ${px} neurons).</p><table class="v222t"><thead><tr><th></th><th>both odours</th><th>social only</th><th>fear only</th></tr></thead><tbody>`;
  for(const [k, lab] of [['onset', 'odour onset'], ['removal', 'odour removal']]){
    const b = P[`${k}_both|${px}`];
    if(!b) continue;
    const rp = (b.rep || []).map(r => r.replicated_4of4 ? ' ✓ 4/4' : ` ${r.n_ok}/4`).join('');
    const nl = b.null ? ` · null ${b.null.neuron_NES_any}/${b.null.n}` : '';
    h += `<tr><td>${lab}</td><td>${cell(b)}<span class="meta">${rp}${nl}</span></td><td>${cell(P[`${k}_social|${px}`])}</td><td>${cell(P[`${k}_fear|${px}`])}</td></tr>`;
  }
  return h + '</tbody></table></div>';
}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--site', required=True)
    f = Path(ap.parse_args().site) / 'index.html'
    s = f.read_text()
    i = s.find(OLD_HEAD)
    assert s.count(OLD_HEAD) == 1 and s.count(OLD_END) == 1, 'v2.22 pooled box not found once (run v222_page.py first)'
    j = s.find(OLD_END, i) + len(OLD_END)
    s = s[:i] + NEW + s[j:]
    i = s.find('const ALL = ')
    j = s.find('\n', i)
    ALL = json.loads(s[i + len('const ALL = '):j].rstrip(';'))
    old = ALL['v222']['names']['mice'].get('67')
    assert old and old.startswith('odour-corner neuron'), old
    ALL['v222']['names']['mice']['67'] = N67
    s = s[:i] + 'const ALL = ' + json.dumps(ALL, separators=(',', ':')) + ';' + s[j:]
    f.write_text(s)
    print(f'v223 page layer: pooled box rewritten; mice #67 label {old!r} -> {N67!r}')


if __name__ == '__main__':
    main()
