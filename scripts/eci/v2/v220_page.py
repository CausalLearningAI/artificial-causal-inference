"""
ECI v2.20 page annotations (scripts/eci/v2/v220_prereg.md fixes F2, F3) on an assembled explorer site, in place:
  F2  concept groups: every NES / NESS entry of v1 (online) and the frozen v2 (new) gets entry['concept'] = {neuron:
      [representative, null, members]} from results/vision/eci_v220/measure.json (R2 groups of the p-rule picks of that
      model and domain: frame-code r >= 0.8, representative = best p); the template shows a chip ("≈ #rep" / "concept of n").
  F3  off-animal flag (mice, only when the I1 geometry gate passed): a neuron whose top-frame maps put > 50% of their
      mass on cells without a stored animal token gets the existing artefact warning with the measured share.
  python scripts/eci/v2/v220_page.py --site results/vision/eci_atlas_v220/site
"""
import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
MEAS = REPO / 'results/vision/eci_v220/measure.json'
MODEL = {'online': 'v1', 'new': 'v2'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--site', required=True)
    site = Path(ap.parse_args().site)
    M = json.loads(MEAS.read_text())
    f = site / 'index.html'
    s = f.read_text()
    i = s.find('const ALL = ')
    j = s.find('\n', i)
    ALL = json.loads(s[i + len('const ALL = '):j].rstrip(';'))
    log = []
    for e in ALL['saes']:
        m = MODEL.get(e['model']['model'])
        dom = e.get('domain')
        if m is None or e.get('tadpole'):
            continue
        red = M.get('redundancy', {}).get(f'{dom}_{m}', {}).get('p')
        if red:
            con = {}
            for rep, mem in red['R2_groups_members'].items():
                for x in mem:
                    con[str(x)] = [int(rep), None, [int(y) for y in mem]]
            e['concept'] = con
            log.append(f'{e["sae"]}: {len(red["R2_groups_members"])} concept groups ({len(con)} neurons)')
        if dom == 'mice' and M.get('I1_gate') == 'passed':
            for k, d in M.get('maps', {}).items():
                mk, jj = k.split('#')
                sh = d.get('I1_off_animal_share')
                if mk == m and sh is not None and sh > 0.5:
                    jj = int(jj)
                    if jj not in e.setdefault('artefact', []):
                        e['artefact'].append(jj)
                    e.setdefault('artefact_text', {})[str(jj)] = (
                        f'Fires mostly off the animals: {sh:.0%} of its top-frame map mass lies on cells with no animal '
                        f'token (mask v5, frames t-2..t+2), measured in ECI v2.20.')
                    log.append(f'{e["sae"]}: #{jj} flagged off-animal ({sh:.2f})')
    s = s[:i] + 'const ALL = ' + json.dumps(ALL, separators=(',', ':')) + ';' + s[j:]
    f.write_text(s)
    print('\n'.join(log) or 'nothing annotated')


if __name__ == '__main__':
    main()
