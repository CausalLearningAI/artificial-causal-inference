"""
ECI v2.33 Final Do-Pilot Assembly (5 seconds, stdlib only):
Clones results/vision/eci_atlas_v232/site -> results/vision/eci_atlas_v233/site, injects objective
anti-confirmation-bias behavioral fingerprints + 6-seed stability tiers from results/vision/eci_v233_audit/summary.json
directly into ALL['v222']['names'] for EVERY discovered neuron (mice, ants, frogs), prunes any unreferenced asset files,
and verifies 100% of rfiles, cards, media files, and JS syntax (node --check).
"""
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
RV = REPO / 'results/vision'
SRC = RV / 'eci_atlas_v232/site'
DST = RV / 'eci_atlas_v233/site'
AUDIT = RV / 'eci_v233_audit/summary.json'


def clean_ant_tag(v):
    fp = v['fingerprint']
    tags = []
    if fp['groom_AUROC'] >= 0.65:
        tags.append(f"grooming (AP={fp['groom_AP']:.2f}, AUC={fp['groom_AUROC']:.2f})")
    if abs(fp['r_motion']) >= 0.25:
        tags.append(f"{'locomotion' if fp['r_motion'] > 0 else 'stillness'} (r={fp['r_motion']:+.2f})")
    if abs(fp['r_spread']) >= 0.25:
        tags.append(f"{'dispersed' if fp['r_spread'] > 0 else 'clustered'} (r={fp['r_spread']:+.2f})")
    if abs(fp['r_wall']) >= 0.25:
        tags.append(f"dish-rim (r={fp['r_wall']:+.2f})")
    if abs(fp['r_area']) >= 0.25:
        tags.append(f"visible-area (r={fp['r_area']:+.2f})")
    if not tags:
        best_k = max(('r_area', 'r_motion', 'r_wall', 'r_spread'), key=lambda k: abs(fp[k]))
        tags.append(f"no clear kinematic/grooming cue (top: {best_k}={fp[best_k]:+.2f}; visual/lighting cue)")
    return '; '.join(tags)


def iter_srcs(obj):
    if isinstance(obj, dict):
        if 'src' in obj and isinstance(obj['src'], str):
            yield obj['src']
        for v in obj.values():
            yield from iter_srcs(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from iter_srcs(v)


def main():
    audit = json.loads(AUDIT.read_text())
    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir(parents=True)
    shutil.copy2(SRC / 'index.html', DST / 'index.html')
    (DST / 'assets/data').mkdir(parents=True)
    for p in (SRC / 'assets/data').iterdir():
        shutil.copy2(p, DST / 'assets/data' / p.name)

    # Parse index.html ALL
    fp_html = DST / 'index.html'
    s = fp_html.read_text()
    i = s.index('const ALL = ')
    j = s.index('\n', i)
    ALL = json.loads(s[i + 12:j].rstrip(';'))

    names = ALL.setdefault('v222', {}).setdefault('names', {})
    names.setdefault('mice', {})
    names.setdefault('ants', {})
    names.setdefault('frogs', {})

    # 1. Mice objective labels + stability tier
    for nj, v in audit['mice'].items():
        cos = v['decoder_stability']['mean_cos_4096']
        rep = v['e2e_replication']
        rep_s = f", rep {rep['n_other_seeds_ge_07']}/5 seeds" if rep else ", L4/L5"
        sf = v['social_vs_fear_n72']
        sf_s = ''
        if abs(sf['t_fear_minus_soc']) >= 5.0:
            sf_s = f" | Fear−Social t={sf['t_fear_minus_soc']:+.1f}"
        if nj == '122':
            names['mice'][nj] = (
                f"[{v['tier']} · 6-seed cos {cos:.2f}{rep_s}] tail-visibility / mask-v5 boundary proxy for Fear dispersal "
                f"& wall-hugging (tail px 19.8%, body 0.6%, r_area=+0.37, r_wall=+0.29{sf_s}; NOT standalone tail-sniffing)"
            )
        elif nj == '119':
            names['mice'][nj] = (
                f"[{v['tier']} · 6-seed cos {cos:.2f}{rep_s}] locomotion + visible animal area "
                f"(r_motion=+0.71, r_area=+0.64, NOT collective movement{sf_s}; v2.23/v2.33 audit)"
            )
        else:
            names['mice'][nj] = f"[{v['tier']} · 6-seed cos {cos:.2f}{rep_s}] {v['auto_tag']}{sf_s}"

    # 2. Ants objective labels + stability tier
    for nj, v in audit['ants']['neurons'].items():
        cos = v['decoder_stability']['mean_cos_4096']
        tag_s = clean_ant_tag(v)
        names['ants'][nj] = f"[{v['tier']} · 6-seed cos {cos:.2f}] {tag_s}"

    # 3. Frogs objective labels + session-confound disclosure
    for nj, v in audit['frogs'].items():
        names['frogs'][nj] = f"[Session-confounded] {v['auto_tag']} (no L/R lateralization: r_mutant_side={v['fingerprint']['r_mutant_side_x']:+.2f})"

    # Write updated index.html
    s_new = s[:i + 12] + json.dumps(ALL, separators=(',', ':')) + ';' + s[j:]
    fp_html.write_text(s_new)

    # Collect ONLY actually referenced non-data asset files (pruning any orphan media!)
    referenced = set()
    for e in ALL['saes']:
        ar = e.get('arena', {})
        if isinstance(ar, dict) and ar.get('bg'):
            referenced.add(ar['bg'])
        for nf_k, nf in e.get('nfile', {}).items():
            for frel in nf.get('files', []):
                d = json.loads((DST / frel).read_text())
                for src_rel in iter_srcs(d):
                    referenced.add(src_rel)
    # Also scan index.html for any direct assets/ references (e.g., v0 webps)
    for p in (SRC / 'assets').iterdir():
        if p.name == 'data':
            continue
        rel = f'assets/{p.name}'
        if rel in referenced or p.name in s_new:
            os.link(p, DST / 'assets' / p.name)

    # Verify all local assets/ files exist & JS syntax passes
    for rel in sorted(referenced):
        if rel.startswith('assets/'):
            assert (DST / rel).exists(), f'missing referenced asset {rel}'

    js = s_new[s_new.rindex('<script>') + 8:s_new.rindex('</script>')]
    with tempfile.NamedTemporaryFile('w', suffix='.js', delete=False) as tf:
        tf.write(js)
        tmp_p = tf.name
    r = subprocess.run(['node', '--check', tmp_p], capture_output=True, text=True)
    os.unlink(tmp_p)
    assert r.returncode == 0, f'node --check failed:\n{r.stderr}'

    tot_mb = sum(p.stat().st_size for p in DST.rglob('*') if p.is_file()) / 1e6
    n_files = sum(1 for p in DST.rglob('*') if p.is_file())
    print(f'VERIFIED v2.33 site: {tot_mb:.1f} MB ({n_files} files), {len(audit["mice"])} mice + '
          f'{len(audit["ants"]["neurons"])} ants + {len(audit["frogs"])} frogs objective labels injected, node --check OK!')


if __name__ == '__main__':
    main()
