"""
Stage the do-pilot atlas page with the explorer's v2 model rebuilt on the FROZEN v2 (PREDk16, tag eci-v2.0) -> NOT
published here. Inputs:
  results/vision/eci_atlas_v2f/site/   the assembled explorer (ATLAS_V2F=1 ATLAS_OUT=results/vision/eci_atlas_v2f
                                       build_atlas_v37.py --steps assemble --asset-map atlas/asset_map.json): v0, v1 as
                                       published, v2 = the frozen dictionaries (mice PREDk16_s2901, ants PREDk16_s2903 with
                                       clips + real per-token heat maps; frogs PREDk16_s3001 juveniles / tadpoles without clips)
  atlas/index.html                     the published page: its 'v2 (frozen)' box (button, box, CSS, data + renderer script)
                                       is grafted verbatim onto the new explorer page (its v2f/*.webp images stay live)
Writes atlas/draft_v2_explorer/{index.html, assets/..., asset_map_new.json, manifest.json}: the new files to add, the
live files to remove, sizes. Checks: every script of the page passes node --check; every referenced local asset exists
(new files here or kept live files); asset-store URLs are those of atlas/asset_map.json.
  python scripts/eci/v2/v2f_explorer_page.py
"""
import hashlib
import os
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference')
SITE = REPO / os.environ.get('ATLAS_SITE', 'results/vision/eci_atlas_v2f/site')  # ECI v2.20: env overrides
LIVE = REPO / 'atlas/index.html'
LIVE_MAN = REPO / 'atlas/manifest.json'
AMAP = REPO / 'atlas/asset_map.json'
LIVE_SITE = REPO / os.environ.get('ATLAS_LIVE_SITE', 'results/vision/eci_atlas_v37/site')
OUT = REPO / os.environ.get('ATLAS_DRAFT', 'atlas/draft_v2_explorer')
sys.path.insert(0, str(REPO / 'scripts/eci/v2'))
import v2freeze_page as VF  # noqa: E402  (BTN, BOX, CSS of the frozen-v2 box)

OLD_NOTE = ('Clips for the frozen neurons are not on this page yet (they need the GPU explorer rebuild); the sheets '
            'show one frame per event.')
NEW_NOTE = ('Clips and per-token heat maps of the frozen neurons: in the explorer pick Model v2 (frozen) (mice #127, #287; '
            'ants #49). The sheets show one frame per event.')


def graft(page, live):
    pre = '\n<script>\nwindow.V222BOX = '  # a live page published from a v2.22+ draft: its box summary comes first (dropped, re-added)
    if live.count(pre) == 1:
        k = live.find(pre)
        live = live[:k] + '\n<script>\n' + live[live.find('\nwindow.V2F = ', k) + 1:]
    i = live.rfind('\n<script>\nwindow.V2F = ')
    assert i > 0 and live.count('window.V2F = ') == 1, 'live page: V2F script not found once'
    payload = live[i:].rstrip()
    assert payload.endswith('</script>'), payload[-200:]
    # the live page is the frozen-v2 page itself once published (its note already replaced): keep it then
    assert payload.count(OLD_NOTE) == 1 or payload.count(NEW_NOTE) == 1, 'live V2F data: the clips note changed'
    payload = payload.replace(OLD_NOTE, NEW_NOTE)
    if os.environ.get('ATLAS_V222_BOX'):  # ECI v2.22 R9: the box is labelled superseded, the explorer's own summary above it
        bx = json.loads(Path(os.environ['ATLAS_V222_BOX']).read_text())
        h0 = 'h += `<h3>Discoveries on the frozen v2 <span class="tag">RANKED</span></h3>`;'
        h1 = ('h += (window.V222BOX||{}).summary_html + `<h3>Discoveries on the frozen v2 '
              '<span class="pre">SUPERSEDED</span></h3>` + (window.V222BOX||{}).superseded_html;')
        assert payload.count(h0) + payload.count(h1) == 1, 'live V2F renderer: discoveries heading not found once'
        payload = payload.replace(h0, h1)  # a live v2.22+ page already has h1
        assert payload.startswith('\n<script>\nwindow.V2F = ')
        payload = '\n<script>\nwindow.V222BOX = ' + json.dumps(bx) + ';\n' + payload[len('\n<script>\n'):]
    for s in (VF.BTN, VF.BOX, VF.CSS):
        assert s in live, f'live page lacks the frozen-v2 box part {s[:60]!r}'
    anchor = '>Alignment</button>'
    assert page.count(anchor) == 1 and page.count('id="alBox" hidden></div>') == 1, 'new page: anchors'
    j = page.find(anchor) + len(anchor)
    page = page[:j] + VF.BTN + page[j:]
    page = page.replace('id="alBox" hidden></div>', 'id="alBox" hidden></div>\n    ' + VF.BOX, 1)
    page = page.replace('</style>', VF.CSS + '</style>', 1)
    return page.rstrip() + payload + '\n'


def node_check(html, tmp):
    if not shutil.which('node'):  # compute nodes have no node: run `python v2f_explorer_page.py --node-check` on a login node
        return 'not run (no node here)', []
    bad = []
    for k, m in enumerate(re.finditer(r'<script>(.*?)</script>', html, re.S)):
        f = tmp / f'script_{k}.js'
        f.write_text(m.group(1))
        r = subprocess.run(['node', '--check', str(f)], capture_output=True, text=True)
        if r.returncode:
            bad.append((k, r.stderr[:400]))
        f.unlink()
    return k + 1, bad


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    (OUT / 'assets' / 'data').mkdir(parents=True)
    live = LIVE.read_text()
    page = graft((SITE / 'index.html').read_text(), live)
    (OUT / 'index.html').write_text(page)
    n_scripts, bad = node_check(page, OUT)
    lm = json.loads(LIVE_MAN.read_text())
    if 'version_files' in lm:
        live_files = dict(lm['version_files'])
    else:  # a snapshot written from a draft manifest (v2.20 on): the live version = its added + kept + box files
        live_files = {**lm['files_to_add_or_replace'], **lm['files_kept_from_live (same name and size)'],
                      **lm['v2f_box_images_kept_live']}
        assert len(live_files) == lm['version_total_files'], (len(live_files), lm['version_total_files'])
    live_files.update(lm.get('live_version_file_packs', {}))
    # the frozen-v2 box images (published with versions 65 / 66 by scripts/eci/v2/v2freeze_page.py; not in atlas/manifest.json)
    fm = json.loads((REPO / 'atlas/draft_v2_frozen/manifest.json').read_text())['files']
    live_files.update({k: v for k, v in fm.items() if k.startswith('v2f/')})
    amap = json.loads(AMAP.read_text())
    # every file of the new version: index.html + the site's assets (data files, local packs, webp) + the live v2f/*.webp
    drefs = set(re.findall(r'assets/data/[\w.\-]+\.json', page))
    texts = [page] + [(SITE / r).read_text() for r in sorted(drefs)]
    refs = {r for t in texts for r in re.findall(r'assets/[\w.\-]+\.(?:mp4|webm|webp|png|jpg)', t)}
    v2f_imgs = set(re.findall(r'v2f/[\w.\-]+\.webp', page))
    urls = {u for t in texts for u in re.findall(r'/_blob/[0-9a-f]+', t)}
    missing = sorted(r for r in drefs | refs if not (SITE / r).exists())
    miss_live = sorted(r for r in v2f_imgs if r not in live_files)
    unknown_urls = sorted(urls - set(amap.values()))
    add, same = {}, {}
    for r in sorted(drefs | refs):
        p = SITE / r
        if not p.exists():
            continue
        q = LIVE_SITE / r  # the live version's files = the published build (results/vision/eci_atlas_v37/site)
        if r in live_files and live_files[r] == p.stat().st_size and q.exists() and q.read_bytes() == p.read_bytes():
            same[r] = p.stat().st_size  # byte-identical to the live file: nothing to upload
            continue
        dst = OUT / r
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(p, dst)
        add[r] = p.stat().st_size
    keep = {r: live_files[r] for r in sorted(v2f_imgs)}
    new_files = {'index.html': len(page.encode()), **add}
    version = {**new_files, **same, **keep}
    remove = sorted(r for r in live_files if r not in version)
    und = [m.start() for m in re.finditer(r'undefined', page)]
    rep = {'status': 'DRAFT, not published', 'artifact': lm['artifact'], 'base_live_version': lm['artifact_version'],
           'base_sha256': hashlib.sha256(LIVE.read_bytes()).hexdigest(),
           'build': ['ATLAS_V2F=1 ATLAS_OUT=results/vision/eci_atlas_v2f ARGS="--steps assemble --asset-map atlas/asset_map.json" '
                     'sbatch scripts/eci/build_atlas_v37.sh', 'python scripts/eci/v2/v2f_explorer_page.py'],
           'code_commit_at_build': os.environ.get('ATLAS_COMMIT') or subprocess.run(
               ['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip(),
           'files_to_add_or_replace': new_files, 'files_kept_from_live (same name and size)': same,
           'v2f_box_images_kept_live': keep, 'files_to_remove': {r: live_files[r] for r in remove},
           'asset_store_urls_referenced': len(urls), 'asset_store_urls_not_in_atlas_asset_map': unknown_urls,
           'version_total_files': len(version), 'version_total_mb': round(sum(version.values()) / 1e6, 2),
           'largest_file_mb': round(max(version.values()) / 1e6, 2),
           'checks': {'scripts': n_scripts, 'node_check_failures': bad, 'missing_local_refs': missing,
                      'v2f_images_not_live': miss_live, 'literal_undefined_in_page_source': len(und)},
           'asset_map': 'atlas/asset_map.json unchanged (v1 packs); the new v2 (frozen) packs are version files '
                        '(assets/v2f*.webm), listed in files_to_add_or_replace',
           'time': time.strftime('%Y-%m-%dT%H:%M:%S')}
    (OUT / 'asset_map_new.json').write_text(json.dumps({}, indent=1))
    (OUT / 'manifest.json').write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if not k.startswith('files')}, indent=1))
    print('add', len(new_files), f'{sum(new_files.values()) / 1e6:.1f} MB; keep', len(same) + len(keep), '; remove', len(remove),
          f'{sum(live_files[r] for r in remove) / 1e6:.1f} MB')
    if bad or missing or miss_live or unknown_urls or len(version) > 511 or sum(version.values()) > 256e6 or \
            max(version.values()) > 15e6:
        raise SystemExit('checks failed')


if __name__ == '__main__':
    if sys.argv[1:] == ['--node-check']:  # node --check of the staged page's scripts, recorded in its manifest
        man = json.loads((OUT / 'manifest.json').read_text())
        n, bad = node_check((OUT / 'index.html').read_text(), OUT)
        man['checks'].update(scripts=n, node_check_failures=bad)
        (OUT / 'manifest.json').write_text(json.dumps(man, indent=1))
        print('node --check:', n, 'scripts,', len(bad), 'failures', bad)
        sys.exit(1 if bad else 0)
    main()
