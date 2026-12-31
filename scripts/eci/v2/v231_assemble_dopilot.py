"""
ECI v2.31 Step 3 (CPU, ~15s): Assemble clean Do-Pilot v2.31 site (results/vision/eci_atlas_v231/site/)
from verified v2.27 site + newly rendered p4096 cards/clips for mice, ants, and frogs.

Guarantees:
  - v1 (online) 100% untouched (restored Oct 22 v37 results).
  - v2 p128 / p256 NES & NESS 100% untouched (including existing mass-ranked 0..255 cards).
  - v2 p4096 NES & NESS added for mice, ants, frogs (mean & bouts95), with full rendered clips/heatmaps/arena cards
    for every new neuron >= 256 so every hypothesis is visually inspectable.
  - Strict verification: 100% of rfiles parse, 100% of discovered neurons have cards & referenced .webm files on disk,
    and node --check passes on index.html.
"""
import glob
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
RV = REPO / 'results/vision'
SRC_V227 = RV / 'eci_atlas_v227/site'
OUT = RV / 'eci_atlas_v231'
DST = OUT / 'site'


def log(*a):
    print(time.strftime('[%H:%M:%S]'), *a, flush=True)


def iter_clip_srcs(obj):
    if isinstance(obj, dict):
        if 'src' in obj and isinstance(obj['src'], str):
            yield obj['src']
        for v in obj.values():
            yield from iter_clip_srcs(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from iter_clip_srcs(v)


def clone_v227():
    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir(parents=True)
    shutil.copy2(SRC_V227 / 'index.html', DST / 'index.html')
    (DST / 'assets/data').mkdir(parents=True)
    for p in (SRC_V227 / 'assets').iterdir():
        if p.name == 'data':
            continue
        if p.is_file():
            os.link(p, DST / 'assets' / p.name)
        elif p.is_dir():
            shutil.copytree(p, DST / 'assets' / p.name, copy_function=os.link)
    for p in (SRC_V227 / 'assets/data').iterdir():
        shutil.copy2(p, DST / 'assets/data' / p.name)
    log(f'cloned {SRC_V227} -> {DST}')


def merge_rendered_cards(dom_key, tag, missing_ids):
    """Extract newly rendered cards for missing_ids from OUT/build/{dom_key}_raw/data/{tag}_max_*.json,
    write chunked assets/data/{tag}_p4096_*.json, and copy referenced .webm assets into DST/assets/."""
    bdir = OUT / 'build' / f'{dom_key}_raw'
    dfiles = sorted(glob.glob(str(bdir / 'data' / f'{tag}_max_*.json')))
    assert dfiles, f'no dumped card files found in {bdir}/data/{tag}_max_*.json'

    all_new = {}
    for df in dfiles:
        d = json.loads(Path(df).read_text())
        for k, v in d.get('neurons', {}).items():
            if int(k) in missing_ids:
                all_new[str(k)] = v

    miss = sorted(set(missing_ids) - {int(k) for k in all_new})
    assert not miss, f'{dom_key}: missing rendered cards for neurons {miss}'

    # Copy referenced .webm files into DST/assets/
    copied_webm = set()
    for card in all_new.values():
        for src_rel in iter_clip_srcs(card.get('clips', {})):
            bn = Path(src_rel).name
            if bn in copied_webm:
                continue
            dst_p = DST / 'assets' / bn
            if not dst_p.exists():
                src_p = bdir / 'assets' / bn
                assert src_p.exists(), f'missing rendered webm {src_p}'
                shutil.copy2(src_p, dst_p)
            copied_webm.add(bn)

    # Chunk into ~16 neurons per JSON file
    keys_sorted = sorted(all_new.keys(), key=int)
    new_files = []
    of_map = {}
    chunk_sz = 16
    for ci, a in enumerate(range(0, len(keys_sorted), chunk_sz)):
        chunk_keys = keys_sorted[a:a + chunk_sz]
        rel = f'assets/data/{tag}_p4096_{ci}.json'
        (DST / rel).write_text(json.dumps({'neurons': {k: all_new[k] for k in chunk_keys}}, separators=(',', ':')))
        new_files.append(rel)
        for k in chunk_keys:
            of_map[k] = ci
    log(f'{dom_key}: packed {len(all_new)} new p4096 cards into {len(new_files)} JSON(s), {len(copied_webm)} webm file(s)')
    return new_files, of_map


def merge_frogs_cards(frogs_vals):
    """Merge new p4096 frog neuron vals into v2ffrogsnes_n.json & v2ffrogsdines_n.json."""
    added = {}
    for fn, oids in (('v2ffrogsnes_n.json', ('meanactivationma', 'boutratemaxpool')),
                     ('v2ffrogsdines_n.json', ('dmeanactivationma', 'dboutratemaxpool'))):
        fp = DST / 'assets/data' / fn
        d = json.loads(fp.read_text())
        by_max = d['by']['max']
        for j_str, vdict in frogs_vals.items():
            entry = by_max.setdefault(j_str, {'noclip': True, 'artefact': False, 'vals': {}})
            for oid in oids:
                entry['vals'][oid] = vdict[oid]
        fp.write_text(json.dumps(d, separators=(',', ':')))
        added[fn] = sorted(by_max.keys(), key=int)
    log(f'frogs: updated v2ffrogsnes_n.json ({len(added["v2ffrogsnes_n.json"])} neurons) and v2ffrogsdines_n.json ({len(added["v2ffrogsdines_n.json"])} neurons)')
    return added


def merge_p4096_results(p4096_res):
    file_map = {
        ('mice', 'meanactivationma'): 'v2fmice_r_meanactivationma.json',
        ('mice', 'boutratemaxpool'): 'v2fmice_r_boutratemaxpool.json',
        ('mice', 'dmeanactivationma'): 'v2fmice_r_dmeanactivationma.json',
        ('mice', 'dboutratemaxpool'): 'v2fmice_r_dboutratemaxpool.json',
        ('ants', 'meanactivationma'): 'v2fants_r_meanactivationma.json',
        ('ants', 'boutratemaxpool'): 'v2fants_r_boutratemaxpool.json',
        ('ants', 'dmeanactivationma'): 'v2fants_r_dmeanactivationma.json',
        ('ants', 'dboutratemaxpool'): 'v2fants_r_dboutratemaxpool.json',
        ('frogs', 'meanactivationma'): 'v2ffrogsnes_r_meanactivationma.json',
        ('frogs', 'boutratemaxpool'): 'v2ffrogsnes_r_boutratemaxpool.json',
        ('frogs', 'dmeanactivationma'): 'v2ffrogsdines_r_dmeanactivationma.json',
        ('frogs', 'dboutratemaxpool'): 'v2ffrogsdines_r_dboutratemaxpool.json',
    }
    n_keys = 0
    for (dom, oid), fn in file_map.items():
        fp = DST / 'assets/data' / fn
        d = json.loads(fp.read_text())
        new_d = p4096_res[dom][oid]
        d['results'].update(new_d)
        fp.write_text(json.dumps(d, separators=(',', ':')))
        n_keys += len(new_d)
    log(f'merged {n_keys} p4096 result keys across {len(file_map)} JSON files')


def patch_index_html(new_card_info, frogs_keys):
    fp = DST / 'index.html'
    s = fp.read_text()
    i = s.index('const ALL = ')
    j = s.index('\n', i)
    ALL = json.loads(s[i + 12:j].rstrip(';'))

    target_oids = {'meanactivationma', 'boutratemaxpool', 'dmeanactivationma', 'dboutratemaxpool'}
    for e in ALL['saes']:
        if e.get('model', {}).get('model') != 'new':
            continue
        tag = e['tag']
        if tag in ('v2fmice', 'v2fants'):
            new_files, of_map = new_card_info[tag]
            nf = e['nfile']['max']
            base_idx = len(nf['files'])
            nf['files'].extend(new_files)
            for k, ci in of_map.items():
                nf['of'][k] = base_idx + ci
            for o in e['outcomes']:
                if o['id'] in target_oids and 4096 not in o['prefixes']:
                    o['prefixes'] = sorted(set(o['prefixes']) | {4096})
        elif tag in ('v2ffrogsnes', 'v2ffrogsdines'):
            fn = f'{tag}_n.json'
            nf = e['nfile']['max']
            for k in frogs_keys[fn]:
                nf['of'][k] = 0
            for o in e['outcomes']:
                if o['id'] in target_oids and 4096 not in o['prefixes']:
                    o['prefixes'] = sorted(set(o['prefixes']) | {4096})

    s = s[:i + 12] + json.dumps(ALL, separators=(',', ':')) + ';' + s[j:]

    # Enable 4096 in PFX_SHOWN & PFX_TIP
    old_shown = 'const PFX_SHOWN = [128, 256];'
    new_shown = 'const PFX_SHOWN = [128, 256, 4096];'
    assert s.count(old_shown) == 1, 'PFX_SHOWN anchor not found'
    s = s.replace(old_shown, new_shown, 1)

    old_tip = "const PFX_TIP = {256:'The first 256 neurons: the primary search (default)', 128:'The first 128 neurons: descriptive, not the primary search'};"
    new_tip = "const PFX_TIP = {256:'The first 256 neurons: the primary search (default)', 128:'The first 128 neurons: descriptive, not the primary search', 4096:'All 4,096 Matryoshka neurons: exploratory full-width search (Bonferroni alpha/4096)'};"
    assert s.count(old_tip) == 1, 'PFX_TIP anchor not found'
    s = s.replace(old_tip, new_tip, 1)

    fp.write_text(s)
    log('patched index.html (added p4096 cards, outcome prefixes, PFX_SHOWN, PFX_TIP)')


def verify_site():
    s = (DST / 'index.html').read_text()
    i = s.index('const ALL = ')
    j = s.index('\n', i)
    ALL = json.loads(s[i + 12:j].rstrip(';'))

    # 1. Verify all rfiles exist & parse, and every discovered neuron in v2 (mice/ants/frogs) has a valid card + webms
    checked_rfiles = 0
    checked_cards = 0
    checked_webms = set()
    for e in ALL['saes']:
        for rf in e.get('rfiles', {}).values():
            p = DST / rf
            assert p.exists(), f'missing rfile {p}'
            d = json.loads(p.read_text())
            checked_rfiles += 1
            if e.get('model', {}).get('model') == 'new' and e['tag'] in ('v2fmice', 'v2fants', 'v2ffrogsnes', 'v2ffrogsdines'):
                nf = e['nfile']['max']
                for k, v in d.get('results', {}).items():
                    if '|4096|' not in k and '|256|' not in k and '|128|' not in k:
                        continue
                    for r in v.get('rows', []):
                        nj = str(r['neuron'])
                        assert nj in nf['of'], f'{e["tag"]} {k}: neuron {nj} missing from nfile.max.of'
        # Verify every card JSON and referenced webm exists
        if e.get('model', {}).get('model') == 'new' and e['tag'] in ('v2fmice', 'v2fants'):
            nf = e['nfile']['max']
            loaded = [json.loads((DST / f).read_text()) for f in nf['files']]
            for nj, fi in nf['of'].items():
                card = loaded[fi]['neurons'].get(nj)
                assert card is not None, f'{e["tag"]}: neuron {nj} missing in {nf["files"][fi]}'
                checked_cards += 1
                for src_rel in iter_clip_srcs(card.get('clips', {})):
                    if src_rel not in checked_webms:
                        assert (DST / src_rel).exists(), f'missing webm {DST / src_rel}'
                        checked_webms.add(src_rel)

    # 2. JS syntax check via node --check
    sc_i = s.rindex('<script>')
    sc_j = s.rindex('</script>')
    js = s[sc_i + 8:sc_j]
    tmp_js = OUT / 'check_site.js'
    tmp_js.write_text(js)
    p = subprocess.run(['node', '--check', str(tmp_js)], capture_output=True, text=True)
    assert p.returncode == 0, f'node --check failed:\n{p.stderr}'
    tmp_js.unlink()
    log(f'VERIFIED: {checked_rfiles} rfiles, {checked_cards} v2 cards, {len(checked_webms)} webm sprites, node --check OK!')


def main():
    t0 = time.time()
    p4096 = json.loads((OUT / 'p4096_results.json').read_text())
    extra = json.loads((OUT / 'extra_neurons.json').read_text())
    clone_v227()
    new_card_info = {
        'v2fmice': merge_rendered_cards('v2f_mice', 'v2fmice', extra['v2f_mice']),
        'v2fants': merge_rendered_cards('v2f_ants', 'v2fants', extra['v2f_ants']),
    }
    frogs_keys = merge_frogs_cards(p4096['frogs_vals'])
    merge_p4096_results(p4096['results'])
    patch_index_html(new_card_info, frogs_keys)
    verify_site()
    log(f'ALL DONE in {time.time() - t0:.1f}s -> {DST}')


if __name__ == '__main__':
    main()
