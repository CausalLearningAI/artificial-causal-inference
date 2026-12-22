"""
ECI v2.27 Do-Pilot explorer builder (local draft -> results/vision/eci_atlas_v227/site/; does NOT publish).

Changes applied cleanly on top of results/vision/eci_atlas_v223/site/:
  1. Restore v1 (online) verbatim to the 2026-10-22 published results (results/vision/eci_atlas_v37/site/assets/data):
     mice NES/NESS, ants NES/NESS, frogs NES/NESS point back to their exact v37 data files.
  2. Leave NES untouched everywhere (v1 restored to v37; v2 NES unchanged).
  3. Upgrade v2 NESS:
     - Keep smallest-p selection (Bonferroni).
     - Unlock paired-transition NESS on mice family A (A_het/wt 1to2/2to3/4to5/5to6, mean & bouts, budgets 128/256):
       when a selected neuron fails paired overlap (check_overlap_paired, <3 pools on one side of 0), tag it
       `marker` (set aside in K, with within-arm cluster deduplication |r| >= 0.7 so duplicate wall markers do not
       flood K) and continue conditioning on overlapping S (tagging subsequent hits `undetermined` when K is non-empty
       and `kept` when K is empty). Null FWER verified 0.004-0.034 across 21,000 draws in v2.26.
     - Clear UI badges in stChip: `direct` (kept), `marker (set aside)` (marker), `undetermined` (undetermined), plus
       a plain-English NESS legend note.
  4. Rename 'v2 (frozen)' -> 'v2' in UI labels/axes; update mice #119 and #122 unreviewed labels with the measured
     v223_interp audit results.
  5. Verify every rfiles reference exists and parses, and check all JS <script> blocks with `node --check`.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'src'))
from eci import contrasts as C  # noqa: E402
from eci import domain as Dm  # noqa: E402
from eci import nes as NES  # noqa: E402

SRC_V223 = REPO / 'results/vision/eci_atlas_v223/site'
SRC_V37 = REPO / 'results/vision/eci_atlas_v37/site'
DST = REPO / 'results/vision/eci_atlas_v227/site'
RV = REPO / 'results/vision'

V37_FILES = [
    'fg448alv37_r_boutratemaxpool.json', 'fg448alv37_r_meanactivationma.json', 'fg448alv37_r_xlatencymax.json',
    'fg448aldines_r_boutratemaxpool.json', 'fg448aldines_r_meanactivationma.json', 'fg448aldines_r_xlatencymax.json',
    'fg448aldines_xn.json',
    'antsfg_r_boutratemaxpool.json', 'antsfg_r_meanactivationma.json', 'antsfg_x.json',
    'antsfgdines_r_boutratemaxpool.json', 'antsfgdines_r_meanactivationma.json', 'antsfgdines_r_xlatencymax.json',
    'antsfgdines_xn.json',
    'frogsfg_r_boutratemaxpool.json', 'frogsfg_r_meanactivationma.json', 'frogsfg_x.json',
    'frogsfgdines_r_boutratemaxpool.json', 'frogsfgdines_r_meanactivationma.json', 'frogsfgdines_r_xlatencymax.json',
    'frogsfgdines_xn.json',
]

V37_RFILES = {
    ('mice', 'NES'): {
        'boutratemaxpool': 'assets/data/fg448alv37_r_boutratemaxpool.json',
        'meanactivationma': 'assets/data/fg448alv37_r_meanactivationma.json',
        'xlatencymax': 'assets/data/fg448alv37_r_xlatencymax.json',
    },
    ('mice', 'NESS'): {
        'boutratemaxpool': 'assets/data/fg448aldines_r_boutratemaxpool.json',
        'meanactivationma': 'assets/data/fg448aldines_r_meanactivationma.json',
        'xlatencymax': 'assets/data/fg448aldines_r_xlatencymax.json',
    },
    ('ants', 'NES'): {
        'boutratemaxpool': 'assets/data/antsfg_r_boutratemaxpool.json',
        'meanactivationma': 'assets/data/antsfg_r_meanactivationma.json',
        'xlatencymax': 'assets/data/antsfg_x.json',
    },
    ('ants', 'NESS'): {
        'boutratemaxpool': 'assets/data/antsfgdines_r_boutratemaxpool.json',
        'meanactivationma': 'assets/data/antsfgdines_r_meanactivationma.json',
        'xlatencymax': 'assets/data/antsfgdines_r_xlatencymax.json',
    },
    ('frogs', 'NES'): {
        'boutratemaxpool': 'assets/data/frogsfg_r_boutratemaxpool.json',
        'meanactivationma': 'assets/data/frogsfg_r_meanactivationma.json',
        'xlatencymax': 'assets/data/frogsfg_x.json',
    },
    ('frogs', 'NESS'): {
        'boutratemaxpool': 'assets/data/frogsfgdines_r_boutratemaxpool.json',
        'meanactivationma': 'assets/data/frogsfgdines_r_meanactivationma.json',
        'xlatencymax': 'assets/data/frogsfgdines_r_xlatencymax.json',
    },
}

NEW_NESS_NOTE = (
    'NESS selects by smallest p-value (Bonferroni). When a selected neuron separates nearly all units/pools between arms '
    '(no overlap), NESS sets it aside as a marker instead of halting after 1 neuron and continues searching; badges '
    'distinguish direct effects (survive conditioning on all overlapping sets), set-aside markers (no overlap), and '
    'undetermined effects (significant given all overlapping neurons, cannot be separated from the set-aside marker).'
)

NEW_STCHIP = (
    "const stChip = r => r.st==='marker' ? '<span class=\"chip warn\" title=\"NESS saturated marker (no overlap): "
    "separates nearly all units/pools between arms; set aside in K so search continues past round 1\">marker (set aside)</span>' : "
    "r.st==='undetermined' ? '<span class=\"chip warn2\" title=\"NESS undetermined: stays significant given every overlapping "
    "subset of other selected neurons, but cannot be separated statistically from the set-aside marker(s) in K\">undetermined</span>' : "
    "r.st==='kept' ? '<span class=\"chip Y\" title=\"NESS direct effect: stays significant (Bonferroni) after conditioning on "
    "every overlapping subset of other selected neurons\">direct</span>' : '';"
)


def log(*a):
    print(time.strftime('[%H:%M:%S]'), *a, flush=True)


def paired_ness_rows(Za, Zb, alpha=0.05, k_excl=5, cluster_r=0.7):
    """FWER-calibrated paired NESS (select='p', smallest p-value, Bonferroni over active neurons).
    When a selected neuron fails paired overlap (check_overlap_paired), it is tagged 'marker' (set aside in K,
    plus within-arm correlated twins |r| >= cluster_r excluded from K-re-entry), and search continues on remaining
    atoms with conservative original-m Bonferroni denominator. Returns list of explorer row dicts."""
    n, m_full = Za.shape
    keep_mask = NES.active_neurons(np.vstack([Za, Zb]), 0.01) & ((Zb - Za).std(0) > 1e-8)
    m_orig = int(keep_mask.sum())
    if m_orig == 0:
        return [], 0

    rows = []
    excluded = set()
    markers = []
    # Pooled stage-averaged levels L = (Za+Zb)/2 are treatment-invariant (swapping a,b leaves L unchanged)
    L = 0.5 * (Za + Zb)
    Lc = L - L.mean(0, keepdims=True)
    sd_L = Lc.std(0)

    def add_run_rows(res, rem_idx, is_marker_step, has_markers):
        if len(res['rounds']) == 0:
            return []
        added = []
        for rec in res['rounds'].to_dict('records'):
            j_orig = int(rem_idx[int(rec['neuron'])])
            st = 'marker' if is_marker_step else ('undetermined' if has_markers else 'kept')
            rows.append({
                'round': len(rows) + 1,
                'neuron': j_orig,
                'tau': float(rec['tau']),
                'p': float(rec['p']),
                'threshold': float(alpha / m_orig),
                'n_tested': int(m_orig),
                'st': st,
            })
            added.append(j_orig)
        return added

    rem = np.arange(m_full, dtype=np.int64)
    r0 = NES.paired_effect_search(Za, Zb, alpha=alpha, select='p')
    stopped = r0.get('stopped', '')
    if 'no overlap' not in stopped:
        add_run_rows(r0, rem, is_marker_step=False, has_markers=False)
        return rows, m_orig

    # Round stopped on overlap failure -> set aside saturated marker(s) and continue
    cur_r = r0
    cur_rem = rem
    for _ in range(k_excl):
        if 'no overlap' not in cur_r.get('stopped', ''):
            add_run_rows(cur_r, cur_rem, is_marker_step=False, has_markers=bool(markers))
            break
        new_m = add_run_rows(cur_r, cur_rem, is_marker_step=True, has_markers=True)
        if not new_m:
            break
        markers.extend(new_m)
        to_excl = set(new_m)
        for jm in new_m:
            if sd_L[jm] > 1e-10:
                corr = np.where(sd_L > 1e-10, (Lc * Lc[:, jm:jm + 1]).mean(0) / (sd_L * sd_L[jm]), 0.0)
                twins = np.flatnonzero(np.abs(corr) >= cluster_r)
                to_excl.update(int(x) for x in twins)
        excluded.update(to_excl)
        cur_rem = np.array([j for j in range(m_full) if j not in excluded], dtype=np.int64)
        if len(cur_rem) == 0:
            break
        # Keep Bonferroni denominator >= m_orig (conservative)
        n_act_rem = int(keep_mask[cur_rem].sum())
        if n_act_rem == 0:
            break
        alpha_adj = alpha * n_act_rem / m_orig
        cur_r = NES.paired_effect_search(Za[:, cur_rem], Zb[:, cur_rem], alpha=alpha_adj, select='p')
    else:
        # hit k_excl cap
        if 'no overlap' not in cur_r.get('stopped', ''):
            add_run_rows(cur_r, cur_rem, is_marker_step=False, has_markers=bool(markers))
    return rows, m_orig


def clone_site():
    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir(parents=True)
    # Copy index.html; hardlink/copy assets quickly
    shutil.copy2(SRC_V223 / 'index.html', DST / 'index.html')
    for sub in SRC_V223.iterdir():
        if sub.name == 'index.html':
            continue
        dst_sub = DST / sub.name
        if sub.is_dir():
            shutil.copytree(sub, dst_sub, copy_function=os.link if sub.name != 'data' else shutil.copy2)
        else:
            os.link(sub, dst_sub)
    # Copy assets/data as real files so edits never mutate v223!
    if (DST / 'assets/data').exists():
        shutil.rmtree(DST / 'assets/data')
    shutil.copytree(SRC_V223 / 'assets/data', DST / 'assets/data')
    log(f'cloned {SRC_V223} -> {DST}')


def restore_v1_files():
    d_dst = DST / 'assets/data'
    d_src = SRC_V37 / 'assets/data'
    for fn in V37_FILES:
        src = d_src / fn
        assert src.exists(), f'missing v37 file {src}'
        shutil.copy2(src, d_dst / fn)
    log(f'restored {len(V37_FILES)} exact v37 (2026-10-22) v1 data files')


def update_mice_paired_ness():
    D = Dm.get_domain('mice', 'core')
    design = D.load_design()
    cache = RV / 'eci_v220/nes/v2f_mice/v2tmp_PREDk16_s2901/_cache'
    fm = np.load(cache / 'video_summaries_max.npz')
    fb = np.load(cache / 'bout_summaries_max.npz')
    summs = {
        ('dmeanactivationma', 'v2fmice_r_dmeanactivationma.json'): {(w, 'v'): fm[f'{w}__mean'] for w in C.WINDOWS},
        ('dboutratemaxpool', 'v2fmice_r_dboutratemaxpool.json'): {
            (w, 'v'): fb[f'{w}__0.95__0__count'] / (fb[f'{w}__n_frames'][:, None] / D.fps / 60.0) for w in C.WINDOWS
        },
    }
    aids = [a.id for a in D.analyses if a.family == 'A']
    total_rows = 0
    for (okey, fn), sm in summs.items():
        fp = DST / 'assets/data' / fn
        data = json.loads(fp.read_text())
        res = data['results']
        for aid in aids:
            an = D.analysis(aid)
            wa, wb = D.window_map(an)['full']
            for px in (128, 256):
                _, Za, Zb = C.paired(sm, design, an.genotype, *an.stages, 'v', wa, wb, px)
                rows, n_tested = paired_ness_rows(Za, Zb)
                k = f'{okey}|{aid}|{px}|full'
                res[k] = {'n_tested_total': n_tested, 'rows': rows}
                total_rows += len(rows)
                if px == 256:
                    log(f'  paired NESS {okey} {aid} p256: {[(r["neuron"], r["st"]) for r in rows]}')
        fp.write_text(json.dumps(data, separators=(',', ':')))
    log(f'updated mice paired NESS ({total_rows} rows written across mean & bouts, p128/p256)')


def patch_html():
    f = DST / 'index.html'
    s = f.read_text()

    # 1. Update ALL json cleanly
    i = s.index('const ALL = ')
    j = s.index('\n', i)
    ALL = json.loads(s[i + len('const ALL = '):j].rstrip(';'))

    # Restore v1 (online) rfiles to exact v37
    restored = 0
    for entry in ALL['saes']:
        m = entry.get('model') or {}
        if m.get('model') == 'online':
            key = (entry.get('domain'), m.get('method'))
            assert key in V37_RFILES, f'unexpected online entry {key}'
            entry['rfiles'] = V37_RFILES[key]
            restored += 1
    assert restored == 6, f'expected 6 online entries, got {restored}'

    # Clean axes tooltips (no 'frozen', clear v1 restore + NESS explanation)
    for ax in ALL['axes']:
        if ax['key'] == 'model':
            ax['tips']['online'] = (
                'v1 (restored to 2026-10-22 published results): DINOv2-base at 448 px, animal mask, '
                'Matryoshka BatchTopK SAE (1024 neurons, k = 16), max pooling.'
            )
            ax['tips']['new'] = (
                'v2 (PREDk16): DINOv3-L/16 patch tokens at native-capped resolution (mice odour corner turned top-right), '
                'animal mask v5, one Matryoshka BatchTopK SAE per domain (4096 neurons, k = 16) with 0.4 s ahead prediction '
                'decoder and contact-weighted loss. NES is kept fixed; NESS uses smallest-p selection with set-aside overlap markers.'
            )
        elif ax['key'] == 'readout':
            ax['tips']['continuous'] = 'Continuous frame code: v1 = max over animal patches; v2 = max over mask tokens, raw.'
        elif ax['key'] == 'method':
            ax['tips']['NESS'] = NEW_NESS_NOTE

    # Update v222 notes + measured v223_interp labels for mice #119 and #122
    ALL['v222']['notes']['ness'] = NEW_NESS_NOTE
    ALL['v222']['notes']['mice_b'] = ALL['v222']['notes']['mice_b'].replace('frozen-v2', 'v2')
    ALL['v222']['names']['mice']['119'] = (
        'visible animal area + single-mouse movement (NOT collective movement: controlled within-video rank regression '
        'std_beta(n_mask_tokens) = +0.516, max_single_disp = +0.190, n_moving = -0.038; v2.23 audit)'
    )
    ALL['v222']['names']['mice']['122'] = (
        'tail detector (body share 0.6%, tail share 19.8% = 9x baseline, 38.5% of active tokens touch detected tails; '
        'no social alignment, nn AUROC 0.544, nt 0.483; v2.23 audit)'
    )
    for dom in ('mice', 'ants', 'frogs'):
        for k_, v_ in list(ALL['v222']['names'].get(dom, {}).items()):
            ALL['v222']['names'][dom][k_] = v_.replace('frozen-v2', 'v2').replace('frozen ', '')

    s = s[:i] + 'const ALL = ' + json.dumps(ALL, separators=(',', ':')) + ';' + s[j:]

    # 2. Replace stChip with crystal-clear 3-state NESS badges
    old_stchip = (
        "const stChip = r => r.st==='undetermined' ? '<span class=\"chip warn2\" title=\"NESS: significant given every tested set "
        "of the other found neurons except sets that nearly reveal the treatment (overlap failure); it may be changed directly or "
        "only through such a neuron\">undetermined</span>' : r.st==='kept' ? '<span class=\"chip Y\" title=\"NESS: significant given "
        "every tested subset of the other found neurons\">kept</span>' : '';"
    )
    assert s.count(old_stchip) == 1, f'stChip count={s.count(old_stchip)}'
    s = s.replace(old_stchip, NEW_STCHIP)

    # 3. Drop all 'v2 (frozen)' / 'frozen' wording -> 'v2' in UI display strings & tooltips
    for a, b in [
        ("online:'v1', new:'v2 (frozen)'", "online:'v1', new:'v2'"),
        ("<th>v1 (deployed)</th><th>v2 (frozen)</th>", "<th>v1 (Oct 22)</th><th>v2</th>"),
        ("['online','v1'], ['new','v2 (frozen)']", "['online','v1'], ['new','v2']"),
        ("v2 = frozen 2026-12-16 (PREDk16, tag eci-v2.0)", "v2 = PREDk16"),
        ("the same frozen v2 SAE", "the same v2 SAE"),
        ("from the frozen-v2 notes or a measured test", "from the v2 notes or a measured test"),
    ]:
        assert s.count(a) == 1, (a, s.count(a))
        s = s.replace(a, b)

    # 4. Also show NESS note on ants/frogs/mice whenever METH() === 'NESS'
    old_n = "if(!GEN() && METH()==='NESS') h += `<p class=\"note\"><b>${esc(V.notes.ness)}</b></p>`;"
    new_n = "if(METH()==='NESS') h += `<p class=\"note\"><b>${esc(V.notes.ness)}</b></p>`;"
    assert s.count(old_n) == 1, f'v222Notes NESS line count={s.count(old_n)}'
    s = s.replace(old_n, new_n)

    f.write_text(s)
    log('patched index.html cleanly')
    return ALL


def verify(ALL):
    # Check every rfiles entry exists and is valid JSON
    missing, checked = [], 0
    for entry in ALL['saes']:
        for k, rel in (entry.get('rfiles') or {}).items():
            p = DST / rel
            checked += 1
            if not p.exists():
                missing.append(rel)
            else:
                json.loads(p.read_text())
    assert not missing, f'missing rfiles: {missing}'
    log(f'rfiles verification PASS: {checked} files exist and parse as JSON')

    # Check all <script> blocks with node --check (if node is available)
    s = (DST / 'index.html').read_text()
    scripts = re.findall(r'<script[^>]*>(.*?)</script>', s, flags=re.S)
    node = shutil.which('node')
    if node:
        for idx, sc in enumerate(scripts):
            if not sc.strip():
                continue
            with tempfile.NamedTemporaryFile('w', suffix='.js', delete=False) as tf:
                tf.write(sc)
                tp = tf.name
            r = subprocess.run([node, '--check', tp], capture_output=True, text=True)
            os.unlink(tp)
            assert r.returncode == 0, f'node --check failed on script {idx}: {r.stderr}'
        log(f'node --check PASS on {len(scripts)} script blocks')
    else:
        log('node not in PATH, skipped node --check')


def main():
    clone_site()
    restore_v1_files()
    update_mice_paired_ness()
    ALL = patch_html()
    verify(ALL)
    log('ALL DONE -> ' + str(DST))


if __name__ == '__main__':
    main()
