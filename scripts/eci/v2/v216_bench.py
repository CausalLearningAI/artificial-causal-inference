"""
ECI v2.16: VPk16 vs PREDk16 on CalMS21 / MABe22 / CRIM13 (pre-registration scripts/eci/v2/v216_bench_prereg.md).
Everything is the v2.12 / v2.12t code (imported); new here: the V input at code time, the R0 / R1-only direction loop,
the paired arm-vs-arm bootstrap.
Steps:
  codes  --dom D --store_root R   (GPU) T2 (plain-mode codes of the v2.10 PREDk16_s3001 on the first 2 scored videos ==
                                  the stored v2.10 codes, columns 0-511), then latents 0-511 of VPk16_s3001-3003 for every
                                  scored frame (input x_t + c_t, v21_train.raw_feats edge rule), written to $LOCAL_DIR and
                                  copied once to BEE/<D>/codes512/<key>.npy
  score  --dom D --key K          (CPU) = v212_bench.cmd_score512, pool none, v2.16 paths -> OUT/bench/<D>_{score512,va2_512}_<K>__none.json
  r1     --dom D                  (CPU) R0 / R1 of every VPk16 direction (v212t readouts / events / VA2), T3, paired video
                                  bootstrap of VPk16 R1 - PREDk16 R1 (stored v2.12t per-direction counts) -> OUT/<D>_r1.json
  report                          (CPU) OUT/tables.md, OUT/summary.json with the pre-registered verdict
"""
import argparse
import json
import os
import shutil
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v210_bench as BB  # noqa: E402
import v212_bench as VB  # noqa: E402
import v212t as T  # noqa: E402

BEE = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_16')
OUT = VB.REPO / 'results/vision/eci_v216'
T12T = VB.REPO / 'results/vision/eci_v2_12t'
SEEDS = (3001, 3002, 3003)
ARM, BASE = 'VPk16', 'PREDk16'
DOMS = ('cal', 'mab', 'crim')
NAMES = {'cal': 'CalMS21', 'mab': 'MABe22 mouse triplets', 'crim': 'CRIM13'}
MS = ('F1', 'VA2_excess', 'VA2')
CAP = VB.CAP512
MARGIN = -0.03
log = BB.log
_nfg212 = VB.nfg_rows


def use_v216_paths():
    """v212_bench reads / writes the arm's dictionaries, codes and score jsons under v2.16; nfg = the v2.12 cache."""
    VB.BEE, VB.OUT = BEE, OUT
    VB.nfg_rows = lambda dom: np.load(Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_12') / dom / 'nfg.npy')


def keys(arm=ARM):
    return [f'{arm}_s{s}' for s in SEEDS]


# ---------------------------------------------------------------------------------------------- codes
def encode(Vs, saes, vin, dev, out, cap=CAP):
    """frame-max threshold codes (columns 0..cap-1) of the M_t tokens of every frame of the videos Vs into out[key] (rows in
    video order); = v212_bench.cmd_codes512 loop, with input x_t + c_t when vin (c_t as v21_train.raw_feats)."""
    import torch
    base, ntok, t0 = 0, 0, time.time()
    for vi, (s, o, V_) in enumerate(Vs):
        n = len(V_.k)
        for b0 in range(0, n, 600):
            b1 = min(n, b0 + 600)
            if vin:
                W = V_.window(b0, b1)
                c, nb = BB.T.centre_rows(W, 1)
                if not len(c):
                    continue
                x, cd, _, _ = BB.T.raw_feats(W['tok'], c, nb, dev)
                x, fi = x + cd, W['fi'][c]
            else:
                f = BB.x_only(V_, b0, b1, dev)
                if f is None:
                    continue
                x, fi = f
            ntok += len(x)
            fl = torch.from_numpy(fi - b0).to(dev)
            for k, (sae, norm) in saes.items():
                m = torch.zeros((b1 - b0, sae.n_latents), device=dev)
                with torch.no_grad():
                    for c0 in range(0, len(x), 65536):
                        cc = sae.encode(norm(x[c0:c0 + 65536]), mode='threshold').float()
                        m.index_reduce_(0, fl[c0:c0 + 65536], cc, 'amax', include_self=True)
                out[k][base + b0: base + b1] = m.half().cpu().numpy()[:, :cap]
        base += n
        if vi % 200 == 0 or vi == len(Vs) - 1:
            log(f'codes {vi + 1}/{len(Vs)} videos, {base:,} frames, {ntok:,} tokens ({time.time() - t0:.0f}s)')
    return base, ntok


def cmd_codes(a):
    import torch
    from src.eci.v2 import sae as SA
    import v212_train as T12
    T12.set_store(a.store_root)
    dom, dev = a.dom, torch.device('cuda')
    R0 = pd.read_parquet(BB.BEE / dom / 'codes' / 'rows.parquet')
    Vs = [(dom, o, BB.T.Video(dom, dom, o)) for o in BB.roles(dom)['scored']]
    assert [o for _, o, V_ in Vs for _ in V_.k] == R0.obs.tolist() and [int(k) for _, _, V_ in Vs for k in V_.k] == R0.k.tolist(), 'rows != v2.10 rows'
    nrow = len(R0)
    (OUT / 'bench').mkdir(parents=True, exist_ok=True)
    # T2: plain-mode codes of the v2.10 PREDk16_s3001 on the first 2 videos == stored v2.10 codes[:, :512]
    n2 = len(Vs[0][2].k) + len(Vs[1][2].k)
    got = {'PREDk16_s3001': np.zeros((n2, CAP), np.float16)}
    encode(Vs[:2], {'PREDk16_s3001': SA.load(VB.sae_path(dom, 'PREDk16_s3001'), dev)}, False, dev, got)
    ref = np.asarray(np.load(VB.code_path(dom, 'PREDk16_s3001'), mmap_mode='r')[:n2, :CAP])
    t2 = {'dom': dom, 'rows': n2, 'equal': bool(np.array_equal(ref.view(np.uint16), got['PREDk16_s3001'].view(np.uint16))),
          'nonzero_rows_ref': int((ref != 0).any(1).sum())}
    (OUT / 'bench' / f'{dom}_T2_codes.json').write_text(json.dumps(t2, indent=1))
    log(f'T2 codes identity {dom}: {t2}')
    if not (t2['equal'] and t2['nonzero_rows_ref'] > 0):
        raise SystemExit('T2 CODES IDENTITY FAILED')
    ks = keys()
    saes = {k: SA.load(BEE / dom / 'sae' / k / 'sae_theta.pt', dev) for k in ks}
    loc = Path(os.environ['LOCAL_DIR'])
    mm = {k: np.lib.format.open_memmap(loc / f'{k}.npy', 'w+', np.float16, (nrow, CAP)) for k in ks}
    t0 = time.time()
    nf, ntok = encode(Vs, saes, True, dev, mm)
    assert nf == nrow
    od = BEE / dom / 'codes512'
    od.mkdir(parents=True, exist_ok=True)
    fz = {}
    for k in ks:
        mm[k].flush()
        fz[k] = float((np.asarray(mm[k]) > 0).any(1).mean())
        del mm[k]

    def cp(k):
        shutil.copyfile(loc / f'{k}.npy', od / f'{k}.npy.part')
        os.replace(od / f'{k}.npy.part', od / f'{k}.npy')
        log(f'copied {k} ({time.time() - t0:.0f}s)')
    with ThreadPoolExecutor(len(ks)) as ex:
        list(ex.map(cp, ks))
    rec = {'dom': dom, 'videos': len(Vs), 'frames': nrow, 'tokens': ntok, 'keys': ks, 'frames_with_any_code': fz, 'time_s': time.time() - t0}
    (OUT / 'bench' / f'{dom}_codes_{ARM}.json').write_text(json.dumps(rec, indent=1))
    log(f'codes {dom} done: {rec}')


# ---------------------------------------------------------------------------------------------- score (= v212_bench.cmd_score512)
def cmd_score(a):
    use_v216_paths()
    VB.cmd_score512(argparse.Namespace(dom=a.dom, key=a.key, pools='none', verify=False))


# ---------------------------------------------------------------------------------------------- R1
def direction(ctx, bi, di, pick, y, sc_b, va_b):
    """= v212t.direction for the readouts R0 and R1 only (no readout choice, no H); R0 checked against the arm's own
    score512 / va2 jsons (T3)."""
    import analysis as AN
    sn, h, qa, qn = pick
    raw0, st_all, valid, vcode, nvid, H, nfg, elig, starts = (ctx[k] for k in ('raw0', 'st_all', 'valid', 'vcode', 'nvid', 'H', 'nfg', 'elig', 'starts'))
    sel, held = np.flatnonzero(H[sn] == h), np.flatnonzero(H[sn] == 1 - h)
    Hd = VB.Held(y, vcode, sel, held, nfg)
    p = Hd.p
    col = lambda j: raw0[:, j].astype(np.float64)  # noqa: E731
    rows_h = held.astype(np.int64)
    _, st_h = AN.sub_starts(H[sn] == 1 - h, starts)
    pi = float(y[held].mean())
    pool_ = elig[elig != qn]
    nul = np.random.default_rng([212, bi, di]).choice(pool_, min(VB.N_NULL, len(pool_)), replace=False)
    vids = np.array([vcode[r[0]] for r in Hd.groups])
    res = {'pick': [sn, int(h), int(qa), int(qn)], 'vids': vids.tolist(), 'Hm': Hd.Hm.tolist(), 'pi_held': pi, 'rd': {}}
    for rd in ('R0', 'R1'):
        spec = (rd,)
        sq, on, th = T.readout(col(qn), spec, st_all, valid, sel, p)
        sa = T.readout(col(qa), spec, st_all, valid, sel, p)[0]
        M = AN.metrics_cols(np.asfortranarray(np.column_stack([sa, sq]).astype(np.float32)), rows_h, y[held], st_h, vcode[held], nvid)[0]
        C = T.event_counts(on, y, Hd.groups)
        N = T.summaries(on, Hd.groups)
        nv = [T.va2_from(T.summaries(T.readout(col(j), spec, st_all, valid, sel, p)[1], Hd.groups), Hd.Hm) for j in nul]
        null = float(np.nanmean(nv)) if np.isfinite(nv).any() else float('nan')
        va2 = T.va2_from(N, Hd.Hm)
        res['rd'][rd] = {'AUROC': float(M[0, 2]), 'AP': float(M[1, 1]) * (1 - pi) + pi, 'top3vid': BB.top3_video(sq, y, vcode, held)[0],
                         'F1': T.f1(C), 'VA2': va2, 'null_VA2_mean': null, 'VA2_excess': va2 - null, 'threshold': th, 'target_rate': p,
                         'achieved_rate': float(on[sel].mean()), 'C': C.tolist(), 'N': N.tolist(), **T.bias_mae(N, Hd.Hm)}
    r0, va = res['rd']['R0'], va_b['per_dir'][di]
    chk = {'top3vid': (r0['top3vid'], sc_b['per_dir']['top3vid'][di]), 'VA2': (r0['VA2'], va['VA2']),
           'null_VA2_mean': (r0['null_VA2_mean'], va['null_VA2_mean']), 'threshold': (r0['threshold'], va['threshold']),
           'pick': (int(qn), int(va['pick']))}
    res['repro_bad'] = {k: v for k, v in chk.items() if not T.same(*v)}
    return res


def arm_boot(D, W, rd='R1'):
    """D {(seed, b): [direction results]} -> {metric: (point, (B,) replicate values)} aggregated as v2.12t `agg`."""
    out = {}
    for m in MS:
        P, R = {}, {}
        for k, dl in D.items():
            P[k] = [d['rd'][rd][m] for d in dl]
            R[k] = [T.boot_values(d['rd'][rd], np.array(d['Hm'], np.float64), W[:, d['vids']])[m] for d in dl]
        out[m] = (float(T.agg(P)), T.agg(R))
    return out


def cmd_r1(a):
    import analysis as AN
    use_v216_paths()
    dom = a.dom
    R = pd.read_parquet(BB.BEE / dom / 'codes' / 'rows.parquet')
    E, valid, labs, H = BB.frame_table(dom, R)
    vcode = pd.factorize(E.obs.values)[0].astype(np.int64)
    ctx = {'st_all': BB.starts_of(R.obs.values), 'valid': valid, 'vcode': vcode, 'nvid': int(vcode.max()) + 1, 'H': H,
           'nfg': VB.nfg_rows(dom)[valid], 'starts': BB.starts_of(E.obs.values)}
    D, bad = {}, {}
    for s in SEEDS:
        k = f'{ARM}_s{s}'
        t0 = time.time()
        ctx['raw0'] = VB.read_codes(VB.code512_path(dom, k), CAP)
        assert len(ctx['raw0']) == len(R)
        ctx['elig'] = np.flatnonzero((ctx['raw0'][valid] > 0).mean(0) >= AN.ELIG)
        sc, va = VB.score512_of(dom, k, 'none'), json.loads((OUT / 'bench' / f'{dom}_va2_512_{k}__none.json').read_text())
        for bi, b in enumerate(labs):
            y = E[b].values.astype(bool)
            D[(s, b)] = []
            for di, pk in enumerate(sc['pon'][b]['picks']):
                r = direction(ctx, bi, di, tuple(pk), y, sc['pon'][b], va['beh'][b])
                D[(s, b)].append(r)
                if r['repro_bad']:
                    bad[f'{k}|{b}|{di}'] = r['repro_bad']
            log(f'{dom} {k} {b}: ' + ', '.join(f'{rd} F1 {np.nanmean([d["rd"][rd]["F1"] for d in D[(s, b)]]):.3f} VA2x '
                                               f'{np.nanmean([d["rd"][rd]["VA2_excess"] for d in D[(s, b)]]):.3f}' for rd in ('R0', 'R1'))
                + f' ({time.time() - t0:.0f}s)')
        del ctx['raw0']
    log(f'T3 R0 reproduction {dom}: {"PASS" if not bad else "FAIL"} {list(bad.items())[:5]}')
    res = {'dom': dom, 'labels': labs, 'n_videos': ctx['nvid'], 'T3_repro_bad': bad, 'dirs': {f'{s}|{b}': v for (s, b), v in D.items()}}
    if bad:
        (OUT / f'{dom}_r1.FAILED.json').write_text(json.dumps(res, default=float))
        raise SystemExit('T3 R0 REPRODUCTION FAILED')
    # baseline: stored v2.12t per-direction results of PREDk16
    P = json.loads((T12T / f'{dom}.json').read_text())
    assert P['n_videos'] == ctx['nvid'] and P['labels'] == labs
    DB = {(int(kk.split('|')[0]), kk.split('|', 1)[1]): v for kk, v in P['dirs'].items()}
    t3b = {m: (float(T.agg({kk: [d['rd']['R1'][m] for d in v] for kk, v in DB.items()})), P['point']['R1'][m]) for m in MS}
    res['T3_baseline_point'] = t3b
    if any(not np.isclose(x, y, rtol=0, atol=1e-12) for x, y in t3b.values()):
        raise SystemExit(f'T3 BASELINE POINT MISMATCH {t3b}')
    same_dirs = all([d['pick'][:2] for d in D[kk]] == [d['pick'][:2] for d in DB[kk]] for kk in D)
    t0 = time.time()
    W = np.random.default_rng(T.BOOT_SEED).multinomial(ctx['nvid'], np.full(ctx['nvid'], 1.0 / ctx['nvid']), size=T.B_BOOT)
    ba, bb = arm_boot(D, W), arm_boot(DB, W)
    res['boot'] = {m: {'arm_point': ba[m][0], 'base_point': bb[m][0], 'delta_point': ba[m][0] - bb[m][0],
                       'delta_reps': (ba[m][1] - bb[m][1]).tolist()} for m in MS}
    res['per_seed'] = {str(s): {m: float(T.agg({kk: [d['rd']['R1'][m] for d in v] for kk, v in D.items() if kk[0] == s})) for m in MS + ('AUROC', 'AP', 'top3vid')}
                       for s in SEEDS}
    res['point'] = {arm: {rd: {m: float(T.agg({kk: [d['rd'][rd][m] for d in v] for kk, v in DD.items()}))
                               for m in MS + ('AUROC', 'AP', 'top3vid', 'achieved_rate', 'target_rate')} for rd in ('R0', 'R1')}
                    for arm, DD in ((ARM, D), (BASE, DB))}
    res['same_halves_as_baseline'] = bool(same_dirs)
    log(f'{dom}: paired bootstrap ({time.time() - t0:.0f}s); ' + ', '.join(
        f'd {m} {res["boot"][m]["delta_point"]:+.4f} {T.ci(res["boot"][m]["delta_reps"])}' for m in MS))
    (OUT / f'{dom}_r1.json').write_text(json.dumps(res, default=float))


# ---------------------------------------------------------------------------------------------- report
def health(dom):
    out = []
    for k in keys():
        f = OUT / 'train' / f'{dom}_{k}.json'
        if f.exists():
            r = json.loads(f.read_text())
            out.append(f"{k}: eval FVE {r['eval_fve']:.4f}, L0 {r['eval_l0']:.2f}, dead {r['dead_at_end_train']}, never-fire {r['never_fire_on_eval_frac']:.4f}, "
                       f"|c|/|x| {r['cfg'].get('c_over_x_median')}, {r['steps_per_s']:.2f} steps/s on {r.get('gpus')}")
    return out


def cmd_report(a):
    J = {d: json.loads((OUT / f'{d}_r1.json').read_text()) for d in DOMS if (OUT / f'{d}_r1.json').exists()}
    L = ['# ECI v2.16: VPk16 (PREDk16 + V motion input) vs PREDk16 on the public benchmarks', '',
         'Pre-registration: scripts/eci/v2/v216_bench_prereg.md. delta = mean over 3 VPk16 seeds - mean over 3 PREDk16 seeds (each seed = '
         'mean over behaviours of the mean over directions), R1 readout (centred 5-frame mean, v2.12t), neuron budget 512; 95% CI = paired '
         'video bootstrap (1,000 replicates, the v2.12t draws, same counts for both arms).', '']
    summ = {'benchmarks': list(J)}
    if len(J) < 3:
        L += [f'**INCOMPLETE**: r1 results for {list(J)} only.', '']
    L += ['## Primary: R1 deltas VPk16 - PREDk16 [95% CI]', '', '| benchmark | d event F1 | d VA2_excess | d VA2 | VPk16 event F1 / PREDk16 | VPk16 VA2_excess / PREDk16 |',
          '|---|---|---|---|---|---|']
    for d, r in J.items():
        b = r['boot']
        L.append(f'| {NAMES[d]} | ' + ' | '.join(f'{b[m]["delta_point"]:+.4f} [{T.ci(b[m]["delta_reps"])[0]:+.4f}, {T.ci(b[m]["delta_reps"])[1]:+.4f}]' for m in MS)
                 + f' | {b["F1"]["arm_point"]:.4f} / {b["F1"]["base_point"]:.4f} | {b["VA2_excess"]["arm_point"]:.4f} / {b["VA2_excess"]["base_point"]:.4f} |')
    if len(J) == 3:
        be = {}
        for m in MS:
            pt = float(np.mean([J[d]['boot'][m]['delta_point'] for d in DOMS]))
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                reps = np.mean([np.array(J[d]['boot'][m]['delta_reps'], float) for d in DOMS], axis=0)
            be[m] = {'point': pt, 'ci': T.ci(reps)}
        L.append('| **benchmark-equal mean** | ' + ' | '.join(f'**{be[m]["point"]:+.4f} [{be[m]["ci"][0]:+.4f}, {be[m]["ci"][1]:+.4f}]**' for m in MS) + ' | | |')
        lo_f, lo_v = be['F1']['ci'][0], be['VA2_excess']['ci'][0]
        verdict = 'HELPS' if lo_f > 0 and lo_v > 0 else 'NON-INFERIOR' if lo_f > MARGIN and lo_v > MARGIN else 'WORSE / NOT SHOWN NON-INFERIOR'
        summ.update(benchmark_equal=be, verdict=verdict)
        L += ['', f'**Verdict (pre-registered): {verdict}** - CI lower bounds: event F1 {lo_f:+.4f}, VA2_excess {lo_v:+.4f} '
              f'(HELPS needs both > 0; NON-INFERIOR needs both > {MARGIN}).']
    L += ['', '## Secondary (reported, not in the rule): point values, R0 = raw code (the v2.12 metrics), R1 = centred mean5', '',
          '| benchmark | readout | arm | AUROC | AP | top3/video | event F1 | VA2 | VA2_excess | achieved/target rate |', '|---|---|---|---|---|---|---|---|---|---|']
    for d, r in J.items():
        for rd in ('R0', 'R1'):
            for arm in (BASE, ARM):
                q = r['point'][arm][rd]
                L.append(f'| {NAMES[d]} | {rd} | {arm} | {q["AUROC"]:.4f} | {q["AP"]:.4f} | {q["top3vid"]:.4f} | {q["F1"]:.4f} | {q["VA2"]:.4f} | '
                         f'{q["VA2_excess"]:.4f} | {q["achieved_rate"]:.4f}/{q["target_rate"]:.4f} |')
    L += ['', '## VPk16 per seed (R1)', '', '| benchmark | seed | event F1 | VA2_excess | AUROC | AP | top3/video |', '|---|---|---|---|---|---|---|']
    for d, r in J.items():
        for s, q in r['per_seed'].items():
            L.append(f'| {NAMES[d]} | {s} | {q["F1"]:.4f} | {q["VA2_excess"]:.4f} | {q["AUROC"]:.4f} | {q["AP"]:.4f} | {q["top3vid"]:.4f} |')
    L += ['', '## Checks and training health', '']
    for d, r in J.items():
        t2 = OUT / 'bench' / f'{d}_T2_codes.json'
        L.append(f'- {NAMES[d]}: T2 codes {json.loads(t2.read_text()) if t2.exists() else "missing"}; T3 R0 reproduction '
                 f'{"PASS" if not r["T3_repro_bad"] else "FAIL"}; baseline R1 points reproduced {r["T3_baseline_point"]}; same halves as baseline: {r["same_halves_as_baseline"]}')
        L += [f'  - {h}' for h in health(d)]
    t1 = OUT / 'train' / 'mab_T1_mine.json'
    if t1.exists():
        L.append(f'- T1 (loader + V switch, MABe22 101 steps): {json.loads(t1.read_text()).get("identity")}')
    (OUT / 'tables.md').write_text('\n'.join(L) + '\n')
    (OUT / 'summary.json').write_text(json.dumps(summ, indent=1, default=float))
    print('\n'.join(L))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('step', choices=('codes', 'score', 'r1', 'report'))
    p.add_argument('--dom', default='cal', choices=DOMS)
    p.add_argument('--key', default='')
    p.add_argument('--store_root', default='')
    a = p.parse_args()
    {'codes': cmd_codes, 'score': cmd_score, 'r1': cmd_r1, 'report': cmd_report}[a.step](a)


if __name__ == '__main__':
    main()
