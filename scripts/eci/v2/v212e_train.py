"""
ECI v2.12e: lab training (mice / ants / frogs) of a v2.12 recipe from a SMALL staged part of the token store.

The training code is scripts/eci/v2/v212_train.cmd_train, called unchanged (imported), with three things patched from here:
  - the token store -> a local staged copy (v212_train.set_store, as the v2.12 staged jobs);
  - outputs -> eci_codes/v2_12e/<dom>/sae/<key>/ and results/vision/eci_v212e/train/ (never the v2.12 or older trees);
  - subsample mode only: the window list (v210_train.windows) -> a fixed subset of windows, and the plan (v210_train.plan)
    -> (the domain's own W_C and step count, N = M_t tokens of the subset, passes = ceil(steps x 4096 / N)), i.e. the
    v2.10 multi-pass mechanism of the small benchmarks.
Staging copies the domain manifest + every index.npz, and only the byte ranges of tok.f16 the run reads (sparse files of
the full size; Video.window reads one contiguous row range per window incl. its 2-frame margins), so the staged store
returns exactly the BeeGFS bytes for every window used.

Steps
  stage --dom D --root R --mode identity --max_steps S   windows of the first chunks of the full-store schedule that S
                                                         steps consume (identity runs vs an existing history)
  stage --dom D --root R --mode subsample --budget N     the first windows of the pass-0 window order (rng WIN_RNG, a
                                                         uniform random sample of all windows) until N M_t tokens
        -> R/<dom>/v2.1_m5/..., R/windows.json; check: 4 staged windows re-read from BeeGFS must be byte-identical
  train --dom D --arm A --seeds ... --root R [--subsample] [--max_steps S --ref HIST.json]
        --ref: every history step present in both (fields loss L0 L1 aux n_dead fve l0) must be equal, else exit 1
"""
import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path('/nfs/scistore19/locatgrp/rcadei/artificial-causal-inference')
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts/eci/v2'))
import v212_train as T12  # noqa: E402

T10, TR = T12.T10, T12.TR
SRC = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_tokens/v2_full')
VER = 'v2.1_m5'
BEE = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_12e')
OUT = REPO / 'results/vision/eci_v212e'
FIELDS = ('loss', 'L0', 'L1', 'aux', 'n_dead', 'fve', 'l0')
log = TR.log


def schedule_chunks(ws, passes):
    """= the chunk list of v212_train.cmd_train."""
    chunks = []
    for ps in range(passes):
        o = np.random.default_rng(TR.WIN_RNG + ps).permutation(len(ws))
        chunks += [[ws[i] for i in o[c0:c0 + TR.CW]] for c0 in range(0, len(o), TR.CW)]
    return chunks


def load_index(dom, vids, root):
    def one(v):
        z = np.load(root / dom / VER / 'videos' / v[0] / v[1] / 'index.npz')
        return (v[0], v[1]), (z['ptr'], np.r_[0, np.cumsum((z['flag'] & 1) > 0)])
    with ThreadPoolExecutor(16) as ex:
        return dict(ex.map(one, vids))


def m_tokens(ix, w):
    ser, obs, i0, i1, nf = w
    ptr, cf = ix[(ser, obs)]
    return int(cf[ptr[i1]] - cf[ptr[i0]])


def byte_range(ix, w):
    """= the rows v23_train.Vid.window reads: frames max(0, i0 - 2) .. min(T, i1 + 2) - 1."""
    ser, obs, i0, i1, nf = w
    ptr = ix[(ser, obs)][0]
    a0, a1 = max(0, i0 - 2), min(nf, i1 + 2)
    return int(ptr[a0]) * 2048, int(ptr[a1]) * 2048


def cmd_stage(a):
    dom, root = a.dom, Path(a.root)
    t0 = time.time()
    vd = root / dom / VER / 'videos'
    vd.mkdir(parents=True, exist_ok=True)
    (root / dom / VER / 'manifest.json').write_bytes((SRC / dom / VER / 'manifest.json').read_bytes())
    T12.set_store(str(root))
    vids = [(s, o) for s, o, _ in T10.videos(dom)]

    def cp_index(v):
        (vd / v[0] / v[1]).mkdir(parents=True, exist_ok=True)
        b = (SRC / dom / VER / 'videos' / v[0] / v[1] / 'index.npz').read_bytes()
        (vd / v[0] / v[1] / 'index.npz').write_bytes(b)
        return len(b)
    with ThreadPoolExecutor(16) as ex:
        nb = sum(ex.map(cp_index, vids))
    log(f'stage {dom}: {len(vids)} index files, {nb / 1e9:.2f} GB in {time.time() - t0:.0f}s')
    ix = load_index(dom, vids, root)
    ws = T10.windows(dom)
    WC, total, NM, passes = T10.plan(dom)
    if a.mode == 'identity':
        need, got, sel = a.max_steps * TR.BS, 0, []
        for ch in schedule_chunks(ws, passes):
            sel += ch
            got += sum(m_tokens(ix, w) for w in ch)
            if got >= need:
                break
    else:
        o = np.random.default_rng(TR.WIN_RNG).permutation(len(ws))
        got, sel = 0, []
        for i in o:
            sel.append(ws[i])
            got += m_tokens(ix, ws[i])
            if got >= a.budget:
                break
    rng = {}
    for w in sel:
        rng.setdefault((w[0], w[1]), []).append(byte_range(ix, w))
    merged = {}
    for v, rs in rng.items():
        rs.sort()
        m = [list(rs[0])]
        for lo, hi in rs[1:]:
            if lo <= m[-1][1]:
                m[-1][1] = max(m[-1][1], hi)
            else:
                m.append([lo, hi])
        merged[v] = m
    tot = sum(hi - lo for m in merged.values() for lo, hi in m)
    log(f'stage {dom} {a.mode}: {len(sel)} windows of {len(ws)}, {got:,} M_t tokens, {len(merged)} videos, {tot / 1e9:.1f} GB to copy')

    def cp_tok(item):
        (ser, obs), m = item
        s, d = SRC / dom / VER / 'videos' / ser / obs / 'tok.f16', vd / ser / obs / 'tok.f16'
        fs, fd = os.open(s, os.O_RDONLY), os.open(d, os.O_WRONLY | os.O_CREAT, 0o644)
        try:
            os.ftruncate(fd, os.fstat(fs).st_size)  # sparse: holes read as zeros, never used by the run
            buf = bytearray(16 << 20)
            for lo, hi in m:
                off = lo
                while off < hi:
                    n = os.preadv(fs, [memoryview(buf)[:min(len(buf), hi - off)]], off)
                    assert n > 0, f'short read {s} at {off}'
                    os.pwrite(fd, memoryview(buf)[:n], off)
                    off += n
        finally:
            os.close(fs)
            os.close(fd)
        return sum(hi - lo for lo, hi in m)
    t1 = time.time()
    done = 0
    with ThreadPoolExecutor(a.streams) as ex:
        for i, n in enumerate(ex.map(cp_tok, merged.items())):
            done += n
            if i % 50 == 0 or i == len(merged) - 1:
                log(f'  {i + 1}/{len(merged)} videos, {done / 1e9:.1f} GB, {done / 1e6 / (time.time() - t1):.1f} MB/s')
    T_store = {(s, o): nf for s, o, nf in T10.videos(dom)}
    rs = np.random.default_rng(0)
    bad = 0
    for j in rs.choice(len(sel), min(4, len(sel)), replace=False):  # staged == BeeGFS on 4 windows
        ser, obs, i0, i1, nf = sel[j]
        T12.set_store(str(root))
        A = TR.V23.Vid(dom, ser, obs).window(i0, i1)['tok']
        T12.set_store(str(SRC))
        B = TR.V23.Vid(dom, ser, obs).window(i0, i1)['tok']
        bad += int(not np.array_equal(A.view(np.uint16), B.view(np.uint16)))
        assert T_store[(ser, obs)] == nf
    rec = {'dom': dom, 'mode': a.mode, 'max_steps': a.max_steps, 'budget': a.budget, 'windows': [list(map(lambda x: x if isinstance(x, str) else int(x), w)) for w in sel],
           'n_windows': len(sel), 'n_windows_all': len(ws), 'M_tokens': got, 'videos': len(merged), 'bytes': tot,
           'copy_s': time.time() - t1, 'MB_per_s': tot / 1e6 / max(1e-9, time.time() - t1), 'streams': a.streams,
           'check_windows_bytes_equal_beegfs': f'{4 - bad}/4', 'plan_full_store': {'WC': WC, 'steps': total, 'N': NM, 'passes': passes}}
    (root / 'windows.json').write_text(json.dumps(rec))
    (OUT / 'stage').mkdir(parents=True, exist_ok=True)
    (OUT / 'stage' / f'{dom}_{a.mode}_{os.environ.get("SLURM_JOB_ID", "local")}.json').write_text(
        json.dumps({k: v for k, v in rec.items() if k != 'windows'}, indent=1))
    log(f'stage done: {json.dumps({k: v for k, v in rec.items() if k != "windows"})}')
    if bad:
        raise SystemExit('STAGED BYTES != BEEGFS')


def cmd_train(a):
    root = Path(a.root)
    T12.BEE, T12.OUT = BEE, OUT
    if a.subsample:
        rec = json.loads((root / 'windows.json').read_text())
        assert rec['mode'] == 'subsample' and rec['dom'] == a.dom
        sub = [tuple(w) for w in rec['windows']]
        WC, total, _, _ = T10.plan(a.dom)
        steps = a.steps or total
        N = int(rec['M_tokens'])
        passes = math.ceil(steps * TR.BS / N)
        T10.windows = lambda dom: list(sub)  # noqa: E731
        T10.plan = lambda dom: (WC, steps, N, passes)  # noqa: E731
        log(f'subsample: {len(sub)} windows, {N:,} M_t tokens, {steps:,} steps, {passes} passes, W_C {WC:.4f}')
    ns = argparse.Namespace(dom=a.dom, arm=a.arm, seeds=a.seeds, max_steps=a.max_steps, hist_every=a.hist_every,
                            tag=a.tag, idcheck=False, store_root=str(root))
    T12.cmd_train(ns)
    if a.ref:
        assert a.max_steps
        got = json.loads((OUT / 'train' / f'{a.dom}_{a.tag or a.arm + "_short"}.json').read_text())['history']
        ref = {h['step']: h for h in json.loads(Path(a.ref).read_text())['history']}
        res = {}
        for key, hist in got.items():
            g = {h['step']: h for h in hist}
            common = sorted(set(g) & set(ref))
            mis = [(s, f, g[s][f], ref[s][f]) for s in common for f in FIELDS if g[s][f] != ref[s][f]]
            res[key] = {'reference': a.ref, 'steps_compared': common, 'fields': FIELDS, 'mismatches': mis, 'pass': bool(common) and not mis}
        (OUT / 'train' / f'{a.dom}_{a.tag}_identity.json').write_text(json.dumps(res, indent=1, default=float))
        log(f'TRAINING IDENTITY: {json.dumps(res, default=float)}')
        if not all(r['pass'] for r in res.values()):
            raise SystemExit('TRAINING IDENTITY FAILED')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('step', choices=('stage', 'train'))
    p.add_argument('--dom', required=True, choices=('mice', 'ants', 'frogs'))
    p.add_argument('--root', required=True)
    p.add_argument('--mode', default='subsample', choices=('identity', 'subsample'))
    p.add_argument('--max_steps', type=int, default=0)
    p.add_argument('--budget', type=int, default=16_000_000)
    p.add_argument('--streams', type=int, default=16)
    p.add_argument('--arm', default='PREDk16', choices=tuple(T12.ARMS))
    p.add_argument('--seeds', default='3001,3002,3003')
    p.add_argument('--subsample', action='store_true')
    p.add_argument('--steps', type=int, default=0, help='subsample: step count (default: the domain schedule)')
    p.add_argument('--hist_every', type=int, default=5000)
    p.add_argument('--tag', default='')
    p.add_argument('--ref', default='')
    a = p.parse_args()
    {'stage': cmd_stage, 'train': cmd_train}[a.step](a)


if __name__ == '__main__':
    main()
