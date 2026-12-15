"""
ECI v2.12t unit tests (CPU, synthetic) -> results/vision/eci_v2_12t/tests.json
  T1 event matching == a brute-force greedy (human bouts in time order take the earliest unmatched compatible event);
     tolerance edges: a gap of exactly 0.5 s does not match, just under does
  T2 hysteresis == a python state machine + minimum-duration removal; never crosses a video boundary
  T3 EMA restarts at each video start (== a python loop); median5 == a truncated python median
  T4 R3 score: every hysteresis-on frame ranks above every off frame, ties inside broken by the raw code
  T5 va2_from == v212_bench.va2_direction (threshold, VA2) on synthetic videos; integer weights == duplicated videos;
     fast Spearman == scipy within 1e-12; R0 readout threshold == va2_direction threshold
  T6 bootstrap: boot_values with all-one counts == the point F1 / VA2 of the direction
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v212t as T  # noqa: E402
import v212_bench as VB  # noqa: E402

rng = np.random.default_rng(0)
R = {}


def brute(P, Hb, tol):
    used = [False] * len(P)
    tp = 0
    for sh, eh in Hb:
        for i, (sp, ep) in enumerate(P):
            if not used[i] and sp < eh + tol and ep > sh - tol:
                used[i] = True
                tp += 1
                break
    return tp, len(P) - tp, len(Hb) - tp


def t1():
    ok = True
    for _ in range(300):
        n = int(rng.integers(20, 200))
        a, b = rng.random(n) < rng.uniform(0.05, 0.5), rng.random(n) < rng.uniform(0.05, 0.5)
        pa, pb = T.runs(a), T.runs(b)
        ok &= T.match(*pa, *pb) == brute(list(zip(*pa)), list(zip(*pb)), T.TOL_FR)
    # edges at 5 fps: human [10, 12), predicted starting at 12 + 2.5 frames (= 0.5 s after the bout end) does not match
    e1 = T.match(np.array([14.5]), np.array([16]), np.array([10]), np.array([12])) == (0, 1, 1)
    e2 = T.match(np.array([14]), np.array([16]), np.array([10]), np.array([12])) == (1, 0, 0)
    e3 = T.match(np.array([2, 3]), np.array([3, 4]), np.array([2]), np.array([4])) == (1, 1, 0)  # one-to-one
    R['T1'] = bool(ok and e1 and e2 and e3)


def t2():
    ok = True
    for _ in range(100):
        x = rng.random(300)
        st = np.r_[0, np.sort(rng.choice(np.arange(1, 300), 4, replace=False)), 300].astype(np.int64)
        hi, lo, m = 0.7, 0.4, int(rng.integers(1, 4))
        ref = np.zeros(300, bool)
        for a0, a1 in zip(st[:-1], st[1:]):
            s = False
            for t in range(a0, a1):
                s = x[t] > lo if s else x[t] > hi
                ref[t] = s
            r0, r1 = T.runs(ref[a0:a1])
            for u, v in zip(r0, r1):
                if v - u < m:
                    ref[a0 + u:a0 + v] = False
        ok &= np.array_equal(T.hysteresis(x, st, hi, lo, m), ref)
    # boundary: on at the end of video 1 must not carry into video 2
    x = np.array([0.9, 0.5, 0.5, 0.5, 0.5])
    ok &= np.array_equal(T.hysteresis(x, np.array([0, 2, 5]), 0.7, 0.4, 1), [True, True, False, False, False])
    R['T2'] = bool(ok)


def t3():
    x = rng.random(50)
    st = np.array([0, 10, 30, 50])
    ref, med = np.empty(50), np.empty(50)
    for a0, a1 in zip(st[:-1], st[1:]):
        s = x[a0]
        for t in range(a0, a1):
            s = x[a0] if t == a0 else 0.7 * s + 0.3 * x[t]
            ref[t] = s
            med[t] = np.median(x[max(a0, t - 2):min(a1, t + 3)])
    R['T3'] = bool(np.allclose(T.ema(x, st, 0.7), ref, rtol=0, atol=1e-15) and np.array_equal(T.median5(x, st), med))


def t4():
    x = np.abs(rng.normal(size=400))
    x[rng.random(400) < 0.4] = 0
    st, valid, sel = np.array([0, 200, 400]), np.ones(400, bool), np.arange(200)
    s, on, th = T.readout(x, ('R3', 0.5, 2), st, valid, sel, 0.2)
    R['T4'] = bool(on.any() and (~on).any() and s[on].min() > s[~on].max() and np.all(np.argsort(s[on], kind='stable') == np.argsort(x[on], kind='stable')))


def synth():
    nv, L = 24, 300
    y = np.zeros(nv * L, bool)
    for v in range(nv):
        for _ in range(int(rng.integers(0, 5))):
            a = v * L + int(rng.integers(0, L - 20))
            y[a:a + int(rng.integers(3, 20))] = True
    vcode = np.repeat(np.arange(nv), L)
    c = np.where(y, rng.random(nv * L) + 0.5, rng.random(nv * L) * 0.8) * (rng.random(nv * L) > 0.3)
    sel, held = np.flatnonzero(vcode < 12), np.flatnonzero(vcode >= 12)
    return y, vcode, c, sel, held


def t5():
    y, vcode, c, sel, held = synth()
    Hd = VB.Held(y, vcode, sel, held, None)
    ref = VB.va2_direction(c, Hd)
    st = np.r_[np.arange(0, len(y), 300), len(y)]
    s, on, th = T.readout(c, ('R0',), st, np.ones(len(y), bool), sel, Hd.p)
    N = T.summaries(on, Hd.groups)
    v = T.va2_from(N, Hd.Hm)
    w = rng.integers(0, 3, len(N))
    dup = np.repeat(np.arange(len(N)), w)
    vw, vd = T.va2_from(N, Hd.Hm, w), T.va2_from(N[dup], Hd.Hm[dup])
    vf = T.va2_from(N, Hd.Hm, fast=True)
    R['T5'] = bool(th == ref['threshold'] and v == ref['VA2'] and np.isfinite(v) and vw == vd and abs(vf - v) < 1e-12)
    R['T5_values'] = {'VA2': v, 'ref': ref['VA2'], 'weighted': vw, 'duplicated': vd}


def t6():
    y, vcode, c, sel, held = synth()
    Hd = VB.Held(y, vcode, sel, held, None)
    on = c > 0.5
    C, N = T.event_counts(on, y, Hd.groups), T.summaries(on, Hd.groups)
    r = {'C': C.tolist(), 'N': N.tolist(), 'null_VA2_mean': 0.1}
    bv = T.boot_values(r, Hd.Hm, np.ones((2, len(N)), np.int64))
    R['T6'] = bool(np.all(bv['F1'] == T.f1(C)) and np.allclose(bv['VA2'], T.va2_from(N, Hd.Hm), atol=1e-12)
                   and np.allclose(bv['VA2_excess'], bv['VA2'] - 0.1))


if __name__ == '__main__':
    for f in (t1, t2, t3, t4, t5, t6):
        f()
    T.OUT.mkdir(parents=True, exist_ok=True)
    (T.OUT / 'tests.json').write_text(json.dumps(R, indent=1, default=float))
    print(json.dumps(R, default=float))
    bad = [k for k, v in R.items() if v is False]
    print('ALL PASS' if not bad else f'FAILED {bad}')
    sys.exit(1 if bad else 0)
