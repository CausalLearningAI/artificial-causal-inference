"""
ECI v2.12 unit tests (CPU, toy sizes) -> results/vision/eci_v2_12/tests.json
  T1 SAE212 with every switch off == v2.7 SAE27 (loss, logs, gradients, parameters after 3 steps) bit for bit
  T2 SAE212 extras path with the InfoNCE term measured only (lam_nce 0) == SAE27 bit for bit (checks the copied loss body)
  T3 PB: loss = SAE27 loss + Matryoshka x_{t-2} term (independent recomputation); W_decb gets gradient, stays unit-norm
  T4 InfoNCE == a per-row python loop; rows with an all-zero prefix code are not anchors; matched codes give a lower loss
  T5 readout pooling (mean / max, centred, truncated) == a naive loop, never crosses a video boundary
  T6 lag rows: centre_index rows at -2 / +2 are the same patch at frame t -/+ 2 (synthetic window)
  T7 (Amendment 1) video-level agreement VA on synthetic videos with a known answer: a neuron equal to the labels (+ noise
     below the rate-matched threshold) gives every Spearman = 1 and VA = 1, latency censored for an event-free video,
     duration drops it; the inverted neuron gives a clearly negative total-time Spearman (< -0.5; not -1, since
     rate matching makes it fire on random negative frames); < 8 held-out videos gives VA = nan
  T8 (Amendment 2) threshold-0 case: a neuron non-zero on fewer selection frames than the prevalence gets threshold 0,
     code-0 frames off, achieved rate < target reported, same on-frames as Amendment 1; doubly-censored latency: videos with
     no event on either side are dropped (latency n = videos with an event on either side, Spearman = a direct computation
     on those videos); VA_excess of a label-copy neuron among random sparse neurons = VA2 - null mean, null mean near 0;
     partial Spearman removes a shared covariate (raw > 0.8, partial ~ 0) and keeps a direct relation (= 1)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v212_train as T12  # noqa: E402
import v212_bench as B12  # noqa: E402

T7, TR = T12.T7, T12.TR
KW = dict(d_in=64, n_latents=1024, prefixes=(128, 256, 512, 1024), k=8, seed=5)


def pair(**opt):
    S27, S12 = T7.make_sae_class(), T12.make_sae_class()
    a = S27(target='next', lam=1.0, **KW)
    b = S12(**opt, **KW)
    sd = {k: v for k, v in b.state_dict().items() if k in a.state_dict()}
    assert set(sd) == set(a.state_dict())
    for k in sd:
        assert torch.equal(sd[k], a.state_dict()[k]), k
    return a, b


def data(n=512, s=0):
    g = torch.Generator().manual_seed(s)
    x = torch.randn(n, 64, generator=g)
    return x, x + 0.3 * torch.randn(n, 64, generator=g), x - 0.3 * torch.randn(n, 64, generator=g), (torch.rand(n, generator=g) < 0.1)


def run(sae, f27, steps=3):
    opt = torch.optim.Adam(sae.parameters(), lr=1e-3)
    logs = []
    for i in range(steps):
        x, x2, xb, c = data(s=i)
        w = torch.where(c, torch.tensor(5.0), torch.tensor(1.0))
        lg = T7.train_step(sae, opt, x, x2, w, i, 100, 1e-3, 2) if f27 else T12.train_step(sae, opt, x, x2, xb, w, i, 100, 1e-3, 2)
        logs.append({k: lg[k] for k in ('loss', 'L0', 'L1', 'aux', 'n_dead', 'fve', 'l0')})
    return logs, {k: v.clone() for k, v in sae.state_dict().items()}


def same(a, b):
    la, sa = run(a, True)
    lb, sb = run(b, False)
    return la == lb and all(torch.equal(sa[k], sb[k]) for k in sa)


def t3():
    a, b = pair(back=1.0)
    x, x2, xb, c = data()
    w = torch.where(c, torch.tensor(5.0), torch.tensor(1.0))
    la, _ = a.forward_train27(x, x2, w)
    lb, lg = b.forward_train212(x, x2, xb, w)
    recon, ref, s = b.b_decb.expand_as(xb), 0.0, 0
    z, _ = b.batch_topk(b.pre_acts(x))
    for m in b.prefixes:
        recon = recon + z[:, s:m] @ b.W_decb[s:m]
        ref = ref + ((recon - xb).pow(2).sum(1) * w).mean()
        s = m
    ok1 = torch.allclose(lb, la + ref, rtol=1e-5) and abs(lg['Lb'] - float(ref)) < 1e-3 * float(ref)
    opt = torch.optim.Adam(b.parameters(), lr=1e-3)
    T12.train_step(b, opt, x, x2, xb, w, 0, 100, 1e-3, 2)
    ok2 = torch.allclose(b.W_decb.norm(dim=1), torch.ones(1024), atol=1e-5) and not torch.equal(b.W_decb, a.W_dec1)
    return ok1 and ok2, {'loss_pb': float(lb), 'loss_27_plus_ref': float(la + ref)}


def t4():
    S12 = T12.make_sae_class()
    m = S12(share=0.1, **KW)
    g = torch.Generator().manual_seed(1)
    z = torch.relu(torch.randn(64, 1024, generator=g))
    z2 = torch.relu(z + 0.5 * torch.randn(64, 1024, generator=g))
    z[3, :T12.NCE_M] = 0
    z2[7, :T12.NCE_M] = 0
    got, okf = m.nce(z, z2)
    a = torch.nn.functional.normalize(z[:, :T12.NCE_M], dim=1, eps=1e-8)
    b = torch.nn.functional.normalize(z2[:, :T12.NCE_M], dim=1, eps=1e-8)
    ls = []
    for i in range(64):
        if i in (3, 7):
            continue
        r = (a[i] @ b.T) / T12.TAU
        c = (b[i] @ a.T) / T12.TAU
        ls.append(0.5 * (torch.logsumexp(r, 0) - r[i] + torch.logsumexp(c, 0) - c[i]))
    ref = torch.stack(ls).mean()
    rnd, _ = m.nce(z, torch.relu(torch.randn(64, 1024, generator=g)))
    return bool(torch.allclose(got, ref, rtol=1e-5)) and abs(okf - 62 / 64) < 1e-9 and float(got) < float(rnd), \
        {'nce': float(got), 'ref': float(ref), 'nce_random_partner': float(rnd), 'ok_frac': okf}


def t5():
    rng = np.random.default_rng(0)
    X = rng.random((50, 7)).astype(np.float32)
    starts = np.array([0, 12, 13, 50])
    ok = True
    for tag in ('none',) + B12.POOLS:
        Y = B12.pool(X, starts, tag)
        if tag == 'none':
            ok &= Y is X
            continue
        w = int(tag[4:]) if tag.startswith('mean') else int(tag[3:])
        f = np.mean if tag.startswith('mean') else np.max
        for a0, a1 in zip(starts[:-1], starts[1:]):
            for i in range(a0, a1):
                lo, hi = max(a0, i - w // 2), min(a1, i + w // 2 + 1)
                ok &= bool(np.allclose(Y[i], f(X[lo:hi], 0), rtol=1e-6, atol=1e-7))
    return ok, {'pools': list(B12.POOLS)}


def t6():
    rng = np.random.default_rng(3)
    fi, pos = [], []
    for f in range(10):
        p = np.sort(rng.choice(200, 40, replace=False))
        p = np.union1d(p, np.arange(20))  # positions 0-19 present in every frame
        fi += [f] * len(p)
        pos += list(p)
    fi, pos = np.array(fi), np.array(pos, np.int64)
    flag = ((pos < 20) & (fi >= 0)).astype(np.uint8)
    W = {'fi': fi, 'pos': pos, 'flag': flag, 'i0': 3, 'i1': 7, 'tok': np.arange(len(fi))[:, None].astype(np.float16)}
    I = TR.centre_index(W, 10)
    ok = all(bool((fi[I[s]] == fi[I['c']] + s).all() and (pos[I[s]] == pos[I['c']]).all()) for s in (-TR.L, TR.L))
    return ok and len(I['c']) == 4 * 20, {'centre_rows': int(len(I['c']))}


def t7():
    rng = np.random.default_rng(7)
    ys, vc = [], []
    for v in range(20):  # video v: (v % 10) bouts of length 1 + v % 10, first bout later for fewer bouts, 300 frames
        y = np.zeros(300, bool)
        nb = v % 10
        for j in range(nb):
            a0 = 200 - 15 * nb + 20 * j
            y[a0:a0 + 1 + nb] = True
        ys.append(y)
        vc.append(np.full(300, v))
    y, vc = np.concatenate(ys), np.concatenate(vc)
    sel, held = np.flatnonzero(vc < 10), np.flatnonzero(vc >= 10)
    c = y + 0.1 * rng.random(len(y))
    r = B12.va_direction(c, y, vc, sel, held)
    ok1 = all(abs(r[k] - 1) < 1e-12 for k in B12.SUMM) and abs(r['VA'] - 1) < 1e-12 and r['n_videos'] == 10 and r['n_duration'] == 9
    inv = B12.va_direction(1.0 - y + 0.1 * rng.random(len(y)), y, vc, sel, held)
    ok2 = inv['total_time'] < -0.5  # rate-matched anti-neuron fires on random negative frames: clearly negative, not exactly -1
    few = B12.va_direction(c, y, vc, sel, np.flatnonzero(vc >= 15))
    ok3 = np.isnan(few['VA']) and few['n_videos'] == 5
    s0 = B12.video_summary(np.zeros(300, bool))
    ok4 = s0[0] == 0 and s0[1] == 0 and s0[2] == 300 / B12.FPS and np.isnan(s0[3])
    s1 = B12.video_summary(np.r_[np.zeros(10, bool), np.ones(5, bool), np.zeros(5, bool), np.ones(10, bool)])
    ok5 = s1 == (0.5, 2 / (30 / B12.FPS / 60), 10 / B12.FPS, 7.5 / B12.FPS)
    return ok1 and ok2 and ok3 and ok4 and ok5, {'perfect': {k: r[k] for k in B12.SUMM + ('VA', 'n_videos', 'n_duration')},
                                                 'inverted_total_time': inv['total_time'], 'few_videos_VA': few['VA'],
                                                 'checks': [bool(x) for x in (ok1, ok2, ok3, ok4, ok5)]}


def t8():
    from scipy.stats import spearmanr
    rng = np.random.default_rng(8)
    ys, vc = [], []
    for v in range(24):  # odd videos: no human event; lengths differ (100-330 frames)
        n = 100 + 10 * v
        y = np.zeros(n, bool)
        if v % 2 == 0:
            y[n // 3: n // 3 + 3 + v // 2] = True
        ys.append(y)
        vc.append(np.full(n, v))
    y, vc = np.concatenate(ys), np.concatenate(vc)
    sel, held = np.flatnonzero(vc < 12), np.flatnonzero(vc >= 12)
    nfg = rng.integers(50, 150, len(y)).astype(float)
    Hd = B12.Held(y, vc, sel, held, nfg)
    # threshold-0 case: neuron non-zero only on half of the positive frames
    c0 = np.where(y & (rng.random(len(y)) < 0.5), 1.0, 0.0)
    r0 = B12.va2_direction(c0, Hd)
    a1 = B12.va_direction(c0, y, vc, sel, held)
    ok1 = r0['threshold'] == 0 and a1['threshold'] == 0 and r0['achieved_rate'] < r0['target_rate'] and r0['achieved_rate'] == float((c0[sel] > 0).mean())
    # doubly-censored latency: label-copy neuron; odd held videos have no event on either side -> dropped
    c1 = y + 0.1 * rng.random(len(y))
    r1 = B12.va2_direction(c1, Hd)
    ev = np.array([y[g].any() for g in Hd.groups])
    lat_h = np.array([B12.video_summary(y[g])[2] for g in Hd.groups])
    lat_n = np.array([B12.video_summary((c1 > r1['threshold'])[g])[2] for g in Hd.groups])
    ok2 = r1['n_latency_s'] == int(ev.sum()) == 6 and r1['n_latency_s'] < len(Hd.groups)
    ok2 = ok2 and (np.isnan(r1['latency_s']) or abs(r1['latency_s'] - spearmanr(lat_n[ev], lat_h[ev])[0]) < 1e-12)
    # VA_excess: column 0 = label copy, 60 random sparse columns
    raw = np.column_stack([c1] + [(rng.random(len(y)) < 0.05) * rng.random(len(y)) for _ in range(60)])
    E = pd.DataFrame({'obs': vc.astype(str), 'beh': y})
    H = {'s0': (vc >= 12).astype(np.int64)}  # direction h=0: select on vc < 12 (H == 0), measure on vc >= 12
    blk = B12.va2_block(raw, E, H, ['beh'], {'beh': [('s0', 0, 0, 0)]}, nfg, raw.shape[1])['beh']
    d = blk['per_dir'][0]
    ok3 = d['null_n'] > 0 and abs(d['VA2_excess'] - (d['VA2'] - d['null_VA2_mean'])) < 1e-12 and abs(d['null_VA2_mean']) < 0.3 and d['VA2'] > 0.9
    z = rng.random(40)
    pa = B12.partial_spearman(z + 0.01 * rng.random(40), z + 0.01 * rng.random(40), np.column_stack([z, rng.random(40)]))
    raw_sp = spearmanr(z + 0.01 * rng.random(40), z + 0.01 * rng.random(40))[0]
    w = rng.random(40)
    pb_ = B12.partial_spearman(w, w, np.column_stack([z, rng.random(40)]))
    ok4 = abs(pa) < 0.4 and raw_sp > 0.8 and abs(pb_ - 1) < 1e-9
    return ok1 and ok2 and ok3 and ok4, {'thr0': {k: r0[k] for k in ('threshold', 'target_rate', 'achieved_rate')},
                                         'latency_n': r1['n_latency_s'], 'held_videos': len(Hd.groups), 'latency_rho': r1['latency_s'],
                                         'VA2': d['VA2'], 'null_mean': d['null_VA2_mean'], 'VA2_excess': d['VA2_excess'],
                                         'partial_shared_cov': pa, 'raw_shared_cov': float(raw_sp), 'partial_direct': pb_,
                                         'checks': [bool(x) for x in (ok1, ok2, ok3, ok4)]}


def main():
    res = {}
    a, b = pair()
    res['T1 plain == SAE27'] = (same(a, b), {})
    a, b = pair(share=0.1)
    res['T2 extras path, nce measured only == SAE27'] = (same(a, b), {})
    res['T3 PB loss / decoder'] = t3()
    res['T4 InfoNCE'] = t4()
    res['T5 readout pooling'] = t5()
    res['T6 lag rows'] = t6()
    res['T7 video-level agreement VA'] = t7()
    res['T8 Amendment 2 VA2 / VA_excess / partial'] = t8()
    out = {k: {'pass': bool(v[0]), **v[1]} for k, v in res.items()}
    T12.OUT.mkdir(parents=True, exist_ok=True)
    (T12.OUT / 'tests.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    if not all(v['pass'] for v in out.values()):
        raise SystemExit('TESTS FAILED')


if __name__ == '__main__':
    main()
