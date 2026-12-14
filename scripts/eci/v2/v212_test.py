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
"""
import json
import sys
from pathlib import Path

import numpy as np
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
    out = {k: {'pass': bool(v[0]), **v[1]} for k, v in res.items()}
    T12.OUT.mkdir(parents=True, exist_ok=True)
    (T12.OUT / 'tests.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    if not all(v['pass'] for v in out.values()):
        raise SystemExit('TESTS FAILED')


if __name__ == '__main__':
    main()
