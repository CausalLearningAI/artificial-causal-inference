"""
ECI v2.11 unit tests of the iSAE components (v211_model.py) on toy problems with a KNOWN dictionary. CPU, a few minutes.
Writes results/vision/eci_v2_11/tests.json; exits 1 if any test fails.
  T1 abs_batch_topk == brute force (n*k largest |pre| over the batch, signs kept)
  T2 aRIP loss: (a) orthonormal dictionary -> ~0; (b) random unit dictionary: the Gaussian estimator == exact
     mean tr(G_S^2)/|S| - 1 on the same supports (Monte Carlo tolerance); (c) gradient steps on the loss alone lower the
     exact value on the observed supports
  T3 base variant == SAE27 forward / backward bit for bit (same init, same batch)
  T4 split readout: SplitView == the plain 2m-latent MatryoshkaBatchTopKSAE (to_plain_split) exactly; reconstruction from the
     split codes == signed reconstruction; calibrate_signed gives mean L0 = k on the calibration tokens
  T5 multistep encoder (isaeme) = iterative hard thresholding when W_enc = D^T / L, F = D D^T / L: on x = z D (known D,
     4-sparse signed z) the support recovery improves with the number of steps and is near perfect at 50 steps
  T6 native save / load round trip (codes identical)
  T7 end-to-end toy training (d 64, true dictionary 128 atoms, 4-sparse SIGNED coefficients, 128 learned latents, prefixes
     32/64/128): recovery of the true atoms (mean over true atoms of the best |cosine|) and the cross-seed paper DCS, for
     base / isae / isaeme, 2 seeds each; isae must recover more of the true atoms than base (base needs two atoms per
     signed concept). Reported, with the assertion only on isae > base recovery.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v211_model as MD  # noqa: E402
import v27_train as T7  # noqa: E402

OUT = Path(__file__).resolve().parents[3] / 'results/vision/eci_v2_11'
R = {}
FAIL = []


def check(name, ok, **info):
    R[name] = {'pass': bool(ok), **info}
    print(time.strftime('%H:%M:%S'), name, 'PASS' if ok else 'FAIL', json.dumps(info, default=float)[:600], flush=True)
    if not ok:
        FAIL.append(name)


def unit_rows(n, d, g):
    W = torch.randn(n, d, generator=g)
    return W / W.norm(dim=1, keepdim=True)


def t1():
    g = torch.Generator().manual_seed(1)
    pre = torch.randn(64, 50, generator=g)
    z, kept = MD.abs_batch_topk(pre, 3)
    flat = pre.flatten()
    o = flat.abs().argsort(descending=True)[:64 * 3]
    ref = torch.zeros_like(flat)
    ref[o] = flat[o]
    check('T1_abs_batch_topk', torch.equal(z.flatten(), ref) and int((z != 0).sum()) == 192 and torch.allclose(kept.sort().values, flat[o].abs().sort().values),
          nnz=int((z != 0).sum()), neg_kept=int((z < 0).sum()))


def exact_rip(pre, W, k):
    idx = pre.abs().topk(2 * k, dim=1).indices
    Ds = W[idx]
    G = Ds @ Ds.transpose(1, 2)
    return float(((G ** 2).sum((1, 2)) / (2 * k) - 1).mean())


def t2():
    g = torch.Generator().manual_seed(2)
    k = 4
    Q, _ = torch.linalg.qr(torch.randn(64, 64, generator=g))
    Wo = Q[:32]                                     # 32 orthonormal rows in R^64
    pre = torch.randn(20000, 32, generator=g)
    r_o = float(MD.rip_loss(pre, Wo, k, torch.Generator().manual_seed(0)))
    W = unit_rows(256, 64, g)
    pre = torch.randn(20000, 256, generator=g)
    est = float(MD.rip_loss(pre, W, k, torch.Generator().manual_seed(0)))
    ex = exact_rip(pre, W, k)
    Wp = W.clone().requires_grad_(True)
    opt = torch.optim.Adam([Wp], lr=1e-2)
    gg = torch.Generator().manual_seed(3)
    for _ in range(200):
        loss = MD.rip_loss(pre[:4096], Wp, k, gg)
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            Wp /= Wp.norm(dim=1, keepdim=True)
    ex2 = exact_rip(pre, Wp.detach(), k)
    check('T2_arip', abs(r_o) < 0.03 and abs(est - ex) < 0.05 * max(ex, 0.05) + 0.01 and ex2 < 0.9 * ex,
          orthonormal_estimate=r_o, random_estimate=est, random_exact=ex, exact_after_200_steps=ex2)


def toy_core(variant, m=128, d=64, prefixes=(32, 64, 128), k=4, seed=0, n_steps=MD.N_STEPS, rip=0.0):
    ISAE = MD.make_isae_class()
    return ISAE(variant=variant, rip_w_eff=rip, n_steps=n_steps, gen_seed=seed, target='next', lam=1.0, d_in=d, n_latents=m, prefixes=prefixes,
                k=k, seed=seed, dead_tokens=100_000)


def t3():
    SAE27 = T7.make_sae_class()
    a = toy_core('base', seed=5)
    b = SAE27(target='next', lam=1.0, d_in=64, n_latents=128, prefixes=(32, 64, 128), k=4, seed=5, dead_tokens=100_000)
    g = torch.Generator().manual_seed(4)
    x, x2 = torch.randn(512, 64, generator=g), torch.randn(512, 64, generator=g)
    w = torch.rand(512, generator=g) + 0.5
    la, ga = a.forward_train27(x, x2, w)
    lb, gb = b.forward_train27(x, x2, w)
    la.backward()
    lb.backward()
    same = torch.equal(la, lb) and all(torch.equal(p.grad, q.grad) for p, q in zip(a.parameters(), b.parameters()))
    check('T3_base_identity', same and ga == gb, loss=float(la))


def trained_like(variant, seed=6, n_steps=MD.N_STEPS):
    c = toy_core(variant, seed=seed, n_steps=n_steps)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        c.W_enc.add_(0.3 * torch.randn(c.W_enc.shape, generator=g))
        c.b_enc.copy_(0.1 * torch.randn(c.b_enc.shape, generator=g))
        c.b_dec.copy_(0.1 * torch.randn(c.b_dec.shape, generator=g))
        if variant == 'isaeme':
            c.init_F()
        c.threshold.fill_(0.8)
    return c.eval()


def t4():
    c = trained_like('isae')
    g = torch.Generator().manual_seed(7)
    x = torch.randn(4000, 64, generator=g)
    sv = MD.SplitView(c)
    p = MD.to_plain_split(c)
    zs, zp = sv.encode(x), p.encode(x, mode='threshold')
    z = c.encode_signed(x)
    rec_s = z @ c.W_dec + c.b_dec
    rec_p = zp @ p.W_dec + p.b_dec
    th, info = MD.calibrate_signed(c, x[:2000])
    l0 = MD.l0_fve(c, x[:2000], th)['l0']
    c2 = trained_like('isaeme')
    th2, info2 = MD.calibrate_signed(c2, x[:2000])
    l02 = MD.l0_fve(c2, x[:2000], th2)['l0']
    check('T4_split_readout', torch.equal(zs, zp) and float((rec_s - rec_p).abs().max()) < 1e-4 and abs(l0 - c.k) < 1e-9 and abs(l02 - c2.k) < 0.05,
          max_abs_split_vs_plain=float((zs - zp).abs().max()), max_abs_recon=float((rec_s - rec_p).abs().max()), neg_codes=int((z < 0).sum()),
          l0_isae=l0, l0_isaeme=l02, theta_isae=th, theta_isaeme=th2, isaeme_cal=info2.get('l0_at_theta'))


def iht_core(D, L, n_steps):
    m, d = D.shape
    c = toy_core('isaeme', m=m, d=d, prefixes=(m,), k=4, n_steps=n_steps)
    with torch.no_grad():
        c.W_dec.copy_(D)
        c.W_enc.copy_(D.T / L)
        c.b_enc.zero_()
        c.b_dec.zero_()
        c.F.copy_(D @ D.T / L)
    return c


def t5():
    g = torch.Generator().manual_seed(8)
    m, d, k, n = 256, 128, 4, 4000
    D = unit_rows(m, d, g)
    L = float(torch.linalg.eigvalsh(D @ D.T).max()) * 1.1
    z = torch.zeros(n, m)
    idx = torch.rand(n, m, generator=g).argsort(1)[:, :k]
    z.scatter_(1, idx, torch.randn(n, k, generator=g).sign() * (1 + torch.rand(n, k, generator=g)))
    x = z @ D
    rec, err = {}, {}
    for T in (1, 5, 50):
        c = iht_core(D, L, T)
        with torch.no_grad():
            _, zh, _ = c.encode_train(x)
        rec[T] = float(((zh != 0) & (z != 0)).sum() / (z != 0).sum())
        err[T] = float((zh - z).norm() / z.norm())
    check('T5_multistep_iht', rec[50] > rec[1] and rec[5] >= rec[1] and rec[50] > 0.95 and err[50] < err[5] < err[1],
          support_recovery_by_steps=rec, code_rel_l2_error_by_steps=err)


def t6(tmp):
    from src.eci.sae import TokenNorm
    c = trained_like('isaeme')
    norm = TokenNorm(64)
    MD.save_native(tmp, c, norm)
    c2, n2 = MD.load_native(tmp)
    x = torch.randn(1000, 64, generator=torch.Generator().manual_seed(9))
    check('T6_native_roundtrip', torch.equal(c.encode_signed(norm(x)), c2.encode_signed(n2(x))) and c2.variant == 'isaeme')


def dcs(A, B):
    from scipy.optimize import linear_sum_assignment
    C = (A @ B.T).abs().numpy()
    r, cc = linear_sum_assignment(-C)
    return float(C[r, cc].mean())


def t7():
    g = torch.Generator().manual_seed(10)
    d, K, k = 64, 128, 4
    Dt = unit_rows(K, d, g)

    def batch(n, gg):
        z = torch.zeros(n, K)
        idx = torch.rand(n, K, generator=gg).argsort(1)[:, :k]
        z.scatter_(1, idx, torch.randn(n, k, generator=gg))
        return z @ Dt + 0.01 * torch.randn(n, d, generator=gg)
    xv = batch(20000, torch.Generator().manual_seed(11))
    V = float((xv - xv.mean(0)).pow(2).sum(1).mean())
    res, dicts = {}, {}
    for var in ('base', 'isae', 'isaeme'):
        for s in (1, 2):
            torch.manual_seed(s)
            c = toy_core(var, seed=s, rip=MD.rip_weight(V, 3) if var != 'base' else 0.0)
            if var == 'isaeme':
                c.init_F()
            with torch.no_grad():
                c.b_dec.copy_(xv.mean(0))
                c.b_dec1.copy_(c.b_dec)
            opt = torch.optim.Adam(c.parameters(), lr=2e-3, betas=(0.9, 0.999))
            gg = torch.Generator().manual_seed(100 + s)
            for step in range(3000):
                x = batch(1024, gg)
                T7.train_step(c, opt, x, x, None, step, 3000, 2e-3, 100)
            W = c.W_dec.detach() / c.W_dec.detach().norm(dim=1, keepdim=True)
            dicts[(var, s)] = W
            res[f'{var}_s{s}'] = {'recovery_mean_best_abscos': float((Dt @ W.T).abs().max(1).values.mean()),
                                  'frac_true_atoms_abscos>0.9': float(((Dt @ W.T).abs().max(1).values > 0.9).float().mean()),
                                  'fve_last': float(1 - ((c.decode(c.encode_signed(xv, c.threshold) if var != 'base' else c.encode(xv)) - xv) ** 2).sum() / ((xv - xv.mean(0)) ** 2).sum())}
        res[f'{var}_dcs_s1_s2'] = dcs(dicts[(var, 1)], dicts[(var, 2)])
    rb = np.mean([res[f'base_s{s}']['recovery_mean_best_abscos'] for s in (1, 2)])
    ri = np.mean([res[f'isae_s{s}']['recovery_mean_best_abscos'] for s in (1, 2)])
    check('T7_toy_training', ri > rb + 0.05, mean_recovery_base=rb, mean_recovery_isae=ri, **res)


if __name__ == '__main__':
    import tempfile
    torch.set_num_threads(8)
    t1()
    t2()
    t3()
    t4()
    t5()
    with tempfile.TemporaryDirectory() as td:
        t6(Path(td) / 'x.pt')
    t7()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'tests.json').write_text(json.dumps({'fail': FAIL, 'tests': R}, indent=1, default=float))
    if FAIL:
        raise SystemExit(f'FAILED: {FAIL}')
    print('ALL TESTS PASS', flush=True)
