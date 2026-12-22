"""
ECI v2.25 training: CBAL (contact-balanced batching) and CTX (5x5 local spatial context + CBAL) on the stored DINOv3-L/16 +
mask v5 token store (pre-registration scripts/eci/v2/v225_prereg.md).

Arms (Matryoshka BatchTopK SAE, 4,096 latents, prefixes 128/256/512/2048/4096, k = 16, PRED target x_{t+2}):
  PREDk16  reference mode (= v2.12 / v2.16 plain path, for T1 bit-exact identity test)
  CBAL     input x_t (1024); stratified contact-balanced batches (p_batch = min(0.35, 30 * p_dom), unit loss weights w = 1)
  CTX      input [x_t, mean_nbr5x5(x_t)] (2048, TokenNorm.fit_blocks([1024, 1024])); D0 reconstructs 2048, D1 predicts x_{t+2}
           (1024, normalized by norm[:1024]) with lam = 2.0; same CBAL stratified batching (w = 1)

Host-memory chunking + per-seed GPU threads (= v216_train.py), safe for 11 GB RTX 2080 Ti and 48+ GB GPUs alike.
Steps:
  ctxcheck --dom D [--store_root R]               (CPU) T0: fast ctx_of_window == pure-Python loop on 20 windows
  train    --dom D --arm A [--seeds ...] [--store_root R] [--max_steps N --tag T [--ref JSON]]
"""
import argparse
import json
import math
import os
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v212_train as T12  # noqa: E402

T10, T7, TR, T6 = T12.T10, T12.T7, T12.TR, T12.T6
BEE = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_25')
OUT = T10.REPO / 'results/vision/eci_v225'
ARMS = ('PREDk16', 'CBAL', 'CTX')
FIELDS = ('loss', 'L0', 'L1', 'aux', 'n_dead', 'fve', 'l0')
P_BATCH_MAX = 0.35
MAX_OVERSAMPLE = 30.0
log = TR.log


def p_dom_of(dom):
    """label-free contact-proxy token fraction from the stored prep json."""
    if dom in ('mice', 'ants'):
        return float(json.loads((T7.OUT27 / f'{dom}_prep.json').read_text())['contact']['proxy_token_frac'])
    return float(json.loads((T10.OUT210 / 'prep' / f'{dom}_prep.json').read_text())['contact']['proxy_token_frac'])


def p_batch_of(dom):
    p = p_dom_of(dom)
    return min(P_BATCH_MAX, MAX_OVERSAMPLE * p) if p > 0 else 0.0


# ---------------------------------------------------------------------------------------------- 5x5 local spatial context
def ctx_frame(x_f, pos_f, G):
    """x_f: (m, 1024) float16/32 mask tokens of one frame, pos_f: (m,) int64 grid indices r*G+c.
    Returns ctx: (m, 1024) float16 mean of OTHER mask tokens within 5x5 Chebyshev window (1 <= max(|dr|,|dc|) <= 2);
    isolated tokens (0 neighbours) fall back to x_f."""
    m = len(pos_f)
    if m == 0:
        return np.empty((0, x_f.shape[1]), np.float16)
    xf = np.asarray(x_f, np.float32)
    if m == 1:
        return xf.astype(np.float16)
    r = (pos_f // G).astype(np.int32)
    c = (pos_f % G).astype(np.int32)
    dist = np.maximum(np.abs(r[:, None] - r[None, :]), np.abs(c[:, None] - c[None, :]))
    adj = ((dist >= 1) & (dist <= 2)).astype(np.float32)
    cnt = adj.sum(1)
    ctx = adj @ xf
    has = cnt > 0
    if has.any():
        ctx[has] /= cnt[has, None]
    if (~has).any():
        ctx[~has] = xf[~has]
    return ctx.astype(np.float16)


def ctx_of_window(W, I, G):
    """Compute [x_t, ctx_t] (float16, (n, 2048)) for every centre token I['c'] of window W."""
    c = I['c']
    if not len(c):
        return np.empty((0, 2048), np.float16)
    tok_c = W['tok'][c]
    fi = W['fi'][c]
    pos = W['pos'][c].astype(np.int64)
    ctx = np.empty_like(tok_c)
    # W['fi'][c] is grouped by frame in order; use unique spans for speed
    chg = np.flatnonzero(np.r_[True, fi[1:] != fi[:-1], True])
    for s0, s1 in zip(chg[:-1], chg[1:]):
        ctx[s0:s1] = ctx_frame(tok_c[s0:s1], pos[s0:s1], G)
    return np.concatenate([tok_c, ctx], axis=1)


def ctx_slow(W, I, G):
    """Pure-Python reference for T0 identity check."""
    c = I['c']
    tok_c = W['tok'][c].astype(np.float32)
    fi = W['fi'][c]
    pos = W['pos'][c].astype(np.int64)
    out = np.empty((len(c), 2048), np.float16)
    by_f = {}
    for k, f in enumerate(fi):
        by_f.setdefault(int(f), []).append(k)
    for f, ks in by_f.items():
        coords = [(int(pos[k]) // G, int(pos[k]) % G) for k in ks]
        for i, k in enumerate(ks):
            r0, c0 = coords[i]
            nbrs = [ks[j] for j, (r1, c1) in enumerate(coords) if j != i and max(abs(r1 - r0), abs(c1 - c0)) <= 2]
            avg = tok_c[nbrs].mean(0) if nbrs else tok_c[k]
            out[k, :1024] = tok_c[k].astype(np.float16)
            out[k, 1024:] = avg.astype(np.float16)
    return out


def load_ctx(st, w):
    """window -> numpy (feat_t [2048 fp16], x_{t+2} [1024 fp16], contact proxy [bool])."""
    ser, obs, i0, i1, nf = w
    W = st.video(ser, obs).window(i0, i1)
    I = TR.centre_index(W, nf)
    G = T7.grid_of(st.dom, ser, obs)
    feat = ctx_of_window(W, I, G)
    xp = W['tok'][I[TR.L]]
    cp = T7.proxy_of_window(W, I, G)
    return feat, xp, cp


def load_plain(st, w):
    x, xp, _, cp = T12.load(st, w, False)
    return x, xp, cp


def sample_feat(st, ws, n, seed, use_ctx):
    xs, tot = [], 0
    for i in np.random.default_rng(seed).permutation(len(ws)):
        x, _, _ = load_ctx(st, ws[i]) if use_ctx else load_plain(st, ws[i])
        if len(x):
            xs.append(x)
            tot += len(x)
            if tot >= n:
                break
    return np.concatenate(xs)[:n]


def cmd_ctxcheck(a):
    T12.set_store(a.store_root)
    dom = a.dom
    st = T10.store(dom)
    vids = T10.videos(dom)
    rng = np.random.default_rng(2250)
    max_diff, tot, n_iso, n_win = 0.0, 0, 0, 0
    for j, vi in enumerate(rng.choice(len(vids), min(20, len(vids)), replace=False)):
        ser, obs, nf = vids[vi]
        if nf - TR.L - 3 <= TR.L:
            continue
        i0 = TR.L if j < 2 else (nf - TR.L - 3 if j < 4 else int(rng.integers(TR.L, nf - TR.L - 3)))
        W = st.video(ser, obs).window(i0, i0 + 3)
        I = TR.centre_index(W, nf)
        if not len(I['c']):
            continue
        G = T7.grid_of(dom, ser, obs)
        got = ctx_of_window(W, I, G)
        ref = ctx_slow(W, I, G)
        diff = float(np.abs(got.astype(np.float32) - ref.astype(np.float32)).max())
        max_diff = max(max_diff, diff)
        n_iso += int(np.all(got[:, :1024] == got[:, 1024:], axis=1).sum())
        tot += len(got)
        n_win += 1
    res = {'dom': dom, 'windows': n_win, 'tokens': tot, 'isolated_tokens': n_iso, 'max_abs_diff': max_diff, 'pass': max_diff <= 1e-3}
    (OUT / 'train').mkdir(parents=True, exist_ok=True)
    (OUT / 'train' / f'{dom}_T0_ctxcheck.json').write_text(json.dumps(res, indent=1))
    log(f'T0 ctxcheck {dom}: {res}')
    if not res['pass']:
        raise SystemExit('T0 CTX CHECK FAILED')


# ---------------------------------------------------------------------------------------------- SAE225
def make_sae_class():
    import torch
    import torch.nn as nn
    from src.eci.sae import MatryoshkaBatchTopKSAE

    class SAE225(MatryoshkaBatchTopKSAE):
        """Matryoshka BatchTopK SAE with separate prediction decoder D1 (output dim d_pred, e.g. 1024 even when d_in=2048)."""

        def __init__(self, d_pred=1024, lam=1.0, **kw):
            super().__init__(**kw)
            self.d_pred, self.lam = int(d_pred), float(lam)
            if self.d_pred == self.d_in:
                w1 = self.W_dec.data.clone()
            else:
                w1 = self.W_dec.data[:, :self.d_pred].clone()
                w1 /= w1.norm(dim=1, keepdim=True).clamp_min(1e-8)
            self.W_dec1 = nn.Parameter(w1)
            self.b_dec1 = nn.Parameter(torch.zeros(self.d_pred))

        def mrecon(self, z, W, b, x, w=None):
            recon, losses, s = b.expand_as(x), [], 0
            for m in self.prefixes:
                recon = recon + z[:, s:m] @ W[s:m]
                e = (recon - x).pow(2).sum(1)
                losses.append((e * w).mean() if w is not None else e.mean())
                s = m
            return losses, recon

        def forward_train225(self, x, x2, w=None):
            pre = self.pre_acts(x)
            z, kept = self.batch_topk(pre)
            l0, x_hat = self.mrecon(z, self.W_dec, self.b_dec, x, w)
            l1, _ = self.mrecon(z, self.W_dec1, self.b_dec1, x2, w)
            L0, L1 = torch.stack(l0).sum(), torch.stack(l1).sum()
            loss = L0 + self.lam * L1
            with torch.no_grad():
                fired = (z > 0).any(0)
                self.tokens_since_fired += x.shape[0]
                self.tokens_since_fired[fired] = 0
                pos = kept[kept > 0]
                if pos.numel():
                    mn = pos.min()
                    if self.threshold < 0:
                        self.threshold.copy_(mn)
                    else:
                        self.threshold.mul_(1 - self.threshold_lr).add_(self.threshold_lr * mn)
            dead = self.tokens_since_fired >= self.dead_tokens
            n_dead = int(dead.sum())
            aux = torch.zeros((), device=x.device)
            if n_dead > 0:
                k_aux = min(self.k_aux, n_dead)
                resid = (x - x_hat).detach()
                pre_dead = torch.relu(pre[:, dead])
                v, i = pre_dead.topk(k_aux, dim=1)
                z_aux = torch.zeros_like(pre_dead).scatter_(1, i, v)
                aux = ((z_aux @ self.W_dec[dead]) - resid).pow(2).sum(1).mean()
                if torch.isfinite(aux):
                    loss = loss + self.aux_coef * aux
            var = (x - x.mean(0)).pow(2).sum(1).mean()
            e_last = (x_hat - x).pow(2).sum(1).mean()
            return loss, {'loss': float(loss), 'L0': float(L0), 'L1': float(L1), 'aux': float(aux), 'n_dead': n_dead,
                          'fve': float(1 - e_last.detach() / var), 'l0': float((z > 0).sum(1).float().mean())}

        @torch.no_grad()
        def post_step(self):
            self.normalize_decoder()
            self.W_dec1.data /= self.W_dec1.data.norm(dim=1, keepdim=True).clamp_min(1e-8)

        @torch.no_grad()
        def remove_parallel_grad(self):
            super().remove_parallel_grad()
            if self.W_dec1.grad is not None:
                W = self.W_dec1.data
                self.W_dec1.grad -= (self.W_dec1.grad * W).sum(1, keepdim=True) * W

    return SAE225


def train_step(sae, opt, x, x2, w, step, total, lr, warmup):
    import torch
    from src.eci.sae import _lr_at
    for pg in opt.param_groups:
        pg['lr'] = _lr_at(step, total, lr, warmup)
    loss, logs = sae.forward_train225(x, x2, w)
    if not math.isfinite(logs['loss']):
        raise RuntimeError(f'non-finite loss at step {step}: {logs}')
    opt.zero_grad(set_to_none=True)
    loss.backward()
    sae.remove_parallel_grad()
    torch.nn.utils.clip_grad_norm_(sae.parameters(), 1.0)
    opt.step()
    sae.post_step()
    return logs


def norm_x2(norm, pb):
    """Normalize 1024-d target x_{t+2} using the first 1024 dims of norm (handles scalar or vector scale)."""
    sc = norm.scale[:1024] if norm.scale.ndim == 1 else norm.scale
    return (pb.float() - norm.mean[:1024]) * sc


def make_balanced_batches(cg_np, nb, bs, p_batch, rng):
    """Return list of nb index arrays (each length bs) with fraction p_batch drawn uniformly from contact tokens
    (cycling shuffled permutations) and 1 - p_batch from non-contact tokens."""
    ic = np.flatnonzero(cg_np)
    inc = np.flatnonzero(~cg_np)
    if p_batch <= 0 or len(ic) == 0 or len(inc) == 0:
        p = rng.permutation(len(cg_np))
        return [p[b * bs:(b + 1) * bs] for b in range(nb)]
    nc = int(round(p_batch * bs))
    nnc = bs - nc

    def draw(pool, need):
        reps = (need // len(pool)) + 2
        chunks = [rng.permutation(pool) for _ in range(reps)]
        return np.concatenate(chunks)[:need]

    all_c = draw(ic, nb * nc)
    all_nc = draw(inc, nb * nnc)
    out = []
    for b in range(nb):
        ib = np.concatenate([all_c[b * nc:(b + 1) * nc], all_nc[b * nnc:(b + 1) * nnc]])
        out.append(ib)
    return out


def compare_hist(mine, ref_path):
    ref = json.loads(Path(ref_path).read_text())['history']
    (hm,), (hr,) = mine.values(), ref.values()
    r = {h['step']: h for h in hr}
    common = [h for h in hm if h['step'] in r]
    assert common, 'no common steps'
    return [(h['step'], f, h[f], r[h['step']][f]) for h in common for f in FIELDS if h[f] != r[h['step']][f]], len(common)


# ---------------------------------------------------------------------------------------------- train
def cmd_train(a):
    import torch
    from src.eci.sae import TokenNorm, geometric_median, save_checkpoint, MatryoshkaBatchTopKSAE
    from src.eci.sae_calibrate import calibrate_threshold, set_threshold, sparsity_stats
    import v20 as V
    T12.set_store(a.store_root)
    SAE225 = make_sae_class()
    dom, arm = a.dom, a.arm
    use_ctx = arm == 'CTX'
    use_cbal = arm in ('CBAL', 'CTX')
    d_in = 2048 if use_ctx else 1024
    blocks = [1024, 1024] if use_ctx else [1024]
    lam = 2.0 if use_ctx else 1.0
    load_fn = load_ctx if use_ctx else load_plain
    seeds = [int(s) for s in a.seeds.split(',')]
    ngpu = torch.cuda.device_count()
    devs = {s: torch.device(f'cuda:{i % ngpu}') for i, s in enumerate(seeds)}
    g0 = torch.device('cuda:0')
    WC, total, NM, passes = T10.plan(dom)
    p_batch = p_batch_of(dom) if use_cbal else 0.0
    steps = int(a.max_steps) if a.max_steps else total
    ws = T10.windows(dom)
    chunks = []
    for ps in range(passes):
        o = np.random.default_rng(TR.WIN_RNG + ps).permutation(len(ws))
        chunks += [[ws[i] for i in o[c0:c0 + TR.CW]] for c0 in range(0, len(o), TR.CW)]
    spec = V.R.spec()['sae']
    assert spec['k'] == 16
    lr, warmup = spec['lr'], 500
    nthr = int(os.environ.get('SLURM_CPUS_PER_TASK', 16))
    st = T10.store(dom)
    ex = ThreadPoolExecutor(max(4, nthr - 2 - len(seeds)))
    log(f'{dom} {arm}: d_in {d_in}, lam {lam}, cbal p_batch {p_batch:.4f} (p_dom {p_dom_of(dom):.4f}), WC {WC:.3f}, '
        f'steps {steps:,} (sched {total:,}), {passes} pass(es), {len(chunks)} chunks, seeds {seeds} on {[str(devs[s]) for s in seeds]}')

    def gather(fs):
        r = [f.result() for f in fs]
        r = [q for q in r if len(q[0])]
        return tuple(torch.from_numpy(np.concatenate([q[j] for q in r])) for j in (0, 1, 2))

    Xn, Pn, Cn = gather([ex.submit(load_fn, st, w) for w in chunks[0]])
    log(f'chunk 0: {len(Xn):,} tokens, shape {tuple(Xn.shape)}, contact-proxy frac {float(Cn.float().mean()):.4f}')
    pending = [ex.submit(load_fn, st, w) for w in chunks[1]] if len(chunks) > 1 else []
    torch.backends.cuda.matmul.allow_tf32 = True

    def new_sae(s):
        dv = devs[s]
        torch.manual_seed(s)
        g = np.random.default_rng(s)
        ii = torch.from_numpy(np.sort(g.choice(len(Xn), min(250_000, len(Xn)), replace=False)))
        init = Xn[ii].to(dv).float()
        norm = TokenNorm(d_in).to(dv).fit_blocks(init, blocks, seed=s)
        sae = SAE225(d_pred=1024, lam=lam, d_in=d_in, n_latents=4096, prefixes=T7.PREFIXES, k=16, seed=s).to(dv)
        with torch.no_grad():
            sae.b_dec.copy_(geometric_median(norm(init[:100_000])))
            sae.b_dec1.copy_(sae.b_dec[:1024])
        return sae, norm

    M = {}
    for s in seeds:
        with torch.cuda.device(devs[s]):
            sae, norm = new_sae(s)
        M[s] = {'sae': sae, 'norm': norm, 'opt': torch.optim.Adam(sae.parameters(), lr=lr, betas=(0.9, 0.999)), 'hist': []}
    gens_t1 = {s: torch.Generator(device=g0).manual_seed(s) for s in seeds}
    rngs_bal = {s: np.random.default_rng(s + 22500) for s in seeds}
    he = int(a.hist_every)
    t0 = time.time()

    def run_seed(s, batches, Xg, Pg, Cg, step0):
        dv, m = devs[s], M[s]
        sae, nm, opt = m['sae'], m['norm'], m['opt']
        with torch.cuda.device(dv):
            wc, one = torch.tensor(WC, device=dv), torch.tensor(1.0, device=dv)
            for b, ib in enumerate(batches):
                step = step0 + b
                xb, pb = Xg[ib].to(dv), Pg[ib].to(dv)
                if use_cbal:
                    w = None
                else:
                    cb = Cg[ib].to(dv)
                    w = torch.where(cb, wc, one)
                lg = train_step(sae, opt, nm(xb), norm_x2(nm, pb), w, step, total, lr, warmup)
                if step % he == 0 or step == steps - 1:
                    lg.update(step=step, elapsed_s=round(time.time() - t0, 1))
                    m['hist'].append(lg)

    tp = ThreadPoolExecutor(len(seeds))
    step, ci, carry, used = 0, 0, None, 0
    while step < steps:
        cur = [Xn, Pn, Cn]
        if carry is not None:
            cur = [torch.cat([q, c]) for q, c in zip(carry, cur)]
        del Xn, Pn, Cn
        n = (len(cur[0]) // TR.BS) * TR.BS
        last = ci == len(chunks) - 1
        carry = None if last else [c[n:].clone() for c in cur]
        Xg, Pg, Cg = [c[:n] for c in cur]
        del cur
        nb = min(n // TR.BS, steps - step)
        if use_cbal:
            cg_np = Cg.numpy()
            batches_by_s = {s: make_balanced_batches(cg_np, nb, TR.BS, p_batch, rngs_bal[s]) for s in seeds}
        else:
            batches_by_s = {}
            for s in seeds:
                p_ = torch.randperm(n, generator=gens_t1[s], device=g0).cpu()
                batches_by_s[s] = [p_[b * TR.BS:(b + 1) * TR.BS] for b in range(nb)]
        for f in [tp.submit(run_seed, s, batches_by_s[s], Xg, Pg, Cg, step) for s in seeds]:
            f.result()
        step += nb
        used += nb * TR.BS
        if ci % 10 == 0 or step >= steps or last:
            s0 = seeds[0]
            rate = step / max(time.time() - t0, 1e-6)
            log(f'step {step:,}/{steps:,} chunk {ci + 1}/{len(chunks)}: {rate:.2f} steps/s ({len(M)} SAEs), '
                f'last hist s{s0} {M[s0]["hist"][-1] if M[s0]["hist"] else None}, ETA {(steps - step) / rate / 60:.0f} min')
        del Xg, Pg, Cg, batches_by_s
        if step >= steps or last:
            break
        ci += 1
        Xn, Pn, Cn = gather(pending)
        pending = [ex.submit(load_fn, st, w) for w in chunks[ci + 1]] if ci + 1 < len(chunks) else []

    tt = time.time() - t0
    for f in pending:
        f.cancel()
    ex.shutdown(wait=False, cancel_futures=True)
    tp.shutdown()
    rec0 = {'node': socket.gethostname(), 'gpus': [torch.cuda.get_device_name(i) for i in range(ngpu)], 'arm': arm,
            'd_in': d_in, 'lam': lam, 'p_batch': p_batch, 'p_dom': p_dom_of(dom), 'steps_run': step, 'steps_schedule': total,
            'tokens_used_per_sae': used, 'passes': used / NM, 'passes_planned': passes, 'train_time_s': tt,
            'steps_per_s': step / tt, 'n_saes_in_job': len(M)}
    log(f'train loop done: {json.dumps(rec0)}')
    (OUT / 'train').mkdir(parents=True, exist_ok=True)
    if a.max_steps:
        out = {f'{arm}_s{s}': m['hist'] for s, m in M.items()}
        res = {'run': rec0, 'history': out}
        if a.ref:
            mis, nc = compare_hist(out, a.ref)
            res['identity'] = {'reference': a.ref, 'common_steps': nc, 'fields': FIELDS, 'mismatches': mis, 'pass': not mis}
            log(f'T1 IDENTITY vs {a.ref}: {"PASS" if not mis else "FAIL"} ({nc} common steps) {mis[:10]}')
        (OUT / 'train' / f'{dom}_{a.tag}.json').write_text(json.dumps(res, indent=1, default=float))
        if a.ref and res['identity']['mismatches']:
            raise SystemExit('T1 TRAINING IDENTITY FAILED')
        return

    # calibrate threshold & eval health on the TRUE unbalanced token distribution
    xc = torch.from_numpy(sample_feat(st, ws, TR.NCAL, 7, use_ctx))
    xe = torch.from_numpy(sample_feat(st, ws, TR.NCAL, 8, use_ctx))
    torch.backends.cuda.matmul.allow_tf32 = False
    for s, m in M.items():
        sae, norm, dv = m['sae'], m['norm'], devs[s]
        with torch.cuda.device(dv):
            sae.eval()
            th, _ = calibrate_threshold(sae, xc, norm=norm)
            set_threshold(sae, th)
            sst = sparsity_stats(sae, xe, th, norm=norm)
            fired = torch.zeros(sae.n_latents, dtype=torch.long, device=dv)
            with torch.no_grad():
                for b0 in range(0, len(xe), 65536):
                    fired += (sae.encode(norm(xe[b0:b0 + 65536].to(dv).float()), mode='threshold') > 0).sum(0)
        key = f'{arm}_s{s}'
        extra = ('W_dec1', 'b_dec1')
        plain = MatryoshkaBatchTopKSAE(d_in=d_in, n_latents=4096, prefixes=T7.PREFIXES, k=16, seed=s)
        plain.load_state_dict({kk: v for kk, v in sae.state_dict().items() if kk not in extra})
        cfg = {**spec, 'k': 16, 'W': 4096, 'd_in': d_in, 'prefixes': list(T7.PREFIXES), 'steps': total, 'arm': arm,
               'lam': lam, 'p_batch': p_batch, 'p_dom': p_dom_of(dom), 'input': '[x_t, mean_nbr5x5(x_t)]' if use_ctx else 'x_t',
               'dom': dom, 'train_videos': 'v210_bench.roles(dom)["train"]' if dom not in ('mice', 'ants') else 'all store videos'}
        rec = {'cfg': cfg, 'seed': s, 'key': key, **rec0, 'theta_star': float(th), 'eval_fve': float(sst['fve']),
               'eval_l0': float(sst['l0']), 'dead_at_end_train': int((sae.tokens_since_fired >= sae.dead_tokens).sum()),
               'never_fire_on_eval_frac': float((fired == 0).float().mean()), 'history': m['hist']}
        od = BEE / dom / 'sae' / key
        od.mkdir(parents=True, exist_ok=True)
        save_checkpoint(od / 'sae_theta.pt', plain, norm, extra={'config': 'eci_v2_25', 'cfg': cfg, 'seed': s, 'theta_star': float(th)})
        torch.save({kk: v.detach().cpu() for kk, v in sae.state_dict().items() if kk in extra}, od / 'decoders.pt')
        (od / 'train.json').write_text(json.dumps(rec, indent=1, default=float))
        (OUT / 'train' / f'{dom}_{key}.json').write_text(json.dumps(rec, indent=1, default=float))
        log(f'{dom} {key}: theta* {th:.4f} eval FVE {sst["fve"]:.5f} L0 {sst["l0"]:.2f} dead(train) {rec["dead_at_end_train"]} '
            f'never-fire(eval) {rec["never_fire_on_eval_frac"]:.4f}')
    log('ALL CHECKPOINTS SAVED')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('step', choices=('ctxcheck', 'train'))
    p.add_argument('--dom', required=True, choices=('cal', 'mab', 'crim', 'mice', 'ants', 'frogs'))
    p.add_argument('--arm', default='CBAL', choices=ARMS)
    p.add_argument('--seeds', default='3001,3002,3003')
    p.add_argument('--max_steps', type=int, default=0)
    p.add_argument('--hist_every', type=int, default=5000)
    p.add_argument('--tag', default='')
    p.add_argument('--ref', default='')
    p.add_argument('--orig', action='store_true')
    p.add_argument('--store_root', default='')
    a = p.parse_args()
    if a.step == 'ctxcheck':
        cmd_ctxcheck(a)
    elif a.orig:
        assert a.max_steps and a.tag
        T12.OUT, T12.BEE = OUT, BEE
        a.idcheck = False
        T12.cmd_train(a)
    else:
        cmd_train(a)


if __name__ == '__main__':
    main()
