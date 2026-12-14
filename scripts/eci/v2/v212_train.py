"""
ECI v2.12: temporal variants of PRED-contact (PREDk16) on the public benchmarks (pre-registration scripts/eci/v2/v212_prereg.md).
cmd_train = v210_train.cmd_train with ONLY these changes:
  (a) SAE class SAE212 = v2.7 SAE27 + two optional temporal terms (both off = SAE27.forward_train27, unchanged):
      back > 0  a third decoder (W_decb, b_decb) on the SAME code z_t reconstructs x_{t-2} (same patch);
                loss += back * Matryoshka prefix sum of its squared error, per-token weights w as the other terms.
      share > 0 T-SAE-style temporal contrastive term on the coarse prefix z[:, :NCE_M] (NCE_M = 512, Matryoshka levels 1-3):
                symmetric InfoNCE between the prefix codes of x_t and x_{t+2} (same patch = positive, the other 4,095 tokens of
                the batch = negatives), cosine / TAU (0.1); rows whose prefix code is all zero at t or t+2 are left out as
                anchors. Its weight lam_nce is label-free: during steps 400-499 (end of the 500-step warm-up) the term is only
                measured; at step 500 lam_nce = share * mean(L0 + L1) / mean(InfoNCE) over those 100 steps, fixed afterwards.
  (b) the chunk loader runs on the CPU (numpy gathers of the same rows) and the chunk is moved to the GPU once: x_{t-2} as a
      third tensor would not fit the GPU next to a GPU-side prefetch on CalMS21 (~4.7M tokens per chunk).
  (c) outputs under eci_codes/v2_12 and results/vision/eci_v2_12.
Arms: PREDk16 (all off), PB (back 1), TSr03 / TSr10 / TSr30 (share 0.03 / 0.1 / 0.3). Data, steps, W_C, init, LR schedule,
batches, threshold calibration and checkpoints = v2.10.
usage: train --dom D --arm A [--seeds 3001,3002,3003] [--max_steps N --idcheck]
  --idcheck (cal, PREDk16, seed 3001, 5,001 steps): history at steps 0 and 5,000 must equal the stored v2.10
            cal_PREDk16_s3001 history exactly, else exit 1.
"""
import argparse
import json
import math
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v210_train as T10  # noqa: E402

T7, TR, T6 = T10.T7, T10.TR, T10.T6
BEE = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_12')
OUT = T10.REPO / 'results/vision/eci_v2_12'
ARMS = {'PREDk16': {}, 'PB': {'back': 1.0}, 'TSr03': {'share': 0.03}, 'TSr10': {'share': 0.1}, 'TSr30': {'share': 0.3}}
SEEDS = (3001, 3002, 3003)
NCE_M, TAU, CAL0, CAL1 = 512, 0.1, 400, 500
log = TR.log


def set_store(root):
    """point every module that reads the token store (v21_train, v23_train, v25_train) at a staged copy; '' = unchanged."""
    if root:
        for m in ('v21_train', 'v23_train', 'v25_train'):  # modules imported later copy v21_train.STORE at import
            if m in sys.modules:
                sys.modules[m].STORE = Path(root)
        log(f'token store -> {root}')


def make_sae_class():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    SAE27 = T7.make_sae_class()

    class SAE212(SAE27):
        def __init__(self, back=0.0, share=0.0, **kw):
            super().__init__(target='next', lam=1.0, **kw)
            self.back, self.share, self.lam_nce = float(back), float(share), 0.0
            if self.back > 0:
                self.W_decb = nn.Parameter(self.W_dec.data.clone())
                self.b_decb = nn.Parameter(torch.zeros(self.d_in))

        @property
        def plain(self):
            return self.back == 0 and self.share == 0

        def nce(self, z, z2):
            a = F.normalize(z[:, :NCE_M], dim=1, eps=1e-8)
            b = F.normalize(z2[:, :NCE_M], dim=1, eps=1e-8)
            ok = (z[:, :NCE_M] > 0).any(1) & (z2[:, :NCE_M] > 0).any(1)
            lg = a @ b.T / TAU
            tg = torch.arange(len(a), device=a.device)
            l = 0.5 * (F.cross_entropy(lg, tg, reduction='none') + F.cross_entropy(lg.T, tg, reduction='none'))
            return l[ok].mean() if ok.any() else lg.sum() * 0, float(ok.float().mean())

        def forward_train212(self, x, x2, xb=None, w=None):
            if self.plain:
                return self.forward_train27(x, x2, w)
            pre = self.pre_acts(x)
            z, kept = self.batch_topk(pre)
            l0, x_hat = self.mrecon(z, self.W_dec, self.b_dec, x, w)
            l1, _ = self.mrecon(z, self.W_dec1, self.b_dec1, x2, w)
            L0, L1 = torch.stack(l0).sum(), torch.stack(l1).sum()
            loss = L0 + self.lam * L1
            lg = {}
            if self.back > 0:
                lb, _ = self.mrecon(z, self.W_decb, self.b_decb, xb, w)
                Lb = torch.stack(lb).sum()
                loss = loss + self.back * Lb
                lg['Lb'] = float(Lb)
            if self.share > 0:
                z2, _ = self.batch_topk(self.pre_acts(x2))
                if self.lam_nce > 0:
                    Ln, okf = self.nce(z, z2)
                    loss = loss + self.lam_nce * Ln
                else:
                    with torch.no_grad():
                        Ln, okf = self.nce(z, z2)
                lg.update(nce=float(Ln), nce_ok=okf, lam_nce=self.lam_nce)
            with torch.no_grad():  # = forward_train27 from here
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
                          'fve': float(1 - e_last.detach() / var), 'l0': float((z > 0).sum(1).float().mean()), **lg}

        @torch.no_grad()
        def post_step(self):
            super().post_step()
            if self.back > 0:
                self.W_decb.data /= self.W_decb.data.norm(dim=1, keepdim=True).clamp_min(1e-8)

        @torch.no_grad()
        def remove_parallel_grad(self):
            super().remove_parallel_grad()
            if self.back > 0 and self.W_decb.grad is not None:
                W = self.W_decb.data
                self.W_decb.grad -= (self.W_decb.grad * W).sum(1, keepdim=True) * W

    return SAE212


def train_step(sae, opt, x, x2, xb, w, step, total, lr, warmup):  # = v27_train.train_step with forward_train212
    import torch
    from src.eci.sae import _lr_at
    for pg in opt.param_groups:
        pg['lr'] = _lr_at(step, total, lr, warmup)
    loss, logs = sae.forward_train212(x, x2, xb, w)
    if not math.isfinite(logs['loss']):
        raise RuntimeError(f'non-finite loss at step {step}: {logs}')
    opt.zero_grad(set_to_none=True)
    loss.backward()
    sae.remove_parallel_grad()
    torch.nn.utils.clip_grad_norm_(sae.parameters(), 1.0)
    opt.step()
    sae.post_step()
    return logs


def load(st, w, back):
    """window -> numpy (x_t, x_{t+2}, x_{t-2} or None, contact proxy); rows = v27_train.Store.load_xpc."""
    ser, obs, i0, i1, nf = w
    W = st.video(ser, obs).window(i0, i1)
    I = TR.centre_index(W, nf)
    tok = W['tok']
    cp = T7.proxy_of_window(W, I, T7.grid_of(st.dom, ser, obs))
    return tok[I['c']], tok[I[TR.L]], (tok[I[-TR.L]] if back else None), cp


def cmd_train(a):
    import torch
    from concurrent.futures import ThreadPoolExecutor
    from src.eci.sae import TokenNorm, geometric_median, save_checkpoint, MatryoshkaBatchTopKSAE
    from src.eci.sae_calibrate import calibrate_threshold, set_threshold, sparsity_stats
    import v20 as V
    set_store(a.store_root)
    SAE212 = make_sae_class()
    dom, arm = a.dom, a.arm
    opt_arm = ARMS[arm]
    back = opt_arm.get('back', 0.0) > 0
    dev = torch.device('cuda')
    seeds = [int(s) for s in a.seeds.split(',')]
    WC, total, NM, passes = T10.plan(dom)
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
    ex = ThreadPoolExecutor(max(4, nthr - 2))
    log(f'{dom} {arm} {opt_arm}: steps {steps:,} (schedule {total:,}), {passes} pass(es), {len(chunks)} chunks, seeds {seeds}, WC {WC:.3f}')

    def gather(fs):
        r = [f.result() for f in fs]
        r = [q for q in r if len(q[0])]
        g = lambda j: torch.from_numpy(np.concatenate([q[j] for q in r])).to(dev)  # noqa: E731
        return g(0), g(1), (g(2) if back else None), g(3)
    pending = [ex.submit(load, st, w, back) for w in chunks[0]]
    Xn, Pn, Bn, Cn = gather(pending)
    log(f'chunk 0: {len(Xn):,} tokens; contact-proxy fraction {float(Cn.float().mean()):.4f}')
    pending = [ex.submit(load, st, w, back) for w in chunks[1]] if len(chunks) > 1 else []
    torch.backends.cuda.matmul.allow_tf32 = True

    def new_sae(s):  # = v210_train.new_sae with SAE212
        torch.manual_seed(s)
        g = np.random.default_rng(s)
        ii = torch.from_numpy(np.sort(g.choice(len(Xn), min(250_000, len(Xn)), replace=False))).to(dev)
        init = Xn[ii].float()
        norm = TokenNorm(1024).to(dev).fit_blocks(init, [1024], seed=s)
        sae = SAE212(**opt_arm, d_in=1024, n_latents=4096, prefixes=T7.PREFIXES, k=16, seed=s).to(dev)
        with torch.no_grad():
            sae.b_dec.copy_(geometric_median(norm(init[:100_000])))
            sae.b_dec1.copy_(sae.b_dec)
            if back:
                sae.b_decb.copy_(sae.b_dec)
        return sae, norm
    M = {}
    for s in seeds:
        sae, norm = new_sae(s)
        M[s] = {'sae': sae, 'norm': norm, 'opt': torch.optim.Adam(sae.parameters(), lr=lr, betas=(0.9, 0.999)), 'hist': [], 'cal': []}
    gens = {s: torch.Generator(device=dev).manual_seed(s) for s in seeds}
    step, ci, carry, used = 0, 0, None, 0
    t0 = time.time()
    tlog, slog, util = time.time(), 0, []
    he = int(a.hist_every)
    while step < steps:
        cur = [Xn, Pn, Bn, Cn]
        if carry is not None:
            cur = [None if c is None else torch.cat([q, c]) for q, c in zip(carry, cur)]
        del Xn, Pn, Bn, Cn
        n = (len(cur[0]) // TR.BS) * TR.BS
        last = ci == len(chunks) - 1
        carry = None if last else [None if c is None else c[n:].clone() for c in cur]
        Xg, Pg, Bg, Cg = [None if c is None else c[:n] for c in cur]
        del cur
        perms = {s: torch.randperm(n, generator=gens[s], device=dev) for s in seeds}
        for b in range(n // TR.BS):
            if step >= steps:
                break
            for s in seeds:
                ib = perms[s][b * TR.BS:(b + 1) * TR.BS]
                xb, pb, cb = Xg[ib], Pg[ib], Cg[ib]
                w = torch.where(cb, torch.tensor(WC, device=dev), torch.tensor(1.0, device=dev))
                m = M[s]
                nm, sae = m['norm'], m['sae']
                lg = train_step(sae, m['opt'], nm(xb), nm(pb), nm(Bg[ib]) if back else None, w, step, total, lr, warmup)
                if sae.share > 0 and CAL0 <= step < CAL1:  # label-free InfoNCE weight (end of warm-up)
                    m['cal'].append((lg['L0'] + lg['L1'], lg['nce']))
                    if step == CAL1 - 1:
                        c = np.array(m['cal'])
                        sae.lam_nce = float(sae.share * c[:, 0].mean() / c[:, 1].mean())
                        log(f's{s}: lam_nce = {sae.share} x {c[:, 0].mean():.2f} / {c[:, 1].mean():.4f} = {sae.lam_nce:.4f}')
                if step % he == 0 or step == steps - 1:
                    lg.update(step=step, elapsed_s=round(time.time() - t0, 1))
                    m['hist'].append(lg)
            used += TR.BS
            step += 1
            if step % 2000 == 0:
                u, mem = TR.V23.gpu_util()
                util.append(u)
                el = time.time() - tlog
                s0 = seeds[0]
                log(f'step {step:,}/{steps:,} chunk {ci + 1}/{len(chunks)}: {(step - slog) / el:.2f} steps/s ({len(M)} SAEs), GPU util {u}% mem {mem} MiB, '
                    f'last hist s{s0} {M[s0]["hist"][-1] if M[s0]["hist"] else None}, ETA {(steps - step) / ((step - slog) / el) / 60:.0f} min')
                tlog, slog = time.time(), step
        del Xg, Pg, Bg, Cg, perms
        if step >= steps or last:
            break
        ci += 1
        Xn, Pn, Bn, Cn = gather(pending)
        pending = [ex.submit(load, st, w, back) for w in chunks[ci + 1]] if ci + 1 < len(chunks) else []
    tt = time.time() - t0
    for f in pending:
        f.cancel()
    ex.shutdown(wait=False, cancel_futures=True)
    rec0 = {'node': socket.gethostname(), 'arm': arm, 'arm_opts': opt_arm, 'steps_run': step, 'steps_schedule': total,
            'tokens_used_per_sae': used, 'passes': used / NM, 'passes_planned': passes, 'train_time_s': tt, 'steps_per_s': step / tt,
            'n_saes_in_job': len(M), 'gpu_util_median': float(np.median(util)) if util else None, 'contact_w': WC}
    log(f'train loop done: {json.dumps(rec0)}')
    (OUT / 'train').mkdir(parents=True, exist_ok=True)
    if a.max_steps:
        out = {f'{arm}_s{s}': m['hist'] for s, m in M.items()}
        res = {'run': rec0, 'history': out}
        if a.idcheck:
            assert dom == 'cal' and arm == 'PREDk16' and seeds == [3001] and steps == 5001
            ref = {h['step']: h for h in json.loads((T10.OUT210 / 'train' / 'cal_PREDk16_s3001.json').read_text())['history']}
            got = {h['step']: h for h in out['PREDk16_s3001']}
            fl = ('loss', 'L0', 'L1', 'aux', 'n_dead', 'fve', 'l0')
            mis = [(s_, f_, got[s_][f_], ref[s_][f_]) for s_ in (0, 5000) for f_ in fl if got[s_][f_] != ref[s_][f_]]
            res['identity'] = {'reference': 'results/vision/eci_v2_10/train/cal_PREDk16_s3001.json', 'steps': [0, 5000], 'fields': fl,
                               'mismatches': mis, 'pass': not mis}
            log(f'IDENTITY vs v2.10 cal PREDk16_s3001: {"PASS" if not mis else "FAIL"} {mis}')
        (OUT / 'train' / f'{dom}_{a.tag or arm + "_short"}.json').write_text(json.dumps(res, indent=1, default=float))
        if a.idcheck and res['identity']['mismatches']:
            raise SystemExit('TRAINING IDENTITY FAILED')
        return
    xc = torch.from_numpy(T6.sample_x(st, ws, TR.NCAL, 7))
    xe = torch.from_numpy(T6.sample_x(st, ws, TR.NCAL, 8))
    for s, m in M.items():
        sae, norm = m['sae'], m['norm']
        sae.eval()
        torch.backends.cuda.matmul.allow_tf32 = False
        th, _ = calibrate_threshold(sae, xc, norm=norm)
        set_threshold(sae, th)
        sst = sparsity_stats(sae, xe, th, norm=norm)
        fired = torch.zeros(sae.n_latents, dtype=torch.long, device=dev)
        with torch.no_grad():
            for b0 in range(0, len(xe), 65536):
                fired += (sae.encode(norm(xe[b0:b0 + 65536].to(dev).float()), mode='threshold') > 0).sum(0)
        key = f'{arm}_s{s}'
        extra = ('W_dec1', 'b_dec1', 'W_decb', 'b_decb')
        plain = MatryoshkaBatchTopKSAE(d_in=1024, n_latents=4096, prefixes=T7.PREFIXES, k=16, seed=s)
        plain.load_state_dict({kk: v for kk, v in sae.state_dict().items() if kk not in extra})
        cfg = {**spec, 'k': 16, 'W': 4096, 'prefixes': list(T7.PREFIXES), 'steps': total, 'arm': arm, 'arm_opts': opt_arm,
               'lam_nce': sae.lam_nce, 'nce_prefix': NCE_M, 'tau': TAU, 'weights': f'contact proxy x {WC:.4f}', 'input': 'x_t',
               'dom': dom, 'train_videos': 'v210_bench.roles(dom)["train"]'}
        rec = {'cfg': cfg, 'seed': s, 'key': key, **rec0, 'theta_star': float(th), 'eval_fve': float(sst['fve']), 'eval_l0': float(sst['l0']),
               'dead_at_end_train': int((sae.tokens_since_fired >= sae.dead_tokens).sum()),
               'never_fire_on_eval_frac': float((fired == 0).float().mean()), 'history': m['hist']}
        od = BEE / dom / 'sae' / key
        od.mkdir(parents=True, exist_ok=True)
        save_checkpoint(od / 'sae_theta.pt', plain, norm, extra={'config': 'eci_v2_12', 'cfg': cfg, 'seed': s, 'theta_star': float(th)})
        torch.save({kk: v.detach().cpu() for kk, v in sae.state_dict().items() if kk in extra}, od / 'decoders.pt')
        (od / 'train.json').write_text(json.dumps(rec, indent=1, default=float))
        (OUT / 'train' / f'{dom}_{key}.json').write_text(json.dumps(rec, indent=1, default=float))
        log(f'{dom} {key}: theta* {th:.4f} eval FVE {sst["fve"]:.5f} L0 {sst["l0"]:.2f} dead(train) {rec["dead_at_end_train"]} '
            f'never-fire(eval) {rec["never_fire_on_eval_frac"]:.4f} lam_nce {sae.lam_nce:.4f}')
    log('ALL CHECKPOINTS SAVED')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('step', choices=('train',))
    p.add_argument('--dom', default='cal', choices=('cal', 'mab', 'crim'))
    p.add_argument('--arm', default='PREDk16', choices=tuple(ARMS))
    p.add_argument('--seeds', default=','.join(map(str, SEEDS)))
    p.add_argument('--max_steps', type=int, default=0)
    p.add_argument('--hist_every', type=int, default=5000)
    p.add_argument('--tag', default='')
    p.add_argument('--idcheck', action='store_true')
    p.add_argument('--store_root', default='', help='staged copy of eci_tokens/v2_full (default: the BeeGFS store)')
    a = p.parse_args()
    cmd_train(a)
