"""
ECI v2.11: identifiable-SAE (iSAE) switches grafted onto the PRED-contact (PREDk) SAE (pre-registration
scripts/eci/v2/v211_prereg.md). Source of the method: Nelson, Karaletsos, Locatello, "Toward Identifiable Sparse
Autoencoders" (arXiv 2605.31245 v2), and their public code (github.com/wjn0/isaes, rsae/rip_topk.py, rsae/rip_loss.py,
rsae/trainers/base_trainer.py, configs/model/topk_isae*.yaml), read 2026-12-01.

Variants (class ISAE = the v2.7 SAE27 class with switches):
  base    exactly SAE27 (forward_train27 of v27_train.make_sae_class) - used for the identity check only.
  isae    (paper: "iSAE" = bidirectional features + aRIP regularisation)
          1. AbsBatchTopK: the batch x k pre-activations with the largest |value| over the whole batch are kept WITH their sign
             (paper eq. 4, AbsTopK; batch version as their code's batch_topk + use_abstopk). Running training threshold =
             EMA of the smallest kept |value|; inference: z = pre * 1[|pre| > theta].
          2. aRIP regulariser on the reconstruction decoder W_dec (paper eq. 6-7; their compute_rip_loss): per token,
             S = the 2k latents with the largest |pre| (per token, as their code), Gaussian N(0,1) values on S,
             R = mean||D_S^T D_S n||^2 / (mean||D_S n||^2)^2 * 2k - 1 (batch means). Weight 0.1 relative to their
             reconstruction loss = mean over Matryoshka levels of MSE / data variance; our reconstruction loss is the SUM over
             the 5 levels of the per-token squared error summed over dims, so the weight is 0.1 x 5 x V, V = mean squared
             norm of the centred normalised tokens on the init sample (label-free, measured per seed).
          3. AuxK keeps |pre| top-k_aux with sign on the dead latents (their compute_auxk_loss with use_abstopk).
  isaeme  (paper: "iSAE-ME" = iSAE + multistep encoder, eq. 10; their encode()): pre0 = (x - b_dec) W_enc + b_enc,
          z_1 = AbsBTK(pre0), z_t = AbsBTK(pre0 + z_{t-1} (I - F)), t = 2..5 (T = 5); F (m x m, full rank, learned)
          initialised to W_dec W_dec^T / (1.1 lambda_max) (their trainer); aRIP and AuxK use the last-step pre-activation.
          Training: BatchTopK at every step (their code uses BatchTopK at step 1 and per-token TopK at steps 2-5; per-token
          TopK is not the sparsifier of our recipe). Inference: threshold |pre| > theta at every step.
Not taken from their code (not in the paper; scale has no faithful mapping): their iSAE configs also add an L1 penalty on
the codes (weight 0.01). Shared recipe items of the paper (unit-norm inputs, tied pre/post bias, no encoder bias) belong to
ALL their models including the TopK baseline, so our baseline recipe (TokenNorm, b_dec geometric median, b_enc, AuxK) is kept.

Readout for the v2.5 scoring code (non-negative codes): a signed latent i is exposed as TWO channels, 2i = relu(z_i) and
2i+1 = relu(-z_i) (SplitView, 8,192 channels; Matryoshka level of channel c = level of latent c // 2). For the single-step
isae this is exactly a plain MatryoshkaBatchTopKSAE with 8,192 latents (to_plain_split; unit-tested).
"""
import math

import numpy as np
import torch
import torch.nn as nn

VARIANTS = ('base', 'isae', 'isaeme')
RIP_W, RIP_MULT, N_STEPS = 0.1, 2, 5


def abs_batch_topk(pre, k):
    """keep the n*k entries with the largest |pre| over the whole batch, with sign -> (z, kept |values|)."""
    a = pre.abs().flatten()
    n_keep = min(pre.shape[0] * k, a.numel())
    v, i = a.topk(n_keep, sorted=False)
    z = torch.zeros_like(a).scatter_(0, i, pre.flatten()[i]).view_as(pre)
    return z, v


def rip_loss(pre, W, k, gen, mult=RIP_MULT):
    """their compute_rip_loss (weighted=False, use_abstopk=True) with dictionary rows W (m, d)."""
    r = k * mult
    idx = pre.detach().abs().topk(r, dim=1).indices
    n = torch.zeros_like(pre).scatter_(1, idx, torch.randn(idx.shape, device=pre.device, generator=gen, dtype=pre.dtype))
    mask = torch.zeros_like(pre).scatter_(1, idx, 1.0)
    proj = n @ W
    proj2 = (proj @ W.T) * mask
    htr = proj.pow(2).sum(1).mean()
    htr2 = proj2.pow(2).sum(1).mean()
    return htr2 / htr ** 2 * r - 1.0


def make_isae_class():
    import v27_train as T7
    SAE27 = T7.make_sae_class()

    class ISAE(SAE27):
        def __init__(self, variant='base', rip_w_eff=0.0, n_steps=N_STEPS, gen_seed=0, **kw):
            super().__init__(**kw)
            assert variant in VARIANTS
            self.variant = variant
            self.n_steps = n_steps if variant == 'isaeme' else 1
            self.rip_w_eff = float(rip_w_eff)
            if variant == 'isaeme':
                self.F = nn.Parameter(torch.zeros(self.n_latents, self.n_latents))
            self._gen_seed = int(gen_seed)
            self._gen = None

        @torch.no_grad()
        def init_F(self):
            G = self.W_dec.data @ self.W_dec.data.T
            L = float(torch.linalg.eigvalsh(G.double()).max()) * 1.1
            self.F.data.copy_(G / L)
            return L

        def gen(self, dev):
            if self._gen is None:
                self._gen = torch.Generator(device=dev).manual_seed(self._gen_seed)
            return self._gen

        # ---------------- encoder
        def encode_train(self, x):
            pre0 = self.pre_acts(x)
            z, kept = abs_batch_topk(pre0, self.k)
            pre = pre0
            if self.variant == 'isaeme':
                S = torch.eye(self.n_latents, device=x.device) - self.F
                for _ in range(self.n_steps - 1):
                    pre = pre0 + z @ S
                    z, kept = abs_batch_topk(pre, self.k)
            return pre, z, kept

        @torch.no_grad()
        def encode_signed(self, x, theta=None):
            """inference codes (n, m), signed: threshold |pre| > theta at every encoder step (sparse z @ S)."""
            th = float(self.threshold if theta is None else theta)
            pre0 = self.pre_acts(x)
            z = pre0 * (pre0.abs() > th)
            if self.variant == 'isaeme':
                S = torch.eye(self.n_latents, device=x.device, dtype=pre0.dtype) - self.F
                for _ in range(self.n_steps - 1):
                    pre = pre0 + torch.sparse.mm(z.to_sparse(), S)
                    z = pre * (pre.abs() > th)
            return z

        @torch.no_grad()
        def pre_final(self, x, theta=None):
            th = float(self.threshold if theta is None else theta)
            pre0 = self.pre_acts(x)
            if self.variant != 'isaeme':
                return pre0
            z = pre0 * (pre0.abs() > th)
            S = torch.eye(self.n_latents, device=x.device, dtype=pre0.dtype) - self.F
            pre = pre0
            for _ in range(self.n_steps - 1):
                pre = pre0 + torch.sparse.mm(z.to_sparse(), S)
                z = pre * (pre.abs() > th)
            return pre

        # ---------------- training
        def forward_train27(self, x, x2, w=None):
            if self.variant == 'base':
                return super().forward_train27(x, x2, w)
            pre, z, kept = self.encode_train(x)
            l0, x_hat = self.mrecon(z, self.W_dec, self.b_dec, x, w)
            tgt = x2 - x if self.target == 'delta' else x2
            l1, _ = self.mrecon(z, self.W_dec1, self.b_dec1, tgt, w)
            L0, L1 = torch.stack(l0).sum(), torch.stack(l1).sum()
            loss = L0 + self.lam * L1
            rip = rip_loss(pre, self.W_dec, self.k, self.gen(x.device))
            loss = loss + self.rip_w_eff * rip
            with torch.no_grad():
                fired = (z != 0).any(0)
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
                pd_ = pre[:, dead]
                i = pd_.abs().topk(k_aux, dim=1).indices
                z_aux = torch.zeros_like(pd_).scatter_(1, i, pd_.gather(1, i))
                aux = ((z_aux @ self.W_dec[dead]) - resid).pow(2).sum(1).mean()
                if torch.isfinite(aux):
                    loss = loss + self.aux_coef * aux
            var = (x - x.mean(0)).pow(2).sum(1).mean()
            e_last = (x_hat - x).pow(2).sum(1).mean()
            return loss, {'loss': float(loss), 'L0': float(L0), 'L1': float(L1), 'aux': float(aux), 'n_dead': n_dead,
                          'fve': float(1 - e_last.detach() / var), 'l0': float((z != 0).sum(1).float().mean()), 'rip': float(rip)}
    return ISAE


class SplitView(nn.Module):
    """non-negative 2m-channel view of a signed SAE for the v2.5 scoring code: encode(x, 'threshold') -> (n, 2m),
    channel 2i = relu(z_i), 2i+1 = relu(-z_i)."""

    def __init__(self, core):
        super().__init__()
        self.core = core
        self.n_latents = 2 * core.n_latents
        self.k = core.k
        self.threshold = core.threshold

    @torch.no_grad()
    def encode(self, x, mode='threshold'):
        assert mode == 'threshold'
        z = self.core.encode_signed(x)
        return torch.stack([torch.relu(z), torch.relu(-z)], 2).reshape(len(z), -1)


def split_prefixes(prefixes):
    return tuple(2 * p for p in prefixes)


@torch.no_grad()
def to_plain_split(core):
    """single-step signed SAE -> the equivalent plain MatryoshkaBatchTopKSAE with 2m latents (interleaved +/-)."""
    from src.eci.sae import MatryoshkaBatchTopKSAE
    assert core.variant == 'isae'
    m, d = core.n_latents, core.d_in
    p = MatryoshkaBatchTopKSAE(d_in=d, n_latents=2 * m, prefixes=split_prefixes(core.prefixes), k=core.k, k_aux=core.k_aux,
                               aux_coef=core.aux_coef, dead_tokens=core.dead_tokens, threshold_lr=core.threshold_lr)
    p.W_enc.copy_(torch.stack([core.W_enc, -core.W_enc], 2).reshape(d, 2 * m))
    p.b_enc.copy_(torch.stack([core.b_enc, -core.b_enc], 1).reshape(2 * m))
    p.W_dec.copy_(torch.stack([core.W_dec, -core.W_dec], 1).reshape(2 * m, d))
    p.b_dec.copy_(core.b_dec)
    p.threshold.copy_(core.threshold)
    return p


@torch.no_grad()
def l0_fve(core, xs, theta, norm=None, batch=32768):
    """mean nonzero signed codes per token and FVE of the full dictionary on raw tokens xs (as sae_calibrate.sparsity_stats)."""
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        dev = core.W_dec.device
        N = len(xs)
        l0, s1, s2, sse = 0, 0, 0, 0
        for a in range(0, N, batch):
            x = xs[a:a + batch].to(dev)
            x = norm(x) if norm is not None else x.float()
            z = core.encode_signed(x, theta)
            xh = z @ core.W_dec + core.b_dec
            l0 += int((z != 0).sum())
            s1 = s1 + x.double().sum(0)
            s2 = s2 + x.double().pow(2).sum(0)
            sse = sse + (x - xh).double().pow(2).sum(0)
        tss = s2 - s1.pow(2) / N
        return {'n_tokens': N, 'theta': float(theta), 'l0': l0 / N, 'fve': float(1 - sse.sum() / tss.sum())}
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


@torch.no_grad()
def calibrate_signed(core, xc, norm=None, iters=50):
    """theta* with mean L0 (nonzero signed codes) = k on xc. isae: exact via the split plain SAE (sae_calibrate rule).
    isaeme: bisection on theta (L0 is non-increasing in theta up to the step interactions; the reached L0 is reported)."""
    from src.eci.sae_calibrate import calibrate_threshold
    if core.variant == 'isae':
        p = to_plain_split(core).to(core.W_dec.device)
        th, info = calibrate_threshold(p, xc, norm=norm)
        return th, {'method': 'exact (split plain SAE)', **info}
    lo, hi = 0.0, float(core.threshold) * 4 + 1.0
    hist = []
    while l0_fve(core, xc[:200_000], hi, norm)['l0'] > core.k:
        hi *= 2
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        l0 = l0_fve(core, xc, mid, norm)['l0']
        hist.append((mid, l0))
        if l0 > core.k:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-5 * hi:
            break
    th = hi
    return th, {'method': 'bisection', 'l0_at_theta': l0_fve(core, xc, th, norm)['l0'], 'steps': len(hist), 'last': hist[-3:]}


def save_native(path, core, norm, extra=None):
    torch.save({'state_dict': {k: v.detach().cpu() for k, v in core.state_dict().items()}, 'norm': {k: v.detach().cpu() for k, v in norm.state_dict().items()},
                'hparams': {'variant': core.variant, 'd_in': core.d_in, 'n_latents': core.n_latents, 'prefixes': list(core.prefixes), 'k': core.k,
                            'k_aux': core.k_aux, 'aux_coef': core.aux_coef, 'dead_tokens': core.dead_tokens, 'threshold_lr': core.threshold_lr,
                            'n_steps': core.n_steps, 'rip_w_eff': core.rip_w_eff, 'target': core.target, 'lam': core.lam},
                **(extra or {})}, path)


def load_native(path, device='cpu'):
    from src.eci.sae import TokenNorm
    ck = torch.load(path, map_location='cpu', weights_only=False)
    h = dict(ck['hparams'])
    ISAE = make_isae_class()
    core = ISAE(variant=h.pop('variant'), rip_w_eff=h.pop('rip_w_eff'), n_steps=h.pop('n_steps'), target=h.pop('target'), lam=h.pop('lam'), **h)
    core.load_state_dict(ck['state_dict'])
    norm = TokenNorm(core.d_in)
    if ck['norm']['scale'].ndim == 1:
        norm.scale = torch.ones(core.d_in)
    norm.load_state_dict(ck['norm'])
    assert float(core.threshold) > 0, f'{path}: no theta*'
    return core.to(device).eval(), norm.to(device)


def load_split(path, device='cpu'):
    core, norm = load_native(path, device)
    return SplitView(core).eval(), norm


def level_of_channel(c, prefixes=(128, 256, 512, 2048, 4096)):
    return 1 + int(np.searchsorted(np.asarray(prefixes), int(c) // 2, side='right'))


def rip_weight(V, n_levels):
    return RIP_W * n_levels * float(V)


if __name__ == '__main__':
    print(math.pi)
