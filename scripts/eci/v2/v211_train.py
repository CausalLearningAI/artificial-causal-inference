"""
ECI v2.11: PRED-contact (PREDk, k = 16) with the iSAE switches (pre-registration scripts/eci/v2/v211_prereg.md; model in
v211_model.py). The training loop is v29_train.cmd_train (= v2.7 PREDk loop) copied, with SAEs given as ARM:SEED pairs,
ARM in PREDk16 (variant base = SAE27 unchanged, identity check only) / ISAE (variant isae) / ISAEME (variant isaeme).
Data stream, per-seed batch permutation, init (TokenNorm, b_dec = geometric median, W_enc = W_dec^T), contact weights W_C
(v2.7 prep values), LR schedule (Adam 5e-4, 500 warm-up, cosine to 10%), gradient clip 1.0, decoder renormalisation and
step counts are the v2.9 code path. All SAEs of one seed see the same batches.
usage: v211_train.py train --dom D --cfgs ISAE:2901,ISAEME:2901,... [--max_steps N] [--hist_every N] [--tag T] [--idcheck]
  --idcheck: the PREDk16 histories must equal the stored v2.9 histories (results/vision/eci_v2_9/train/<dom>_PREDk16_s<seed>.json)
             at every common logged step, bit for bit; otherwise the job fails (exit 1).
"""
import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v27_train as T7  # noqa: E402
import v211_model as MD  # noqa: E402

TR, T6 = T7.TR, T7.T6
REPO = T7.REPO
BEE211 = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_11')
OUT211 = REPO / 'results/vision/eci_v2_11'
OUT29 = REPO / 'results/vision/eci_v2_9'
VAR = {'PREDk16': 'base', 'ISAE': 'isae', 'ISAEME': 'isaeme'}
K = 16
SEEDS = tuple(range(2901, 2907))
log = TR.log


def cmd_train(a):
    import torch
    from concurrent.futures import ThreadPoolExecutor
    from src.eci.sae import TokenNorm, geometric_median
    import v20 as V
    ISAE = MD.make_isae_class()
    dom = a.dom
    dev = torch.device('cuda')
    cfgs = [(c.split(':')[0], int(c.split(':')[1])) for c in a.cfgs.split(',')]
    assert all(arm in VAR for arm, _ in cfgs), cfgs
    seeds = list(dict.fromkeys(s for _, s in cfgs))
    steps = int(a.max_steps) if a.max_steps else T7.STEPS[dom]
    total = T7.STEPS[dom]
    ws = TR.windows(dom)
    o = np.random.default_rng(TR.WIN_RNG).permutation(len(ws))
    chunks = [[ws[i] for i in o[c0:c0 + TR.CW]] for c0 in range(0, len(o), TR.CW)]
    spec = V.R.spec()['sae']
    assert spec['k'] == K
    lr, warmup = spec['lr'], 500
    nthr = int(os.environ.get('SLURM_CPUS_PER_TASK', 16))
    st = T7.Store(dom)
    ex = ThreadPoolExecutor(max(4, nthr - 2))
    WC = json.loads((T7.OUT27 / f'{dom}_prep.json').read_text())['contact']['w']  # the v2.7 value (not re-measured)
    log(f'{dom}: steps {steps:,} (schedule {total:,}), {len(chunks)} chunks/pass, SAEs {cfgs}, WC {WC:.3f}')
    fcheck = {'windows': 0, 'tokens': 0}

    def gather(fs):
        xs, ps, cs = [], [], []
        for f in fs:
            x, xp, cp, _, keep = f.result()
            if len(x):
                xs.append(x)
                ps.append(xp)
                cs.append(cp)
            if keep is not None and len(x):
                rx, rp = T6.xp_np(keep[0]['tok'], keep[1])
                if not (np.array_equal(x.cpu().numpy().view(np.uint16), rx.view(np.uint16)) and np.array_equal(xp.cpu().numpy().view(np.uint16), rp.view(np.uint16))):
                    raise SystemExit('GPU FEATURE IDENTITY FAILED')
                fcheck['windows'] += 1
                fcheck['tokens'] += len(rx)
        return torch.cat(xs), torch.cat(ps), torch.cat(cs)
    pending = [ex.submit(st.load_xpc, w, dev, i < 16) for i, w in enumerate(chunks[0])]
    Xn, Pn, Cn = gather(pending)
    log(f'GPU == numpy (x_t, x_t+2), bit-exact: {fcheck}; contact-proxy fraction in chunk 0: {float(Cn.float().mean()):.4f}')
    pending = [ex.submit(st.load_xpc, w, dev) for w in chunks[1]]
    torch.backends.cuda.matmul.allow_tf32 = True
    init_info = {}

    def new_sae(arm, s):  # = v29_train.new_sae (k 16) + the iSAE switches
        torch.manual_seed(s)
        g = np.random.default_rng(s)
        ii = torch.from_numpy(np.sort(g.choice(len(Xn), min(250_000, len(Xn)), replace=False))).to(dev)
        init = Xn[ii].float()
        norm = TokenNorm(1024).to(dev).fit_blocks(init, [1024], seed=s)
        sae = ISAE(variant=VAR[arm], gen_seed=s, target='next', lam=1.0, d_in=1024, n_latents=4096, prefixes=T7.PREFIXES, k=K, seed=s).to(dev)
        with torch.no_grad():
            xi = norm(init[:100_000])
            sae.b_dec.copy_(geometric_median(xi))
            sae.b_dec1.copy_(sae.b_dec)
            if VAR[arm] != 'base':
                Vv = float((xi - xi.mean(0)).pow(2).sum(1).mean())
                sae.rip_w_eff = MD.rip_weight(Vv, len(T7.PREFIXES))
                info = {'V_init': Vv, 'rip_w_eff': sae.rip_w_eff}
                if VAR[arm] == 'isaeme':
                    info['F_init_L'] = sae.init_F()
                init_info[f'{arm}_s{s}'] = info
                log(f'{arm}_s{s} init: {info}')
        return sae, norm
    M = {}
    for arm, s in cfgs:
        sae, norm = new_sae(arm, s)
        M[(arm, s)] = {'sae': sae, 'norm': norm, 'opt': torch.optim.Adam(sae.parameters(), lr=lr, betas=(0.9, 0.999)), 'hist': [], 't': 0.0}
    by_seed = {s: [c for c in cfgs if c[1] == s] for s in seeds}
    gens = {s: torch.Generator(device=dev).manual_seed(s) for s in seeds}
    step, ci, cx, cp_, cc_, used = 0, 0, None, None, None, 0
    t0 = time.time()
    tlog, slog, util, wst = time.time(), 0, [], []
    he = int(a.hist_every)
    while step < steps:
        Xc = Xn if cx is None else torch.cat([cx, Xn])
        Pc = Pn if cp_ is None else torch.cat([cp_, Pn])
        Cc = Cn if cc_ is None else torch.cat([cc_, Cn])
        del Xn, Pn, Cn
        n = (len(Xc) // TR.BS) * TR.BS
        last = ci == len(chunks) - 1
        cx, cp_, cc_ = (None, None, None) if last else (Xc[n:].clone(), Pc[n:].clone(), Cc[n:].clone())
        Xg, Pg, Cg = Xc[:n], Pc[:n], Cc[:n]
        del Xc, Pc, Cc
        perms = {s: torch.randperm(n, generator=gens[s], device=dev) for s in seeds}
        for b in range(n // TR.BS):
            if step >= steps:
                break
            for s in seeds:
                ib = perms[s][b * TR.BS:(b + 1) * TR.BS]
                xb, pb, cb = Xg[ib], Pg[ib], Cg[ib]
                w = torch.where(cb, torch.tensor(WC, device=dev), torch.tensor(1.0, device=dev))
                if step % 2000 == 0 and s == seeds[0]:
                    wst.append([float(w.mean()), float((w * cb).sum() / w.sum())])
                for key in by_seed[s]:
                    m = M[key]
                    nm = m['norm']
                    lg = T7.train_step(m['sae'], m['opt'], nm(xb), nm(pb), w, step, total, lr, warmup)
                    if step % he == 0 or step == steps - 1:
                        lg.update(step=step, elapsed_s=round(time.time() - t0, 1))
                        m['hist'].append(lg)
            used += TR.BS
            step += 1
            if step % 2000 == 0:
                u, mem = TR.V23.gpu_util()
                util.append(u)
                el = time.time() - tlog
                msg = ', '.join(f'{arm}_s{s} fve {M[(arm, s)]["hist"][-1]["fve"]:.4f} rip {M[(arm, s)]["hist"][-1].get("rip", float("nan")):.4f} '
                                f'dead {M[(arm, s)]["hist"][-1]["n_dead"]}' for arm, s in list(M)[:3] if M[(arm, s)]['hist'])
                log(f'step {step:,}/{steps:,} chunk {ci + 1}: {(step - slog) / el:.2f} steps/s ({len(M)} SAEs), GPU util {u}% mem {mem} MiB, '
                    f'{msg}, ETA {(steps - step) / ((step - slog) / el) / 60:.0f} min')
                tlog, slog = time.time(), step
        del Xg, Pg, Cg, perms
        if step >= steps or last:
            break
        ci += 1
        Xn, Pn, Cn = gather(pending)
        pending = [ex.submit(st.load_xpc, w, dev) for w in chunks[ci + 1]] if ci + 1 < len(chunks) else []
    tt = time.time() - t0
    for f in pending:
        f.cancel()
    ex.shutdown(wait=False, cancel_futures=True)
    NM = json.loads((TR.OUT25 / f'{dom}_count.json').read_text())['M_used']
    rec0 = {'node': socket.gethostname(), 'gpu': torch.cuda.get_device_name(0), 'steps_run': step, 'steps_schedule': total, 'tokens_used_per_sae': used,
            'passes': used / NM, 'train_time_s': tt, 'gpu_hours': tt / 3600, 'steps_per_s': step / tt, 'n_saes_in_job': len(M),
            'gpu_util_median': float(np.median(util)) if util else None, 'gpu_identity': fcheck, 'contact_w': WC,
            'batch_weight_stats_[mean, proxy share]': wst, 'init': init_info}
    log(f'train loop done: {json.dumps(rec0)}')
    (OUT211 / 'train').mkdir(parents=True, exist_ok=True)
    if a.max_steps:  # identity / smoke run: histories only
        out = {f'{arm}_s{s}': m['hist'] for (arm, s), m in M.items()}
        res = {'run': rec0, 'history': out}
        if a.idcheck:
            res['idcheck'] = idcheck(dom, out)
        (OUT211 / 'train' / f'{dom}_{a.tag or "short"}.json').write_text(json.dumps(res, indent=1, default=float))
        if a.idcheck and not res['idcheck']['pass']:
            raise SystemExit(f'IDENTITY CHECK FAILED: {json.dumps(res["idcheck"])}')
        return
    xc = torch.from_numpy(T6.sample_x(st, ws, TR.NCAL, 7))
    xe = torch.from_numpy(T6.sample_x(st, ws, TR.NCAL, 8))
    for (arm, s), m in M.items():
        sae, norm = m['sae'], m['norm']
        key = f'{arm}_s{s}'
        sae.eval()
        torch.backends.cuda.matmul.allow_tf32 = False
        th, cinfo = MD.calibrate_signed(sae, xc, norm=norm)
        sae.threshold.fill_(float(th))
        sst = MD.l0_fve(sae, xe, th, norm=norm)
        fired = torch.zeros(sae.n_latents, dtype=torch.long, device=dev)
        fired_split = torch.zeros(2 * sae.n_latents, dtype=torch.long, device=dev)
        sv = MD.SplitView(sae)
        with torch.no_grad():
            for b0 in range(0, len(xe), 65536):
                xb = norm(xe[b0:b0 + 65536].to(dev).float())
                fired += (sae.encode_signed(xb) != 0).sum(0)
                fired_split += (sv.encode(xb) > 0).sum(0)
        cfg = {**spec, 'k': K, 'W': 4096, 'prefixes': list(T7.PREFIXES), 'steps': total, 'arm': arm, 'variant': sae.variant, 'n_steps': sae.n_steps,
               'rip_w_eff': sae.rip_w_eff, 'target': sae.target, 'lam': sae.lam, 'weights': f'contact proxy x {WC:.4f}', 'input': 'x_t',
               'lag_frames': TR.L, 'edge_rule': f'{TR.L} <= t < T - {TR.L}'}
        rec = {'cfg': cfg, 'seed': s, 'key': key, **rec0, 'theta_star': float(th), 'calibration': cinfo, 'eval_fve': float(sst['fve']),
               'eval_l0': float(sst['l0']), 'dead_at_end_train': int((sae.tokens_since_fired >= sae.dead_tokens).sum()),
               'never_fire_on_eval_frac': float((fired == 0).float().mean()),
               'split_channels_never_fire_on_eval_frac': float((fired_split == 0).float().mean()), 'history': m['hist']}
        out = BEE211 / dom / 'sae' / key
        out.mkdir(parents=True, exist_ok=True)
        MD.save_native(out / 'isae_native.pt', sae, norm, extra={'config': 'eci_v2_11', 'cfg': cfg, 'seed': s, 'theta_star': float(th)})
        if sae.variant == 'isae':  # the equivalent plain 8,192-latent checkpoint (cross-check of the split readout)
            from src.eci.sae import save_checkpoint
            plain = MD.to_plain_split(sae).to(dev)
            with torch.no_grad():
                xb = norm(xe[:20000].to(dev).float())
                rec['split_vs_plain_max_abs_diff'] = float((plain.encode(xb, mode='threshold') - sv.encode(xb)).abs().max())
            save_checkpoint(out / 'sae_theta.pt', plain.cpu(), norm, extra={'config': 'eci_v2_11 split view of isae_native.pt', 'seed': s, 'theta_star': float(th)})
        (out / 'train.json').write_text(json.dumps(rec, indent=1, default=float))
        (OUT211 / 'train' / f'{dom}_{key}.json').write_text(json.dumps(rec, indent=1, default=float))
        log(f'{dom} {key}: theta* {th:.4f} ({cinfo.get("method")}) eval FVE {sst["fve"]:.5f} L0 {sst["l0"]:.2f} dead(train) {rec["dead_at_end_train"]} '
            f'never-fire(eval) {rec["never_fire_on_eval_frac"]:.4f} split never-fire {rec["split_channels_never_fire_on_eval_frac"]:.4f}')
    log('ALL CHECKPOINTS SAVED')


def idcheck(dom, hist):
    """PREDk16 histories of this run vs the stored v2.9 ones, every common logged step, exact equality of every logged scalar."""
    out = {'pass': True, 'compared': {}}
    for key, h in hist.items():
        if not key.startswith('PREDk16_'):
            continue
        ref = json.loads((OUT29 / 'train' / f'{dom}_{key}.json').read_text())['history']
        rs = {r['step']: r for r in ref}
        cmp = []
        for r in h:
            if r['step'] in rs:
                q = rs[r['step']]
                diff = {f: [r[f], q[f]] for f in ('loss', 'L0', 'L1', 'aux', 'n_dead', 'fve', 'l0') if r[f] != q[f]}
                cmp.append({'step': r['step'], 'equal': not diff, 'diff': diff, 'loss': r['loss']})
        ok = bool(cmp) and all(c['equal'] for c in cmp)
        out['compared'][key] = cmp
        out['pass'] = out['pass'] and ok
    if not out['compared']:
        out['pass'] = False
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('step', choices=('train',))
    p.add_argument('--dom', default='mice', choices=('mice', 'ants'))
    p.add_argument('--cfgs', required=True)
    p.add_argument('--max_steps', type=int, default=0)
    p.add_argument('--hist_every', type=int, default=5000)
    p.add_argument('--tag', default='')
    p.add_argument('--idcheck', action='store_true')
    a = p.parse_args()
    cmd_train(a)
