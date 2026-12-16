"""
ECI v2.16 training: VPk16 (= PREDk16 + the v2.1 V motion input, v2.15 P2) on the public benchmarks (pre-registration
scripts/eci/v2/v216_bench_prereg.md).

cmd_train = v212_train.cmd_train for the all-off arm (PREDk16 recipe: Matryoshka BatchTopK 4,096 latents, k 16, decoder 1
predicts x_{t+2}, contact-proxy weights W_C; same windows, chunks, passes, steps, init, LR schedule, calibration) with:
  (a) arm VPk16: the window loader and the calibration / FVE samples are v215_train.load_v / sample_v (encoder input and
      decoder-0 target x_t + (x_{t+1} - x_{t-1}) / 2 in fp16, decoder-1 target the raw x_{t+2}); V215_PLAIN=1 turns the
      input change off (identity test T1);
  (b) host-memory chunks: a CalMS21 / CRIM13 chunk (2.4-4.5M tokens) does not fit an 11 GB RTX 2080 Ti, so the chunk stays
      in host memory and each seed's batch rows are gathered on the host and copied to its GPU. The permutations are drawn
      exactly as before (one CUDA generator per seed on cuda:0, seeded with the seed) and moved to the host;
  (c) seeds run in parallel threads, seed i on GPU i mod (number of visible GPUs);
  (d) outputs under eci_codes/v2_16 and results/vision/eci_v216.
usage:
  train --dom D --arm VPk16 [--seeds 3001,3002,3003] [--store_root R] [--max_steps N --tag T [--ref JSON]]
  train --dom D --arm PREDk16 --orig --max_steps N --tag T     (the unchanged v212_train.cmd_train, reference for T1)
  --max_steps: short run, history only -> OUT/train/<D>_<T>.json; --ref: its history must equal the reference json's
  history (same seed, fields of v212e_train.FIELDS, every common step) bit for bit, else exit 1.
"""
import argparse
import json
import os
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v215_train as V15  # noqa: E402  (load_v / sample_v; adds arm VPk16 to v212_train.ARMS)

T12, TR = V15.T12, V15.TR
T10, T6 = T12.T10, T12.T6
BEE = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_16')
OUT = T10.REPO / 'results/vision/eci_v216'
FIELDS = ('loss', 'L0', 'L1', 'aux', 'n_dead', 'fve', 'l0')
log = TR.log


def compare(mine, ref_path):
    """histories {key: [rows]} with one key each -> list of (step, field, mine, ref) mismatches over the common steps."""
    ref = json.loads(Path(ref_path).read_text())['history']
    (hm,), (hr,) = mine.values(), ref.values()
    r = {h['step']: h for h in hr}
    common = [h for h in hm if h['step'] in r]
    assert common, 'no common steps'
    return [(h['step'], f, h[f], r[h['step']][f]) for h in common for f in FIELDS if h[f] != r[h['step']][f]], len(common)


def cmd_train(a):
    import torch
    from src.eci.sae import TokenNorm, geometric_median, save_checkpoint, MatryoshkaBatchTopKSAE
    from src.eci.sae_calibrate import calibrate_threshold, set_threshold, sparsity_stats
    import v20 as V
    T12.set_store(a.store_root)
    SAE212 = T12.make_sae_class()
    dom, arm = a.dom, a.arm
    assert arm in ('PREDk16', 'VPk16')
    vin = arm == 'VPk16' and not V15.PLAIN
    load = V15.load_v if vin else T12.load
    sample = V15.sample_v if vin else T6.sample_x
    inp = V15.INPUT if arm == 'VPk16' else 'x_t'
    seeds = [int(s) for s in a.seeds.split(',')]
    ngpu = torch.cuda.device_count()
    devs = {s: torch.device(f'cuda:{i % ngpu}') for i, s in enumerate(seeds)}
    g0 = torch.device('cuda:0')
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
    ex = ThreadPoolExecutor(max(4, nthr - 2 - len(seeds)))
    log(f'{dom} {arm} input {inp}: steps {steps:,} (schedule {total:,}), {passes} pass(es), {len(chunks)} chunks of {TR.CW} windows, '
        f'seeds {seeds} on {[str(devs[s]) for s in seeds]} ({ngpu} GPUs: {[torch.cuda.get_device_name(i) for i in range(ngpu)]}), WC {WC:.3f}')

    def gather(fs):  # host tensors (x, x_{t+2}, contact proxy)
        r = [f.result() for f in fs]
        r = [q for q in r if len(q[0])]
        return tuple(torch.from_numpy(np.concatenate([q[j] for q in r])) for j in (0, 1, 3))
    Xn, Pn, Cn = gather([ex.submit(load, st, w, False) for w in chunks[0]])
    log(f'chunk 0: {len(Xn):,} tokens; contact-proxy fraction {float(Cn.float().mean()):.4f}')
    pending = [ex.submit(load, st, w, False) for w in chunks[1]] if len(chunks) > 1 else []
    torch.backends.cuda.matmul.allow_tf32 = True  # as v212_train (no effect on an RTX 2080 Ti: no TF32 units)

    def new_sae(s):  # = v212_train new_sae (init rows gathered on the host, then moved to the seed's GPU)
        dv = devs[s]
        torch.manual_seed(s)
        g = np.random.default_rng(s)
        ii = torch.from_numpy(np.sort(g.choice(len(Xn), min(250_000, len(Xn)), replace=False)))
        init = Xn[ii].to(dv).float()
        norm = TokenNorm(1024).to(dv).fit_blocks(init, [1024], seed=s)
        sae = SAE212(d_in=1024, n_latents=4096, prefixes=T12.T7.PREFIXES, k=16, seed=s).to(dv)
        with torch.no_grad():
            sae.b_dec.copy_(geometric_median(norm(init[:100_000])))
            sae.b_dec1.copy_(sae.b_dec)
        return sae, norm
    M = {}
    for s in seeds:
        with torch.cuda.device(devs[s]):
            sae, norm = new_sae(s)
        M[s] = {'sae': sae, 'norm': norm, 'opt': torch.optim.Adam(sae.parameters(), lr=lr, betas=(0.9, 0.999)), 'hist': []}
    gens = {s: torch.Generator(device=g0).manual_seed(s) for s in seeds}
    he = int(a.hist_every)
    t0 = time.time()

    def run_seed(s, perm, Xg, Pg, Cg, step0, nb):
        dv, m = devs[s], M[s]
        sae, nm, opt = m['sae'], m['norm'], m['opt']
        with torch.cuda.device(dv):
            wc, one = torch.tensor(WC, device=dv), torch.tensor(1.0, device=dv)
            for b in range(nb):
                step = step0 + b
                ib = perm[b * TR.BS:(b + 1) * TR.BS]
                xb, pb, cb = Xg[ib].to(dv), Pg[ib].to(dv), Cg[ib].to(dv)
                lg = T12.train_step(sae, opt, nm(xb), nm(pb), None, torch.where(cb, wc, one), step, total, lr, warmup)
                if step % he == 0 or step == steps - 1:
                    lg.update(step=step, elapsed_s=round(time.time() - t0, 1))
                    m['hist'].append(lg)
    tp = ThreadPoolExecutor(len(seeds))
    step, ci, carry, used, tlog = 0, 0, None, 0, time.time()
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
        perms = {s: torch.randperm(n, generator=gens[s], device=g0).cpu() for s in seeds}
        for f in [tp.submit(run_seed, s, perms[s], Xg, Pg, Cg, step, nb) for s in seeds]:
            f.result()
        step += nb
        used += nb * TR.BS
        if ci % 10 == 0 or step >= steps or last:
            el = time.time() - tlog
            s0 = seeds[0]
            log(f'step {step:,}/{steps:,} chunk {ci + 1}/{len(chunks)}: {step / (time.time() - t0):.2f} steps/s overall ({len(M)} SAEs), '
                f'last hist s{s0} {M[s0]["hist"][-1] if M[s0]["hist"] else None}, ETA {(steps - step) / (step / (time.time() - t0)) / 60:.0f} min')
            tlog = time.time()
        del Xg, Pg, Cg, perms
        if step >= steps or last:
            break
        ci += 1
        Xn, Pn, Cn = gather(pending)
        pending = [ex.submit(load, st, w, False) for w in chunks[ci + 1]] if ci + 1 < len(chunks) else []
    tt = time.time() - t0
    for f in pending:
        f.cancel()
    ex.shutdown(wait=False, cancel_futures=True)
    tp.shutdown()
    rec0 = {'node': socket.gethostname(), 'gpus': [torch.cuda.get_device_name(i) for i in range(ngpu)], 'arm': arm, 'input': inp,
            'steps_run': step, 'steps_schedule': total, 'tokens_used_per_sae': used, 'passes': used / NM, 'passes_planned': passes,
            'train_time_s': tt, 'steps_per_s': step / tt, 'n_saes_in_job': len(M), 'contact_w': WC, 'chunk_windows': TR.CW,
            'loader': 'v216 host-memory chunks, per-seed threads'}
    log(f'train loop done: {json.dumps(rec0)}')
    (OUT / 'train').mkdir(parents=True, exist_ok=True)
    if a.max_steps:
        out = {f'{arm}_s{s}': m['hist'] for s, m in M.items()}
        res = {'run': rec0, 'history': out}
        if a.ref:
            mis, nc = compare(out, a.ref)
            res['identity'] = {'reference': a.ref, 'common_steps': nc, 'fields': FIELDS, 'mismatches': mis, 'pass': not mis}
            log(f'IDENTITY vs {a.ref}: {"PASS" if not mis else "FAIL"} ({nc} common steps) {mis[:10]}')
        (OUT / 'train' / f'{dom}_{a.tag}.json').write_text(json.dumps(res, indent=1, default=float))
        if a.ref and res['identity']['mismatches']:
            raise SystemExit('TRAINING IDENTITY FAILED')
        return
    xc = torch.from_numpy(sample(st, ws, TR.NCAL, 7))
    xe = torch.from_numpy(sample(st, ws, TR.NCAL, 8))
    cox = float(np.median(V15.STATS)) if V15.STATS else None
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
        plain = MatryoshkaBatchTopKSAE(d_in=1024, n_latents=4096, prefixes=T12.T7.PREFIXES, k=16, seed=s)
        plain.load_state_dict({kk: v for kk, v in sae.state_dict().items() if kk not in extra})
        cfg = {**spec, 'k': 16, 'W': 4096, 'prefixes': list(T12.T7.PREFIXES), 'steps': total, 'arm': arm, 'arm_opts': {},
               'weights': f'contact proxy x {WC:.4f}', 'input': inp, 'c_over_x_median': cox, 'dom': dom,
               'train_videos': 'v210_bench.roles(dom)["train"]'}
        rec = {'cfg': cfg, 'seed': s, 'key': key, **rec0, 'theta_star': float(th), 'eval_fve': float(sst['fve']), 'eval_l0': float(sst['l0']),
               'dead_at_end_train': int((sae.tokens_since_fired >= sae.dead_tokens).sum()),
               'never_fire_on_eval_frac': float((fired == 0).float().mean()), 'history': m['hist']}
        od = BEE / dom / 'sae' / key
        od.mkdir(parents=True, exist_ok=True)
        save_checkpoint(od / 'sae_theta.pt', plain, norm, extra={'config': 'eci_v2_16', 'cfg': cfg, 'seed': s, 'theta_star': float(th)})
        torch.save({kk: v.detach().cpu() for kk, v in sae.state_dict().items() if kk in extra}, od / 'decoders.pt')
        (od / 'train.json').write_text(json.dumps(rec, indent=1, default=float))
        (OUT / 'train' / f'{dom}_{key}.json').write_text(json.dumps(rec, indent=1, default=float))
        log(f'{dom} {key}: theta* {th:.4f} eval FVE {sst["fve"]:.5f} L0 {sst["l0"]:.2f} dead(train) {rec["dead_at_end_train"]} '
            f'never-fire(eval) {rec["never_fire_on_eval_frac"]:.4f} median |c|/|x| {cox}')
    log('ALL CHECKPOINTS SAVED')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('step', choices=('train',))
    p.add_argument('--dom', required=True, choices=('cal', 'mab', 'crim'))
    p.add_argument('--arm', default='VPk16', choices=('PREDk16', 'VPk16'))
    p.add_argument('--seeds', default='3001,3002,3003')
    p.add_argument('--max_steps', type=int, default=0)
    p.add_argument('--hist_every', type=int, default=5000)
    p.add_argument('--tag', default='')
    p.add_argument('--ref', default='')
    p.add_argument('--orig', action='store_true', help='run the unchanged v212_train.cmd_train (outputs under results/vision/eci_v216)')
    p.add_argument('--store_root', default='')
    a = p.parse_args()
    if a.orig:
        assert a.max_steps and a.tag, '--orig is only for short reference runs'
        T12.OUT, T12.BEE = OUT, BEE
        a.idcheck = False
        T12.cmd_train(a)
    else:
        cmd_train(a)


if __name__ == '__main__':
    main()
