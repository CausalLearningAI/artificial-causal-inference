"""
v2.13 SECONDARY analyses (Amendment 2 of scripts/eci/v2/v213_prereg.md, declared before computing):
  S1 SG-only 2-fold cross-fit of the whole Amendment-1 pipeline (selection objective = event F1 on one fold's videos;
     disc gate / rate validity / thresholds from full-SG statistics = declared leak), tested on the other fold;
  S2 the Amendment-1 picks on the non-SG held-out videos per annotator;
  S3 SG per-pool prevalence of nose-tail and nose-nose.
-> results/vision/eci_v213/secondary.md, secondary.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v213_report as R  # noqa: E402

REPO = R.REPO
OUT = R.OUT
BEH = R.BEH
BN = R.BN


class FoldDict(R.Dict):
    """the SG event F1 of every neuron / pseudo-neuron recomputed on the videos vm only."""
    vm = None

    def f1(self, rn, nm, b, ps=False):
        if nm != 'sg' or self.vm is None:
            return super().f1(rn, nm, b, ps)
        c = self.pv()[f'{"ps:" if ps else ""}{rn}|{b}'][:, self.vm].astype(np.int64).sum(1)
        return R.f1c(c)


def select(D, keys):
    gate = next((g for g in R.GATES if D['v1_s0'].joint(g) is not None), R.GATES[-1])
    J = {k: D[k].joint(gate) for k in keys}
    v2 = [k for k in keys if k != 'v1_s0']
    arm = {}
    for k in v2:
        arm.setdefault(k.rsplit('_s', 1)[0], []).append(k)
    sc = {k: (J[k]['score'] if J[k] else 0.0) for k in keys}
    med = {a: float(np.median([sc[k] for k in ks])) for a, ks in arm.items()}
    ba = max(med, key=lambda a: med[a])
    return gate, max(arm[ba], key=lambda k: sc[k]), J


def main():
    keys = [l.split()[0] for l in (OUT / 'keys.txt').read_text().splitlines() if l.strip()]
    D = {k: FoldDict(k) for k in keys}
    z = D['v1_s0'].z
    pools = list(z['pools'])
    psg = z['psg'].astype(bool)
    vpool = z['vpool']
    vsg, vnon = z['vsg'].astype(bool), z['vnon'].astype(bool)
    sgp = [i for i in range(len(pools)) if psg[i]]  # sorted pool ids (pools are sorted)
    fold = {'A': sgp[0::2], 'B': sgp[1::2]}
    vm = {f: vsg & np.isin(vpool, ps) for f, ps in fold.items()}
    rep = {'folds': {f: [pools[i] for i in ps] for f, ps in fold.items()}, 'S1': {}}
    per_pool = {'sel': {b: {} for b in BEH}, 'v1': {b: {} for b in BEH}}
    for tr, te in (('A', 'B'), ('B', 'A')):
        for k in keys:
            D[k].vm = vm[tr]
        gate, sel, J = select(D, keys)
        d = {'train': tr, 'test': te, 'gate': gate, 'selected': sel,
             'pick': J[sel], 'v1_pick': J['v1_s0']}
        for who, k in (('sel', sel), ('v1', 'v1_s0')):
            pk = J[k]
            if pk is None:
                d[f'{who}_test'] = None
                continue
            o = {}
            for b in BEH:
                c = D[k].pv()[f'{pk["readout"]}|{b}'][pk['picks'][b]].astype(np.int64)  # (144, 4)
                ct = c[vm[te]].sum(0)
                o[b] = {'evf1': float(R.f1c(ct)[0]), 'counts': ct.tolist()}
                for q in fold[te]:
                    per_pool[who][b][q] = c[vsg & (vpool == q)].sum(0)
            d[f'{who}_test'] = o
        rep['S1'][f'{tr}->{te}'] = d
    rng = np.random.default_rng(2014)
    bi = rng.integers(0, len(sgp), (2000, len(sgp)))
    cf = {}
    for b in BEH:
        if not all(len(per_pool[w][b]) == len(sgp) for w in ('sel', 'v1')):
            cf[b] = None
            continue
        S = np.stack([per_pool['sel'][b][q] for q in sgp])
        V = np.stack([per_pool['v1'][b][q] for q in sgp])
        fs, fv = float(R.f1c(S.sum(0))[0]), float(R.f1c(V.sum(0))[0])
        bs, bv = R.f1c(S[bi].sum(1))[0], R.f1c(V[bi].sum(1))[0]
        cf[b] = {'sel_evf1': fs, 'v1_evf1': fv, 'diff': fs - fv, 'diff_ci': R.ci(bs - bv), 'sel_ci': R.ci(bs), 'v1_ci': R.ci(bv)}
    rep['S1']['crossfit'] = cf
    # S2 per annotator (Amendment-1 picks from report.json)
    main_rep = json.loads((OUT / 'report.json').read_text())
    picks = {k: main_rep['eval'][k] for k in (main_rep['primary'], 'v1_s0')}
    sys.path.insert(0, str(REPO / 'scripts/eci/v2'))
    import v28_audit_neurons as A
    F, _ = A.C.mice_table()
    vobs = np.load(R.REPO / 'results/vision/eci_v212a/align/v1_s0_neurons.npz')['video_obs']
    obs = F.obs.values
    st = np.r_[np.flatnonzero(np.r_[True, obs[1:] != obs[:-1]]), len(F)]
    assert (obs[st[:-1]] == vobs).all()
    vann = F.annot.values[st[:-1]]
    rng = np.random.default_rng(2015)
    s2 = {}
    for an in sorted(set(vann[vnon])):
        va = vnon & (vann == an)
        pa = sorted(set(vpool[va]))
        bidx = rng.integers(0, len(pa), (2000, len(pa)))
        rows = np.isin(obs, vobs[va])
        d = {'n_videos': int(va.sum()), 'n_pools': len(pa),
             'prevalence': {b: float(F[f'y_{b}'].values[rows].mean()) for b in BEH},
             'videos_without_nt': int(sum(F.y_nt.values[st[i]:st[i + 1]].sum() == 0 for i in np.flatnonzero(va)))}
        for k, e in picks.items():
            for b in BEH:
                c = D[k].pv()[f'{e["readout"]}|{b}'][e[b]['neuron']].astype(np.int64)
                P = np.stack([c[va & (vpool == q)].sum(0) for q in pa])
                d[f'{k}|{b}'] = {'evf1': float(R.f1c(P.sum(0))[0]), 'ci': R.ci(R.f1c(P[bidx].sum(1))[0]), '_b': R.f1c(P[bidx].sum(1))[0]}
        for b in BEH:
            k0 = main_rep['primary']
            d[f'diff|{b}'] = {'diff': d[f'{k0}|{b}']['evf1'] - d[f'v1_s0|{b}']['evf1'],
                              'ci': R.ci(d[f'{k0}|{b}']['_b'] - d[f'v1_s0|{b}']['_b'])}
        for kk in list(d):
            if isinstance(d[kk], dict):
                d[kk].pop('_b', None)
        s2[an] = d
    rep['S2'] = s2
    # S3 SG per-pool prevalence
    s3 = {}
    for q in sgp:
        rows = np.isin(obs, vobs[vsg & (vpool == q)])
        s3[pools[q]] = {b: float(F[f'y_{b}'].values[rows].mean()) for b in BEH}
    rep['S3'] = s3
    # tables
    L = ['# v2.13 SECONDARY analyses (Amendment 2; the pre-declared PRIMARY result is in tables.md)\n',
         'Event F1 = bout F1 at +-1 s (v2.12s definition). Picks: Amendment-1 rule (rate validity, gate = highest of '
         '0.60/0.55/0.50 where v1 is valid, robust arm-median selector).\n',
         f'## S1 SG-only 2-fold cross-fit (folds by sorted pool id, alternating: A = {rep["folds"]["A"]}, B = {rep["folds"]["B"]})\n',
         'Declared leak: disc gate, rate validity and thresholds use full-SG statistics; the selection objective and the outcome '
         '(event F1) are fold-clean.\n',
         '| direction | gate | selected (readout, nose-nose # / nose-tail #) | v1 (readout, # / #) | nose-nose F1 sel / v1 | nose-tail F1 sel / v1 |',
         '|---|---|---|---|---|---|']
    for dn in ('A->B', 'B->A'):
        d = rep['S1'][dn]
        pk, vp = d['pick'], d['v1_pick']
        st_ = d['sel_test'] or {}
        vt = d['v1_test'] or {}
        L.append(f'| {dn} | {d["gate"]} | {d["selected"]} ({pk["readout"]}, #{pk["picks"]["nose_nose"]} / #{pk["picks"]["nt"]}) | '
                 + (f'v1_s0 ({vp["readout"]}, #{vp["picks"]["nose_nose"]} / #{vp["picks"]["nt"]})' if vp else 'invalid') + ' | '
                 + ' | '.join(f'{st_[b]["evf1"]:.3f} / {vt[b]["evf1"]:.3f}' if b in st_ and b in vt else 'n/a' for b in BEH) + ' |')
    L.append('')
    L.append('| behaviour | cross-fit event F1 selected [CI] | v1 [CI] | diff [95% CI, SG-pool bootstrap] |')
    L.append('|---|---|---|---|')
    for b in BEH:
        c = cf[b]
        L.append(f'| {BN[b]} | ' + (f'{c["sel_evf1"]:.3f} [{c["sel_ci"][0]:.3f}, {c["sel_ci"][1]:.3f}] | {c["v1_evf1"]:.3f} '
                                   f'[{c["v1_ci"][0]:.3f}, {c["v1_ci"][1]:.3f}] | {c["diff"]:+.3f} [{c["diff_ci"][0]:+.3f}, '
                                   f'{c["diff_ci"][1]:+.3f}] |' if c else 'n/a | n/a | n/a |'))
    k0 = main_rep['primary']
    L.append(f'\n## S2 non-SG held-out videos per annotator ({k0} #{picks[k0]["nose_nose"]["neuron"]} / #{picks[k0]["nt"]["neuron"]} vs '
             f'v1 #{picks["v1_s0"]["nose_nose"]["neuron"]} / #{picks["v1_s0"]["nt"]["neuron"]})\n')
    L.append('| annotator | videos (pools) | prevalence nose-nose / nose-tail | videos without nose-tail | nose-nose F1 sel / v1, diff [CI] | '
             'nose-tail F1 sel / v1, diff [CI] |')
    L.append('|---|---|---|---|---|---|')
    for an, d in s2.items():
        L.append(f'| {an} | {d["n_videos"]} ({d["n_pools"]}) | {d["prevalence"]["nose_nose"]:.4f} / {d["prevalence"]["nt"]:.4f} | '
                 f'{d["videos_without_nt"]} | ' + ' | '.join(
                     f'{d[f"{k0}|{b}"]["evf1"]:.3f} / {d[f"v1_s0|{b}"]["evf1"]:.3f}, {d[f"diff|{b}"]["diff"]:+.3f} '
                     f'[{d[f"diff|{b}"]["ci"][0]:+.3f}, {d[f"diff|{b}"]["ci"][1]:+.3f}]' for b in BEH) + ' |')
    L.append('\n## S3 SG per-pool prevalence (frame fraction, eval frames)\n')
    L.append('| SG pool | fold | nose-nose | nose-tail |')
    L.append('|---|---|---|---|')
    for q in sgp:
        L.append(f'| {pools[q]} | {"A" if q in fold["A"] else "B"} | {s3[pools[q]]["nose_nose"]:.4f} | {s3[pools[q]]["nt"]:.4f} |')
    (OUT / 'secondary.md').write_text('\n'.join(L) + '\n')
    (OUT / 'secondary.json').write_text(json.dumps(rep, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else float(o)))
    print('\n'.join(L))


if __name__ == '__main__':
    main()
