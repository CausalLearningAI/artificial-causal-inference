"""
ECI v2.11 amendment (scripts/eci/v2/v211_amend_v218.md): v2.17 contact-local codes for the iSAE dictionaries ISAE_s2901-6.
Runs v217_encode.py unchanged with: P = 1,024 channels (= the first 512 signed latents through the exact split view
sae_theta.pt, channel 2i = relu(z_i), 2i+1 = relu(-z_i)), model folder eci_codes/v2_11/mice/sae, output
eci_codes/v2_11/mice/v218_videos. Check: on the first chunk of every key, the codes equal the native signed encoder
(isae_native.pt, v211_model.SplitView) restricted to the first 1,024 channels (max abs diff logged, must be < 1e-4).
usage (Slurm only): sbatch --array=0-137%24 scripts/eci/v2/v217_encode.sh  -> via v211_enc218.sh
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v214_contact as VC  # noqa: E402
VC.P = 1024
import v217_encode as E  # noqa: E402
import v211_model as MD  # noqa: E402

assert E.P == 1024
SAE11 = Path('/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_11/mice/sae')
OUT = '/mnt/beegfs/locatgrp/shared/rcadei/eci_codes/v2_11/mice/v218_videos'
KEYS = [f'ISAE_s{s}' for s in range(2901, 2907)]
E.sae_dir = lambda k: SAE11 / k
_load0, _codes0 = E.load_saes, VC.codes_first512
NAT, CHECKED = {}, {}


def load_saes(keys):
    S = _load0(keys)
    for k in keys:
        NAT[id(S[k][0])] = (k, MD.load_split(SAE11 / k / 'isae_native.pt', 'cpu'))
    return S


def codes(S, x):
    import torch
    c = _codes0(S, x)
    k, (sv, norm) = NAT[id(S[0])]
    if k not in CHECKED:
        with torch.no_grad():
            ref = sv.encode(norm(x[:4000]))[:, :VC.P]
        d = float((ref - c[:4000]).abs().max())
        CHECKED[k] = d
        VC.log(f'NATIVE CHECK {k}: max abs diff split-view first {VC.P} channels vs native signed encoder = {d:.2e} '
               f'(L0 first-512 latents per token {float((c[:4000] > 0).sum(1).float().mean()):.2f})')
        assert d < 1e-4, f'{k}: native check failed {d}'
    return c


E.load_saes = load_saes
VC.codes_first512 = codes

if __name__ == '__main__':
    if '--keys' not in sys.argv:
        sys.argv += ['--keys', ','.join(KEYS)]
    if '--out' not in sys.argv:
        sys.argv += ['--out', OUT]
    E.main()
