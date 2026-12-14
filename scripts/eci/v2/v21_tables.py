"""v2.1 extra tables (AMENDMENTS 1-3): W, S_N2, PB-rescored rows and the D2 aggregation test, next to S / V. CPU, small
json reads -> results/vision/eci_v2_1/tables_extra.md"""
import json
from pathlib import Path
import numpy as np

O = Path(__file__).resolve().parents[3] / 'results/vision/eci_v2_1'
ONLID = ('YOL', 'BOL', 'FOL', 'onlid_any', 'lid_any3')


def summ(files):
    S = [json.loads(f.read_text()) for f in files if f.exists()]
    if not S:
        return None
    el = lambda x, rd: {c: r for c, r in x[rd]['gate'].items() if r['eligible'] and c.split('|')[1] not in ONLID}  # noqa
    out = {'n': len(S)}
    for rd in ('hmm', 'smooth'):
        out[f'pass_{rd}'] = [sum(r['PASS_final'] for r in el(x, rd).values()) for x in S]
        out[f'auroc_{rd}'] = [float(np.mean([r['v2_AUROC'] for r in el(x, rd).values()])) for x in S]
        out[f'top1_{rd}'] = [float(np.mean([r['v2_top1_prec'] for r in el(x, rd).values()])) for x in S]
        out[f'nap_{rd}'] = [float(np.mean([x[rd]['cells'][c]['nAP'] for c in el(x, rd)])) for x in S]
    out['dyn'] = [x['dyn256']['share'] for x in S]
    out['fve'] = [x['fve'] for x in S]
    out['ncells'] = len(el(S[0], 'hmm'))
    return out


def mr(v):
    return f'{np.median(v):.3f} [{min(v):.3f}, {max(v):.3f}]' if len(v) > 1 else f'{v[0]:.3f}'


def main():
    L, res = [], {}
    for dom in ('mice', 'ants'):
        D = O / dom
        rows = {}
        for arm in ('S', 'V', 'W', 'SN2'):
            rows[arm] = summ([D / f'{arm}_s{s}.json' for s in (1001, 1002, 1003)])
        rows['PB rescored'] = summ(list(D.glob('PB_s*.json')))
        for arm in ('S', 'V'):
            for g in ('top3', 'top5', 'top10', 'mean'):
                rows[f'{arm} agg={g}'] = summ([D / f'{arm}_s{s}_{g}.json' for s in (1001, 1002, 1003)])
        res[dom] = rows
        nc = next(r['ncells'] for r in rows.values() if r)
        L += [f'## {dom} (gate = final rule, {nc} eligible cells; metric named per column; median [range] over seeds)', '',
              '| arm | gate passes P(on) per seed | gate passes cont per seed | mean AUROC P(on) | mean AUROC cont | mean top-1% prec P(on) | '
              'mean top-1% prec cont | mean nAP P(on) | mean nAP cont | dyn share @256 | SAE FVE |', '|' + '---|' * 11]
        for k, r in rows.items():
            if r is None:
                L.append(f'| {k} | not available |' + ' |' * 9)
                continue
            L.append(f'| {k} | {r["pass_hmm"]} | {r["pass_smooth"]} | {mr(r["auroc_hmm"])} | {mr(r["auroc_smooth"])} | {mr(r["top1_hmm"])} | '
                     f'{mr(r["top1_smooth"])} | {mr(r["nap_hmm"])} | {mr(r["nap_smooth"])} | {mr(r["dyn"])} | {mr(r["fve"])} |')
        L.append('')
    p2 = {d: json.loads((O / f'{d}_prep2.json').read_text()) for d in ('mice', 'ants') if (O / f'{d}_prep2.json').exists()}
    L += ['prep2 (W ratios, N2 tokens / frame): ' + json.dumps(p2)]
    (O / 'tables_extra.md').write_text('\n'.join(L))
    (O / 'tables_extra.json').write_text(json.dumps(res, indent=1, default=float))
    print('\n'.join(L))


if __name__ == '__main__':
    main()
