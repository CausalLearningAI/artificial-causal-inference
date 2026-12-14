"""v2.12e storage diagnosis: summarise a v212e_iotest.sh log -> per-phase streams, nodes, per-stream MB/s and aggregate MB/s
(aggregate = all bytes of the phase / (last stream end - first stream start)). MB = 1e6 bytes.
  python scripts/eci/v2/v212e_iosum.py results/vision/eci_v212e/iotest/v212e_iotest_<job>.out"""
import sys
from collections import defaultdict

rows = defaultdict(list)
for line in open(sys.argv[1]):
    p = line.split()
    if p and p[0] == 'STREAM':
        rows[p[1]].append((p[2], float(p[4]), float(p[5]), int(p[6])))
    elif p and p[0] in ('WRITE', 'READBACK'):
        t0, t1, b = float(p[3]), float(p[4]), int(p[5] or 0)
        print(f'{p[0]:8s} {p[1]} on {p[2]}: {b / 1e6:.0f} MB in {t1 - t0:.1f} s = {b / 1e6 / (t1 - t0):.1f} MB/s')
for ph in sorted(rows):
    r = rows[ph]
    b = sum(x[3] for x in r)
    span = max(x[2] for x in r) - min(x[1] for x in r)
    per = sorted(x[3] / 1e6 / (x[2] - x[1]) for x in r)
    pn = defaultdict(float)
    for h, t0, t1, bb in r:
        pn[h] += bb / 1e6 / (t1 - t0)
    print(f'phase {ph}: {len(r)} streams on {len(pn)} nodes ({",".join(sorted(pn))}); {b / 1e6:.0f} MB in {span:.1f} s; '
          f'aggregate {b / 1e6 / span:.1f} MB/s; per stream MB/s min {per[0]:.1f} median {per[len(per) // 2]:.1f} max {per[-1]:.1f}; '
          f'per node MB/s {" ".join(f"{h}={v:.1f}" for h, v in sorted(pn.items()))}')
