"""
v28_sheets.py with its big input (the held-out raw-code cache, raw_path(dom, key), several GB) read from a /localhome copy
instead of BeeGFS (BeeGFS read at ~4 MB/s on 2026-12-14; the unstaged run 5537625 spent 1.7 h on that one read and timed
out). Staging is done by scripts/eci/v2/v212d_sheets_staged.sh (16 parallel dd streams); this wrapper only redirects
raw_path to the local copy (env RAW_LOCAL), then runs v28_sheets.main() unchanged.
  python v212d_sheets_staged.py --print-raw --ver 29 --dom mice --key K      (prints the BeeGFS path to stage)
  RAW_LOCAL=/localhome/... python v212d_sheets_staged.py <v28_sheets args>
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v28_sheets as S  # noqa: E402

if __name__ == '__main__':
    if sys.argv[1] == '--print-raw':
        a = sys.argv[2:]
        S.init(a[a.index('--ver') + 1])
        print(S.raw_path(a[a.index('--dom') + 1], a[a.index('--key') + 1]))
        sys.exit(0)
    loc = os.environ.get('RAW_LOCAL')
    if loc:
        S.raw_path = lambda dom, key: Path(loc)
    S.main()
