"""v2.15: run the v2.13 clip-gallery tool (v213_clips.py, imported unchanged) with its output root redirected to
results/vision/eci_v215/clips (so the v2.13 worker's gallery index is not touched). Same arguments as v213_clips.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v213_clips as M  # noqa: E402

M.OUT = M.REPO / 'results/vision/eci_v215/clips'
if __name__ == '__main__':
    M.main()
