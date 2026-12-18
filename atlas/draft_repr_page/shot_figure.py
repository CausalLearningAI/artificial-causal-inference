"""
Screenshot the pipeline figure block (header + first <figure>) of the representation page, before and after the draft
edit, in headless chromium (playwright). Run inside a Slurm job (see shot_figure.sh). No network: web fonts fall back.
  before = atlas/repr_page_draft/index.html (snapshot of live 1797494231-588b) + the October figure
           results/vision/eci_v2/fig/fig_pipeline_v2.webp
  after  = atlas/draft_repr_page/index.html + atlas/draft_repr_page/fig_pipeline_v2.webp
Output: atlas/draft_repr_page/screens/{before,after}_figure.png (+ *_page_top.png, the first 1800 px of the page)
"""
import shutil
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parents[2]
D = REPO / 'atlas/draft_repr_page'
TMP = Path(sys.argv[1])
CASES = {'before': (REPO / 'atlas/repr_page_draft/index.html', REPO / 'results/vision/eci_v2/fig/fig_pipeline_v2.webp'),
         'after': (D / 'index.html', D / 'fig_pipeline_v2.webp')}
(D / 'screens').mkdir(exist_ok=True)
with sync_playwright() as p:
    b = p.chromium.launch()
    for name, (html, fig) in CASES.items():
        t = TMP / name
        t.mkdir(parents=True, exist_ok=True)
        shutil.copy(html, t / 'index.html')
        shutil.copy(fig, t / 'fig_pipeline_v2.webp')
        pg = b.new_page(viewport={'width': 1280, 'height': 1000}, device_scale_factor=2)
        pg.route('**/*', lambda r: r.abort() if r.request.url.startswith('http') else r.continue_())
        pg.goto((t / 'index.html').as_uri())
        pg.wait_for_function("() => { const i = document.querySelector('img[src=\"fig_pipeline_v2.webp\"]');"
                             " return i && i.complete && i.naturalWidth > 0; }", timeout=30000)
        fig_el = pg.locator('figure:has(img[src="fig_pipeline_v2.webp"])')
        fig_el.screenshot(path=str(D / 'screens' / f'{name}_figure.png'))
        pg.screenshot(path=str(D / 'screens' / f'{name}_page_top.png'), clip={'x': 0, 'y': 0, 'width': 1280, 'height': 1800})
        print(name, 'ok', flush=True)
    b.close()
