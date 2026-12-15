"""Print the HTML figures (figures/html/*.html) to paper_figures/<name>.pdf, a one-page vector PDF, and paper_figures/<name>.png
(2x screenshot), in headless Chromium.

Playwright is an optional extra. To install it:
    uv sync --extra html && uv run playwright install chromium

Usage (from the repository root):
    python figures/html/render_html.py                      # every page in figures/html/
    python figures/html/render_html.py overview_demon ...   # chosen pages, by name

The pages load DejaVu fonts from a CDN, so rendering needs a network connection. A page renders its root element `main.wrap`.
Set PW_CHANNEL=chrome to use an installed Google Chrome instead of Playwright's Chromium.
"""
import os
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

HTML = Path(__file__).resolve().parent
OUT = HTML.parents[1] / 'paper_figures'


def render(page, src, stem):
    page.goto(src.as_uri(), wait_until='networkidle'); page.evaluate('document.fonts.ready')
    page.locator('main.wrap').screenshot(path=str(OUT / f'{stem}.png'))
    bb = page.locator('main.wrap').bounding_box()
    page.add_style_tag(content='@page { margin: 0 } html, body { width: max-content }')
    page.pdf(path=str(OUT / f'{stem}.pdf'), width=f"{bb['width']:.0f}px", height=f"{bb['height'] + 1:.0f}px", print_background=True,
             margin=dict(top='0', right='0', bottom='0', left='0'), page_ranges='1')
    # a family counts as missing only if none of its faces loaded
    return page.evaluate('(() => { const fs = [...document.fonts]; const ok = new Set(fs.filter(f => f.status === "loaded").map(f => f.family));'
                         ' return fs.map(f => f.family).filter(f => !ok.has(f)); })()')


def main(names):
    pages = [HTML / f'{Path(n).stem}.html' for n in names] or sorted(HTML.glob('*.html'))
    OUT.mkdir(exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=os.environ.get('PW_CHANNEL') or None)
        for src in pages:
            page = browser.new_page(viewport={'width': 1240, 'height': 800}, device_scale_factor=2)
            missing = render(page, src, src.stem); page.close()
            print(src.stem, '->', OUT / f'{src.stem}.pdf', '| fonts not loaded:', sorted(set(missing)) or 'none')
        browser.close()


if __name__ == '__main__':
    main(sys.argv[1:])
