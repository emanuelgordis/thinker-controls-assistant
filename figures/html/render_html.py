"""Print the HTML figures (figures/html/*.html) to <out>/<name>.pdf, a one-page vector PDF, and <out>/<name>.png (2x screenshot),
in headless Chromium (out: outputs/figures/ by default).

Playwright is an optional extra. To install it:
    uv sync --extra html && uv run playwright install chromium

Usage (from the repository root):
    python figures/html/render_html.py                      # every page in figures/html/
    python figures/html/render_html.py overview_demon ...   # chosen pages, by name or by path to an .html file
    python figures/html/render_html.py --out DIR ...        # another output folder

The pages load DejaVu fonts from a CDN, so rendering needs a network connection. A page renders its root element `main.wrap`.
Set PW_CHANNEL=chrome to use an installed Google Chrome instead of Playwright's Chromium. `python -m figures.render` prints
them the same way, with Figure 1's chart rebuilt from figure_data/ first, and `--check` compares them with the paper's files.
"""
import argparse
import os
from pathlib import Path

from playwright.sync_api import sync_playwright

HTML = Path(__file__).resolve().parent
OUT = HTML.parents[1] / 'outputs' / 'figures'


def render(page, src, dest):
    """Print page file `src` to dest.pdf and dest.png; returns the font families that did not load."""
    page.goto(src.as_uri(), wait_until='networkidle'); page.evaluate('document.fonts.ready')
    page.locator('main.wrap').screenshot(path=f'{dest}.png')
    bb = page.locator('main.wrap').bounding_box()
    page.add_style_tag(content='@page { margin: 0 } html, body { width: max-content }')
    page.pdf(path=f'{dest}.pdf', width=f"{bb['width']:.0f}px", height=f"{bb['height'] + 1:.0f}px", print_background=True,
             margin=dict(top='0', right='0', bottom='0', left='0'), page_ranges='1')
    # a family counts as missing only if none of its faces loaded
    return page.evaluate('(() => { const fs = [...document.fonts]; const ok = new Set(fs.filter(f => f.status === "loaded").map(f => f.family));'
                         ' return fs.map(f => f.family).filter(f => !ok.has(f)); })()')


def main(names, out=OUT):
    pages = [Path(n) if n.endswith('.html') and Path(n).exists() else HTML / f'{Path(n).stem}.html' for n in names] or sorted(HTML.glob('*.html'))
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=os.environ.get('PW_CHANNEL') or None)
        for src in pages:
            page = browser.new_page(viewport={'width': 1240, 'height': 800}, device_scale_factor=2)
            missing = render(page, src, out / src.stem); page.close()
            print(src.stem, '->', out / f'{src.stem}.pdf', '| fonts not loaded:', sorted(set(missing)) or 'none')
        browser.close()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Print the HTML figures to PDF and PNG')
    ap.add_argument('names', nargs='*', help='pages, by name (figures/html/<name>.html) or path (default: every page)')
    ap.add_argument('--out', default=str(OUT), help='output folder (default: outputs/figures/)')
    a = ap.parse_args()
    main(a.names, a.out)
