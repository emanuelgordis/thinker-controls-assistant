"""Draw the paper's figures from figure_data/, and check them against the paper's own files.

Each figure is a script in this folder (figures/<key>.py) that draws its figure with matplotlib and saves it under the paper's
file name. render(key) runs that script with savefig hooked: when the script saves the paper's figure, the paper's terms are applied
to every text artist, every font size is scaled by one factor so the median text prints at `target` pt when the figure is
included at `width` x the paper's text width (6.5 in), and the figure is saved tight-cropped to <out>/<paper>.pdf and .png
(out: outputs/figures/ by default). Marks, lines, colours and layout are untouched. Any other file a script saves is discarded.
The five HTML figures (figures/html/) are printed to PDF by headless Chrome (figures/html/render_html.py, the html extra);
Figure 1's chart is rebuilt from figure_data/ (figures/overview_svg.py) before its page is printed.

paper_figures/ holds the paper's own file of every figure; figures/check.py compares a figure drawn here with it.

Usage:  python -m figures.render [KEY ...] [--out DIR] [--check]   (no key: every figure; --check: compare each with the paper's)
        from figures.render import render; render('persona_space')   (returns the PNG path; the PDF is beside it)
"""
import io
import os
import re
import runpy
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / 'figures'
OUT_DIR = ROOT / 'outputs' / 'figures'   # default output folder; paper_figures/ holds the paper's own files
TEXTWIDTH = 6.5   # in, the paper's \textwidth
TARGET = 7.5      # pt, median printed text (tick labels dominate the median)

# The paper's terms for labels the analysis scripts wrote in the project's working vocabulary.
TERMS = [(r'\bdirecting\b', 'system-prompt'), (r'\bDirecting\b', 'System-prompt'), (r'\binstructing\b', 'system-prompt'),
         (r'\bInstructing\b', 'System-prompt'), (r'\brehearsing\b', 'thinker'), (r'\bRehearsing\b', 'Thinker'),
         (r'\bv_new\b', 'planner axis'), (r'\bpre-fill\b', 'prefill'), (r'\bPre-fill\b', 'Prefill'),
         (r'\bperforming\b', 'assistant'), (r'\bPerforming\b', 'Assistant'), (r'\bnat/t\b', 'nats/token')]

# One entry per figure, in paper order (figures/registry.py). A script saves its figure under the paper's file name.
#   paper: file name in the paper; width: include width (x textwidth) the text is sized for; target: median text size (pt);
#   tweak: code run on the finished figure before scaling; direct: saved as the script draws it (no relabelling or scaling);
#   html: the figure is an HTML page in figures/html/, printed to PDF by figures/html/render_html.py;
#   svg: module whose svg() rebuilds the page's chart from figure_data/ (it replaces the copy in the page before printing).
from figures.registry import REGISTRY   # noqa: E402
FIGS = {k: dict(dict(width=1.0, target=TARGET, tweak=None, direct=False, html=None, svg=None), **v) for k, v in REGISTRY.items()}


def _tickid(fig):
    ids = set()
    for ax in fig.get_axes():
        for axis in (ax.xaxis, ax.yaxis):
            for t in axis.majorTicks + axis.minorTicks:
                ids |= {id(t.label1), id(t.label2)}
    return ids


def _texts(fig):
    """The text that is drawn: tick labels in view, plus every other visible non-empty text artist."""
    from matplotlib.text import Text
    fig.canvas.draw()
    tid = _tickid(fig)
    vis = [t for t in fig.findobj(Text) if id(t) not in tid and t.get_visible() and t.get_text().strip()]
    for ax in fig.get_axes():
        if not ax.get_visible():
            continue
        for axis in (ax.xaxis, ax.yaxis):
            vis += [t for t in axis.get_majorticklabels() + axis.get_minorticklabels() if t.get_visible() and t.get_text().strip()]
    return vis


def _scale(fig, f):
    import matplotlib.legend
    from matplotlib.text import Text
    tid = _tickid(fig)
    for ax in fig.get_axes():
        for name, axis in (('x', ax.xaxis), ('y', ax.yaxis)):
            for which, ticks in (('major', axis.majorTicks), ('minor', axis.minorTicks)):
                if ticks:
                    ax.tick_params(axis=name, which=which, labelsize=ticks[0].label1.get_fontsize() * f)
    for t in fig.findobj(Text):
        if id(t) not in tid:
            t.set_fontsize(t.get_fontsize() * f)
    for lg in fig.findobj(matplotlib.legend.Legend):
        lg._fontsize *= f


def _width(fig, pad=0.02):
    fig.canvas.draw()
    return fig.get_tightbbox(fig.canvas.get_renderer()).width + 2 * pad


def _run(key, out):
    """Run one figure script in this process with savefig hooked; writes out/<paper>.pdf and .png."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.figure
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.text import Text
    S = FIGS[key]
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    save = matplotlib.figure.Figure.savefig
    shared = {}

    def to_paper(fig, kw):
        for t in fig.findobj(Text):
            s = t.get_text(); n = s
            for a, b in TERMS:
                n = re.sub(a, b, n)
            if n != s:
                t.set_text(n)
        for a in list(fig.artists):   # a legend added twice (fig.add_artist(fig.legend(...))) is drawn twice
            if any(a is l for l in fig.legends):
                fig.artists.remove(a)
        if S['tweak']:
            exec(S['tweak'], {'fig': fig, 'plt': plt, 'np': np})
        f_med = statistics.median(t.get_fontsize() for t in _texts(fig))
        W0 = _width(fig) if str(kw.get('bbox_inches')) == 'tight' else fig.get_size_inches()[0]
        r = shared.setdefault('r', S['target'] * W0 / (f_med * S['width'] * TEXTWIDTH))   # one factor for every part of a figure
        _scale(fig, r)
        matplotlib.rcParams['pdf.fonttype'] = 42
        fc = kw.get('facecolor', fig.get_facecolor())
        save(fig, out / f"{S['paper']}.pdf", bbox_inches='tight', pad_inches=0.02, facecolor=fc)
        save(fig, out / f"{S['paper']}.png", dpi=150, bbox_inches='tight', pad_inches=0.02, facecolor=fc)

    def savefig(self, fname, *a, **k):
        if not isinstance(fname, (str, os.PathLike)):
            return save(self, fname, *a, **k)
        p = Path(str(fname)); stem = p.stem if p.suffix else p.name
        if stem != S['paper']:
            return None   # every other file the script saves is discarded
        if S['direct']:   # as the script saves it, PDF and a 150 dpi PNG
            ext = p.suffix.lower() or '.png'
            k2 = {kk: vv for kk, vv in k.items() if kk not in ('format', 'dpi')}
            save(self, out / f"{S['paper']}{ext}", *a, **k)
            if ext == '.pdf':
                save(self, out / f"{S['paper']}.png", dpi=150, **k2)
            return None
        if not getattr(self, '_paper_done', False):
            self._paper_done = True
            to_paper(self, k)

    matplotlib.figure.Figure.savefig = savefig
    src = FIG_DIR / f'{key}.py'; argv, cwd, path0 = sys.argv, os.getcwd(), list(sys.path)
    sys.argv = [str(src)]; sys.path.insert(0, str(src.parent)); sys.path.insert(0, str(ROOT)); os.chdir(src.parent)
    try:
        runpy.run_path(str(src), run_name='__main__')
    except SystemExit:
        pass
    finally:
        sys.argv, sys.path[:] = argv, path0; os.chdir(cwd); matplotlib.figure.Figure.savefig = save; plt.close('all')


def can_print_html():
    """Whether the HTML figures can be printed here: Playwright is installed (uv sync --extra html; then
    uv run playwright install chromium, or PW_CHANNEL=chrome to use an installed Google Chrome)."""
    import importlib.util
    return importlib.util.find_spec('playwright') is not None


def render(key, out=OUT_DIR):
    """Draw one figure into folder `out` in a fresh process (scripts set rcParams; they must not leak). Returns the PNG path;
    the PDF beside it is the figure as printed. An HTML figure is printed by figures/html/render_html.py, with its chart
    rebuilt from figure_data/ first when it has one (svg)."""
    S = FIGS[key]; out = Path(out); out.mkdir(parents=True, exist_ok=True)
    if S['html']:
        if not can_print_html():
            raise ImportError('printing the HTML figures needs Playwright: uv sync --extra html && uv run playwright install chromium')
        page = FIG_DIR / 'html' / S['html']
        if S['svg']:   # the page with its chart rebuilt from figure_data/
            import importlib
            chart = importlib.import_module(S['svg']).svg()
            text = page.read_text(); old = re.search(r'<svg.*?</svg>', text, re.S)
            page = out / S['html']; page.write_text(text[:old.start()] + chart + text[old.end():])
        cmd = [sys.executable, str(FIG_DIR / 'html' / 'render_html.py'), '--out', str(out), str(page)]
    else:
        cmd = [sys.executable, '-m', 'figures.render', '--one', key, '--out', str(out)]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f'{key} failed:\n{r.stderr[-3000:]}')
    return out / f"{S['paper']}.png"


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description="Draw the paper's figures from figure_data/")
    ap.add_argument('keys', nargs='*', help='figures to draw, by key (default: every figure)')
    ap.add_argument('--out', default=str(OUT_DIR), help='output folder (default: outputs/figures/)')
    ap.add_argument('--check', action='store_true', help="compare each figure drawn with the paper's own file in paper_figures/")
    ap.add_argument('--one', help=argparse.SUPPRESS)   # internal: draw one figure in this process
    a = ap.parse_args()
    if a.one:
        _run(a.one, a.out); sys.exit(0)
    if a.check:
        from figures.check import compare, describe
    keys, n, n_round = a.keys or list(FIGS), 0, 0
    for k in keys:
        if FIGS[k]['html'] and not can_print_html():
            print(f'{k:19s} not drawn: the HTML figures need Playwright (uv sync --extra html && uv run playwright install chromium)')
            continue
        png = render(k, a.out)
        if a.check:
            r = compare(png.with_suffix('.pdf')); n += r['same']; n_round += r['rounding']; print(f'{k:19s} {describe(r)}')
        else:
            print(f'{k:19s} {png}')
    if a.check:
        print(f"{n} of {len(keys)} identical to the paper's files" + (f', {n_round} the same up to rounding' if n_round else ''))
