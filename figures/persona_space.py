"""Figure 5 (fig:thinking-pca): PC1-3 and the assistant axis of the assistant (answer) and CoT (thinking) persona spaces, Qwen3-32B,
in log-probability space.

Each panel places the 275 personas by their weighted cosine with one principal component (or with the assistant axis) of their own
space: answer space = rated-3 system-prompt answers, thinking space = rated-3 prefill-only thinking. The personas of the other space are
projected onto the same direction (small dots under the axis); the star is the space's own default (the Assistant; the Thinker = the
default thinking after a neutral opener), the diamond the other space's default. Data: figure_data/persona_space/persona_space_values.json
(per space: roles, explained variance of PC1-3, and per component the native and projected loadings and the two defaults).
"""
import json
from pathlib import Path
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize

DATA = Path(__file__).resolve().parents[1] / 'figure_data' / 'persona_space'
PAPER = 'persona_space_logprob'

INK, LEADER = '#222222', '#C7C7C7'
PALETTE = LinearSegmentedColormap.from_list('aa_low_ink', ['#7C5AA6', '#6E8CA9', '#25A99B'])   # assistant (answer) personas
NORMALIZE = Normalize(vmin=-1.0, vmax=1.0)
BIN_EDGES = np.linspace(-1.0, 1.0, 33)

WIDTH_IN = 0.85 * 6.5   # printed at 0.85 x the text width
FS = dict(tick=6.0, lab=6.5, title=7.5, var=6.5, col=8.5, asst=7.0, cross=6.0, leg=6.5)

# Colour follows where a persona was measured, in both columns: the assistant (answers) purple -> slate -> teal, the CoT (thinking) orange.
COT_PALETTE = LinearSegmentedColormap.from_list('cot', ['#9C4F45', '#C47A4A', '#EC8A2C'])
SPAN = {'answer':   dict(pal=None, proj='#25A99B', default='#173BFF', default_label='Assistant', axis='Assistant'),   # pal None: PALETTE
        'thinking': dict(pal=COT_PALETTE, proj='#D87532', default='#C2410C', default_label='Thinker', axis='Thinker')}   # "Thinker" as a persona
COL_TITLE = {'answer': 'Assistant persona space', 'thinking': 'CoT persona space'}

# Layout in points (role labels as in Lu et al.'s PC figure; variance under the PC label). Each panel's y data
# unit is one point: ABOVE points over the axis line, BELOW under it. Role names stack three above and three below each end (most extreme
# farthest from the axis, so the leaders do not cross); the row label sits left of the panel with the variance under it.
ABOVE, BELOW, HIST, LH = 36.0, 34.0, 22.0, 7.4        # pt: panel above / below the axis, tallest histogram bar, stacked-name line height
ROW_GAP, MARGIN, COL_GAP = 7.0, 0.56, 0.10            # pt between rows; in: left margin per column (row labels), gap between the columns
TOP_IN = 0.40                                          # in: legend + column headings
N_STACK = 3                                            # names per stack (Lu et al.: 3 above, 3 below each end)
from matplotlib import patheffects
HALO = [patheffects.withStroke(linewidth=2.0, foreground='white')]   # white outline: lines behind a label stop at its letters


def _hw(names, PW):   # half the widest name, in x data units (2.0 across the panel)
    from matplotlib.textpath import TextPath
    from matplotlib.font_manager import FontProperties
    w = max(TextPath((0, 0), r.replace('_', ' ').title(), prop=FontProperties(size=FS['lab'])).get_extents().width for r in names)
    return 0.5 * w * 2.0 / (PW * 72)


def clear_of_lines(sx, names, lines, side, PW, pad=0.025):
    """The stack centre nearest sx whose span misses every line, kept inside the panel and on its own half; sx if there is none."""
    hw = _hw(names, PW); lo, hi = (-1.0 + hw, -0.15) if side == 'left' else (0.15, 1.0 - hw)
    ok = lambda x: lo <= x <= hi and all(abs(x - l) > hw + pad for l in lines)
    cands = [x for x in np.linspace(lo, hi, 400) if ok(x)]
    return float(min(cands, key=lambda x: abs(x - sx))) if cands and not ok(sx) else sx


def draw(rows, stem):
    """rows: [(label, [answer-space result, thinking-space result], component index or None for the axis)]."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.transforms import blended_transform_factory
    n = len(rows); row_in = (ABOVE + BELOW) / 72; gap_in = ROW_GAP / 72
    H = TOP_IN + n * row_in + (n - 1) * gap_in + 0.02; W = WIDTH_IN
    PW = (W - 2 * MARGIN - COL_GAP) / 2
    fig = plt.figure(figsize=(W, H), facecolor='white'); axes = {}
    for ri, (label, results, k) in enumerate(rows):
        for col, res in enumerate(results):
            x0 = MARGIN + col * (PW + COL_GAP + MARGIN); y0 = H - TOP_IN - (ri + 1) * row_in - ri * gap_in
            ax = fig.add_axes([x0 / W, y0 / H, PW / W, row_in / H]); axes[ri, col] = ax
            own, other = SPAN[res.space], SPAN[res.cross_space]; pal = own['pal'] or PALETTE
            c = k or 0; rm = res.values[c]; crm = res.cross_values[c]
            pop = np.array([rm[r] for r in res.roles]); cpop = np.array([crm[r] for r in res.roles])
            counts, edges = np.histogram(pop, bins=BIN_EDGES); sc = HIST / counts.max()
            for cnt, l, w in zip(counts, edges[:-1], np.diff(edges)):
                if cnt: ax.bar(l, cnt * sc, width=w, align='edge', color=pal(NORMALIZE(l + w / 2)), alpha=0.27, edgecolor='none', zorder=0)
            ax.scatter(pop, np.zeros_like(pop), s=6, c=[pal(NORMALIZE(v)) for v in pop], alpha=0.53, linewidths=0, zorder=4, clip_on=False)
            ax.scatter(cpop, np.full_like(cpop, -2.6), s=3.2, color=other['proj'], alpha=0.25, linewidths=0, zorder=2, clip_on=False)
            d = float(res.default[c]); cd = float(res.cross_default[c])
            # the defaults' lines only above the axis (not through the lower names) and under the tick labels (zorder < the axis's 2.5)
            ax.vlines(d, -4, ABOVE - 9, color=own['default'], linewidth=0.7, linestyle=(0, (4, 2)), zorder=2.2, clip_on=False)
            ax.vlines(cd, -4, ABOVE - 9, color=other['default'], linewidth=0.7, linestyle=(0, (2.2, 2.2)), zorder=2.2, clip_on=False)
            ax.scatter([d], [0.0], marker='*', s=48, color=own['default'], linewidth=0.3, zorder=7, clip_on=False)
            ax.scatter([cd], [0.0], marker='D', s=15, facecolor='white', edgecolor=other['default'], linewidth=0.9, zorder=8, clip_on=False)
            ha = 'right' if d > 0.72 else ('left' if d < -0.72 else 'center')
            ax.text(d + {'right': -0.01, 'left': 0.01, 'center': 0}[ha], ABOVE, own['default_label'], ha=ha, va='top', fontsize=FS['asst'], color=own['default'], zorder=8, path_effects=HALO)
            order = sorted(rm, key=lambda r: (rm[r], r))
            for side, ends in (('left', order[:2 * N_STACK]), ('right', order[::-1][:2 * N_STACK])):
                sx = float(np.mean([rm[r] for r in ends]))
                sx = float(np.clip(sx + 0.12, -0.78, -0.56)) if side == 'left' else float(np.clip(sx - 0.12, 0.56, 0.78))
                sx = clear_of_lines(sx, ends[0::2], (d, cd), side, PW)   # the upper names off the defaults' lines where there is room
                for above, names in ((True, ends[0::2]), (False, ends[1::2])):   # names[0] is the most extreme: farthest from the axis
                    for i, r in enumerate(names):
                        lvl = len(names) - 1 - i
                        y = 3.0 + lvl * LH if above else -11.5 - lvl * LH
                        name = r.replace('_', ' ').title(); va = 'bottom' if above else 'top'
                        ax.annotate(name, xy=(rm[r], 0.0), xytext=(sx, y), textcoords='data', ha='center', va=va, fontsize=FS['lab'], color='none', zorder=1.5,
                                    arrowprops=dict(arrowstyle='-', color=LEADER, lw=0.45, shrinkA=0.6, shrinkB=0,
                                                    relpos=(0.0 if rm[r] < sx else 1.0, 0.5)))
                        ax.text(sx, y, name, ha='center', va=va, fontsize=FS['lab'], color=INK, zorder=6, path_effects=HALO)
            ax.set_xlim(-1.0, 1.0); ax.set_ylim(-BELOW, ABOVE); ax.set_yticks([])
            for s_ in ('top', 'right', 'left'): ax.spines[s_].set_visible(False)
            ax.spines['bottom'].set_position(('data', 0.0)); ax.spines['bottom'].set_linewidth(0.8)
            ax.set_xticks([-0.8, -0.4, 0.0, 0.4, 0.8]); ax.tick_params(axis='x', length=2.5, width=0.7, pad=1.2, labelsize=FS['tick'], labelbottom=True, colors=INK)
            for t in ax.get_xticklabels(): t.set_path_effects(HALO)   # leaders to the lower names cross the tick labels: they pass behind
            lt = blended_transform_factory(ax.transAxes, ax.transData)
            top, sub = (label, f'{100 * res.explained[c]:.1f}%') if k is not None else (own['axis'], 'axis')
            ax.text(-0.02, 1.0, top, transform=lt, ha='right', va='bottom', fontsize=FS['title'], fontweight='bold', color=INK)
            ax.text(-0.02, -1.0, sub, transform=lt, ha='right', va='top', fontsize=FS['var'] if k is not None else FS['title'],
                    fontweight='normal' if k is not None else 'bold', color='#52514e' if k is not None else INK)
    for col, res in enumerate(rows[0][1]):
        x0 = MARGIN + col * (PW + COL_GAP + MARGIN)
        fig.text((x0 + PW / 2) / W, (H - TOP_IN + 0.04) / H, COL_TITLE[res.space], ha='center', va='bottom', fontsize=FS['col'], fontweight='bold', color=INK)
    A, T = SPAN['answer'], SPAN['thinking']
    hs = [Line2D([0], [0], marker='o', ls='none', ms=3.4, mfc=A['proj'], mew=0, label='assistant personas'),
          Line2D([0], [0], marker='*', ls=(0, (4, 2)), ms=6, color=A['default'], lw=0.7, label='the Assistant'),
          Line2D([0], [0], marker='o', ls='none', ms=3.4, mfc=T['proj'], mew=0, label='CoT personas'),
          Line2D([0], [0], marker='*', ls=(0, (4, 2)), ms=6, color=T['default'], lw=0.7, label='the Thinker'),
          Line2D([0], [0], marker='D', ls=(0, (2.2, 2.2)), ms=3.4, color='#8a8984', mfc='white', mec='#8a8984', lw=0.7, label='projected from the other space')]
    fig.legend(handles=hs, loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=5, frameon=False, fontsize=FS['leg'], handlelength=1.5, columnspacing=0.8,
               handletextpad=0.3, borderaxespad=0.0, borderpad=0.1)
    fig.savefig(f'{stem}.pdf', facecolor='white'); plt.close(fig)


class Result:
    """One space's loadings on its PCs (or on its assistant axis), in the form draw() reads."""
    def __init__(self, space, d, comps):
        self.space, self.cross_space, self.roles = space, d['cross_space'], d['roles']
        self.explained = np.array(d['explained'])
        self.values = [dict(zip(d['roles'], c['values'])) for c in comps]
        self.cross_values = [dict(zip(d['roles'], c['cross_values'])) for c in comps]
        self.default = np.array([c['default'] for c in comps]); self.cross_default = np.array([c['cross_default'] for c in comps])


def main():
    D = json.loads((DATA / 'persona_space_values.json').read_text())
    pcs = [Result(s, D[s], D[s]['components'][:3]) for s in ('answer', 'thinking')]
    axs = [Result(s, D[s], D[s]['components'][3:]) for s in ('answer', 'thinking')]
    draw([('PC1', pcs, 0), ('PC2', pcs, 1), ('PC3', pcs, 2), (None, axs, None)], PAPER)


if __name__ == '__main__':
    main()
