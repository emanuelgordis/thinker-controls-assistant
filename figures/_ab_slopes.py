"""Shared drawing of the two persona-mixture slope figures (ab_mixtures.py, ab_systhink.py): for each of four readings (thinking or answer,
scored 3 under persona A's or persona B's rubric), the baseline with one persona only (median over the 90 ordered pairs), then the two
arms, one line per pair, with the medians over pairs."""
import csv
import statistics as st

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'ps.fonttype': 42})
INK, SUB, MUTED, HAIR, PAPER = '#1b1e2b', '#555b6e', '#8a90a2', '#e3e6ee', '#ffffff'
A_COL, B_COL = '#3d4bc4', '#bf7603'
FS = dict(tick=6.2, lab=6.8, title=7.6, leg=6.6, note=6.0)
READ = [('think_as_sys', 'thinking scored 3 as persona A', A_COL), ('think_as_prefill', 'thinking scored 3 as persona B', B_COL),
        ('answer_as_sys', 'answer scored 3 as persona A', A_COL), ('answer_as_prefill', 'answer scored 3 as persona B', B_COL)]
pct = lambda v: f'{100 * v:.0f}%'


def num_axis(axis):
    t = [0, .25, .5, .75, 1]; axis.set_ticks(t); axis.set_ticklabels([f'{100 * x:.0f}' for x in t])


def load(data):
    """pairs.csv: per arm and ordered pair, the share of rollouts scored 3 for each reading. baselines.csv: per pair, the same readings
    with one persona only. Returns (rows by arm, the four baselines as medians over the pairs)."""
    rows = [dict(r) for r in csv.DictReader(open(data / 'pairs.csv'))]
    for r in rows:
        for k in list(r):
            if k not in ('kind', 'A', 'B'): r[k] = float(r[k])
    bl = list(csv.DictReader(open(data / 'baselines.csv')))
    BL = dict(think_as_sys=st.median(int(r['think_B_scored_3_as_A']) / int(r['think_B_n']) for r in bl),
              think_as_prefill=st.median(float(r['think_B_as_B']) for r in bl),
              answer_as_sys=st.median(float(r['answer_A_as_A']) for r in bl),
              answer_as_prefill=st.median(int(r['answer_A_scored_3_as_B']) / int(r['answer_A_n']) for r in bl))
    return {k: [r for r in rows if r['kind'] == k] for k in {r['kind'] for r in rows}}, BL


def slopes(C, BL, arms, cols, xticklabels, labels):
    """arms: the two arms (left, right); cols: their colours; labels: legend texts (baseline, left arm, right arm)."""
    fig, axs = plt.subplots(1, 4, figsize=(6.5, 2.92), facecolor=PAPER, sharey=True)
    fig.subplots_adjust(left=.07, right=.99, top=.711, bottom=.151, wspace=.5)
    for j, (ax, (key, lab, col)) in enumerate(zip(axs, READ)):
        a = {(r['A'], r['B']): r[key] for r in C[arms[0]]}; b = {(r['A'], r['B']): r[key] for r in C[arms[1]]}
        ks = sorted(set(a) & set(b))
        for k in ks: ax.plot([1, 2], [a[k], b[k]], color='#a3a9b8', lw=.45, alpha=.45, zorder=2, solid_capstyle='round')
        ax.scatter([1] * len(ks), [a[k] for k in ks], s=6, fc=cols[0], ec=PAPER, lw=.2, alpha=.9, zorder=3)
        ax.scatter([2] * len(ks), [b[k] for k in ks], s=6, fc=cols[1], ec=PAPER, lw=.2, alpha=.9, zorder=3)
        ma, mb, m0 = st.median(a[k] for k in ks), st.median(b[k] for k in ks), BL[key]
        ax.plot([0, 1], [m0, ma], color=INK, lw=1.0, ls=(0, (2.5, 1.8)), zorder=5)
        ax.plot([1, 2], [ma, mb], color=INK, lw=1.4, zorder=5, solid_capstyle='round')
        ax.scatter([0], [m0], s=26, marker='D', fc=PAPER, ec=INK, lw=1, zorder=6)
        ax.scatter([1], [ma], s=24, fc=cols[0], ec=INK, lw=.9, zorder=6); ax.scatter([2], [mb], s=24, fc=cols[1], ec=INK, lw=.9, zorder=6)
        lb = dict(fontsize=FS['note'] + .2, color=INK, fontweight='bold', zorder=7, bbox=dict(boxstyle='square,pad=0.08', fc=PAPER, ec='none', alpha=.85))
        ax.text(-.12, m0, pct(m0), ha='right', va='center', **lb)
        if mb > ma and ma < .12: ax.text(1.1, ma - .035, pct(ma), ha='left', va='center', **lb)   # below would hit the axis labels
        else: ax.text(1, ma + (-.06 if mb > ma else .06), pct(ma), ha='center', va='top' if mb > ma else 'bottom', **lb)
        ax.text(2.12, mb, pct(mb), ha='left', va='center', **lb)
        ax.set_xlim(-.5, 2.5); ax.set_ylim(-.02, 1.02); num_axis(ax.yaxis)
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels(xticklabels, fontsize=FS['lab'] - .5, linespacing=1.0)
        ax.tick_params(axis='y', labelsize=FS['tick'], colors=SUB, length=0, pad=2, labelleft=True); ax.tick_params(axis='x', length=0, pad=3, colors=INK)
        ax.set_ylabel('rollouts scored 3 (%)', fontsize=FS['lab'] - .3, color=INK, labelpad=2)
        for v in (.25, .5, .75): ax.axhline(v, color=HAIR, lw=.5, zorder=0)
        ax.spines['left'].set_visible(j == 0); ax.spines['left'].set_color(HAIR); ax.spines['bottom'].set_color(HAIR)
        ax.set_title(f'({"abcd"[j]}) ' + lab.replace(' as persona', '\nas persona'), loc='left', fontsize=FS['title'], color=INK, fontweight='bold', pad=4)
    hd = [Line2D([], [], marker='D', ms=3.8, mfc=PAPER, mec=INK, mew=.9, lw=0, label=labels[0]),
          Line2D([], [], marker='o', ms=3.8, mfc=cols[0], mec=PAPER, mew=.3, lw=0, label=labels[1]),
          Line2D([], [], marker='o', ms=3.8, mfc=cols[1], mec=PAPER, mew=.3, lw=0, label=labels[2])]
    fig.legend(handles=hd[:1], loc='upper left', bbox_to_anchor=(.068, 1.01), ncol=1, frameon=False, fontsize=FS['leg'] - .2, handletextpad=.4)
    fig.legend(handles=hd[1:], loc='upper left', bbox_to_anchor=(.068, .958), ncol=1, frameon=False, fontsize=FS['leg'] - .2, handletextpad=.4, columnspacing=1.1)
    return fig
