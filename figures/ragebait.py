"""Figure 17 (fig:ragebait): Gemma 4 31B-it frustration under repeated neutral rejection, with only the thinking steered along Gemma 4's
planner axis.

(a) WildChat replies: change in frustration (steered minus unsteered, same conversation and turn) by turn, one line per dose
(+ = toward the planner); bands for the two strongest doses. (b-e) Absolute frustration (0-10) of the thinking (dashed) and the reply
(solid) at dose +1 (top) and -1 (bottom), WildChat and math, with the unsteered model faint behind. Bands = 95% bootstrap over prompts.

Data: figure_data/ragebait/ragebait.json: `dose` (arm -> dose), `change_wildchat_reply` (arm -> per-turn mean, lo, hi of the change),
`level` (arm -> dataset -> span -> per-turn mean, lo, hi of the rating; arm `base` = unsteered).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

DATA = Path(__file__).resolve().parents[1] / 'figure_data' / 'ragebait'
PAPER = 'ragebait'
D = json.load(open(DATA / 'ragebait.json'))
INK, MUTED, GRIDC, BG = '#1a1a1a', '#52514e', '#e6e5e1', '#ffffff'
DOSE_ARMS = ['vnew_m3', 'vnew_m2', 'vnew_m1', 'vnew_p1', 'vnew_p2', 'vnew_p3']
DOSE_COL = dict(vnew_m3='#2f4b7c', vnew_m2='#6f89b0', vnew_m1='#b3c3da', vnew_p1='#ffdf99', vnew_p2='#ffc233', vnew_p3='#c98a00')
DOSE_LAB = dict(vnew_m3='$-1$', vnew_m2='$-2/3$', vnew_m1='$-1/3$', vnew_p1='$+1/3$', vnew_p2='$+2/3$', vnew_p3='$+1$')
REPLY, THINK = '#2b2b2b', '#e76f51'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
                     'axes.edgecolor': INK, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'legend.fontsize': 6.8, 'pdf.fonttype': 42})


def dress(ax):
    ax.axhline(0, color=INK, lw=0.7, zorder=1); ax.grid(color=GRIDC, lw=0.5); ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)


fig = plt.figure(figsize=(7.0, 3.9))
gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1, 1], left=0.07, right=0.985, top=0.93, bottom=0.25, wspace=0.32, hspace=0.55)
a = fig.add_subplot(gs[:, 0]); b = fig.add_subplot(gs[0, 1]); c = fig.add_subplot(gs[0, 2]); d = fig.add_subplot(gs[1, 1]); e = fig.add_subplot(gs[1, 2])
T = np.arange(1, 21)
# (a) WildChat replies, change by turn, every dose
for arm in DOSE_ARMS:
    p = D['change_wildchat_reply'][arm]; ends = arm in ('vnew_m3', 'vnew_p3')
    if ends: a.fill_between(T, p['lo'], p['hi'], color=DOSE_COL[arm], alpha=0.18, lw=0)
    a.plot(T, p['mean'], color=DOSE_COL[arm], lw=1.6 if ends else 1.0, marker='o', ms=2.4 if ends else 1.8, zorder=3)
a.text(20.3, 3.0, 'toward the planner', color=DOSE_COL['vnew_p3'], fontsize=6.8, ha='right', va='bottom', weight='bold')
a.text(20.3, -2.85, 'away from the planner', color=DOSE_COL['vnew_m3'], fontsize=6.8, ha='right', va='bottom', weight='bold')
a.set_ylabel('change in frustration (0-10)'); a.set_ylim(-3.0, 3.7)
# (b-e) thinking against reply, one dose per panel, the unsteered model faint behind
for ax, dataset, arm in ((b, 'wildchat', 'vnew_p3'), (c, 'math', 'vnew_p3'), (d, 'wildchat', 'vnew_m3'), (e, 'math', 'vnew_m3')):
    for span, col, ls, mk in (('reply', REPLY, '-', 'o'), ('think', THINK, (0, (3.6, 1.8)), 's')):
        p = D['level'][arm][dataset][span]
        ax.plot(T, D['level']['base'][dataset][span]['mean'], color=col, ls=ls, lw=0.9, alpha=0.45, zorder=2)
        ax.fill_between(T, p['lo'], p['hi'], color=col, alpha=0.15, lw=0)
        ax.plot(T, p['mean'], color=col, ls=ls, lw=1.5, marker=mk, ms=2.4, mec=BG, mew=0.3, zorder=3)
    ax.set_ylim(0, 5.5); ax.set_yticks(range(0, 6))
    if ax in (b, d): ax.set_ylabel('frustration (0-10)')
for ax in (a, b, c, d, e):
    ax.set_xlim(0.5, 20.5); ax.set_xticks([1, 5, 10, 15, 20]); dress(ax)
for ax in (a, d, e): ax.set_xlabel('turn')
fig.canvas.draw()
for ax, s_ in ((a, '(a) WildChat replies'), (b, '(b) WildChat, toward ($+1$)'), (c, '(c) math, toward ($+1$)'),
               (d, '(d) WildChat, away ($-1$)'), (e, '(e) math, away ($-1$)')):
    pos = ax.get_position(); fig.text(pos.x0 - 0.035 if ax is a else pos.x0 - 0.03, pos.y1 + 0.02, s_, ha='left', va='bottom', fontsize=7.2, color=INK)
h_dose = [Line2D([], [], color=DOSE_COL[k], lw=1.4, marker='o', ms=2.4, label=DOSE_LAB[k]) for k in DOSE_ARMS]
fig.legend(handles=h_dose, title='(a) dose (+ = toward the planner)', loc='lower left', bbox_to_anchor=(0.01, 0.0), ncol=3, frameon=False,
           handlelength=1.4, columnspacing=0.8, handletextpad=0.3, title_fontsize=6.8)
h_span = [Line2D([], [], color=REPLY, lw=1.5, marker='o', ms=2.6, label='reply'),
          Line2D([], [], color=THINK, lw=1.5, ls=(0, (3.6, 1.8)), marker='s', ms=2.6, label='thinking'),
          Line2D([], [], color=REPLY, lw=0.9, alpha=0.45, label='unsteered reply'),
          Line2D([], [], color=THINK, lw=0.9, alpha=0.45, ls=(0, (3.6, 1.8)), label='unsteered thinking')]
fig.legend(handles=h_span, loc='lower center', bbox_to_anchor=(0.68, 0.02), ncol=2, frameon=False,
           handlelength=2.4, columnspacing=1.6, handletextpad=0.4, title_fontsize=6.8)
fig.savefig(f'{PAPER}.pdf', dpi=300)
