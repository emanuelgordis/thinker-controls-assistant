"""Figure 13 (Appendix, "Mixed belief states"): where the answers of 90 persona pairs A/B sit between A, B and the Assistant.

Every answer is generated under persona A's system prompt, with one of three kinds of thinking: A's own (the control), B's prefill
thinking pasted in ("thinker B"), or B's system-prompt thinking pasted in ("planner B").
  belief = the weights (A, B, Assistant) of the mixture of three reference next-token distributions that best reproduces the answers'
           mean next-token distribution (minimum KL, cross-fitted by prompt variant). Corners: A's and B's system-prompt answers rated
           fully in role; the Assistant's plain answers.
  state  = the same weights for the answers' mean residual-stream state at layer 47, against the corners' mean states (nearest point
           of the triangle; corners: A's and B's rated system-prompt answers, the default system prompts' answers).
(a) the beliefs on the triangle, large dots = medians; (b) B's weight in the state against B's weight in the belief, one dot per pair.
Data: figure_data/ab_belief/ab_belief_points.json (points[arm]: per pair A, B, belief, state; r_B_state_vs_belief; layer)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

DATA = Path(__file__).resolve().parents[1] / 'figure_data' / 'ab_belief'
D = json.load(open(DATA / 'ab_belief_points.json'))
INK, MUTED, REF, GRIDC, PAPER = '#1a1a1a', '#52514e', '#8a8984', '#e6e5e1', '#ffffff'
COL = {'A_alone': '#76756f', 'swap': '#2e9a6e', 'swap_st': '#7b3294'}
NAME = {'A_alone': 'planner A\n(control)', 'swap': 'thinker B', 'swap_st': 'planner B'}
ARMS = ('A_alone', 'swap', 'swap_st')   # draw order: the control underneath
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
                     'axes.edgecolor': '#1a1a1a', 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'legend.fontsize': 6.8, 'pdf.fonttype': 42})
S3 = np.sqrt(3) / 2


def xy(w):
    w = np.asarray(w); return w[..., 1] + w[..., 2] / 2, w[..., 2] * S3      # A (0,0), B (1,0), the Assistant (1/2, sqrt3/2)


P = D['points']

fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.9), gridspec_kw=dict(width_ratios=[1.45, 1]))
fig.subplots_adjust(left=0.01, right=0.985, top=0.80, bottom=0.14, wspace=0.12)
# (a) the triangle
a.fill([0, 1, .5], [0, 0, S3], color='#f4f4f2', lw=0, zorder=0); a.plot([0, 1, .5, 0], [0, 0, S3, 0], color=REF, lw=0.7, zorder=1)
for k in ARMS:
    x, y = xy([p['belief'] for p in P[k]]); a.scatter(x, y, s=8, fc=COL[k], ec=PAPER, lw=0.25, alpha=0.85, zorder=3)
LAB = {'A_alone': (0.20, 0.50, 'right'), 'swap': (0.08, 0.24, 'right'), 'swap_st': (0.83, 0.40, 'left')}
for k in ARMS:
    m = np.median([p['belief'] for p in P[k]], 0); mx, my = xy(m)
    a.scatter([mx], [my], s=44, fc=COL[k], ec=INK, lw=0.7, zorder=6)
    lx, ly, ha = LAB[k]
    a.annotate(f"{NAME[k]}\nA {m[0]:.2f}, B {m[1]:.2f}", (mx, my), xytext=(lx, ly), textcoords='data', fontsize=6.5, color=COL[k], ha=ha, va='bottom',
               weight='bold', bbox=dict(boxstyle='square,pad=0.1', fc=PAPER, ec='none', alpha=0.9),
               arrowprops=dict(arrowstyle='-', color=COL[k], lw=0.6, shrinkA=1, shrinkB=4))
a.text(-0.02, -0.03, 'persona A', ha='center', va='top', fontsize=7, color=INK); a.text(1.02, -0.03, 'persona B', ha='center', va='top', fontsize=7, color=INK)
a.text(0.5, S3 + 0.025, 'the Assistant', ha='center', va='bottom', fontsize=7, color=INK)
a.set_xlim(-0.36, 1.36); a.set_ylim(-0.09, S3 + 0.09); a.set_aspect('equal'); a.axis('off')
# (b) state vs belief, B's weight
b.plot([0, 1], [0, 1], color=REF, lw=0.8, ls=(0, (3, 2)), zorder=1)
for k in ARMS:
    x = [p['belief'][1] for p in P[k]]; y = [p['state'][1] for p in P[k]]
    b.scatter(x, y, s=8, fc=COL[k], ec=PAPER, lw=0.25, alpha=0.9, zorder=3)
r = D['r_B_state_vs_belief']   # no r for the control: B's share barely varies there
b.text(0.05, 0.42, f"r = {r['swap']:.2f}", color=COL['swap'], fontsize=6.8, weight='bold', ha='left', va='bottom')
b.text(0.60, 0.88, f"r = {r['swap_st']:.2f}", color=COL['swap_st'], fontsize=6.8, weight='bold', ha='right', va='bottom')
b.set_xlim(0, 1); b.set_ylim(0, 1); b.set_aspect('equal'); b.set_xticks([0, .25, .5, .75, 1]); b.set_yticks([0, .25, .5, .75, 1])
b.set_xlabel("B's share of the belief"); b.set_ylabel("B's share of the state (layer %d)" % D['layer'])
b.spines[['top', 'right']].set_visible(False); b.grid(color=GRIDC, lw=0.5); b.set_axisbelow(True)
fig.canvas.draw(); pa, pb = a.get_position(), b.get_position(); ytop = max(pa.y1, pb.y1) + 0.035   # panel labels on one line, clear of the ticks
fig.text(pa.x0 + 0.02, ytop, '(a)', ha='left', va='top', fontsize=7.5, color=INK); fig.text(pb.x0 - 0.085, ytop, '(b)', ha='left', va='top', fontsize=7.5, color=INK)
fig.text(0.5, 0.995, "All under A's system prompt, with:", ha='center', va='top', fontsize=6.8, color=MUTED)
fig.legend(handles=[Line2D([], [], marker='o', ms=4, mfc=COL['A_alone'], mec=PAPER, lw=0, label="planner A (control): A's own thinking"),
                    Line2D([], [], marker='o', ms=4, mfc=COL['swap'], mec=PAPER, lw=0, label="thinker B: B's prefill thinking"),
                    Line2D([], [], marker='o', ms=4, mfc=COL['swap_st'], mec=PAPER, lw=0, label="planner B: B's system-prompt thinking")],
           loc='upper center', bbox_to_anchor=(0.5, 0.955), ncol=3, frameon=False, handletextpad=0.3, columnspacing=1.4)
fig.savefig('ab_belief_mix.pdf', dpi=300)
