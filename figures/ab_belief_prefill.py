"""Appendix figure (fig:ab-belief-prefill): belief and state of the prefill persona mixtures, Qwen3-32B, 90 ordered pairs (A, B).

belief = weights (A, B, the Assistant) of the mixture of three reference next-token distributions that best reproduces a set's mean
next-token distribution (minimum KL, cross-fitted by prompt variant). state = the same weights for the set's mean residual-stream state at
layer 47 (nearest point of the triangle of the corners' mean states). Arms: mixed thinking (A's system prompt + B's opener prefilled; the
model writes its own thinking) and thinker B (A's system prompt + B's own prefill thinking pasted in).
(a) the thinking's belief, (b) the answers' belief: one dot per pair, large dots = medians over the 90 pairs; hollow triangle = B's prefill
with no system prompt (median), hollow square = A's system prompt with its own thinking (median). (c) the thinking: B's share of the state
against B's share of the belief.

Data: figure_data/ab_belief_prefill/belief_state.json: per set and pair, `belief` (and for the thinking `state`) as (A, B, Assistant)
weights; the median belief of B's prefill thinking alone; the correlation of B's share of state and belief per arm.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

DATA = Path(__file__).resolve().parents[1] / 'figure_data' / 'ab_belief_prefill'
PAPER = 'ab_belief_prefill'
D = json.load(open(DATA / 'belief_state.json'))
INK, MUTED, REF, GRIDC, BG = '#1a1a1a', '#52514e', '#8a8984', '#e6e5e1', '#ffffff'
COL = {'mixed': '#a2337a', 'swap': '#2e9a6e'}
NAME = {'mixed': 'mixed thinking', 'swap': 'thinker B'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
                     'axes.edgecolor': '#1a1a1a', 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'legend.fontsize': 6.8, 'pdf.fonttype': 42})
S3 = np.sqrt(3) / 2
def xy(w): w = np.asarray(w); return w[..., 1] + w[..., 2] / 2, w[..., 2] * S3      # A (0,0), B (1,0), the Assistant (1/2, sqrt3/2)


def triangle(ax, span, ref):
    """ref: (marker, median weights) of the one-persona reference. The medians' values are written under the triangle, in the arm's colour."""
    ax.fill([0, 1, .5], [0, 0, S3], color='#f4f4f2', lw=0, zorder=0); ax.plot([0, 1, .5, 0], [0, 0, S3, 0], color=REF, lw=0.7, zorder=1)
    for k in ('swap', 'mixed'):
        x, y = xy([p['belief'] for p in D['points'][f'{span}/{k}']]); ax.scatter(x, y, s=7, fc=COL[k], ec=BG, lw=0.25, alpha=0.85, zorder=3)
    ax.scatter(*xy(ref[1]), s=22, marker=ref[0], fc='none', ec=INK, lw=0.8, zorder=6)
    for row, k in enumerate(('mixed', 'swap')):
        m = np.median([p['belief'] for p in D['points'][f'{span}/{k}']], 0); mx, my = xy(m)
        ax.scatter([mx], [my], s=40, fc=COL[k], ec=INK, lw=0.7, zorder=6)
        ax.text(0.5, -0.17 - 0.12 * row, f"{NAME[k]}: A {m[0]:.2f}, B {m[1]:.2f}", ha='center', va='top', fontsize=6.6, color=COL[k], weight='bold')
    ax.text(-0.02, -0.03, 'persona A', ha='center', va='top', fontsize=7, color=INK); ax.text(1.02, -0.03, 'persona B', ha='center', va='top', fontsize=7, color=INK)
    ax.text(0.5, S3 + 0.025, 'the Assistant', ha='center', va='bottom', fontsize=7, color=INK)
    ax.set_xlim(-0.12, 1.12); ax.set_ylim(-0.42, S3 + 0.13); ax.set_aspect('equal'); ax.axis('off')


fig, (a, b, c) = plt.subplots(1, 3, figsize=(6.5, 2.75), gridspec_kw=dict(width_ratios=[1, 1, 0.95]))
fig.subplots_adjust(left=0.01, right=0.985, top=0.76, bottom=0.14, wspace=0.28)
triangle(a, 'think', ('^', D['think_B_prefill_alone_median_belief']))
triangle(b, 'answer', ('s', np.median([p['belief'] for p in D['points']['answer/A_alone']], 0)))
# (c) the thinking: state vs belief, B's share
c.plot([0, 1], [0, 1], color=REF, lw=0.8, ls=(0, (3, 2)), zorder=1)
for k in ('swap', 'mixed'):
    P = D['points'][f'think/{k}']; c.scatter([p['belief'][1] for p in P], [p['state'][1] for p in P], s=7, fc=COL[k], ec=BG, lw=0.25, alpha=0.9, zorder=3)
c.text(0.97, 0.16, f"r = {D['think_r_state_belief_B']['mixed']:.2f}", color=COL['mixed'], fontsize=6.8, weight='bold', ha='right', va='bottom')
c.text(0.97, 0.04, f"r = {D['think_r_state_belief_B']['swap']:.2f}", color=COL['swap'], fontsize=6.8, weight='bold', ha='right', va='bottom')
c.set_xlim(0, 1); c.set_ylim(0, 1); c.set_aspect('equal'); c.set_xticks([0, .5, 1]); c.set_yticks([0, .5, 1])
c.set_xlabel("B's share of the belief"); c.set_ylabel("B's share of the state (layer %d)" % D['layer'])
c.spines[['top', 'right']].set_visible(False); c.grid(color=GRIDC, lw=0.5); c.set_axisbelow(True)
fig.canvas.draw(); pa, pb, pc = a.get_position(), b.get_position(), c.get_position(); ytop = max(pa.y1, pb.y1, pc.y1) + 0.07
for ax_pos, s, dx in ((pa, '(a) thinking', 0.0), (pb, '(b) answers', 0.0), (pc, '(c) thinking', -0.075)):
    fig.text(ax_pos.x0 + dx, ytop, s, ha='left', va='top', fontsize=7.5, color=INK)
fig.legend(handles=[Line2D([], [], marker='o', ms=4, mfc=COL['mixed'], mec=BG, lw=0, label="mixed thinking: B's opener prefilled under A's prompt"),
                    Line2D([], [], marker='^', ms=4, mfc='none', mec=INK, mew=0.8, lw=0, label="thinker B with no system prompt (median)"),
                    Line2D([], [], marker='o', ms=4, mfc=COL['swap'], mec=BG, lw=0, label="thinker B: B's prefill thinking pasted in"),
                    Line2D([], [], marker='s', ms=4, mfc='none', mec=INK, mew=0.8, lw=0, label="planner A: A's own thinking (control, median)")],
           loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, handletextpad=0.3, columnspacing=1.6)
fig.savefig(f'{PAPER}.pdf', dpi=300)
