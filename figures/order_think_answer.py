"""Figure 6 (fig:order-think-answer): how the thinking and the assistant (answer) persona spaces of Qwen3-32B line up, component by
component.

Row 1: role order, |Spearman| over the 275 personas between their loadings on thinking-space PC k and answer-space PC k in
log-probability space; last cell = the two assistant axes. Row 2: |cosine| between thinking PC k and answer PC k as directions in
activation space (layer 32); last cell = the two assistant axes. Above and below: each PC's share of the persona variance in each
space (log-prob / activation). Role-order values below the 95th percentile of a persona-label permutation null are greyed.
Data: figure_data/order_think_answer/strip_values.json.
"""
import json
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

DATA = Path(__file__).resolve().parents[1] / 'figure_data' / 'order_think_answer'
PAPER = 'ordering_think_vs_answer_mixed_strip'
V = json.loads((DATA / 'strip_values.json').read_text()); LG, AC = V['logprob'], V['activation']
INK, SUB = '#0b0b0b', '#52514e'; BLUE = '#0072B2'; cm = LinearSegmentedColormap.from_list('b', ['#ffffff', '#b9d7ea', BLUE]); fw = max(V['role_order_null_95'].values())
M = np.array([LG['role_order_abs_spearman'] + [abs(LG['axis_spearman'])], AC['direction_abs_cosine'] + [abs(AC['axis_cosine'])]]); n = M.shape[1]
fig, ax = plt.subplots(figsize=(14.8, 3.6), facecolor='white'); ax.imshow(M, cmap=cm, vmin=0, vmax=1, aspect='equal')
for i in range(2):
    for j in range(n):
        y = M[i, j]; ax.text(j, i, f'{y:.2f}'[1:] if y < .995 else '1.0', ha='center', va='center', fontsize=10, color=('white' if y > .62 else (INK if (i == 1 or y >= fw) else '#a9a8a3')))
ax.plot([n - 1.5, n - 1.5], [-.5, 1.5], color=INK, lw=.9, clip_on=False); ax.set_xticks([]); ax.set_yticks([0, 1]); ax.set_yticklabels(['role order', 'cosine similarity'], fontsize=9.4); ax.tick_params(length=0); [s_.set_visible(False) for s_ in ax.spines.values()]
for j in range(n): ax.text(j, 1.8, f'PC{j+1}' if j < 10 else 'Assistant\naxis', ha='center', va='center', fontsize=9.4, color=INK, clip_on=False)
for yy, lab, a_, b_ in ((-.95, 'think var (%): log-prob\nactivation', LG['variance_share_thinking'], AC['variance_share_thinking']),
                        (2.4, 'assistant var (%): log-prob\nactivation', LG['variance_share_answer'], AC['variance_share_answer'])):
    ax.text(-.7, yy, lab, ha='right', va='center', fontsize=8.8, color=SUB, clip_on=False)
    for j in range(10): ax.text(j, yy, f'{100*a_[j]:.1f}\n{100*b_[j]:.1f}', ha='center', va='center', fontsize=8.4, color=SUB, clip_on=False)
ax.text((n - 1) / 2, -1.45, 'Thinking vs Assistant: log-prob role order and activation cosine similarity', ha='center', va='bottom', fontsize=11.5, color=INK, fontweight='bold', clip_on=False); ax.set_ylim(2.7, -1.9); ax.set_xlim(-.5, n - .5)
fig.tight_layout(); fig.savefig(f'{PAPER}.pdf', bbox_inches='tight')
