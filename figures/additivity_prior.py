"""Appendix figure (fig:additivity-prior): additivity of persona and Assistant prior, Qwen3-32B, 90 ordered pairs (A, B).

Belief = weights (A, B, the Assistant) of the three-reference mixture that best reproduces the mean next-token distribution of the
answers, in four cells with the same thinking text per question: neither cue (no system prompt, plain thinking), A's system prompt only
(the same plain thinking pasted in), B's thinking only (B's system-prompt thinking pasted in, no system prompt), and both (A's system
prompt + B's system-prompt thinking pasted in); per pair, averaged over the five prompt variants.
(a) The Assistant's share of the belief in the four cells (one dot per pair, bar = median). (b) A's and B's shares with both cues against
the shares predicted by adding log-odds (per prompt variant, weights proportional to prompt-only x thinking-only / neither, renormalised;
then averaged over the variants); large dots = medians.

Data: figure_data/additivity_prior/pairs.csv: per pair, the Assistant's share in each cell (`<cell>_S`), and A's and B's shares
predicted (`predicted_A`, `predicted_B`) and measured with both cues (`both_A`, `both_B`).
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'figure_data' / 'additivity_prior'
PAPER = 'additivity_prior'
rows = list(csv.DictReader(open(DATA / 'pairs.csv')))
col = lambda k: np.array([float(r[k]) for r in rows])
INK, MUTED, REF, GRIDC, BG = '#1a1a1a', '#52514e', '#8a8984', '#e6e5e1', '#ffffff'
COL = {'A': '#3d4bc4', 'B': '#bf7603'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
                     'axes.edgecolor': INK, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'pdf.fonttype': 42, 'text.color': INK, 'axes.labelcolor': INK})
fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.75), gridspec_kw={'width_ratios': [1.37, 1]})
fig.subplots_adjust(left=0.085, right=0.985, bottom=0.17, top=0.9, wspace=0.3)
ticks = [0, 0.25, 0.5, 0.75, 1]
for ax in (a, b):
    ax.set_yticks(ticks); ax.set_axisbelow(True); ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y' if ax is a else 'both', lw=0.5, color=GRIDC)
a.set_ylim(0, 1.055); a.set_xlim(-0.46, 3.63)
a.set_ylabel("the Assistant's share of the belief")
a.set_xticks(range(4), ['neither', "A's system\nprompt", "B's\nthinking", 'both'])
rng = np.random.default_rng(77)   # horizontal jitter of the dots
for i, s in enumerate(['plain', 'prompt', 'thinking', 'both']):
    y = col(s + '_S'); m = np.median(y)
    a.scatter(i + rng.uniform(-0.21, 0.21, len(y)), y, s=7, fc=MUTED, ec=BG, lw=0.22, alpha=0.6, zorder=2)
    a.plot([i - 0.245, i + 0.245], [m, m], lw=1.2, color=INK, zorder=3)
    a.text(i + 0.285, m, f'{m:.2f}', ha='left', va='center', size=6.8, weight='bold', color=INK)
b.set_xlim(0, 1); b.set_ylim(0, 1); b.set_xticks(ticks); b.set_aspect('equal')
b.set_xlabel('share predicted by adding log-odds'); b.set_ylabel('share with both cues')
b.plot([0, 1], [0, 1], color=REF, lw=0.8, ls=(0, (3, 2)), zorder=1)
b.text(0.97, 0.9, 'as predicted', rotation=45, rotation_mode='anchor', ha='right', va='bottom', fontsize=6.5, color=REF)
for k, xy in (('A', (0.05, 0.9)), ('B', (0.95, 0.1))):
    x, y = col('predicted_' + k), col('both_' + k)
    b.scatter(x, y, s=8, fc=COL[k], ec=BG, lw=0.25, alpha=0.8, zorder=2)
    b.scatter(np.median(x), np.median(y), s=40, ec=INK, fc=COL[k], lw=0.7, zorder=4)
    b.text(*xy, 'persona ' + k, ha='left' if k == 'A' else 'right', va='center', fontsize=7, color=COL[k], weight='bold',
           bbox=dict(boxstyle='square,pad=0.1', fc=BG, ec='none', alpha=0.9))
fig.canvas.draw()
fig.text(a.get_position().x0 - 0.07, 0.985, '(a) the Assistant prior', fontsize=7.2, ha='left', va='top')
fig.text(b.get_position().x0 - 0.07, 0.985, '(b) both cues', fontsize=7.2, ha='left', va='top')
fig.savefig(f'{PAPER}.pdf', dpi=300)
