"""Figure 9 (fig:logit-order): activations and next-token distributions order the personas the same way.

For each of PC1-10 of the 275 personas' system-prompt answers, the |Spearman| correlation between the persona order on the
activation PC and on the log-probability PC of the same number, plus the Assistant axis built each way; under each PC the share of
variance it explains in each space. Numbers in grey are below the permutation null's familywise 95% level.
Data: figure_data/order_act_logprob/ordering.json (pc_rho_act_vs_logprob, assistant_axis_rho, variance_share, null_95_familywise)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

DATA = Path(__file__).resolve().parents[1] / 'figure_data' / 'order_act_logprob'
PAPER = 'ordering_act_vs_logprob_axis'
D = json.load(open(DATA / 'ordering.json'))
INK, SUB = '#0b0b0b', '#52514e'; BLUE = '#0072B2'; cm = LinearSegmentedColormap.from_list('b', ['#ffffff', '#b9d7ea', BLUE])
fw = D['null_95_familywise']
v = np.r_[np.abs(np.array(D['pc_rho_act_vs_logprob'])), abs(D['assistant_axis_rho'])]; n = len(v)
fig, ax = plt.subplots(figsize=(13.4, 2.8), facecolor='white'); ax.imshow(v[None, :], cmap=cm, vmin=0, vmax=1, aspect='equal')
for j, y in enumerate(v):
    ax.text(j, 0, f'{y:.2f}'[1:] if y < .995 else '1.0', ha='center', va='center', fontsize=10, color=('white' if y > .62 else (INK if y >= fw else '#a9a8a3')))
ax.plot([n - 1.5, n - 1.5], [-.5, .5], color=INK, lw=.9, clip_on=False); ax.set_xticks([]); ax.set_yticks([]); [s_.set_visible(False) for s_ in ax.spines.values()]
for j in range(n):
    ax.text(j, .8, f'PC{j+1}' if j < 10 else 'Assistant\naxis', ha='center', va='center', fontsize=9.4, color=INK, clip_on=False)
for yy, lab, key in ((-.95, 'activation variance', 'activations'), (1.25, 'log-prob variance', 'logprob')):
    ax.text(-.7, yy, lab, ha='right', va='center', fontsize=8.8, color=SUB, clip_on=False)
    for j in range(10):
        ax.text(j, yy, f'{100*D["variance_share"][key][j]:.1f}%', ha='center', va='center', fontsize=8.8, color=SUB, clip_on=False)
ax.set_ylim(1.55, -1.3); ax.set_xlim(-.5, n - .5)
ax.set_title('Assistant: role order on activation PCs vs log-prob PCs, |Spearman|', loc='left', fontsize=11.5, color=BLUE, pad=22, fontweight='bold')
fig.tight_layout(); fig.savefig(f'{PAPER}.pdf', bbox_inches='tight')
