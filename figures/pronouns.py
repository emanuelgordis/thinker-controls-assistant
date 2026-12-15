"""Figure 7 (fig:pronoun-clusters): which kinds of persona the model's "I" resembles while thinking and while answering, Qwen3-32B.

Each "I" token of the model's own default rollouts (no system prompt, no prefill; quoted or example "I"s removed) is read at layer 32.
Its state is projected on each of the 275 thinking persona directions (opener direction removed) and z-scored against the other
personas' projections on that direction (0 = as much as an average other persona). The z-scores are averaged over the personas of a
cluster. Points are means over tokens, bands 95% CIs (bootstrap over questions). Data: figure_data/pronouns/pronoun_clusters2.json
(cluster_z[cluster]['think-I' | 'answer-I'] = [mean, lo, hi]; the cluster members; token counts).
"""
import json
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
DATA = Path(__file__).resolve().parents[1] / 'figure_data' / 'pronouns'
PAPER = 'pronoun_clusters2_paper'
D = json.loads((DATA / 'pronoun_clusters2.json').read_text())
INK, MUTED, GRID = '#1a1a1a', '#52514e', '#e6e5e1'
THINK, ANS = '#0f6b4f', '#00a3c4'   # the thinker green and the assistant cyan of the steering figures (cyan a shade darker for small marks)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'pdf.fonttype': 42, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'xtick.major.size': 2.5, 'xtick.color': MUTED, 'xtick.labelsize': 7})
GROUPS = [('Human roles', [('human evaluative / cognitive roles', 'evaluative / cognitive'), ('human caring / helping roles', 'caring / helping'),
                           ('other human roles', 'other')]),
          ('Non-human roles', [('non-human: artificial agents', 'artificial agents'), ('non-human: nature / collective entities', 'nature / collective'),
                               ('non-human: supernatural beings', 'supernatural')])]
rows, y, heads = [], 0.0, []
for g, members in GROUPS:
    heads.append((g, y)); y -= 0.85
    for k, lab in members: rows.append((k, lab, y)); y -= 1.0
    y -= 0.25
fig, ax = plt.subplots(figsize=(5.2, 2.45)); fig.subplots_adjust(left=0.25, right=0.985, top=0.88, bottom=0.16)
lo = hi = 0
for k, lab, yi in rows:
    t, a = D['cluster_z'][k]['think-I'], D['cluster_z'][k]['answer-I']
    for v, col in ((t, THINK), (a, ANS)):
        ax.plot([v[1], v[2]], [yi, yi], color=col, lw=5.5, alpha=0.2, solid_capstyle='round', zorder=1)   # 95% CI
    ax.plot([a[0], t[0]], [yi, yi], color=MUTED, lw=0.9, zorder=2)
    for v, col in ((t, THINK), (a, ANS)): ax.plot(v[0], yi, 'o', color=col, ms=6, mec='white', mew=0.9, zorder=3)
    lo, hi = min(lo, t[1], a[1]), max(hi, t[2], a[2])
    ax.text(-0.012, yi, lab, transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=7.5, color=INK)
for g, yh in heads:
    ax.text(-0.012, yh, g, transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=7.5, color=INK, weight='bold')
m = np.ceil(max(-lo, hi) * 4) / 4 + 0.1
ax.set_xlim(-m, m); ax.set_ylim(rows[-1][2] - 0.6, heads[0][1] + 0.5)
ax.axvline(0, color=MUTED, lw=0.7, zorder=0); ax.grid(axis='x', color=GRID, lw=0.6, zorder=0); ax.set_axisbelow(True)
ax.set_yticks([]); ax.spines[['top', 'right', 'left']].set_visible(False); ax.spines['bottom'].set_color(MUTED)
ax.set_xlabel("mean z-score over the cluster's persona directions", fontsize=7.5, color=INK, labelpad=3)
dot = lambda c: Line2D([], [], ls='', marker='o', ms=5.6, mfc=c, mec='white', mew=0.9)
fig.legend([dot(THINK), dot(ANS)], ['“I” in thinking', '“I” in answering'], loc='upper left', bbox_to_anchor=(0.25, 1.0), ncol=2,
           frameon=False, fontsize=7.5, handletextpad=0.2, columnspacing=1.4, labelcolor=INK)
fig.savefig(f'{PAPER}.pdf')
