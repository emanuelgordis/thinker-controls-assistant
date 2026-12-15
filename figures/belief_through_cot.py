"""Appendix figure (fig:belief-through-cot): Qwen3-32B's state through the thinking, layer 47.

Map match (linear CKA, cross-half) between the 275 personas' states and the persona map of the answers that follow, at three points of
the rollout: the last prompt token, the last thinking token, and just before the answer. Dashed squares: with the system prompt; solid
circles: the system prompt removed and the same thinking pasted in (at the last prompt token every persona then has the same state, drawn
as 0, "no persona yet"); open circle: the prompt-removed state just before the answer against the answers given with the prompt. Dashed
grey: the thinking's words alone against the answers' map.

Data: figure_data/belief_through_cot/map_match.json.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import _steering_style as PS
from _belief_map import SYS, MUTED, REF, clean

DATA = Path(__file__).resolve().parents[1] / 'figure_data' / 'belief_through_cot'
PAPER = 'belief_through_cot'
D = json.load(open(DATA / 'map_match.json'))
w, wo, sw, tw = D['with_prompt'], D['without_prompt'], D['without_vs_answers_with_prompt'], D['thinking_words_alone']
fig, a = plt.subplots(figsize=(4.2, 2.8)); xx = np.arange(3)
a.plot([1.05, 2.25], [tw, tw], color=REF, lw=0.9, ls=(0, (3, 2))); a.text(2.3, tw, "thinking's\nwords alone\n(%.2f)" % tw, color=MUTED, ha='left', va='center', fontsize=6.3)
a.plot(xx, w, color=SYS, lw=1.4, ls=PS.DASH, marker='s', ms=3.6, mec='white', mew=0.6, zorder=3)
a.plot(xx[:2], [0, wo[1]], color=SYS, lw=0.9, ls=':', zorder=2); a.plot(0, 0, 'o', color=SYS, ms=4.0, mec='white', mew=0.6, zorder=4, clip_on=False)
a.text(0.08, 0.03, 'prompt removed:\nno persona yet', color=SYS, ha='left', va='bottom', fontsize=6.3)
a.plot(xx[1:], wo[1:], color=SYS, lw=1.6, ls='-', marker='o', ms=4.0, mec='white', mew=0.6, zorder=4)
a.plot(2, sw, 'o', mfc='white', mec=SYS, mew=1.1, ms=4.2, zorder=4)
for i in range(2): a.text(i, w[i] + 0.03, '%.2f' % w[i], color=SYS, ha='center', va='bottom', fontsize=6.5)
a.text(2, w[2] - 0.025, '%.2f' % w[2], color=SYS, ha='center', va='top', fontsize=6.5)
a.text(0.93, wo[1] - 0.005, '%.2f' % wo[1], color=SYS, ha='right', va='top', fontsize=6.5); a.text(2, wo[2] + 0.03, '%.2f' % wo[2], color=SYS, ha='center', va='bottom', fontsize=6.5)
a.text(1.93, sw - 0.035, '%.2f vs the answers\ngiven with the prompt' % sw, color=SYS, ha='right', va='top', fontsize=6.3)
a.set_xticks(xx); a.set_xticklabels(['last prompt\ntoken', 'last thinking\ntoken', 'just before\nthe answer']); a.set_xlim(-0.3, 2.85)
a.set_ylim(0, 1.0); a.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); a.set_ylabel('map match with the answers\nthat follow (CKA)'); clean(a)
fig.legend(handles=[Line2D([], [], color=SYS, lw=1.4, ls=PS.DASH, marker='s', ms=3.6, mec='white', label='with the system prompt'),
                    Line2D([], [], color=SYS, lw=1.6, ls='-', marker='o', ms=4.0, mec='white', label='system prompt removed,\nsame thinking pasted in')],
           loc='upper center', bbox_to_anchor=(0.55, 1.0), ncol=2, frameon=False, handlelength=2.6, columnspacing=1.4)
fig.subplots_adjust(left=0.15, right=0.97, top=0.86, bottom=0.14)
fig.savefig(f'{PAPER}.pdf', dpi=300)
