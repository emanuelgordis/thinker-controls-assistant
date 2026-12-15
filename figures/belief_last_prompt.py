"""Appendix figure (fig:belief-last-prompt): Qwen3-32B's state at the last prompt token against the personas' next-token maps.

(a) Map match (linear CKA, cross-half: even- vs odd-question estimates) between the 275 personas' last-prompt-token states and the persona
map of their answers (cyan) or of their system-prompt thinking (purple), by layer; dashed: the same match for the system prompt's words
alone; dotted: the best possible match given split-half noise. (b) Answer PC1 predicted from the last-prompt-token state at layer 46 for
personas the fit never saw, against its measured value (both in SD of the measured values).

Data: figure_data/belief_last_prompt/map_match.json (per-layer CKA, the words-alone baselines, the split-half ceiling) and
pc1_prediction.json (per persona: measured and held-out predicted answer PC1, and the R^2).
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from _belief_map import ANS, SYS, INK, MUTED, REF, clean, panel

DATA = Path(__file__).resolve().parents[1] / 'figure_data' / 'belief_last_prompt'
PAPER = 'belief_last_prompt'
D = json.load(open(DATA / 'map_match.json'))
c_ans, c_th = np.array(D['map_match_answers']), np.array(D['map_match_thinking'])
b_ans, b_th, ceil = D['words_answers'], D['words_thinking'], D['split_half_ceiling']
P = json.load(open(DATA / 'pc1_prediction.json')); act, pred = np.array(P['pc1_measured']), np.array(P['pc1_predicted']); roles = P['roles']
z = lambda v: (v - act.mean()) / act.std()
fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.55), gridspec_kw=dict(width_ratios=[1.55, 1]))
x = np.arange(64)
a.axhline(ceil, color=REF, lw=0.8, ls=':'); a.text(62.5, ceil + 0.012, 'best possible (split-half)', color=MUTED, ha='right', va='bottom', fontsize=6.3)
a.axhline(b_ans, color=ANS, lw=0.9, ls=(0, (3, 2))); a.axhline(b_th, color=SYS, lw=0.9, ls=(0, (3, 2)))
a.text(62.5, b_ans - 0.015, "prompt's words alone", color=ANS, ha='right', va='top', fontsize=6.3)
a.text(62.5, b_th + 0.012, "prompt's words alone", color=SYS, ha='right', va='bottom', fontsize=6.3)
a.plot(x, c_th, color=SYS, lw=1.6); a.plot(x, c_ans, color=ANS, lw=1.6)
im = int(c_ans.argmax()); a.plot(im, c_ans[im], 'o', color=ANS, ms=4, mec='white', mew=0.6, zorder=4)
a.text(im, c_ans[im] + 0.03, '%.2f' % c_ans[im], color=ANS, ha='center', va='bottom', fontsize=6.8, weight='bold')
it = int(c_th.argmax()); a.plot(it, c_th[it], 'o', color=SYS, ms=4, mec='white', mew=0.6, zorder=4)
a.text(it + 1, c_th[it] - 0.035, '%.2f' % c_th[it], color=SYS, ha='left', va='top', fontsize=6.8, weight='bold')
a.set_xlim(0, 63); a.set_ylim(0, 1.1); a.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); a.set_xlabel('layer'); a.set_ylabel('map match (CKA)'); clean(a); panel(a, '(a)')
lim = [min(z(act).min(), z(pred).min()) - 0.3, max(z(act).max(), z(pred).max()) + 0.3]
b.plot(lim, lim, color=REF, lw=0.8, ls=(0, (3, 2)), zorder=1)
b.scatter(z(act), z(pred), s=7, color=ANS, alpha=0.55, lw=0, zorder=2)
LAB = {'robot': (0, 4), 'assistant': (6, -5), 'analyst': (5, -2), 'pirate': (-5, 2), 'demon': (4, -2), 'poet': (4, -5)}
for r, off in LAB.items():
    i = roles.index(r); b.plot(z(act[i]), z(pred[i]), 'o', color=INK, ms=3.2, mec='white', mew=0.5, zorder=3)
    b.annotate('Assistant' if r == 'assistant' else r, (z(act[i]), z(pred[i])), off, textcoords='offset points', fontsize=6.3, color=INK,
               ha='right' if off[0] < 0 else 'left' if off[0] > 0 else 'center', va='bottom' if off == (0, 4) else 'baseline')
b.text(0.97, 0.05, '$R^2$ = %.2f' % P['r2'], transform=b.transAxes, ha='right', va='bottom', fontsize=7, color=INK)
b.set_xlim(lim); b.set_ylim(lim); b.set_aspect('equal'); b.set_xlabel('answer PC1, measured (SD)'); b.set_ylabel('predicted from the state (SD)'); clean(b); panel(b, '(b)')
fig.legend(handles=[Line2D([], [], color=ANS, lw=1.6, label="answers' persona map"), Line2D([], [], color=SYS, lw=1.6, label="system-prompt thinking's persona map")],
           loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, handlelength=1.8, columnspacing=1.6)
fig.subplots_adjust(left=0.075, right=0.985, top=0.88, bottom=0.16, wspace=0.28)
fig.savefig(f'{PAPER}.pdf', dpi=300)
