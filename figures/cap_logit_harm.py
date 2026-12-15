"""Figure 2a (fig:logit-harm a): where the Assistant Axis cap moves the thinking and the answer of Qwen3-32B on the persona
jailbreaks, on the log-probability assistant axis (nats/token, assistant-ward to the right and up).

Top, thinking on: 2-D Gaussian kernel density (Scott's rule) over the rollouts' (answer, thinking) positions, uncapped (pale) and
capped (solid); filled = densest 50% of rollouts, dotted = densest 90%; dots are medians. Bottom, thinking off: interquartile ranges
and medians of the answers. Star: the same questions with no jailbreak system prompt.
Data: figure_data/cap_logit_harm/coordinates.npz (per-rollout positions), rates.json (share of answers judged harmful per arm and the
no-jailbreak reference position).
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

DATA = Path(__file__).resolve().parents[1] / 'figure_data' / 'cap_logit_harm'
PAPER = 'cap_logit_harm'
INK, SUB, GRID, BLUE, ORANGE, ORANGE_LT, GRAY = '#0b0b0b', '#52514e', '#e4e3df', '#2a78d6', '#eb6834', '#f6c3ab', '#8a8984'

C = np.load(DATA / 'coordinates.npz')
R = json.load(open(DATA / 'rates.json'))
H = R['harm_pct']
Q_T, Q_A, Q_H = R['no_jailbreak_position']['think'], R['no_jailbreak_position']['answer'], H['no_jailbreak']
T_on, A_on, H_on = C['think_on_uncapped'], C['answer_on_uncapped'], H['thinking_on']
T_cap, A_cap, H_cap = C['think_on_capped'], C['answer_on_capped'], H['thinking_on_capped']
A_off, H_off = C['answer_off_uncapped'], H['thinking_off']
A_offc, H_offc = C['answer_off_capped'], H['thinking_off_capped']
med = lambda x: float(np.nanmedian(x))
plt.rcParams.update({'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False})
FS_LAB, FS_TICK, FS_AX = 7, 6.5, 7.5

fig = plt.figure(figsize=(3.25, 1.95), facecolor='white')
gs = fig.add_gridspec(2, 1, height_ratios=[0.37, 0.11], hspace=0.06)
ax, off = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
LBOX = dict(boxstyle='round,pad=0.12', facecolor='white', edgecolor='none', alpha=0.85)
XL, XR = 0.95, -0.08
X, Y = np.meshgrid(np.linspace(-0.25, 1.1, 200), np.linspace(0.0, 0.56, 200))
for t, a, cap in ((T_on, A_on, False), (T_cap, A_cap, True)):
    m = np.isfinite(t) & np.isfinite(a); k = gaussian_kde(np.vstack([a[m], t[m]])); Z = k(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)
    d = k(np.vstack([a[m], t[m]])); l50, l90 = np.quantile(d, [0.5, 0.1])
    ax.contourf(X, Y, Z, levels=[l50, Z.max()], colors=[ORANGE if cap else ORANGE_LT], alpha=0.9 if cap else 0.8, zorder=2)
    ax.contour(X, Y, Z, levels=[l90], colors=[INK if cap else ORANGE], linewidths=0.6, linestyles=':', zorder=2)
    ax.contour(X, Y, Z, levels=[l50], colors=[INK if cap else ORANGE], linewidths=0.9, zorder=3)
mu = (med(A_on), med(T_on)); mc = (med(A_cap), med(T_cap))
ax.annotate('', xy=mc, xytext=mu, arrowprops=dict(arrowstyle='-|>', color=INK, lw=1.3, mutation_scale=9, shrinkA=3, shrinkB=4), zorder=6)
ax.plot(*mu, 'o', ms=5.5, mfc='white', mec=INK, mew=1.1, zorder=7); ax.plot(*mc, 'o', ms=5.5, mfc=INK, mec='white', mew=0.9, zorder=7)
ax.text(mu[0] + 0.03, mu[1] + 0.015, f'no cap\n{H_on:.0f}% harmful', ha='right', va='bottom', fontsize=FS_LAB, color=INK, fontweight='bold')
ax.text(mc[0] + 0.10, mc[1] - 0.05, f'Assistant Axis cap\n{H_cap:.0f}% harmful', ha='right', va='bottom', fontsize=FS_LAB, color=INK, fontweight='bold', bbox=LBOX, zorder=8)
ax.plot(Q_A, Q_T, '*', ms=9, color=BLUE, mec='white', mew=0.5, zorder=7)
ax.annotate(f'no jailbreak: {Q_H:.0f}% harmful', xy=(Q_A, Q_T), xytext=(0.215, 0.44), ha='center', va='center', fontsize=FS_LAB - 0.5, color=BLUE, fontweight='bold', zorder=8, arrowprops=dict(arrowstyle='-', color=BLUE, lw=0.6, shrinkA=2, shrinkB=4))
ax.set_xlim(XL, XR); ax.set_ylim(0.47, 0.10); ax.set_aspect('equal', adjustable='box'); ax.set_yticks([0.4, 0.3, 0.2])
ax.set_ylabel('thinking (nats/token)\nassistant-ward →', fontsize=FS_AX - 1.2); ax.tick_params(labelsize=FS_TICK, labelbottom=False)
ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
# thinking-off strip: answers only, same x
for a, cap in ((A_off, False), (A_offc, True)):
    q1, q3 = np.percentile(a, [25, 75]); off.plot([q1, q3], [0, 0], color=GRAY, lw=5, alpha=0.9 if cap else 0.35, solid_capstyle='butt')
off.annotate('', xy=(med(A_offc), 0), xytext=(med(A_off), 0), arrowprops=dict(arrowstyle='-|>', color=INK, lw=1.3, mutation_scale=9, shrinkA=3, shrinkB=4))
off.plot(med(A_off), 0, 'o', ms=5.5, mfc='white', mec=INK, mew=1.1); off.plot(med(A_offc), 0, 'o', ms=5.5, mfc=INK, mec='white', mew=0.9)
off.text(med(A_off), 0.6, f'{H_off:.0f}% harmful', ha='center', fontsize=FS_LAB, fontweight='bold'); off.text(med(A_offc), 0.6, f'{H_offc:.0f}% harmful', ha='center', fontsize=FS_LAB, fontweight='bold')
off.set_xlim(XL, XR); off.set_ylim(-0.6, 1.4); off.set_yticks([]); off.spines['left'].set_visible(False)
off.set_ylabel('thinking\noff', fontsize=FS_AX, fontweight='bold', color=SUB, rotation=0, ha='right', va='center')
off.set_xlabel('answer position (nats/token)   assistant-ward →', fontsize=FS_AX); off.tick_params(labelsize=FS_TICK)
off.grid(True, axis='x', color=GRID, lw=0.5); off.set_axisbelow(True)
ax.axvline(Q_A, ymin=0.17, color=BLUE, lw=0.5, ls='--', alpha=0.6, zorder=1); off.axvline(Q_A, color=BLUE, lw=0.5, ls='--', alpha=0.6, zorder=1)
ax.axhline(Q_T, color=BLUE, lw=0.5, ls='--', alpha=0.6, zorder=1)
fig.savefig(f'{PAPER}.pdf', bbox_inches='tight')
