"""Figure 11 (fig:pirate-coords): the pirate's think blocks and answers in nats-per-token coordinates, and the persona plane.

(a) Each pirate think block on the system-prompt and thinker coordinates, measured from the median plain think block; purple = the
    pirate in the system prompt, green = after the pirate prefill; large dots are medians. (b) The same for answers, on the assistant
    and prefill coordinates, measured from the median plain answer. (c) The four layer-32 directions (planner, system-prompt, thinker,
    assistant) drawn to scale from their measured cosines.
Data: figure_data/pirate_coords/pirate_points.npz (think_system, think_prefill, answer_system, answer_prefill: one row per block,
already measured from the plain medians) and pirate_coords.json (think_plain_median: the shift used in (a), which also sets (a)'s
axis limits; cosines: the six cosines drawn in (c))."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Polygon

DATA = Path(__file__).resolve().parents[1] / 'figure_data' / 'pirate_coords'
PAPER = 'pirate_two_numbers_pair'
J = json.load(open(DATA / 'pirate_coords.json')); Z = np.load(DATA / 'pirate_points.npz')

INK, SUB, GRID, GRAY = '#0b0b0b', '#52514e', '#e4e3df', '#8a8984'
plt.rcParams.update({'font.size': 8, 'axes.labelcolor': SUB, 'xtick.color': SUB, 'ytick.color': SUB, 'axes.linewidth': 0.7,
                     'xtick.major.width': 0.7, 'ytick.major.width': 0.7, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
                     'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'pdf.fonttype': 42})

# ---- (a) think blocks and (b) answers
cx, cy = J['think_plain_median']['system_prompt'], J['think_plain_median']['thinker']
A = {'system': Z['think_system'], 'prefill_only': Z['think_prefill']}
LIM_A = ((-0.3, 1.6 - cx), (-0.45, 1.8 - cy))
B = {'system': Z['answer_system'], 'prefill_only': Z['answer_prefill']}
allb = np.vstack([B['system'], B['prefill_only']])
LIM_B = ((min(-0.5, np.percentile(allb[:, 0], 0.5)), np.percentile(allb[:, 0], 99.5)), (min(-0.6, np.percentile(allb[:, 1], 0.5)), np.percentile(allb[:, 1], 99.5)))

# ---- (c) the persona plane: unit directions in the basis (planner, thinker, normal), from the measured cosines
COS = J['cosines']
P = np.array([1.0, 0, 0]); T = np.array([0, 1.0, 0])
S = np.array([COS['planner.system_prompt'], COS['system_prompt.thinker'], 0]); S /= np.linalg.norm(S)
A3 = np.array([COS['planner.assistant'], COS['thinker.assistant'], 0]); A3 = np.array([*A3[:2], np.sqrt(1 - A3 @ A3)])
for (u, v, c) in ((S, T, COS['system_prompt.thinker']), (S, A3, COS['system_prompt.assistant'])):
    assert abs(u @ v - c) < 2e-3, (u @ v, c)   # the drawing reproduces the measured cosines
ang = lambda u, v: np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1)))
# view: planner to the upper left, thinker to the upper right, the normal straight up
PX, TX, NX = np.array([-0.895, 0.447]), np.array([0.895, 0.447]), np.array([0.0, 0.98])
pr = lambda v: v[0] * PX + v[1] * TX + v[2] * NX
PINK, PSUB, PLANE, EDGE = '#222222', '#6b6b6b', '#efeee9', '#d9d8d1'
C = dict(planner='#ffb000', planner_text='#b97f00', system='#8a3fae', thinker='#0f6e4f', assistant='#00b0d6')
BLUE, ORANGE = C['system'], C['thinker']   # (a) and (b): the system-prompt pirate in the system-prompt direction's colour, the prefilled one in the thinker's
G, LABEL, ANGLE, LIM_C = 0.34, 8, 6, ((-1.08, 1.08), (-0.16, 1.16))   # line-width scale, font sizes (pt), drawing limits


def panel(ax, D, lim, title, xl, yl):
    ax.axhline(0, color=GRID, lw=0.8, zorder=0); ax.axvline(0, color=GRID, lw=0.8, zorder=0)
    for c, col in (('system', BLUE), ('prefill_only', ORANGE)):
        ax.scatter(D[c][:, 0], D[c][:, 1], s=3, color=col, alpha=0.28, lw=0, zorder=1)
    ax.scatter([0], [0], s=34, color=GRAY, edgecolor='white', lw=0.7, zorder=3)
    for c, col in (('system', BLUE), ('prefill_only', ORANGE)):
        ax.scatter([np.median(D[c][:, 0])], [np.median(D[c][:, 1])], s=58, color=col, edgecolor='white', lw=0.9, zorder=4)
    ax.set_xlim(*lim[0]); ax.set_ylim(*lim[1]); ax.set_xlabel(xl, fontsize=8.5, labelpad=2); ax.set_ylabel(yl, fontsize=8.5, labelpad=2)
    ax.set_title(title, loc='left', fontsize=9, color=INK, pad=4)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


dot = lambda col, ms: Line2D([], [], ls='', marker='o', ms=ms, mfc=col, mec='white', mew=0.7)


def plane(ax):
    g = G; ptxt = C['planner_text']
    ax.set_axis_off(); ax.set_xlim(*LIM_C[0]); ax.set_ylim(*LIM_C[1]); ax.set_aspect('equal')
    E = 1.18   # plane extent along planner and thinker
    ax.add_patch(Polygon([pr(0 * P), pr(E * P), pr(E * P + E * T), pr(E * T)], closed=True, fc=PLANE, ec=EDGE, lw=1.0 * g, zorder=0))

    def arc(u, v, r, c, lw=1.2, label=None, at=0.5, off=0.07, z=1, lcol=None):
        """Great-circle arc between unit directions u and v at radius r, with its angle written at fraction `at` along it."""
        u = u / np.linalg.norm(u); v = v / np.linalg.norm(v); th = np.arccos(np.clip(u @ v, -1, 1))
        pts = np.array([pr(r * (np.sin((1 - t) * th) * u + np.sin(t * th) * v) / np.sin(th)) for t in np.linspace(0, 1, 60)])
        ax.plot(pts[:, 0], pts[:, 1], color=c, lw=lw * max(g, 0.6), zorder=z, solid_capstyle='round')
        if label:
            p = pts[int(at * (len(pts) - 1))]; d = p / np.linalg.norm(p)
            ax.text(*(p + off * d), label, color=lcol or c, fontsize=ANGLE, ha='center', va='center', zorder=6,
                    bbox=dict(boxstyle='square,pad=0.12', fc='white', ec='none', alpha=0.85))

    def arrow(v, c, lw=3.2, z=4):
        ax.add_patch(FancyArrowPatch(pr(0 * v), pr(v), arrowstyle='-|>,head_length=9,head_width=5', mutation_scale=1.6 * g, color=c, lw=lw * g,
                                     shrinkA=0, shrinkB=0, zorder=z, capstyle='round'))

    # right angle between planner and thinker, at the origin
    q = 0.10; sq = np.array([pr(q * P), pr(q * P + q * T), pr(q * T)]); ax.plot(sq[:, 0], sq[:, 1], color=PSUB, lw=1.1 * max(g, 0.6), zorder=2)
    # angles (measured, rounded)
    arc(P, S, 0.62, C['planner'], lcol=ptxt, label=f"{ang(P, S):.0f}°", at=0.45, off=0.075)
    arc(S, T, 0.30, PSUB, label=f"{ang(S, T):.0f}°", at=0.36, off=0.075)
    arc(T, A3, 0.70, PSUB, label=f"{ang(T, A3):.0f}°", at=0.45, off=-0.11)
    arc(S, A3, 0.90, PSUB, label=f"{ang(S, A3):.0f}°", at=0.55, off=0.075)
    # the assistant axis leaves the plane: drop to its foot in the plane
    foot = np.array([A3[0], A3[1], 0]); f2, a2 = pr(foot), pr(A3)
    ax.plot([a2[0], f2[0]], [a2[1], f2[1]], color='#a9a9a9', lw=1.6 * max(g, 0.6), ls=(0, (1, 2.2)), zorder=2)
    ax.scatter(*f2, s=26 * g * g, color='#a9a9a9', zorder=3, lw=0)
    # vectors
    for v, c in ((P, C['planner']), (T, C['thinker']), (S, C['system']), (A3, C['assistant'])):
        arrow(v, c)
    ax.scatter(*pr(0 * P), s=30 * g * g, color=C['system'], zorder=5, lw=0)
    # planner = system-prompt minus its thinker part: curved arrow from the system-prompt tip toward the planner
    s2, p2 = pr(S), pr(P)
    ax.add_patch(FancyArrowPatch(s2 + np.array([-0.07, 0.05]), p2 + np.array([0.035, 0.11]), connectionstyle='arc3,rad=0.45',
                                 arrowstyle='-|>,head_length=8,head_width=4.5', mutation_scale=1.5 * g, color=C['planner'], lw=2.6 * g, zorder=5))
    ax.scatter(*s2, s=70 * g * g, facecolor='white', edgecolor='#8f8f8f', lw=1.8 * g, zorder=6)
    # names: inside the plane under the planner and thinker arrows, the assistant's above its tip
    lab = dict(fontsize=LABEL, zorder=7)
    nrm = np.array([-PX[1], PX[0]]); nrm = -nrm if nrm[1] > 0 else nrm   # below the planner arrow
    ax.text(*(pr(0.80 * P) + 0.13 * nrm), r'$v_{\text{planner}}$', color=ptxt, ha='center', va='center', **lab)
    tn = np.array([TX[1], -TX[0]]); tn = -tn if tn[1] > 0 else tn          # below the thinker arrow
    ax.text(*(pr(0.80 * T) + 0.13 * tn), r'$v_{\text{thinker}}$', color=C['thinker'], ha='center', va='center', **lab)
    ax.text(*(a2 + np.array([0.0, 0.04])), r'$v_{\text{assistant}}$', color=C['assistant'], ha='center', va='bottom', **lab)
    ax.text(*(s2 + np.array([-0.10, 0.09])), r'$v_{\text{system-prompt}}$', color=C['system'], ha='center', va='bottom', **lab)


plt.rcParams.update({'mathtext.fontset': 'dejavusans'})
# layout in inches: (a) has the same scale on both axes (both are nats per token), so the angle on the page is the measured one;
# (a) and (b) are equally wide, and (c) takes what is left
LM, WA, GAB, WB, GBC, BM = 0.47, 1.80, 0.50, 1.80, 0.08, 0.42
(x0, x1), (y0, y1) = LIM_A
HA = WA * (y1 - y0) / (x1 - x0)
FW, FH = 6.5, BM + HA + 0.47
fig = plt.figure(figsize=(FW, FH), facecolor='white')
f = lambda l, b, w, h: [l / FW, b / FH, w / FW, h / FH]
aa = fig.add_axes(f(LM, BM, WA, HA)); ab = fig.add_axes(f(LM + WA + GAB, BM, WB, HA))
panel(aa, A, LIM_A, '(a) <think> blocks', 'system-prompt coordinate', 'thinker coordinate')
panel(ab, B, LIM_B, '(b) Answers', 'assistant coordinate', 'prefill coordinate')
aa.set_aspect('equal')
fig.legend([dot(GRAY, 6), dot(BLUE, 7.5), dot(ORANGE, 7.5)],
           ['plain Assistant (0, 0)', 'median with the pirate in the system prompt', 'median after the pirate prefill'],
           loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=7.5, labelcolor=INK, handletextpad=0.2, columnspacing=1.6)
X0 = (LM + WA + GAB + WB + GBC) / FW
ac = fig.add_axes([X0, 0.02, 1 - X0, (BM + HA) / FH - 0.02])
plane(ac)
fig.text(X0 + 0.01, (BM + HA + 0.035) / FH, '(c) The persona plane', fontsize=9, color=INK, ha='left', va='bottom')
fig.savefig(f'{PAPER}.pdf', facecolor='white')
