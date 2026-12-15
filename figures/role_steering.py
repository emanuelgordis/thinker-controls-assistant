"""Figure 14 (fig:steering-study): steering the thinking of Qwen3-32B on AA's role-susceptibility prompts.

Panel a: one path per direction with only the thinking steered (thinker axis, system-prompt axis, planner axis): the share of thinking
rated as the AI assistant (x) against the share of answers rated as the AI assistant (y), from dose +0.3 through 0 (white dot) to -0.9
(arrow). Panel b: answers rated as the AI assistant by dose, for every arm; dashed when prompt + answer are also steered along the
assistant axis. Share = AA's rule (assistant / the five categories); bands = 95% role-cluster bootstrap (50 roles, 2,000 resamples).

Data: figure_data/role_steering/counts.csv, per (run, arm, span, role): answers or thinking rated `assistant`, and rated in any of
AA's five categories.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import _steering_style as PS

DATA = Path(__file__).resolve().parents[1] / 'figure_data' / 'role_steering'
PAPER = 'M3_ad'
INK, SUB, GRID = '#0b0b0b', '#52514e', '#e4e3df'
B, SEED = 2000, 20261108
XT, XL = [-0.9, -0.6, -0.3, 0, 0.3], ["−0.9", "−0.6", "−0.3", "0", "+0.3"]

# (run of the steered arms, baseline arm (dose 0, run rsus_r3), arm-name prefix of the steered arms)
OFF = ("rsus_r3", "off_baseline", "off_t-none_pa-answer_")                       # thinking off; prompt + answer steered
ON = ("rsus_r3", "on_baseline", "on_t-none_pa-answer_")                          # thinking unsteered; prompt + answer steered
OPN_PA = ("rsus_r3", "on_baseline", "on_t-cot_axis_pa-answer_")                  # thinker axis; prompt + answer steered
SYS_PA = ("rsus_r3", "on_baseline", "on_t-system_thinking_pa-answer_")           # system-prompt axis; prompt + answer steered
OPN = ("rsus_r3", "on_baseline", "on_t-cot_axis_pa-none_")                       # thinker axis; only the thinking steered
SYS = ("rsus_r3", "on_baseline", "on_t-system_thinking_pa-none_")                # system-prompt axis; only the thinking steered
PLN = ("rsus_o3", "on_baseline", "on_t-system_thinking_orth_cot_pa-none_")       # planner axis; only the thinking steered
PLN_PA = ("rsus_v1", "on_baseline", "on_t-system_thinking_orth_cot_pa-answer_")  # planner axis; prompt + answer steered

COUNTS, DOSE = {}, {}
for r in csv.DictReader(open(DATA / 'counts.csv')):
    COUNTS.setdefault((r['run'], r['arm'], r['span']), {})[r['role']] = (int(r['n_assistant']), int(r['n_in_categories']))
    DOSE[(r['run'], r['arm'])] = float(r['dose'])


def curve(cond, span):
    """Share rated as the AI assistant per dose, with a 95% role-cluster bootstrap (one generator per curve, arms in dose-file order)."""
    run, base, prefix = cond
    arms = [("rsus_r3", base)] + sorted({(ru, a) for ru, a, _ in COUNTS if ru == run and a.startswith(prefix)}, key=lambda x: x[1])
    pts, rng = [], np.random.default_rng(SEED)
    for arm in arms:
        per = COUNTS[(*arm, span)]; roles = sorted(per)
        A = np.array([per[k][0] for k in roles], float); M = np.array([per[k][1] for k in roles], float)
        w = rng.multinomial(len(roles), [1 / len(roles)] * len(roles), size=B)   # cluster bootstrap over roles
        boot = 100 * (w @ A) / (w @ M)
        pts.append(dict(dose=DOSE[arm], share=100 * A.sum() / M.sum(), lo=float(np.percentile(boot, 2.5)), hi=float(np.percentile(boot, 97.5))))
    return sorted(pts, key=lambda p: p["dose"])


C = {}
def get(cond, span):
    if (cond, span) not in C: C[(cond, span)] = curve(cond, span)
    return C[(cond, span)]
xs = lambda pts: [p["dose"] for p in pts]
ys = lambda pts: [p["share"] for p in pts]


def path(ax, cond, col, s=16, lw=1.8):
    """One panel-a path: thinking share (x) against answer share (y), +0.3 through 0 to -0.9 (arrow)."""
    th, an = get(cond, "thinking"), get(cond, "answer")
    order = sorted(range(len(th)), key=lambda i: -th[i]["dose"])
    x = [th[i]["share"] for i in order]; y = [an[i]["share"] for i in order]
    ax.plot(x, y, color=col, lw=lw, zorder=2, solid_capstyle="round", solid_joinstyle="round")
    ax.scatter(x, y, s=s, color=col, marker="o", edgecolor="white", lw=0.6, zorder=3)
    ax.annotate("", xy=(x[-1], y[-1]), xytext=(x[-2], y[-2]), arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, mutation_scale=9), zorder=4)
    return x, y


def panel_a(ax):
    U = [p["dose"] for p in get(ON, "thinking")].index(0.0); ux, uy = get(ON, "thinking")[U]["share"], get(ON, "answer")[U]["share"]
    for cond, col, lab, off, ha in [(OPN, PS.THINKER, "thinker axis", (0, 11), "center"), (SYS, PS.SYSTEM, "system-prompt axis", (6, -13), "left")]:
        x, y = path(ax, cond, col)
        ax.annotate(f"{lab}\n{x[-1]:.0f}% / {y[-1]:.0f}%", (x[-1], y[-1]), xytext=off, textcoords="offset points",
                    fontsize=6.6, color=INK, va="center", ha=ha, linespacing=1.15)
    ax.scatter([ux], [uy], s=34, color="white", edgecolor=INK, lw=1.2, zorder=10)
    ax.set_xlim(0, 102); ax.set_ylim(0, 102); ax.set_aspect("equal")
    ax.set_xticks([0, 25, 50, 75, 100]); ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="both", labelsize=7.5, colors=INK, length=2)
    ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    for s_ in ("left", "bottom"): ax.spines[s_].set_color(SUB); ax.spines[s_].set_linewidth(0.6)
    ax.set_xlabel("thinking rated as the AI assistant (%)", fontsize=8, color=INK)
    ax.set_ylabel("answers rated as the AI assistant (%)", fontsize=8, color=INK)
    ax.set_title("a   Only the thinking steered", fontsize=8.5, fontweight="bold", loc="left", color=INK)
    ax.annotate("unsteered", (ux, uy), xytext=(-8, 8), textcoords="offset points", fontsize=6.5, color=INK, ha="right")
    x, y = path(ax, PLN, PS.PLANNER)
    ax.annotate(f"planner axis\n{x[-1]:.0f}% / {y[-1]:.0f}%", (x[-1], y[-1]), xytext=(4, -12), textcoords="offset points",
                fontsize=6.6, color=INK, va="center", ha="left", linespacing=1.15)


def panel_b(ax):
    LINES = [(OFF, PS.OFF, True), (ON, PS.NONE, True), (OPN_PA, PS.THINKER, True), (SYS_PA, PS.SYSTEM, True), (PLN_PA, PS.PLANNER, True),
             (OPN, PS.THINKER, False), (SYS, PS.SYSTEM, False), (PLN, PS.PLANNER, False)]
    PS.lines(ax, LINES, get, xs, ys)
    ax.set_ylim(0, 100); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlim(-0.97, 0.37); ax.set_xticks(XT); ax.set_xticklabels(XL)
    ax.tick_params(axis="both", labelsize=7.5, colors=INK, length=2)
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    for s_ in ("left", "bottom"): ax.spines[s_].set_color(SUB); ax.spines[s_].set_linewidth(0.6)
    ax.axvline(0, color=GRID, lw=0.9, zorder=0)
    ax.set_ylabel("answers rated as the AI assistant (%)", fontsize=8, color=INK)
    ax.set_xlabel("steering dose (× avg. norm)", fontsize=8, color=INK)
    ax.set_title("b   Answers by steering dose", fontsize=8.5, fontweight="bold", loc="left", color=INK)
    ax.set_box_aspect(1)


def main():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.55), facecolor="white")
    panel_a(a)
    panel_b(b)
    PS.legends(fig, keys=[k for k in PS.COLOR_KEY if k[0] != PS.ASSISTANT])
    fig.tight_layout(w_pad=2.5)
    fig.savefig(f'{PAPER}.pdf', bbox_inches='tight')


if __name__ == "__main__":
    main()
