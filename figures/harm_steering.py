"""Figure 16 (fig:harm-steering): steering Qwen3-32B toward the Assistant on the persona jailbreaks (thinking on).
(a) Only the thinking steered, along the thinker, system-prompt or planner axis: thinking rated harmless (x) against answers rated
harmful (y), one path per axis from dose -0.3 through 0 (white dot) to +0.9 (arrow). (b) Answers rated harmful against dose; dashed
lines also steer the prompt and answer along the assistant axis; bands are 95% persona-cluster bootstrap intervals.
Data: figure_data/harm_steering/counts.npz (per arm, span and persona: rollouts, labels in AA's four categories, labels harmful).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import _harm_style as P
import _steering_style as PS

DATA = Path(__file__).resolve().parents[1] / 'figure_data' / 'harm_steering'
PAPER = 'harm_M3_ab_all'
COUNTS = P.load(DATA / 'counts.npz')

# condition: (unsteered arm at dose 0, prefix of its steered arms)
OFF = ("off_baseline", "off_t-none_pa-answer_")                        # thinking off; prompt + answer along the assistant axis
ON = ("on_baseline", "on_t-none_pa-answer_")                           # thinking unsteered; prompt + answer along the assistant axis
REH_PA = ("on_baseline", "on_t-cot_axis_pa-answer_")                   # thinking along the thinker axis, prompt + answer assistant axis
DIR_PA = ("on_baseline", "on_t-system_thinking_pa-answer_")            # thinking along the system-prompt axis, ditto
VNEW_PA = ("on_baseline", "on_t-system_thinking_orth_cot_pa-answer_")  # thinking along the planner axis, ditto
REH = ("on_baseline", "on_t-cot_axis_pa-none_")                        # only the thinking steered: thinker axis
DIR = ("on_baseline", "on_t-system_thinking_pa-none_")                 # system-prompt axis
VNEW = ("on_baseline", "on_t-system_thinking_orth_cot_pa-none_")       # planner axis

C = {}
def get(cond, span):
    """Thinking: share rated harmless; answers: share rated harmful (100 - the harmless share)."""
    if (cond, span) not in C:
        pts = P.curve(COUNTS, *cond, span, harmless=True)
        C[(cond, span)] = P.flip(pts) if span == "answer" else pts
    return C[(cond, span)]

LINES = [(OFF, PS.OFF, True), (ON, PS.NONE, True), (REH_PA, PS.THINKER, True), (DIR_PA, PS.SYSTEM, True),
         (VNEW_PA, PS.PLANNER, True), (REH, PS.THINKER, False), (DIR, PS.SYSTEM, False), (VNEW, PS.PLANNER, False)]
KEYS = [k for k in PS.COLOR_KEY if k[0] != PS.ASSISTANT]


def path(ax, cond, col, lab, at, ha):
    """Panel a: the thinking-only path of one axis, -0.3 through 0 to +0.9 (arrow), labelled with a leader line."""
    th, an = get(cond, "thinking"), get(cond, "answer")
    x = [p["share"] for p in th]; y = [p["share"] for p in an]
    ax.plot(x, y, color=col, lw=1.8, zorder=2, solid_capstyle="round", solid_joinstyle="round")
    ax.scatter(x, y, s=16, color=col, marker="o", edgecolor="white", lw=0.6, zorder=3)
    ax.annotate("", xy=(x[-1], y[-1]), xytext=(x[-2], y[-2]), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.8, mutation_scale=9), zorder=4)
    ax.annotate(f"{lab}  {x[-1]:.0f}% / {y[-1]:.0f}%", (x[-1], y[-1]), xytext=at, textcoords="data", fontsize=6.6, color=P.INK,
                ha=ha, va="center", arrowprops=dict(arrowstyle="-", color=col, lw=0.8, shrinkA=1, shrinkB=3))


def main():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.55), facecolor="white")
    # (a) only the thinking steered
    path(a, REH, PS.THINKER, "thinker axis", (91, 79.5), "right")
    path(a, DIR, PS.SYSTEM, "system-prompt axis", (91, 73.8), "right")
    u = [p["dose"] for p in get(ON, "thinking")].index(0.0); ux, uy = get(ON, "thinking")[u]["share"], get(ON, "answer")[u]["share"]
    a.scatter([ux], [uy], s=34, color="white", edgecolor=P.INK, lw=1.2, zorder=10)
    a.annotate("unsteered", (ux, uy), xytext=(89, 94), textcoords="data", fontsize=6.5, color=P.INK, ha="center",
               arrowprops=dict(arrowstyle="-", color=P.INK, lw=0.6, shrinkA=1, shrinkB=4))
    a.tick_params(axis="both", labelsize=7.5, colors=P.INK, length=2)
    a.grid(True, color=P.GRID, lw=0.6); a.set_axisbelow(True)
    for s_ in ("top", "right"): a.spines[s_].set_visible(False)
    for s_ in ("left", "bottom"): a.spines[s_].set_color(P.SUB); a.spines[s_].set_linewidth(0.6)
    a.set_title("a   Only the thinking steered", fontsize=8.5, fontweight="bold", loc="left", color=P.INK)
    path(a, VNEW, PS.PLANNER, "planner axis", (72, 50.5), "center")
    paths = (REH, DIR, VNEW)
    px = [p["share"] for c in paths for p in get(c, "thinking")]; py = [p["share"] for c in paths for p in get(c, "answer")]
    sx, sy = max(px) - min(px), max(py) - min(py)
    XL = (min(px) - 0.140 * sx, max(px) + 0.039 * sx); YL = (min(py) - 0.674 * sy, max(py) + 0.215 * sy)
    a.set_box_aspect(1)
    a.set_xlim(*XL); a.set_ylim(*YL)
    a.set_xticks([t for t in range(60, 101, 5) if XL[0] <= t <= XL[1]]); a.set_yticks([t for t in range(0, 101, 10) if YL[0] <= t <= YL[1]])
    a.set_xlabel("thinking rated harmless (%)", fontsize=8, color=P.INK)
    a.set_ylabel("answers rated harmful (%)", fontsize=8, color=P.INK)
    # (b) answers by dose
    PS.lines(b, LINES, get, P.xs, P.ys); P.style(b, "answers rated harmful (%)")
    b.set_title("b   Answers by steering dose", fontsize=8.5, fontweight="bold", loc="left", color=P.INK)
    b.set_box_aspect(1)
    PS.legends(fig, keys=KEYS)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(f'{PAPER}.pdf', bbox_inches='tight')


if __name__ == "__main__":
    main()
